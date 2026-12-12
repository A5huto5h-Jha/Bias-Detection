import uuid

import pytest

from backend.assessment.aggregation import EvidenceVoiceInput, aggregate_independent_evidence
from backend.assessment.confidence import compute_calibrated_confidence_and_intervals
from backend.assessment.methodology import DIMENSION_METHODOLOGY, render_one_page_methodology_note
from backend.assessment.report_writer import (
    StructuredFinding,
    generate_validated_assessment_report,
    validate_report_sentences_cited,
)
from backend.database.models import Assessment, Investigation
from backend.database.session import SessionLocal


# Hour 1 Done-When: Separate 5 dimensions defined with definition, inputs, range, and what it does NOT mean
def test_hour1_methodology_dimensions_and_contract():
    expected_keys = {
        "sensationalism",
        "selectivity",
        "attribution",
        "framing_divergence",
        "factual_divergence",
    }
    assert set(DIMENSION_METHODOLOGY.keys()) == expected_keys

    for key, spec in DIMENSION_METHODOLOGY.items():
        assert spec.score_range == (0.0, 1.0)
        assert len(spec.inputs) >= 2
        assert "not" in spec.what_it_does_not_mean.lower()

    note = render_one_page_methodology_note()
    assert "What It Does NOT Mean" in note
    assert "Sensationalism" in note and "Factual Divergence" in note


# Hour 2 Done-When: A test with 8 wire copies counts as 1 effective voice
def test_hour2_eight_wire_copies_collapse_into_one_voice():
    wire_items: list[EvidenceVoiceInput] = []
    dependent_links: list[tuple[str, str]] = []

    for i in range(8):
        art_id = f"art-wire-{i}"
        wire_items.append(
            EvidenceVoiceInput(
                evidence_id=f"ev-wire-{i}",
                article_id=art_id,
                publisher_id=f"pub-{i}",
                publisher_name=f"Affiliate Outlet {i}",
                source_role="wire_agency" if i == 0 else "syndicated_copy",
                stance="support",
                dimension_signals={
                    "sensationalism": 0.15,
                    "selectivity": 0.20,
                    "attribution": 0.10,
                    "framing_divergence": 0.12,
                    "factual_divergence": 0.05,
                },
            )
        )
        if i > 0:
            # Link every syndicated copy back to the wire dispatch (art-wire-0)
            dependent_links.append(("art-wire-0", art_id))

    agg = aggregate_independent_evidence(wire_items, dependent_pairs=dependent_links)
    assert agg.raw_source_count == 8
    assert agg.effective_independent_sources == 1.0
    assert len(agg.collapsed_voices) == 1
    assert agg.collapsed_voices[0].member_count == 8
    assert agg.collapsed_voices[0].role_weight == 0.85


# Hour 3 Done-When: Low-evidence example abstains with an explanation; multi-source produces bootstrap intervals
def test_hour3_low_evidence_abstains_with_explanation():
    # Low-evidence scenario: only 1 noisy/low-margin source
    low_items = [
        EvidenceVoiceInput(
            evidence_id="ev-low-1",
            article_id="art-low-1",
            publisher_id="pub-low-1",
            publisher_name="Single Blog",
            source_role="commentary",
            stance="insufficient_evidence",
            dimension_signals={
                "sensationalism": 0.60,
                "selectivity": 0.50,
                "attribution": 0.40,
                "framing_divergence": 0.55,
                "factual_divergence": 0.30,
            },
            relevance_score=0.40,
            nli_margin=0.10,
            extraction_confidence=0.65,
        )
    ]
    low_agg = aggregate_independent_evidence(low_items)
    low_conf = compute_calibrated_confidence_and_intervals(low_agg)

    assert low_conf.abstained is True
    assert low_conf.abstention_reason is not None
    assert "abstained" in low_conf.abstention_reason.lower()
    assert low_conf.overall_confidence < 0.50

    # High-evidence scenario: 4 independent outlets agreeing
    strong_items = [
        EvidenceVoiceInput(
            evidence_id=f"ev-str-{i}",
            article_id=f"art-str-{i}",
            publisher_id=f"pub-str-{i}",
            publisher_name=f"Independent Paper {i}",
            source_role="original_reporting",
            stance="support",
            dimension_signals={
                "sensationalism": 0.20 + (i * 0.02),
                "selectivity": 0.15,
                "attribution": 0.10,
                "framing_divergence": 0.18,
                "factual_divergence": 0.05,
            },
            relevance_score=0.90,
            nli_margin=0.82,
            extraction_confidence=0.92,
        )
        for i in range(4)
    ]
    strong_agg = aggregate_independent_evidence(strong_items)
    strong_conf = compute_calibrated_confidence_and_intervals(strong_agg)

    assert strong_conf.abstained is False
    assert strong_conf.abstention_reason is None
    assert strong_conf.overall_confidence >= 0.75
    interval = strong_conf.dimension_intervals["sensationalism"]
    assert interval.ci_low <= interval.point_estimate <= interval.ci_high


# Hour 4 Done-When: Report with an uncited sentence is rejected and regenerated, then saved to DB
@pytest.mark.anyio
async def test_hour4_uncited_sentence_rejected_and_regenerated():
    db = SessionLocal()
    tag = uuid.uuid4().hex[:8]

    try:
        inv = Investigation(input_type="text", submitted_text=f"Assessment test {tag}", status="running")
        db.add(inv)
        db.commit()
        db.refresh(inv)

        items = [
            EvidenceVoiceInput(
                evidence_id=f"ev-r-{i}",
                article_id=f"art-r-{i}",
                publisher_id=f"pub-r-{i}",
                publisher_name=f"Paper {i}",
                source_role="original_reporting",
                stance="support",
                dimension_signals={
                    "sensationalism": 0.25,
                    "selectivity": 0.30,
                    "attribution": 0.15,
                    "framing_divergence": 0.20,
                    "factual_divergence": 0.10,
                },
                relevance_score=0.88,
                nli_margin=0.78,
                extraction_confidence=0.90,
            )
            for i in range(3)
        ]
        agg = aggregate_independent_evidence(items)
        conf = compute_calibrated_confidence_and_intervals(agg)

        findings = [
            StructuredFinding(
                finding_id="F-01",
                dimension="selectivity",
                summary="Submitted article omitted the $1.4B cost overrun reported by three outlets.",
                evidence_id="ev-r-0",
                publisher="Paper 0",
                source_url="https://example.org/p0",
                excerpt="Project costs exceeded estimates by $1.4B.",
            ),
            StructuredFinding(
                finding_id="F-02",
                dimension="sensationalism",
                summary="Headline used neutral language aligned with body reporting.",
                evidence_id="ev-r-1",
                publisher="Paper 1",
                source_url="https://example.org/p1",
                excerpt="Ministry inaugurated coastal rail line on Friday.",
            ),
        ]

        # Attempt 1 returns an uncited second sentence -> MUST be rejected
        # Attempt 2 cites [F-01] and [F-02] in every sentence -> MUST be accepted
        call_counter = {"n": 0}

        async def mock_report_writer(ctx: dict, feedback: str | None) -> str:
            call_counter["n"] += 1
            if call_counter["n"] == 1:
                return (
                    "The submitted article omitted the $1.4B cost overrun [F-01]. "
                    "Overall editorial tone appears biased without specific evidence."
                )
            assert feedback is not None and "REJECTED" in feedback
            return (
                "The submitted article omitted the $1.4B cost overrun reported by independent outlets [F-01]. "
                "Headline phrasing remained aligned with the underlying body text [F-02]."
            )

        report = await generate_validated_assessment_report(
            inv.id,
            agg,
            conf,
            findings,
            mock_report_writer,
            db=db,
        )

        assert report.regeneration_attempts == 2
        assert len(report.rejected_drafts) == 1
        ok, uncited = validate_report_sentences_cited(report.narrative_summary, {"F-01", "F-02"})
        assert ok is True and uncited == []

        saved_row = db.query(Assessment).filter(Assessment.investigation_id == inv.id).first()
        assert saved_row is not None
        assert saved_row.abstained is False
        assert len(saved_row.citations) == 2
    finally:
        db.close()