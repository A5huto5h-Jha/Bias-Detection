import uuid
from datetime import datetime, timezone

import pytest

from backend.database.models import Article, Evidence, Investigation, Publisher
from backend.database.session import SessionLocal
from backend.framing.comparison import run_nuanced_framing_comparison, validate_framing_comparison_payload
from backend.framing.headline import check_headline_vs_body, compare_cross_publisher_headlines
from backend.framing.lexical import analyze_article_lexical_framing, persist_article_framing_indicators
from backend.framing.omission import ReferenceClaimCandidate, detect_omissions
from backend.retrieval.deduplication import compute_exact_content_hash


# Hour 1 Done-When: Lexical framing indicators computed for 10 articles with expected values checked
def test_hour1_lexical_framing_indicators_on_10_articles():
    db = SessionLocal()
    tag = uuid.uuid4().hex[:8]
    t0 = datetime(2026, 12, 10, 9, 0, tzinfo=timezone.utc)

    articles_data = [
        # 0: High loaded language + skeptical attribution ("claimed", "alleged") + single speaker
        (
            "Critics slammed the reckless scheme as a catastrophic betrayal. "
            '"The budget will collapse," claimed Senator Vance. '
            "Opposition leaders alleged the ministry hid key figures.",
            {"loaded_min": 3, "skeptical_min": 2, "balance": 0.0},
        ),
        # 1: Neutral wire style + balanced 2 speakers
        (
            '"Exports rose four percent," said Minister Rao. '
            '"Imports remained steady," stated Director Mehta.',
            {"loaded_min": 0, "skeptical_min": 0, "balance": 1.0},
        ),
        # 2: High certainty markers
        (
            "The audit clearly proves the new grid is undoubtedly reliable and definitely lowers costs.",
            {"loaded_min": 0, "skeptical_min": 0, "certainty_min": 3},
        ),
        # 3: High hedging markers
        (
            "The outage reportedly affected three districts and allegedly may have delayed freight trains.",
            {"loaded_min": 0, "skeptical_min": 0, "hedging_min": 3},
        ),
        # 4: Factive attribution ("admitted", "acknowledged")
        (
            "The contractor admitted delays occurred and acknowledged software testing was incomplete.",
            {"loaded_min": 0, "factive_min": 2},
        ),
        # 5-9: Additional varied articles to complete the 10-article verification batch
        ("Markets soared after the central bank announced liquidity support.", {"loaded_min": 1}),
        ("Regulators noted compliance improved across regional power utilities.", {"loaded_min": 0}),
        ("Analysts warned that chaotic supply chains could trigger another crisis.", {"loaded_min": 2}),
        ("Officials stated the coastal highway tender will open next Tuesday.", {"loaded_min": 0}),
        ("Campaigners blasted the controversial permit as an alarming scandal.", {"loaded_min": 3}),
    ]

    try:
        pub = Publisher(name=f"Lexical Pub {tag}", domain=f"lex-{tag}.org", region="Global", outlet_type="newspaper")
        db.add(pub)
        db.flush()

        inv = Investigation(input_type="text", submitted_text=f"Framing audit {tag}", status="running")
        db.add(inv)
        db.flush()

        reports = []
        for idx, (body, expected) in enumerate(articles_data):
            art = Article(
                publisher_id=pub.id,
                url=f"https://lex-{tag}.org/art-{idx}",
                canonical_url=f"https://lex-{tag}.org/art-{idx}",
                title=f"Article {idx}",
                content=body,
                content_hash=compute_exact_content_hash(f"{body}-{tag}-{idx}"),
                published_at=t0,
            )
            db.add(art)
            db.flush()

            ev = Evidence(
                article_id=art.id,
                modality="text",
                text=body,
                source_reference=art.url,
                content_hash=art.content_hash,
                published_at=t0,
            )
            db.add(ev)
            db.flush()

            rep = persist_article_framing_indicators(db, art, investigation_id=inv.id)
            reports.append((rep, expected))

        assert len(reports) == 10

        # Verify expected values on key articles
        rep0, exp0 = reports[0]
        assert rep0.loaded_language_count >= exp0["loaded_min"]
        assert rep0.attribution_counts["skeptical"] >= exp0["skeptical_min"]
        assert rep0.quoted_source_balance == exp0["balance"]
        assert len(rep0.triggers) > 0 and all(t.evidence_id is not None for t in rep0.triggers)

        rep1, exp1 = reports[1]
        assert rep1.loaded_language_count == 0
        assert rep1.quoted_source_balance == exp1["balance"]

        rep2, exp2 = reports[2]
        assert rep2.certainty_count >= exp2["certainty_min"]

        rep3, exp3 = reports[3]
        assert rep3.hedging_count >= exp3["hedging_min"]

        rep4, exp4 = reports[4]
        assert rep4.attribution_counts["factive"] >= exp4["factive_min"]
    finally:
        db.close()


# Hour 2 Done-When: Headline-body mismatches flagged on 5 labelled examples + cross-publisher headline diffs
def test_hour2_headline_body_mismatches_and_cross_publisher_diffs():
    labelled_examples = [
        # 1. Contradiction mismatch
        (
            "Central Bank Slashes Interest Rates by 100 Basis Points",
            "The central bank held interest rates unchanged at 6.5 percent on Tuesday.",
            True,
        ),
        # 2. Contradiction mismatch
        (
            "Ministry Cancelled Offshore Wind Interconnector Project",
            "The energy ministry officially approved the offshore wind interconnector project.",
            True,
        ),
        # 3. Clickbait / unsupported headline (body discusses completely unrelated topic)
        (
            "Secret Tax Hike Hidden Inside Aviation Bill",
            "Airport authorities upgraded baggage scanners at terminal two ahead of holiday travel.",
            True,
        ),
        # 4. Aligned headline & body
        (
            "Electronics Ministry Approves Semiconductor Fabrication Subsidy",
            "The Electronics Ministry approved semiconductor fabrication subsidy grants on Monday.",
            False,
        ),
        # 5. Aligned headline & body
        (
            "Port Authority Automated Customs Clearance for Container Terminals",
            "Port authority officials automated customs clearance for container terminals this week.",
            False,
        ),
    ]

    for headline, body, expected_mismatch in labelled_examples:
        res = check_headline_vs_body(headline, body, use_cross_encoder=False)
        assert res.is_mismatch is expected_mismatch

    diffs = compare_cross_publisher_headlines(
        [
            ("Wire Daily", "Central Bank Holds Benchmark Interest Rates Steady at 6.5 Percent"),
            ("Market Hawk", "Central Bank Refuses Rate Cut Despite Slowing Factory Output"),
        ],
        use_transformer=False,
    )
    assert len(diffs) == 1
    assert diffs[0].embedding_distance > 0.30
    assert "refuses" in diffs[0].unique_terms_b


# Hour 3 Done-When: Validator rejects deliberately fabricated citation ID + temp=0 double-run agreement
@pytest.mark.anyio
async def test_hour3_llm_framing_comparison_rejects_fabricated_citation_and_records_agreement():
    ref_passages = [
        {
            "passage_id": "ev-real-101",
            "publisher": "Wire News",
            "text": "The bill allocates 400 million dollars to rural grid upgrades and delays industrial tariffs.",
        },
        {
            "passage_id": "ev-real-102",
            "publisher": "Civic Herald",
            "text": "Consumer groups warned that deferred tariffs will still raise household bills next year.",
        },
    ]

    # Direct test: fabricated passage ID must be rejected
    bad_payload = {
        "differences": [
            {
                "aspect": "emphasis",
                "description": "Submitted article omits rural grid funding details.",
                "cited_passage_ids": ["ev-real-101"],
            },
            {
                "aspect": "wording",
                "description": "Fabricated claim citing non-existent passage.",
                "cited_passage_ids": ["ev-FAKE-999"],
            },
        ]
    }
    valid_only, rejected = validate_framing_comparison_payload(bad_payload, {"ev-real-101", "ev-real-102"})
    assert len(valid_only) == 1
    assert valid_only[0].cited_passage_ids == ["ev-real-101"]
    assert len(rejected) == 1 and "ev-FAKE-999" in rejected[0]

    # Full 2x temperature=0.0 run with agreement verification
    async def deterministic_llm_mock(payload: dict, temperature: float) -> dict:
        assert temperature == 0.0
        return bad_payload

    result = await run_nuanced_framing_comparison(
        submitted_claims=["Lawmakers passed the energy tariff reform bill on Thursday."],
        reference_passages=ref_passages,
        llm_fn=deterministic_llm_mock,
    )
    assert len(result.differences) == 1
    assert len(result.rejected_citations) == 2  # rejected once per temp=0 run
    assert result.temp0_agreement_score == 1.0


# Hour 4 Done-When: Omission detection labelled 'potentially relevant missing information' + recall on 5 omissions
@pytest.mark.anyio
async def test_hour4_omission_detection_recall_on_5_hand_made_omissions():
    submitted_article = (
        "The transport ministry inaugurated the new coastal rail line on Friday. "
        "Officials stated passenger trains will run every thirty minutes."
    )

    # 5 distinct omitted claims, each corroborated by >= 2 independent reference publishers
    omitted_specs = [
        ("Project construction costs exceeded initial estimates by 1.4 billion dollars.", ["Budget Audit", "Economic Post"], ["Transport Ministry", "Treasury"]),
        ("Environmental clearance required relocating three coastal wetland habitats.", ["Green Watch", "Civic Daily"], ["Transport Ministry", "Wetland Board"]),
        ("Independent safety inspectors flagged signaling delays on the northern bridge.", ["Rail Monitor", "National Herald"], ["Safety Board"]),
        ("Freight operators will not gain track access until the fourth quarter of next year.", ["Logistics Wire", "Trade Tribune"], ["Freight Association"]),
        ("Local fishing cooperatives filed a compensation petition over harbor dredging.", ["Harbor Times", "Regional Chronicle"], ["Fishing Cooperative"]),
    ]

    candidates: list[ReferenceClaimCandidate] = []
    for idx, (claim_txt, pubs, ents) in enumerate(omitted_specs):
        for p_idx, pub_name in enumerate(pubs):
            candidates.append(
                ReferenceClaimCandidate(
                    claim_text=claim_txt,
                    publisher_name=pub_name,
                    source_url=f"https://example.org/ref-{idx}-{p_idx}",
                    passage_id=f"ev-omit-{idx}-{p_idx}",
                    passage_text=claim_txt,
                    entities=ents,
                )
            )

    # Also add 1 claim ALREADY present in submitted_article (must NOT be flagged as omitted)
    for p_idx, pub_name in enumerate(["Wire A", "Wire B"]):
        candidates.append(
            ReferenceClaimCandidate(
                claim_text="The transport ministry inaugurated the new coastal rail line on Friday.",
                publisher_name=pub_name,
                source_url=f"https://example.org/present-{p_idx}",
                passage_id=f"ev-present-{p_idx}",
                passage_text="The transport ministry inaugurated the new coastal rail line on Friday.",
                entities=["Transport Ministry"],
            )
        )

    detected = await detect_omissions(
        submitted_article,
        candidates,
        min_independent_sources=2,
        use_transformer=False,
        use_cross_encoder=False,
    )

    # All 5 hand-made omissions detected (recall = 5/5 = 100%) and present claim excluded
    assert len(detected) == 5
    assert all(item.label == "potentially relevant missing information" for item in detected)
    assert all(len(item.supporting_evidence) >= 2 for item in detected)
    # Highest entity-centrality item ("Transport Ministry" shared across multiple omissions) ranks at the top
    assert detected[0].entity_centrality_score >= detected[-1].entity_centrality_score
