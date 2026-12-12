import re
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from sqlalchemy.orm import Session

from backend.assessment.aggregation import IndependenceAggregationResult
from backend.assessment.confidence import CalibratedAssessmentConfidence
from backend.assessment.methodology import DIMENSION_METHODOLOGY
from backend.database.models import Assessment

# Async LLM writer signature: (structured_context, feedback_error_or_none) -> narrative_text
ReportWriterLlmFn = Callable[[dict, str | None], Awaitable[str]]


@dataclass
class StructuredFinding:
    finding_id: str  # e.g. "F-01"
    dimension: str
    summary: str
    evidence_id: str
    publisher: str
    source_url: str
    excerpt: str


@dataclass
class FinalAssessmentReport:
    investigation_id: str
    dimensions: dict[str, dict]
    findings: list[StructuredFinding]
    citations: list[dict[str, str]]
    confidence: dict
    limitations: list[str]
    narrative_summary: str
    regeneration_attempts: int
    rejected_drafts: list[str] = field(default_factory=list)


def validate_report_sentences_cited(
    narrative_text: str,
    valid_finding_ids: set[str],
) -> tuple[bool, list[str]]:
    """
    Day 8 Hour 4 Sentence-Level Citation Validator:
    - Report ke har sentence ko split karke check karta hai ki usme kam se kam ek valid
      finding ID (`[F-01]`, `[F-02]`, etc.) cite kiya gaya hai ya nahi.
    - Agar ek bhi sentence bina citation ke ho (ya fake finding ID cite kare),
      toh `(False, uncited_sentences)` return karke draft ko reject karta hai.
    """
    clean_text = (narrative_text or "").strip()
    if not clean_text:
        return False, ["<empty report>"]

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", clean_text) if s.strip()]
    if not sentences:
        return False, ["<no sentences parsed>"]

    uncited: list[str] = []
    citation_pattern = re.compile(r"\[(F-\d+)\]")

    for sent in sentences:
        found_ids = citation_pattern.findall(sent)
        valid_hits = [fid for fid in found_ids if fid in valid_finding_ids]
        if not valid_hits:
            uncited.append(sent)

    return len(uncited) == 0, uncited


async def generate_validated_assessment_report(
    investigation_id: uuid.UUID,
    agg: IndependenceAggregationResult,
    conf: CalibratedAssessmentConfidence,
    findings: list[StructuredFinding],
    llm_writer_fn: ReportWriterLlmFn,
    *,
    max_retries: int = 2,
    db: Session | None = None,
) -> FinalAssessmentReport:
    """
    Day 8 Hour 4:
    1. Structured findings (`F-01`, `F-02`, ...), dimensions, intervals, aur limitations pack karta hai.
    2. LLM report writer ko call karta hai; har sentence mein `[F-XX]` citation mandatory hai.
    3. Agar validator kisi bhi sentence ko uncited paata hai, toh draft reject hota hai aur
       feedback ke saath LLM writer dubara regenerate karta hai.
    4. Validated report ko `assessments` table mein persist karta hai.
    """
    valid_ids = {f.finding_id for f in findings}

    dimensions_payload: dict[str, dict] = {}
    for dk, spec in DIMENSION_METHODOLOGY.items():
        interval = conf.dimension_intervals[dk]
        dimensions_payload[dk] = {
            "display_name": spec.display_name,
            "score": interval.point_estimate,
            "ci_low": interval.ci_low,
            "ci_high": interval.ci_high,
            "evidence_count": interval.evidence_count,
            "definition": spec.definition,
            "what_it_does_not_mean": spec.what_it_does_not_mean,
        }

    citations_payload = [
        {
            "finding_id": f.finding_id,
            "evidence_id": f.evidence_id,
            "publisher": f.publisher,
            "source_url": f.source_url,
            "excerpt": f.excerpt,
        }
        for f in findings
    ]

    limitations = [
        "Scores reflect observable textual and cross-outlet patterns in retrieved sources, not editorial intent.",
        "Dependent or syndicated wire copies are collapsed into single independent voices before aggregation.",
    ]
    if conf.abstained and conf.abstention_reason:
        limitations.insert(0, conf.abstention_reason)

    structured_context = {
        "investigation_id": str(investigation_id),
        "abstained": conf.abstained,
        "abstention_reason": conf.abstention_reason,
        "overall_confidence": conf.overall_confidence,
        "dimensions": dimensions_payload,
        "findings": [
            {
                "finding_id": f.finding_id,
                "dimension": f.dimension,
                "summary": f.summary,
                "publisher": f.publisher,
            }
            for f in findings
        ],
        "limitations": limitations,
    }

    rejected_drafts: list[str] = []
    feedback: str | None = None
    accepted_narrative: str | None = None
    attempts = 0

    for attempt in range(1, max_retries + 2):
        attempts = attempt
        draft = await llm_writer_fn(structured_context, feedback)
        is_valid, uncited_sentences = validate_report_sentences_cited(draft, valid_ids)
        if is_valid:
            accepted_narrative = draft.strip()
            break

        rejected_drafts.append(draft)
        feedback = (
            "REJECTED: Every sentence must cite at least one valid finding ID like [F-01]. "
            f"Uncited sentences found: {uncited_sentences}"
        )

    if accepted_narrative is None:
        raise ValueError(
            f"Report generation failed citation validation after {attempts} attempt(s). "
            f"Last feedback: {feedback}"
        )

    confidence_payload = {
        "overall_confidence": conf.overall_confidence,
        "abstained": conf.abstained,
        "abstention_reason": conf.abstention_reason,
        "component_factors": conf.component_factors,
    }

    if db is not None:
        all_lows = [v.ci_low for v in conf.dimension_intervals.values()] or [0.0]
        all_highs = [v.ci_high for v in conf.dimension_intervals.values()] or [1.0]
        db.add(
            Assessment(
                investigation_id=investigation_id,
                dimensions=dimensions_payload,
                effective_independent_sources=agg.effective_independent_sources,
                confidence=conf.overall_confidence,
                confidence_interval=[round(min(all_lows), 4), round(max(all_highs), 4)],
                abstained=conf.abstained,
                abstention_reason=conf.abstention_reason,
                report_markdown=accepted_narrative,
                citations=citations_payload,
                limitations=limitations,
            )
        )
        db.commit()

    return FinalAssessmentReport(
        investigation_id=str(investigation_id),
        dimensions=dimensions_payload,
        findings=findings,
        citations=citations_payload,
        confidence=confidence_payload,
        limitations=limitations,
        narrative_summary=accepted_narrative,
        regeneration_attempts=attempts,
        rejected_drafts=rejected_drafts,
    )
