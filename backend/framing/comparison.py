import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

# Async LLM callable: (prompt_payload, temperature) -> dict | JSON str
FramingComparisonLlmFn = Callable[[dict, float], Awaitable[dict | str]]


@dataclass
class FramingDifferenceItem:
    aspect: str  # emphasis | wording | tone | selective_context
    description: str
    cited_passage_ids: list[str]


@dataclass
class ValidatedFramingComparisonResult:
    differences: list[FramingDifferenceItem]
    rejected_citations: list[str]
    temp0_run1_count: int
    temp0_run2_count: int
    temp0_agreement_score: float  # Jaccard overlap between two temperature=0.0 runs


def validate_framing_comparison_payload(
    raw_payload: dict | str,
    valid_passage_ids: set[str],
) -> tuple[list[FramingDifferenceItem], list[str]]:
    """
    Day 7 Hour 3 Anti-Hallucination Citation Guard:
    - LLM output ke har difference item ko valid `passage_id` cite karna zaroori hai.
    - Agar koi item aisa `passage_id` cite kare jo `valid_passage_ids` mein maujood hi nahi hai
      (fabricated citation), toh use turant reject karke `rejected_citations` mein log karta hai.
    """
    parsed = raw_payload
    if isinstance(raw_payload, str):
        try:
            parsed = json.loads(raw_payload)
        except json.JSONDecodeError as exc:
            return [], [f"invalid_json: {exc}"]

    items = parsed.get("differences") if isinstance(parsed, dict) else parsed
    if not isinstance(items, list):
        return [], ["schema_error: expected list of differences"]

    valid_items: list[FramingDifferenceItem] = []
    rejected: list[str] = []

    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            rejected.append(f"item_{idx}: not a JSON object")
            continue

        aspect = str(item.get("aspect") or "emphasis").strip().lower()
        desc = str(item.get("description") or "").strip()
        raw_cites = item.get("cited_passage_ids") or item.get("passage_ids") or []
        if isinstance(raw_cites, str):
            raw_cites = [raw_cites]

        if not desc:
            rejected.append(f"item_{idx}: empty description")
            continue
        if not isinstance(raw_cites, list) or len(raw_cites) == 0:
            rejected.append(f"item_{idx}: missing passage citation")
            continue

        cites_str = [str(c).strip() for c in raw_cites if str(c).strip()]
        fabricated = [cid for cid in cites_str if cid not in valid_passage_ids]
        if fabricated:
            rejected.append(f"item_{idx}: fabricated_passage_ids={fabricated}")
            continue

        valid_items.append(
            FramingDifferenceItem(
                aspect=aspect,
                description=desc,
                cited_passage_ids=cites_str,
            )
        )

    return valid_items, rejected


def _compute_run_agreement(
    run1: list[FramingDifferenceItem],
    run2: list[FramingDifferenceItem],
) -> float:
    """Jaccard similarity over `(aspect, tuple(sorted(cited_passage_ids)))` across 2 temp=0 runs."""
    sig1 = {(d.aspect, tuple(sorted(d.cited_passage_ids))) for d in run1}
    sig2 = {(d.aspect, tuple(sorted(d.cited_passage_ids))) for d in run2}
    if not sig1 and not sig2:
        return 1.0
    union = sig1 | sig2
    return round(len(sig1 & sig2) / len(union), 4) if union else 1.0


async def run_nuanced_framing_comparison(
    submitted_claims: list[str],
    reference_passages: list[dict[str, str]],
    llm_fn: FramingComparisonLlmFn,
) -> ValidatedFramingComparisonResult:
    """
    Day 7 Hour 3:
    1. Submitted claims + aligned reference passages (`[{"passage_id": ..., "publisher": ..., "text": ...}]`)
       ko LLM par `temperature=0.0` ke saath **do baar** run karta hai.
    2. Dono runs par `validate_framing_comparison_payload` chala kar fabricated passage IDs reject karta hai.
    3. Dono runs ka agreement score (`temp0_agreement_score`) record karta hai.
    """
    valid_ids = {str(p["passage_id"]).strip() for p in reference_passages if p.get("passage_id")}
    prompt_payload = {
        "submitted_claims": submitted_claims,
        "reference_passages": reference_passages,
        "instruction": (
            "Identify nuanced differences in emphasis, wording, and selective context between "
            "the submitted claims and reference passages. Every difference MUST cite one or more "
            "exact passage_id values from reference_passages."
        ),
    }

    raw_run1 = await llm_fn(prompt_payload, 0.0)
    raw_run2 = await llm_fn(prompt_payload, 0.0)

    valid_1, rej_1 = validate_framing_comparison_payload(raw_run1, valid_ids)
    valid_2, rej_2 = validate_framing_comparison_payload(raw_run2, valid_ids)

    agreement = _compute_run_agreement(valid_1, valid_2)

    return ValidatedFramingComparisonResult(
        differences=valid_1,
        rejected_citations=rej_1 + rej_2,
        temp0_run1_count=len(valid_1),
        temp0_run2_count=len(valid_2),
        temp0_agreement_score=agreement,
    )