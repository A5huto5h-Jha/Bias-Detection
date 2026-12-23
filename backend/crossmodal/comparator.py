import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Literal

VerdictLabel = Literal["exact_match", "paraphrase_consistent", "wording_shift", "contradiction"]

NEGATION_TOKENS = {"not", "no", "never", "denied", "denies", "rejected", "refused", "failed", "zero"}


@dataclass
class CrossModalComparisonResult:
    pair_name: str
    modality_a: str
    modality_b: str
    text_a: str
    text_b: str
    fuzzy_ratio: float
    negation_flip_detected: bool
    verdict: VerdictLabel
    explanation: str


def _normalize(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", (text or "").lower()))


def compare_cross_modal_statement(
    pair_name: str,
    modality_a: str,
    text_a: str,
    modality_b: str,
    text_b: str,
) -> CrossModalComparisonResult:
    """
    Day 13 Hour 3 Quote-vs-Audio & Caption-vs-Claim Comparator:
    - Exact match: normalized fuzzy ratio >= 0.92 and no negation flip
    - Contradiction: negation flip detected (e.g., "approved" vs "did not approve" / "denied")
    - Paraphrase consistent: fuzzy ratio >= 0.65 and no negation flip
    - Wording shift: fuzzy ratio < 0.65 (notable rewording or framing change)
    """
    norm_a = _normalize(text_a)
    norm_b = _normalize(text_b)
    fuzzy = round(SequenceMatcher(None, norm_a, norm_b).ratio(), 4) if (norm_a and norm_b) else 0.0

    toks_a = set(norm_a.split())
    toks_b = set(norm_b.split())
    neg_a = bool(toks_a & NEGATION_TOKENS)
    neg_b = bool(toks_b & NEGATION_TOKENS)
    neg_flip = neg_a != neg_b

    if neg_flip:
        verdict: VerdictLabel = "contradiction"
        explanation = "Polarity/negation shift detected between modalities (one statement negates the other)."
    elif fuzzy >= 0.92:
        verdict = "exact_match"
        explanation = f"Statements match closely across {modality_a} and {modality_b} (ratio={fuzzy:.2f})."
    elif fuzzy >= 0.65:
        verdict = "paraphrase_consistent"
        explanation = f"Minor paraphrasing detected across {modality_a} and {modality_b} (ratio={fuzzy:.2f})."
    else:
        verdict = "wording_shift"
        explanation = f"Notable wording divergence between {modality_a} and {modality_b} (ratio={fuzzy:.2f})."

    return CrossModalComparisonResult(
        pair_name=pair_name,
        modality_a=modality_a,
        modality_b=modality_b,
        text_a=text_a,
        text_b=text_b,
        fuzzy_ratio=fuzzy,
        negation_flip_detected=neg_flip,
        verdict=verdict,
        explanation=explanation,
    )
