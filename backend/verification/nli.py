import math
import re
from dataclasses import dataclass
from functools import lru_cache

NEGATION_WORDS = {"no", "not", "never", "none", "denied", "denies", "rejected", "false", "cancelled", "halted", "fell", "dropped", "cut"}
AFFIRMATION_WORDS = {"confirmed", "approved", "signed", "rose", "increased", "maintained", "held", "steady", "passed", "launched"}


@dataclass
class NLIProbabilities:
    entailment: float
    contradiction: float
    neutral: float
    predicted_label: str  # support | contradiction | insufficient_evidence
    margin: float  # top_prob - second_prob (used to detect close/ambiguous NLI predictions)
    model_used: str


@lru_cache(maxsize=1)
def _load_nli_cross_encoder():
    """Hugging Face NLI cross-encoder load karta hai agar installed ho, warna None."""
    try:
        from sentence_transformers import CrossEncoder

        return CrossEncoder("cross-encoder/nli-deberta-v3-small")
    except Exception:
        return None


def _softmax(logits: list[float]) -> list[float]:
    max_l = max(logits)
    exps = [math.exp(x - max_l) for x in logits]
    total = sum(exps)
    return [e / total for e in exps]


def _heuristic_nli_fallback(claim_text: str, passage_text: str) -> tuple[float, float, float]:
    """
    Offline deterministic NLI fallback:
    - High content-word overlap + aligned polarity -> entailment
    - High topic overlap + opposing polarity/numbers -> contradiction
    - Low topic overlap -> neutral
    """
    stopwords = {"the", "a", "an", "in", "on", "at", "to", "for", "of", "and", "or", "is", "are", "was", "were", "by", "with", "that", "this"}
    c_tokens = {t for t in re.findall(r"[a-z0-9]+", claim_text.lower()) if t not in stopwords}
    p_tokens = {t for t in re.findall(r"[a-z0-9]+", passage_text.lower()) if t not in stopwords}

    if not c_tokens or not p_tokens:
        return 0.10, 0.10, 0.80

    overlap_ratio = len(c_tokens & p_tokens) / len(c_tokens)
    if overlap_ratio < 0.25:
        return 0.12, 0.10, 0.78

    c_neg = bool(c_tokens & NEGATION_WORDS)
    p_neg = bool(p_tokens & NEGATION_WORDS)

    # Check conflicting numeric values (e.g. "6.5 percent" vs "4.0 percent")
    c_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", claim_text))
    p_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", passage_text))
    num_conflict = bool(c_nums and p_nums and not (c_nums & p_nums) and overlap_ratio >= 0.45)

    if (c_neg != p_neg and overlap_ratio >= 0.40) or num_conflict:
        contra = min(0.88, 0.55 + overlap_ratio * 0.30)
        ent = 0.08
        neu = max(0.04, 1.0 - contra - ent)
        return ent, contra, neu

    if overlap_ratio >= 0.60 and c_neg == p_neg:
        ent = min(0.90, 0.52 + overlap_ratio * 0.38)
        contra = 0.06
        neu = max(0.04, 1.0 - ent - contra)
        return ent, contra, neu

    # Ambiguous / partial overlap -> close probabilities (triggers LLM second stage)
    return 0.34, 0.22, 0.44


def score_claim_passage_nli(
    claim_text: str,
    passage_text: str,
    *,
    use_cross_encoder: bool = True,
) -> NLIProbabilities:
    """
    Day 6 Hour 3: Returns calibrated `(entailment, contradiction, neutral)` probabilities
    plus `margin` (top - second highest probability) so close pairs can be escalated to an LLM.
    """
    model = _load_nli_cross_encoder() if use_cross_encoder else None
    if model is not None:
        raw_logits = model.predict([(passage_text, claim_text)])[0]
        # cross-encoder/nli-deberta-v3-small label order: 0=contradiction, 1=entailment, 2=neutral
        probs = _softmax([float(x) for x in raw_logits])
        contra, ent, neu = probs[0], probs[1], probs[2]
        model_name = "cross-encoder/nli-deberta-v3-small"
    else:
        ent, contra, neu = _heuristic_nli_fallback(claim_text, passage_text)
        model_name = "heuristic-nli-fallback-v1"

    label_scores = {
        "support": ent,
        "contradiction": contra,
        "insufficient_evidence": neu,
    }
    sorted_probs = sorted(label_scores.items(), key=lambda kv: -kv[1])
    best_label, top_p = sorted_probs[0]
    second_p = sorted_probs[1][1]

    return NLIProbabilities(
        entailment=round(ent, 4),
        contradiction=round(contra, 4),
        neutral=round(neu, 4),
        predicted_label=best_label,
        margin=round(top_p - second_p, 4),
        model_used=model_name,
    )
