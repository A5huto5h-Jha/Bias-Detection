import math
import re
from dataclasses import dataclass

from backend.crossmodal.canonical import CanonicalEvidence

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "in", "on", "at", "to", "for",
    "of", "and", "or", "by", "with", "from", "as", "that", "this", "it", "be",
    "has", "have", "had", "said", "stated", "told", "reported",
}


@dataclass
class CrossModalMatch:
    source_id: str
    source_modality: str
    target_id: str
    target_modality: str
    source_text: str
    target_text: str
    token_overlap_score: float
    cosine_similarity: float | None
    combined_score: float
    matched: bool


def _content_tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", (text or "").lower())
    return {w for w in words if w not in STOPWORDS and len(w) > 1}


def _cosine_sim(vec_a: list[float], vec_b: list[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a)) or 1.0
    norm_b = math.sqrt(sum(b * b for b in vec_b)) or 1.0
    return round(dot / (norm_a * norm_b), 4)


def match_claims_cross_modal(
    source_items: list[CanonicalEvidence],
    target_items: list[CanonicalEvidence],
    *,
    embeddings: dict[str, list[float]] | None = None,
    match_threshold: float = 0.45,
) -> list[CrossModalMatch]:
    """
    Day 13 Hour 2 Cross-Modal Claim Matching:
    - Spoken transcript claims (`source_items`) ko written article claims (`target_items`) se match karta hai.
    - Stopword-filtered Jaccard/overlap score + optional dense embedding cosine similarity combine karta hai.
    """
    matches: list[CrossModalMatch] = []

    for src in source_items:
        src_toks = _content_tokens(src.text)
        best_match: CrossModalMatch | None = None

        for tgt in target_items:
            tgt_toks = _content_tokens(tgt.text)
            if not src_toks or not tgt_toks:
                overlap = 0.0
            else:
                inter = len(src_toks & tgt_toks)
                denom = min(len(src_toks), len(tgt_toks)) or 1
                overlap = round(inter / denom, 4)

            cos_score: float | None = None
            if embeddings and src.evidence_id in embeddings and tgt.evidence_id in embeddings:
                cos_score = _cosine_sim(embeddings[src.evidence_id], embeddings[tgt.evidence_id])
                combined = round((0.45 * overlap) + (0.55 * max(0.0, cos_score)), 4)
            else:
                combined = overlap

            candidate = CrossModalMatch(
                source_id=src.evidence_id,
                source_modality=src.modality,
                target_id=tgt.evidence_id,
                target_modality=tgt.modality,
                source_text=src.text,
                target_text=tgt.text,
                token_overlap_score=overlap,
                cosine_similarity=cos_score,
                combined_score=combined,
                matched=combined >= match_threshold,
            )

            if best_match is None or candidate.combined_score > best_match.combined_score:
                best_match = candidate

        if best_match is not None:
            matches.append(best_match)

    return matches
