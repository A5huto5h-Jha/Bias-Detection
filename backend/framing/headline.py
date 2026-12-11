import re
from dataclasses import dataclass

from backend.retrieval.semantic import cosine_similarity, embed_text
from backend.verification.nli import score_claim_passage_nli

STOPWORDS = {
    "the", "a", "an", "in", "on", "at", "to", "for", "of", "and", "or",
    "is", "are", "was", "were", "by", "with", "that", "this", "as", "from",
}


@dataclass
class HeadlineBodyCheckResult:
    headline: str
    is_mismatch: bool
    mismatch_type: str  # aligned | distortion_contradiction | clickbait_unsupported
    max_entailment: float
    max_contradiction: float
    best_matching_sentence: str


@dataclass
class CrossPublisherHeadlineDiff:
    publisher_a: str
    headline_a: str
    publisher_b: str
    headline_b: str
    embedding_distance: float  # 0.0 = identical framing, >0.45 = divergent framing
    unique_terms_a: list[str]
    unique_terms_b: list[str]


def check_headline_vs_body(
    headline: str,
    body_text: str,
    *,
    contradiction_threshold: float = 0.50,
    entailment_threshold: float = 0.45,
    use_cross_encoder: bool = True,
) -> HeadlineBodyCheckResult:
    """
    Day 7 Hour 2 (Part A): Headline ko article body ke sentences ke saath NLI se compare karta hai:
    - Agar koi body sentence headline ko contradict kare (`contra >= 0.50`) -> `distortion_contradiction`
    - Agar kisi bhi sentence se entailment na mile (`max_ent < 0.45`) -> `clickbait_unsupported`
    - Warna -> `aligned`
    """
    clean_headline = (headline or "").strip()
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", body_text or "") if len(s.strip()) >= 12]
    if not sentences:
        sentences = [body_text or ""]

    max_ent = 0.0
    max_contra = 0.0
    best_sent = sentences[0] if sentences else ""

    for sent in sentences:
        probs = score_claim_passage_nli(clean_headline, sent, use_cross_encoder=use_cross_encoder)
        if probs.entailment > max_ent:
            max_ent = probs.entailment
            best_sent = sent
        if probs.contradiction > max_contra:
            max_contra = probs.contradiction
            if probs.contradiction >= contradiction_threshold:
                best_sent = sent

    if max_contra >= contradiction_threshold:
        return HeadlineBodyCheckResult(
            headline=clean_headline,
            is_mismatch=True,
            mismatch_type="distortion_contradiction",
            max_entailment=round(max_ent, 4),
            max_contradiction=round(max_contra, 4),
            best_matching_sentence=best_sent,
        )

    if max_ent < entailment_threshold:
        return HeadlineBodyCheckResult(
            headline=clean_headline,
            is_mismatch=True,
            mismatch_type="clickbait_unsupported",
            max_entailment=round(max_ent, 4),
            max_contradiction=round(max_contra, 4),
            best_matching_sentence=best_sent,
        )

    return HeadlineBodyCheckResult(
        headline=clean_headline,
        is_mismatch=False,
        mismatch_type="aligned",
        max_entailment=round(max_ent, 4),
        max_contradiction=round(max_contra, 4),
        best_matching_sentence=best_sent,
    )


def compare_cross_publisher_headlines(
    publisher_headlines: list[tuple[str, str]],
    *,
    use_transformer: bool = True,
) -> list[CrossPublisherHeadlineDiff]:
    """
    Day 7 Hour 2 (Part B): Ek hi event par alag-alag publishers ki headlines ke beech
    embedding cosine distance aur unique framing terms (differences) list karta hai.
    """
    if len(publisher_headlines) < 2:
        return []

    vectors = [embed_text(h, use_transformer=use_transformer) for _, h in publisher_headlines]
    token_sets = [
        {t for t in re.findall(r"[a-z0-9]+", h.lower()) if t not in STOPWORDS and len(t) > 2}
        for _, h in publisher_headlines
    ]

    diffs: list[CrossPublisherHeadlineDiff] = []
    for i in range(len(publisher_headlines)):
        for j in range(i + 1, len(publisher_headlines)):
            pub_a, head_a = publisher_headlines[i]
            pub_b, head_b = publisher_headlines[j]
            sim = cosine_similarity(vectors[i], vectors[j])
            dist = round(max(0.0, 1.0 - sim), 4)

            only_a = sorted(token_sets[i] - token_sets[j])
            only_b = sorted(token_sets[j] - token_sets[i])

            diffs.append(
                CrossPublisherHeadlineDiff(
                    publisher_a=pub_a,
                    headline_a=head_a,
                    publisher_b=pub_b,
                    headline_b=head_b,
                    embedding_distance=dist,
                    unique_terms_a=only_a,
                    unique_terms_b=only_b,
                )
            )

    diffs.sort(key=lambda d: -d.embedding_distance)
    return diffs