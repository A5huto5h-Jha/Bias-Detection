from dataclasses import dataclass

from backend.retrieval.deduplication import compute_simhash, hamming_distance
from backend.retrieval.semantic import cosine_similarity, embed_text


@dataclass
class CandidateArticleScore:
    article_id: str
    title: str
    semantic_similarity: float
    simhash_distance: int
    simhash_similarity: float
    hybrid_score: float
    is_near_duplicate: bool


def rank_articles_hybrid(
    seed_text: str,
    candidates: list[dict],
    *,
    semantic_weight: float = 0.75,
    simhash_weight: float = 0.25,
    near_dup_hamming_threshold: int = 3,
    use_transformer: bool = True,
) -> list[CandidateArticleScore]:
    """
    Day 4 Hour 3 Hybrid Relevance Ranking:
    - Semantic cosine similarity (all-MiniLM-L6-v2 embeddings) topic relevance measure karta hai
    - 64-bit SimHash proximity (`1 - hamming_distance / 64`) lexical/structural overlap capture karta hai
    - Near-duplicates (hamming <= 3) ko flag karta hai aur candidates ko highest hybrid_score par sort karta hai
    """
    seed_vec = embed_text(seed_text, use_transformer=use_transformer)
    seed_simhash = compute_simhash(seed_text)

    scored: list[CandidateArticleScore] = []
    for item in candidates:
        art_id = str(item["id"])
        title = item.get("title") or ""
        body = item.get("content") or ""
        full_text = f"{title}\n{body}".strip()

        cand_vec = item.get("embedding") or embed_text(full_text, use_transformer=use_transformer)
        cand_simhash = item.get("simhash") if item.get("simhash") is not None else compute_simhash(full_text)

        sem_sim = max(0.0, cosine_similarity(seed_vec, cand_vec))
        h_dist = hamming_distance(seed_simhash, cand_simhash)
        sh_sim = max(0.0, 1.0 - (h_dist / 64.0))

        hybrid = (semantic_weight * sem_sim) + (simhash_weight * sh_sim)
        scored.append(
            CandidateArticleScore(
                article_id=art_id,
                title=title,
                semantic_similarity=round(sem_sim, 4),
                simhash_distance=h_dist,
                simhash_similarity=round(sh_sim, 4),
                hybrid_score=round(hybrid, 4),
                is_near_duplicate=(h_dist <= near_dup_hamming_threshold),
            )
        )

    scored.sort(key=lambda s: s.hybrid_score, reverse=True)
    return scored