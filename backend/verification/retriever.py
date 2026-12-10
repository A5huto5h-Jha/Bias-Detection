import uuid
from dataclasses import dataclass

from sqlalchemy import func
from sqlalchemy.orm import Session

from backend.database.models import Article, Evidence, Publisher
from backend.retrieval.semantic import cosine_similarity, embed_text
from backend.verification.bm25 import OkapiBM25Index


@dataclass
class RetrievedPassage:
    evidence_id: uuid.UUID
    article_id: uuid.UUID
    publisher_id: uuid.UUID | None
    publisher_name: str
    source_url: str
    text: str
    bm25_rank: int | None
    fts_rank: int | None
    semantic_rank: int | None
    rrf_score: float


def search_passages_postgres_fts(
    db: Session,
    query: str,
    *,
    article_ids: list[uuid.UUID] | None = None,
    limit: int = 20,
) -> list[tuple[uuid.UUID, float]]:
    """
    Day 6 Hour 1: PostgreSQL native Full-Text Search (`to_tsvector` + `plainto_tsquery` + `ts_rank_cd`).
    """
    ts_vec = func.to_tsvector("english", Evidence.text)
    ts_qry = func.plainto_tsquery("english", query)
    rank_expr = func.ts_rank_cd(ts_vec, ts_qry).label("fts_score")

    stmt = db.query(Evidence.id, rank_expr).filter(ts_vec.op("@@")(ts_qry))
    if article_ids:
        stmt = stmt.filter(Evidence.article_id.in_(article_ids))

    rows = stmt.order_by(rank_expr.desc()).limit(limit).all()
    return [(row[0], float(row[1] or 0.0)) for row in rows]


def search_passages_semantic_pgvector(
    db: Session,
    query: str,
    *,
    article_ids: list[uuid.UUID] | None = None,
    limit: int = 20,
    use_transformer: bool = True,
) -> list[tuple[uuid.UUID, float]]:
    """
    Day 6 Hour 2: pgvector cosine-distance nearest-neighbor passage search.
    (Agar kisi evidence row par embedding NULL ho toh in-memory fallback se gracefully score karta hai.)
    """
    q_vec = embed_text(query, use_transformer=use_transformer)

    # First try pgvector SQL operator on rows that have non-null embeddings
    dist_expr = Evidence.embedding.cosine_distance(q_vec).label("cos_dist")
    stmt = db.query(Evidence.id, dist_expr).filter(Evidence.embedding.is_not(None))
    if article_ids:
        stmt = stmt.filter(Evidence.article_id.in_(article_ids))

    rows = stmt.order_by(dist_expr.asc()).limit(limit).all()
    if rows:
        return [(row[0], round(1.0 - float(row[1] or 0.0), 6)) for row in rows]

    # Fallback when test rows were inserted without precomputed embeddings
    fallback_stmt = db.query(Evidence)
    if article_ids:
        fallback_stmt = fallback_stmt.filter(Evidence.article_id.in_(article_ids))
    candidates = fallback_stmt.all()
    scored: list[tuple[uuid.UUID, float]] = []
    for ev in candidates:
        ev_vec = embed_text(ev.text or "", use_transformer=use_transformer)
        scored.append((ev.id, round(cosine_similarity(q_vec, ev_vec), 6)))
    scored.sort(key=lambda item: -item[1])
    return scored[:limit]


def hybrid_retrieve_passages(
    db: Session,
    query: str,
    *,
    article_ids: list[uuid.UUID] | None = None,
    top_k: int = 10,
    rrf_k: int = 60,
    bm25_weight: float = 0.30,
    fts_weight: float = 0.25,
    semantic_weight: float = 0.45,
    use_transformer: bool = True,
) -> list[RetrievedPassage]:
    """
    Day 6 Hour 2: Reciprocal Rank Fusion (RRF) combining:
    1. Custom Okapi BM25
    2. PostgreSQL Full-Text Search (ts_rank_cd)
    3. pgvector Semantic Similarity
    Har result ke saath individual `bm25_rank`, `fts_rank`, aur `semantic_rank` return karta hai.
    """
    base_stmt = (
        db.query(Evidence, Article, Publisher)
        .join(Article, Evidence.article_id == Article.id)
        .outerjoin(Publisher, Article.publisher_id == Publisher.id)
    )
    if article_ids:
        base_stmt = base_stmt.filter(Evidence.article_id.in_(article_ids))

    records = base_stmt.all()
    if not records:
        return []

    ev_meta: dict[uuid.UUID, tuple[Evidence, Article, Publisher | None]] = {
        ev.id: (ev, art, pub) for ev, art, pub in records
    }
    ordered_ids = [ev.id for ev, _, _ in records]
    ordered_texts = [(ev.text or "") for ev, _, _ in records]

    # 1. BM25 ranks
    bm25_idx = OkapiBM25Index(ordered_texts, doc_ids=[str(eid) for eid in ordered_ids])
    bm25_hits = bm25_idx.search(query, top_k=len(ordered_ids))
    bm25_ranks: dict[uuid.UUID, int] = {
        uuid.UUID(hit.doc_id): hit.rank for hit in bm25_hits if hit.score > 0.0
    }

    # 2. PostgreSQL FTS ranks
    fts_hits = search_passages_postgres_fts(db, query, article_ids=article_ids, limit=len(ordered_ids))
    fts_ranks: dict[uuid.UUID, int] = {eid: idx for idx, (eid, _) in enumerate(fts_hits, start=1)}

    # 3. pgvector Semantic ranks
    sem_hits = search_passages_semantic_pgvector(
        db, query, article_ids=article_ids, limit=len(ordered_ids), use_transformer=use_transformer
    )
    sem_ranks: dict[uuid.UUID, int] = {eid: idx for idx, (eid, _) in enumerate(sem_hits, start=1)}

    # 4. Weighted Reciprocal Rank Fusion: sum(w_i / (rrf_k + rank_i))
    fused: list[RetrievedPassage] = []
    for eid, (ev, art, pub) in ev_meta.items():
        r_bm25 = bm25_ranks.get(eid)
        r_fts = fts_ranks.get(eid)
        r_sem = sem_ranks.get(eid)

        score = 0.0
        if r_bm25 is not None:
            score += bm25_weight / (rrf_k + r_bm25)
        if r_fts is not None:
            score += fts_weight / (rrf_k + r_fts)
        if r_sem is not None:
            score += semantic_weight / (rrf_k + r_sem)

        fused.append(
            RetrievedPassage(
                evidence_id=ev.id,
                article_id=art.id,
                publisher_id=art.publisher_id,
                publisher_name=pub.name if pub else "Unknown",
                source_url=ev.source_reference or art.url,
                text=ev.text or "",
                bm25_rank=r_bm25,
                fts_rank=r_fts,
                semantic_rank=r_sem,
                rrf_score=round(score, 6),
            )
        )

    fused.sort(key=lambda item: (-item.rrf_score, str(item.evidence_id)))
    return fused[:top_k]