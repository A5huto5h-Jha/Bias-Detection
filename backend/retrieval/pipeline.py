import asyncio
import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone

from sqlalchemy.orm import Session

from backend.database.models import Article, Evidence, Publisher, RetrievalRun
from backend.ingestion.article import ExtractedArticle, article_to_canonical_evidence, extract_article
from backend.ingestion.fetcher import SafeAsyncFetcher
from backend.retrieval.query_gen import ArticleSeedInput, LlmQueryRewriter, build_search_queries
from backend.retrieval.search_provider import SearchHit, SearchProvider
from backend.retrieval.source_filter import (
    LabeledSearchHit,
    RegisteredPublisher,
    filter_and_label_hits,
)

logger = logging.getLogger("framinglens.retrieval")


@dataclass
class RetrievalSummary:
    retrieval_run_id: str
    investigation_id: str
    queries_executed: list[str]
    raw_hits_count: int
    dropped_unregistered_count: int
    stored_articles_count: int
    distinct_publishers_count: int
    failed_fetches_count: int


def load_active_publishers(db: Session) -> list[RegisteredPublisher]:
    """PostgreSQL `publishers` table se saare active publishers load karta hai."""
    rows = db.query(Publisher).filter(Publisher.is_active.is_(True)).all()
    return [
        RegisteredPublisher(
            id=str(row.id),
            name=row.name,
            domain=row.domain,
            region=row.region or "Global",
            outlet_type=row.outlet_type or "newspaper",
            is_active=bool(row.is_active),
        )
        for row in rows
    ]


def _select_diverse_candidates(
    labeled_hits: list[LabeledSearchHit],
    target_max: int = 15,
    max_per_publisher: int = 3,
) -> list[LabeledSearchHit]:
    """
    Round-robin diversity selector: pehle har publisher ka 1st article leta hai, phir 2nd,
    taaki ek hi submission se >= 4 publishers cover hon.
    """
    unique_hits: list[LabeledSearchHit] = []
    seen_urls: set[str] = set()
    for item in labeled_hits:
        clean = item.hit.url.split("#")[0].rstrip("/")
        if clean not in seen_urls:
            seen_urls.add(clean)
            unique_hits.append(item)

    by_pub: dict[str, list[LabeledSearchHit]] = {}
    for item in unique_hits:
        by_pub.setdefault(item.publisher_id, []).append(item)

    selected: list[LabeledSearchHit] = []
    for round_idx in range(max_per_publisher):
        for pub_id, items in by_pub.items():
            if round_idx < len(items):
                selected.append(items[round_idx])
                if len(selected) >= target_max:
                    return selected
    return selected


async def run_reference_retrieval(
    db: Session,
    *,
    investigation_id: uuid.UUID,
    seed: ArticleSeedInput,
    search_provider: SearchProvider,
    fetcher: SafeAsyncFetcher | None = None,
    llm_rewriter: LlmQueryRewriter | None = None,
    max_concurrency: int = 5,
    target_articles: int = 12,
) -> RetrievalSummary:
    """
    Day 3 Hour 4 Concurrent Retrieval Pipeline:
    1. Multi-angle search queries generate karta hai (>= 4 distinct queries)
    2. Har query ke liye SearchProvider (cached) call karta hai
    3. Curated source registry filter lagata hai (unregistered domains dropped & counted)
    4. asyncio.Semaphore(max_concurrency) + SafeAsyncFetcher se concurrently articles fetch karta hai
    5. Deduplicated Articles, Evidence rows, aur RetrievalRun DB mein commit karta hai
    """
    active_fetcher = fetcher or SafeAsyncFetcher()
    registry = load_active_publishers(db)

    # Step 1: Generate >= 4 distinct queries
    queries = await build_search_queries(seed, llm_rewriter=llm_rewriter)

    # Step 2: Execute search queries
    all_raw_hits: list[SearchHit] = []
    for q in queries:
        resp = await search_provider.search(q, max_results=10)
        all_raw_hits.extend(resp.hits)

    # Step 3: Filter to curated registry & label with outlet_type
    audit = filter_and_label_hits(all_raw_hits, registry)
    candidates = _select_diverse_candidates(audit.kept, target_max=max(target_articles + 4, 15))

    # Step 4: Concurrent fetching bounded by asyncio.Semaphore + per-domain rate limits
    semaphore = asyncio.Semaphore(max_concurrency)
    failed_count = 0

    async def _fetch_one(candidate: LabeledSearchHit) -> tuple[LabeledSearchHit, ExtractedArticle | None]:
        nonlocal failed_count
        async with semaphore:
            try:
                art = await extract_article(candidate.hit.url, fetcher=active_fetcher)
                return candidate, art
            except Exception as exc:
                failed_count += 1
                logger.warning(
                    "retrieval_article_fetch_failed",
                    extra={"url": candidate.hit.url, "error": str(exc)},
                )
                return candidate, None

    fetched_pairs = await asyncio.gather(*(_fetch_one(c) for c in candidates))

    # Step 5: Store unique articles & CanonicalEvidence rows in PostgreSQL
    stored_articles: list[Article] = []
    seen_hashes: set[str] = set()
    seen_canonical_urls: set[str] = set()
    distinct_publishers: set[str] = set()

    for candidate, extracted in fetched_pairs:
        if extracted is None:
            continue
        if len(stored_articles) >= target_articles:
            break
        if extracted.content_hash in seen_hashes or extracted.canonical_url in seen_canonical_urls:
            continue

        seen_hashes.add(extracted.content_hash)
        seen_canonical_urls.add(extracted.canonical_url)
        distinct_publishers.add(candidate.publisher_id)

        existing = db.query(Article).filter(Article.canonical_url == extracted.canonical_url).first()
        if existing is not None:
            article_row = existing
        else:
            article_row = Article(
                publisher_id=uuid.UUID(candidate.publisher_id),
                url=extracted.requested_url,
                canonical_url=extracted.canonical_url,
                title=extracted.title or candidate.hit.title or "Untitled Article",
                author=extracted.author,
                content=extracted.content,
                extraction_method=extracted.extraction_path,
                extraction_status="complete" if extracted.extraction_status != "partial" else "partial",
                content_hash=extracted.content_hash,
                published_at=extracted.published_at or candidate.hit.published_at,
                retrieved_at=datetime.now(timezone.utc),
            )
            db.add(article_row)
            db.flush()

        # Link article to this investigation via unified Evidence table
        evidence_contract = article_to_canonical_evidence(extracted)
        evidence_row = Evidence(
            article_id=article_row.id,
            investigation_id=investigation_id,
            modality=evidence_contract.modality.value,
            text=evidence_contract.text,
            source_reference=evidence_contract.source_reference,
            location_within_source={
                **evidence_contract.location_within_source,
                "outlet_type": candidate.outlet_type,
                "region": candidate.region,
            },
            extraction_confidence=evidence_contract.extraction_confidence,
            content_hash=evidence_contract.content_hash,
            published_at=evidence_contract.published_at,
            retrieved_at=evidence_contract.retrieved_at,
        )
        db.add(evidence_row)
        stored_articles.append(article_row)

    # Record retrieval_run audit log matching RetrievalRun schema
    run_row = RetrievalRun(
        investigation_id=investigation_id,
        provider=search_provider.provider_name,
        queries=queries,
        results_count=len(all_raw_hits),
        filtered_out_count=audit.dropped_unregistered_count,
        raw_results={
            "stored_articles_count": len(stored_articles),
            "distinct_publishers_count": len(distinct_publishers),
            "dropped_domains": audit.dropped_domains,
        },
    )
    db.add(run_row)
    db.commit()
    db.refresh(run_row)

    return RetrievalSummary(
        retrieval_run_id=str(run_row.id),
        investigation_id=str(investigation_id),
        queries_executed=queries,
        raw_hits_count=len(all_raw_hits),
        dropped_unregistered_count=audit.dropped_unregistered_count,
        stored_articles_count=len(stored_articles),
        distinct_publishers_count=len(distinct_publishers),
        failed_fetches_count=failed_count,
    )