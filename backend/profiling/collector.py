import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

from sqlalchemy.orm import Session

from backend.database.models import Article, ArticleEvent, Event, Publisher, PublisherProfile
from backend.retrieval.deduplication import canonicalize_url, compute_exact_content_hash

HistoricalFeedProviderFn = Callable[[str, datetime, datetime], Awaitable[list[dict]]]


@dataclass
class HistoricalCollectionSummary:
    topics_processed: list[str]
    window_start: datetime
    window_end: datetime
    articles_collected: int
    duplicates_skipped: int
    rate_limit_waits: int
    per_topic_counts: dict[str, int] = field(default_factory=dict)


class DomainRateLimiter:
    """Enforces per-domain minimum interval between requests during background collection."""

    def __init__(self, min_interval_seconds: float = 0.25) -> None:
        self.min_interval_seconds = max(0.0, min_interval_seconds)
        self._last_seen: dict[str, float] = {}
        self.wait_events: int = 0

    async def acquire(self, domain: str) -> None:
        if self.min_interval_seconds <= 0.0:
            return
        now = time.monotonic()
        last = self._last_seen.get(domain)
        if last is not None:
            elapsed = now - last
            if elapsed < self.min_interval_seconds:
                self.wait_events += 1
                await asyncio.sleep(self.min_interval_seconds - elapsed)
        self._last_seen[domain] = time.monotonic()


async def collect_historical_coverage_job(
    db: Session,
    topics: list[str],
    provider_fn: HistoricalFeedProviderFn,
    *,
    days_back: int = 7,
    reference_time: datetime | None = None,
    min_domain_interval_seconds: float = 0.05,
) -> HistoricalCollectionSummary:
    """
    Day 9 Hour 1 Background Job:
    1. Registered topics ke liye pichhle `days_back` (7 din) ki coverage rate-limited tareeke se collect karta hai.
    2. URL canonicalization + exact content hash deduplication chalata hai.
    3. `Article`, `Event`, `ArticleEvent` link aur `(publisher_id, topic)` `PublisherProfile` row initialize karta hai.
    """
    window_end = reference_time or datetime.now(timezone.utc)
    window_start = window_end - timedelta(days=days_back)

    limiter = DomainRateLimiter(min_interval_seconds=min_domain_interval_seconds)
    collected = 0
    duplicates = 0
    per_topic: dict[str, int] = {t: 0 for t in topics}

    for topic in topics:
        clean_topic = topic.strip().lower()
        raw_items = await provider_fn(clean_topic, window_start, window_end)

        for item in raw_items:
            pub_at: datetime = item.get("published_at") or window_end
            if pub_at.tzinfo is None:
                pub_at = pub_at.replace(tzinfo=timezone.utc)

            if pub_at < window_start or pub_at > window_end:
                continue

            domain = (item.get("domain") or "unknown.org").strip().lower()
            await limiter.acquire(domain)

            raw_url = item["url"]
            canon_url = canonicalize_url(raw_url)
            content = (item.get("content") or "").strip()
            c_hash = compute_exact_content_hash(content or canon_url)

            existing = (
                db.query(Article)
                .filter((Article.canonical_url == canon_url) | (Article.content_hash == c_hash))
                .first()
            )
            if existing is not None:
                duplicates += 1
                continue

            pub = db.query(Publisher).filter(Publisher.domain == domain).first()
            if pub is None:
                pub = Publisher(
                    name=item.get("publisher_name") or domain,
                    domain=domain,
                    region=item.get("region") or "Global",
                    outlet_type=item.get("outlet_type") or "newspaper",
                )
                db.add(pub)
                db.flush()

            ev_desc = item.get("event_title") or f"Registered coverage: {clean_topic}"
            event_row = db.query(Event).filter(Event.descriptor == ev_desc).first()
            if event_row is None:
                event_row = Event(
                    descriptor=ev_desc,
                    entities={"topic": clean_topic},
                    event_date=pub_at,
                )
                db.add(event_row)
                db.flush()

            art = Article(
                publisher_id=pub.id,
                url=raw_url,
                canonical_url=canon_url,
                title=item.get("title") or f"{clean_topic.title()} Report",
                content=content,
                content_hash=c_hash,
                published_at=pub_at,
            )
            db.add(art)
            db.flush()

            db.add(ArticleEvent(article_id=art.id, event_id=event_row.id))

            prof = (
                db.query(PublisherProfile)
                .filter(PublisherProfile.publisher_id == pub.id, PublisherProfile.topic == clean_topic)
                .first()
            )
            if prof is None:
                db.add(
                    PublisherProfile(
                        publisher_id=pub.id,
                        topic=clean_topic,
                        sample_size=0,
                        indicator_stats={},
                    )
                )

            collected += 1
            per_topic[clean_topic] = per_topic.get(clean_topic, 0) + 1

    db.commit()
    return HistoricalCollectionSummary(
        topics_processed=[t.strip().lower() for t in topics],
        window_start=window_start,
        window_end=window_end,
        articles_collected=collected,
        duplicates_skipped=duplicates,
        rate_limit_waits=limiter.wait_events,
        per_topic_counts=per_topic,
    )
