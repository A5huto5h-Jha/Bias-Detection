import uuid
from dataclasses import dataclass
from datetime import datetime, timezone

from sqlalchemy.orm import Session

from backend.database.models import Article, ArticleEvent, Event, Evidence, Publisher


@dataclass
class AsOfArticleRecord:
    article_id: str
    event_id: str
    publisher_id: str
    publisher_name: str
    title: str
    url: str
    published_at: datetime
    content: str
    evidence_ids: list[str]


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def retrieve_articles_as_of(
    db: Session,
    event_id: uuid.UUID,
    as_of_time: datetime,
) -> list[AsOfArticleRecord]:
    """
    Day 10 Hour 1 (`as-of` Retrieval Mode — Zero Future Leakage):
    1. Sirf wahi articles aur evidence passages return karta hai jinka `published_at <= as_of_time` ho.
    2. `as_of_time` ke baad publish hue kisi bhi article ko DB query level AND Python guard level
       dono par strictly filter out karta hai taaki historical backtest mein future leakage na ho.
    3. Results ko chronological order (`published_at ASC`) mein index karke return karta hai.
    """
    cutoff = _ensure_utc(as_of_time)

    rows = (
        db.query(Article, Publisher)
        .join(ArticleEvent, ArticleEvent.article_id == Article.id)
        .join(Publisher, Article.publisher_id == Publisher.id)
        .filter(
            ArticleEvent.event_id == event_id,
            Article.published_at.isnot(None),
            Article.published_at <= cutoff,
        )
        .order_by(Article.published_at.asc(), Article.id.asc())
        .all()
    )

    results: list[AsOfArticleRecord] = []
    for art, pub in rows:
        pub_dt = _ensure_utc(art.published_at)
        # Double-check temporal guard against timezone edge cases
        if pub_dt > cutoff:
            continue

        ev_rows = (
            db.query(Evidence)
            .filter(
                Evidence.article_id == art.id,
                (Evidence.published_at.is_(None)) | (Evidence.published_at <= cutoff),
            )
            .all()
        )
        results.append(
            AsOfArticleRecord(
                article_id=str(art.id),
                event_id=str(event_id),
                publisher_id=str(pub.id),
                publisher_name=pub.name,
                title=art.title,
                url=art.url,
                published_at=pub_dt,
                content=art.content or "",
                evidence_ids=[str(e.id) for e in ev_rows],
            )
        )

    return results