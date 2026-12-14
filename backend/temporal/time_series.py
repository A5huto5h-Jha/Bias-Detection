import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone

from sqlalchemy.orm import Session

from backend.database.models import Article, ArticleEvent, Claim, Event, Evidence, Publisher
from backend.framing.lexical import analyze_article_lexical_framing


@dataclass
class TemporalBucketPoint:
    event_id: str
    publisher_id: str
    publisher_name: str
    bucket_start: str
    bucket_end: str
    article_count: int
    claim_count: int
    mean_loaded_language_per_100w: float
    mean_skeptical_attribution_ratio: float
    mean_quoted_source_balance: float
    article_ids: list[str]


def _floor_to_bucket(dt: datetime, bucket_hours: int = 24) -> datetime:
    utc_dt = dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    if bucket_hours == 24:
        return utc_dt.replace(hour=0, minute=0, second=0, microsecond=0)
    floored_hour = (utc_dt.hour // bucket_hours) * bucket_hours
    return utc_dt.replace(hour=floored_hour, minute=0, second=0, microsecond=0)


def build_and_store_event_time_series(
    db: Session,
    event_ids: list[uuid.UUID],
    *,
    bucket_hours: int = 24,
    persist: bool = True,
) -> dict[str, list[TemporalBucketPoint]]:
    """
    Day 10 Hour 2:
    1. Har `event_id` ke liye articles ko `(publisher_id, time_bucket)` mein group karta hai.
    2. Har bucket mein:
       - `article_count`: Kitne articles publish hue
       - `claim_count`: Un articles se kitne atomic claims extract hue
       - `mean_loaded_language_per_100w`, `mean_skeptical_attribution_ratio`, `mean_quoted_source_balance`
         compute karta hai.
    3. Computed time-series ko `Event.entities["time_series"]` mein store karta hai taaki Day 10 Hour 2
       ke 3+ events ka longitudinal record DB mein persist rahe.
    """
    all_series: dict[str, list[TemporalBucketPoint]] = {}

    for ev_id in event_ids:
        event_row = db.query(Event).filter(Event.id == ev_id).first()
        if event_row is None:
            continue

        rows = (
            db.query(Article, Publisher)
            .join(ArticleEvent, ArticleEvent.article_id == Article.id)
            .join(Publisher, Article.publisher_id == Publisher.id)
            .filter(ArticleEvent.event_id == ev_id, Article.published_at.isnot(None))
            .order_by(Article.published_at.asc())
            .all()
        )

        # Group by (publisher_id, bucket_start)
        buckets: dict[tuple[uuid.UUID, datetime], dict] = {}
        for art, pub in rows:
            b_start = _floor_to_bucket(art.published_at, bucket_hours=bucket_hours)
            key = (pub.id, b_start)
            slot = buckets.setdefault(
                key,
                {
                    "publisher_id": pub.id,
                    "publisher_name": pub.name,
                    "bucket_start": b_start,
                    "bucket_end": b_start + timedelta(hours=bucket_hours),
                    "articles": [],
                    "claim_count": 0,
                    "loaded_vals": [],
                    "skeptical_vals": [],
                    "balance_vals": [],
                },
            )

            lex = analyze_article_lexical_framing(art.content or "", article_id=str(art.id))
            c_count = (
                db.query(Claim)
                .join(Evidence, Claim.evidence_id == Evidence.id)
                .filter(Evidence.article_id == art.id)
                .count()
            )

            slot["articles"].append(str(art.id))
            slot["claim_count"] += c_count
            slot["loaded_vals"].append(lex.loaded_language_per_100w)
            slot["skeptical_vals"].append(lex.skeptical_attribution_ratio)
            slot["balance_vals"].append(lex.quoted_source_balance)

        points: list[TemporalBucketPoint] = []
        for (_, b_start), slot in sorted(buckets.items(), key=lambda kv: (kv[0][1], kv[1]["publisher_name"])):
            n = len(slot["articles"]) or 1
            points.append(
                TemporalBucketPoint(
                    event_id=str(ev_id),
                    publisher_id=str(slot["publisher_id"]),
                    publisher_name=slot["publisher_name"],
                    bucket_start=slot["bucket_start"].isoformat(),
                    bucket_end=slot["bucket_end"].isoformat(),
                    article_count=len(slot["articles"]),
                    claim_count=slot["claim_count"],
                    mean_loaded_language_per_100w=round(sum(slot["loaded_vals"]) / n, 4),
                    mean_skeptical_attribution_ratio=round(sum(slot["skeptical_vals"]) / n, 4),
                    mean_quoted_source_balance=round(sum(slot["balance_vals"]) / n, 4),
                    article_ids=slot["articles"],
                )
            )

        all_series[str(ev_id)] = points

        if persist:
            ent_copy = dict(event_row.entities) if isinstance(event_row.entities, dict) else {}
            ent_copy["time_series"] = [asdict(p) for p in points]
            event_row.entities = ent_copy

    if persist:
        db.commit()

    return all_series