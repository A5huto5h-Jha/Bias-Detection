import uuid
from dataclasses import dataclass
from datetime import datetime, timezone

from sqlalchemy.orm import Session

from backend.database.models import Article, ArticleEvent, Event, Publisher, PublisherProfile
from backend.framing.lexical import analyze_article_lexical_framing


@dataclass
class PublisherTopicIndicatorRow:
    publisher_id: str
    publisher_name: str
    topic: str
    article_count: int
    indicator_means: dict[str, float]
    per_article_samples: dict[str, list[float]]


def aggregate_indicators_by_publisher_and_topic(
    db: Session,
    *,
    publisher_ids: list[uuid.UUID] | None = None,
    persist: bool = True,
) -> list[PublisherTopicIndicatorRow]:
    """
    Day 9 Hour 2:
    Har `(publisher_id, topic)` pair ke saare articles load karta hai (via `ArticleEvent -> Event.entities["topic"]`),
    lexical framing indicators compute karta hai, aur `publisher_profiles` mein `sample_size` + `indicator_stats` save karta hai.
    """
    query = (
        db.query(Article, Publisher, Event)
        .join(Publisher, Article.publisher_id == Publisher.id)
        .join(ArticleEvent, ArticleEvent.article_id == Article.id)
        .join(Event, ArticleEvent.event_id == Event.id)
    )
    if publisher_ids:
        query = query.filter(Article.publisher_id.in_(publisher_ids))

    rows = query.all()

    grouped: dict[tuple[uuid.UUID, str], dict] = {}
    for art, pub, ev in rows:
        ent_dict = ev.entities if isinstance(ev.entities, dict) else {}
        raw_topic = ent_dict.get("topic") or ev.descriptor or "general"
        topic_key = str(raw_topic).strip().lower()
        cell_key = (pub.id, topic_key)
        bucket = grouped.setdefault(
            cell_key,
            {
                "publisher_id": pub.id,
                "publisher_name": pub.name,
                "topic": topic_key,
                "samples": {
                    "loaded_language_per_100w": [],
                    "skeptical_attribution_ratio": [],
                    "certainty_to_hedging_ratio": [],
                    "quoted_source_balance": [],
                },
            },
        )

        lex = analyze_article_lexical_framing(art.content or "", article_id=str(art.id))
        bucket["samples"]["loaded_language_per_100w"].append(lex.loaded_language_per_100w)
        bucket["samples"]["skeptical_attribution_ratio"].append(lex.skeptical_attribution_ratio)
        bucket["samples"]["certainty_to_hedging_ratio"].append(lex.certainty_to_hedging_ratio)
        bucket["samples"]["quoted_source_balance"].append(lex.quoted_source_balance)

    results: list[PublisherTopicIndicatorRow] = []
    now = datetime.now(timezone.utc)

    for (pub_id, topic_key), bucket in sorted(grouped.items(), key=lambda kv: (kv[1]["publisher_name"], kv[0][1])):
        samples: dict[str, list[float]] = bucket["samples"]
        n_articles = len(samples["loaded_language_per_100w"])
        means = {
            k: round(sum(vals) / n_articles, 4) if n_articles > 0 else 0.0
            for k, vals in samples.items()
        }

        if persist:
            prof = (
                db.query(PublisherProfile)
                .filter(PublisherProfile.publisher_id == pub_id, PublisherProfile.topic == topic_key)
                .first()
            )
            if prof is None:
                prof = PublisherProfile(
                    publisher_id=pub_id,
                    topic=topic_key,
                )
                db.add(prof)

            prof.sample_size = n_articles
            prof.indicator_stats = {"means": means, "samples": samples}
            prof.updated_at = now

        results.append(
            PublisherTopicIndicatorRow(
                publisher_id=str(pub_id),
                publisher_name=bucket["publisher_name"],
                topic=topic_key,
                article_count=n_articles,
                indicator_means=means,
                per_article_samples=samples,
            )
        )

    if persist:
        db.commit()

    return results
