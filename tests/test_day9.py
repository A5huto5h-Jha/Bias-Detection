import uuid
from datetime import datetime, timedelta, timezone

import pytest

from backend.database.models import PublisherProfile
from backend.database.session import SessionLocal
from backend.profiling.aggregator import aggregate_indicators_by_publisher_and_topic
from backend.profiling.collector import collect_historical_coverage_job
from backend.profiling.comparison import (
    FORBIDDEN_GLOBAL_POLITICAL_LABELS,
    build_topic_conditioned_publisher_profile,
    compare_publishers_on_topic,
)


@pytest.mark.anyio
async def test_day9_end_to_end_historical_profiling_and_topic_conditioned_comparison():
    db = SessionLocal()
    tag = uuid.uuid4().hex[:8]
    ref_now = datetime(2026, 12, 13, 12, 0, tzinfo=timezone.utc)
    topics = [f"economy-{tag}", f"climate-{tag}", f"healthcare-{tag}"]

    # Mock 1-week historical coverage feed for 2 publishers across 3 topics
    async def mock_historical_feed(topic: str, w_start: datetime, w_end: datetime) -> list[dict]:
        items: list[dict] = []
        # Publisher A ("Metro Wire"): 6 neutral articles on economy, 6 charged/skeptical articles on climate, 2 on healthcare (< min_samples=5)
        if topic.startswith("economy-"):
            for i in range(6):
                items.append(
                    {
                        "publisher_name": f"Metro Wire {tag}",
                        "domain": f"metrowire-{tag}.org",
                        "url": f"https://metrowire-{tag}.org/econ-{i}",
                        "title": f"Central Bank Liquidity Review {i}",
                        "content": f'"GDP grew four percent in quarter {i} ({tag})," said Minister Rao. "Inflation eased," stated Director Mehta.',
                        "published_at": ref_now - timedelta(days=i),
                        "event_title": f"Event {topic}",
                    }
                )
            # Publisher B ("Civic Ledger"): 6 charged articles on economy
            for i in range(6):
                items.append(
                    {
                        "publisher_name": f"Civic Ledger {tag}",
                        "domain": f"civicledger-{tag}.org",
                        "url": f"https://civicledger-{tag}.org/econ-{i}",
                        "title": f"Reckless Fiscal Scheme Sparks Crisis {i}",
                        "content": f'Critics slammed the reckless scheme as a catastrophic scandal in report {i} ({tag}). "Deficits soared," claimed Senator Vance.',
                        "published_at": ref_now - timedelta(days=i),
                        "event_title": f"Event {topic}",
                    }
                )
        elif topic.startswith("climate-"):
            for i in range(6):
                items.append(
                    {
                        "publisher_name": f"Metro Wire {tag}",
                        "domain": f"metrowire-{tag}.org",
                        "url": f"https://metrowire-{tag}.org/clim-{i}",
                        "title": f"Alarming Emissions Surge Fuels Chaos {i}",
                        "content": f'Campaigners blasted the catastrophic betrayal on emissions target {i} ({tag}). Officials allegedly hid data.',
                        "published_at": ref_now - timedelta(days=i),
                        "event_title": f"Event {topic}",
                    }
                )
            # Include 1 out-of-window item (10 days old) that MUST be ignored by the 7-day job
            items.append(
                {
                    "publisher_name": f"Metro Wire {tag}",
                    "domain": f"metrowire-{tag}.org",
                    "url": f"https://metrowire-{tag}.org/clim-old",
                    "title": "Old Archive Story",
                    "content": "Archive story outside the 7-day window.",
                    "published_at": ref_now - timedelta(days=10),
                    "event_title": f"Event {topic}",
                }
            )
        elif topic.startswith("healthcare-"):
            # Only 2 articles (< min_samples=5) to test 'insufficient data' rule
            for i in range(2):
                items.append(
                    {
                        "publisher_name": f"Metro Wire {tag}",
                        "domain": f"metrowire-{tag}.org",
                        "url": f"https://metrowire-{tag}.org/health-{i}",
                        "title": f"Hospital Staffing Update {i}",
                        "content": f'"Clinic hours expanded," noted Director Sen in update {i} ({tag}).',
                        "published_at": ref_now - timedelta(days=i),
                        "event_title": f"Event {topic}",
                    }
                )
        return items

    try:
        # Hour 1: Collect 1 week of coverage across 3 topics with domain rate limiting
        summary = await collect_historical_coverage_job(
            db,
            topics,
            mock_historical_feed,
            days_back=7,
            reference_time=ref_now,
            min_domain_interval_seconds=0.01,
        )
        assert len(summary.topics_processed) == 3
        assert summary.articles_collected == 20  # 6 + 6 + 6 + 2 (old 10-day item excluded)
        assert summary.rate_limit_waits >= 1

        # Hour 2: Aggregate framing indicators by (publisher, topic) and persist into publisher_profiles
        agg_rows = aggregate_indicators_by_publisher_and_topic(db, persist=True)
        pub_a_name = f"Metro Wire {tag}"
        pub_b_name = f"Civic Ledger {tag}"
        metro_rows = [r for r in agg_rows if r.publisher_name == pub_a_name]
        assert len(metro_rows) == 3

        saved_profiles = db.query(PublisherProfile).filter(PublisherProfile.topic.in_(topics)).all()
        assert len(saved_profiles) == 4  # Metro (3 topics) + Civic (1 topic)

        # Hour 3: Cross-publisher comparison with bootstrap CIs & minimum-n rule
        econ_comp = compare_publishers_on_topic(
            agg_rows,
            pub_a_name,
            pub_b_name,
            f"economy-{tag}",
            min_samples=5,
        )
        assert econ_comp.status == "ok"
        assert econ_comp.n_a == 6 and econ_comp.n_b == 6
        loaded_diff = next(d for d in econ_comp.metric_diffs if d.metric == "loaded_language_per_100w")
        # Metro Wire is neutral (0.0) while Civic Ledger is heavily loaded (> 10.0)
        assert loaded_diff.difference_a_minus_b < 0.0
        assert loaded_diff.ci_low <= loaded_diff.difference_a_minus_b <= loaded_diff.ci_high

        # Minimum-n guard: healthcare has only 2 samples (< 5) -> MUST report 'insufficient data'
        health_comp = compare_publishers_on_topic(
            agg_rows,
            pub_a_name,
            pub_b_name,
            f"healthcare-{tag}",
            min_samples=5,
        )
        assert health_comp.status == "insufficient data"
        assert health_comp.metric_diffs == []

        # Hour 4: Topic-conditioned profile separates general tendency from per-topic tendency (no single political label)
        profile = build_topic_conditioned_publisher_profile(metro_rows, min_samples=5)
        assert profile.contains_global_political_label is False
        assert profile.topic_slices[f"economy-{tag}"].status == "ok"
        assert profile.topic_slices[f"climate-{tag}"].status == "ok"
        assert profile.topic_slices[f"healthcare-{tag}"].status == "insufficient data"

        # Economy is more restrained than Metro Wire's overall baseline; Climate is much higher loaded language
        econ_delta = profile.topic_slices[f"economy-{tag}"].delta_vs_publisher_general["loaded_language_per_100w"]
        clim_delta = profile.topic_slices[f"climate-{tag}"].delta_vs_publisher_general["loaded_language_per_100w"]
        assert econ_delta < 0.0 < clim_delta

        # Verify no reductive political label appears anywhere in descriptive tendencies
        all_tendencies = " ".join(s.descriptive_tendency.lower() for s in profile.topic_slices.values())
        for forbidden in FORBIDDEN_GLOBAL_POLITICAL_LABELS:
            assert forbidden not in all_tendencies.split()
    finally:
        db.close()
