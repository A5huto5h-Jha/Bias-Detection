import uuid
from datetime import datetime, timedelta, timezone

from backend.database.models import Article, ArticleEvent, Claim, Event, Evidence, Publisher
from backend.database.session import SessionLocal
from backend.retrieval.deduplication import compute_exact_content_hash
from backend.temporal.as_of_retrieval import retrieve_articles_as_of
from backend.temporal.drift_and_revisions import (
    detect_and_record_article_revision,
    detect_stream_drift,
)
from backend.temporal.monitoring import run_narrative_change_monitor
from backend.temporal.time_series import build_and_store_event_time_series


def test_day10_as_of_leakage_time_series_river_drift_and_monitoring():
    db = SessionLocal()
    tag = uuid.uuid4().hex[:8]
    base_t = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)

    try:
        pub = Publisher(
            name=f"Chronicle {tag}",
            domain=f"chronicle-{tag}.org",
            region="Global",
            outlet_type="newspaper",
        )
        db.add(pub)
        db.flush()

        # Create 3 events to satisfy Hour 2 ("time series stored for 3 events")
        events: list[Event] = []
        for e_idx in range(3):
            ev = Event(
                descriptor=f"Temporal Event {e_idx} ({tag})",
                entities={"topic": f"policy-{e_idx}"},
                event_date=base_t,
            )
            db.add(ev)
            events.append(ev)
        db.flush()

        # Populate Event 0 with 4 articles across 4 days (Days 0, 1, 2, 3)
        # Days 0-1 are BEFORE `as_of_cutoff`; Days 2-3 are AFTER `as_of_cutoff` (future articles)
        ev0_articles: list[Article] = []
        bodies = [
            '"Port throughput rose two percent," said Director Rao.',
            '"Cargo schedules remained steady," noted Official Mehta.',
            "Critics slammed the reckless port deal as a catastrophic betrayal and crisis!",
            "Campaigners blasted the alarming scandal and chaotic port collapse!",
        ]
        for day_offset, text_body in enumerate(bodies):
            pub_time = base_t + timedelta(days=day_offset)
            art = Article(
                publisher_id=pub.id,
                url=f"https://chronicle-{tag}.org/ev0-day-{day_offset}",
                canonical_url=f"https://chronicle-{tag}.org/ev0-day-{day_offset}",
                title=f"Port Update Day {day_offset}",
                content=f"{text_body} [{tag}]", content_hash=compute_exact_content_hash(f"{text_body} [{tag}]"),
                published_at=pub_time,
            )
            db.add(art)
            db.flush()
            db.add(ArticleEvent(article_id=art.id, event_id=events[0].id))

            ev_row = Evidence(
                article_id=art.id,
                modality="text",
                text=text_body,
                source_reference=art.url,
                content_hash=art.content_hash,
                published_at=pub_time,
            )
            db.add(ev_row)
            db.flush()

            db.add(
                Claim(event_id=events[0].id, evidence_id=ev_row.id, claim_text=text_body, verbatim_sentence=text_body, claim_type="fact", extraction_confidence=0.90)
            )
            ev0_articles.append(art)

        # Populate Event 1 and Event 2 with 1 article each so all 3 events have stored time series
        for e_idx in (1, 2):
            art = Article(
                publisher_id=pub.id,
                url=f"https://chronicle-{tag}.org/ev{e_idx}-art0",
                canonical_url=f"https://chronicle-{tag}.org/ev{e_idx}-art0",
                title=f"Event {e_idx} Coverage",
                content='"Grid capacity expanded," stated Engineer Sen.',
                content_hash=compute_exact_content_hash(f"ev-{e_idx}-{tag}"),
                published_at=base_t,
            )
            db.add(art)
            db.flush()
            db.add(ArticleEvent(article_id=art.id, event_id=events[e_idx].id))

        db.commit()

        # --- Hour 1 Done-When: Leakage test confirms NO future article is returned in as-of mode ---
        as_of_cutoff = base_t + timedelta(days=1, hours=12)
        as_of_results = retrieve_articles_as_of(db, events[0].id, as_of_cutoff)
        assert len(as_of_results) == 2
        assert all(r.published_at <= as_of_cutoff for r in as_of_results)

        # --- Hour 2 Done-When: Time series stored for 3 events ---
        ts_map = build_and_store_event_time_series(db, [e.id for e in events], persist=True)
        assert len(ts_map) == 3
        assert len(ts_map[str(events[0].id)]) == 4
        db.refresh(events[0])
        assert "time_series" in events[0].entities and len(events[0].entities["time_series"]) == 4

        # --- Hour 3 Done-When: River ADWIN fires on synthetic shift & stays quiet on stationary data ---
        stationary_stream = [0.50, 0.52, 0.49, 0.51, 0.50, 0.48, 0.52, 0.50, 0.51, 0.49] * 3
        quiet_res = detect_stream_drift(stationary_stream, method="adwin", delta=0.01)
        assert quiet_res.drift_detected is False

        shifted_stream = ([0.20, 0.22, 0.19, 0.21, 0.20] * 8) + ([8.50, 8.80, 9.10, 8.70, 8.90] * 8)
        shift_res = detect_stream_drift(shifted_stream, method="adwin", delta=0.01)
        assert shift_res.drift_detected is True
        assert shift_res.shift_magnitude > 5.0

        # Re-fetch revision detection (content_hash change signals an edited article)
        no_change = detect_and_record_article_revision(db, ev0_articles[0], ev0_articles[0].content)
        assert no_change.revised is False

        edited = detect_and_record_article_revision(
            db,
            ev0_articles[0],
            '"Port throughput rose two percent," said Director Rao, though auditors later questioned the figure.',
        )
        assert edited.revised is True
        assert edited.previous_hash != edited.current_hash

        # --- Hour 4 Done-When: Narrative-change monitoring stores alerts with type, magnitude, window, evidence ---
        # Build synthetic shifted time-series points for Event 0 so ADWIN fires inside the monitor
        ev0_series = ts_map[str(events[0].id)]
        padded_series = (ev0_series[:2] * 12) + (ev0_series[2:] * 12)
        alerts = run_narrative_change_monitor(
            db,
            events[0].id,
            padded_series,
            revisions=[edited],
            last_window_cutoff=as_of_cutoff,
            persist=True,
        )
        alert_types = {a.alert_type for a in alerts}
        assert {"framing_drift", "article_revision", "emerging_claim"}.issubset(alert_types)
        for al in alerts:
            assert al.magnitude > 0
            assert len(al.evidence_ids) >= 1
            assert "not proof of editorial manipulation" in al.epistemic_note.lower()

        db.refresh(events[0])
        assert len(events[0].entities.get("narrative_alerts", [])) == len(alerts)
    finally:
        db.close()


