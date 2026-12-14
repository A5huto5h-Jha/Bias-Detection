import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

from sqlalchemy.orm import Session

from backend.database.models import Article, ArticleEvent, Claim, Event, Evidence
from backend.temporal.drift_and_revisions import (
    ArticleRevisionRecord,
    DriftDetectionResult,
    detect_stream_drift,
)
from backend.temporal.time_series import TemporalBucketPoint


@dataclass
class NarrativeChangeAlert:
    alert_id: str
    event_id: str
    alert_type: str  # "framing_drift" | "claim_surge" | "article_revision" | "emerging_claim"
    magnitude: float
    window_start: str
    window_end: str
    summary: str
    evidence_ids: list[str]
    epistemic_note: str = (
        "Observation of a measurable shift in coverage patterns, not proof of editorial manipulation."
    )


def run_narrative_change_monitor(
    db: Session,
    event_id: uuid.UUID,
    time_series_points: list[TemporalBucketPoint],
    *,
    revisions: list[ArticleRevisionRecord] | None = None,
    last_window_cutoff: datetime | None = None,
    persist: bool = True,
) -> list[NarrativeChangeAlert]:
    """
    Day 10 Hour 4 Narrative-Change Monitoring Pipeline:
    1. Time-series framing stream par River `ADWIN` drift check chalata hai -> `framing_drift` alert.
    2. Re-fetch revisions mein `revised=True` articles ko flag karta hai -> `article_revision` alert.
    3. `last_window_cutoff` ke baad aaye naye claims ko list karta hai -> `emerging_claim` alert.
    4. Sabhi alerts ko `type`, `magnitude`, `window`, `evidence_ids`, aur non-accusatory
       epistemic note ke saath `Event.entities["narrative_alerts"]` mein persist karta hai.
    """
    event_row = db.query(Event).filter(Event.id == event_id).first()
    if event_row is None:
        raise ValueError(f"Event {event_id} not found")

    alerts: list[NarrativeChangeAlert] = []
    now_iso = datetime.now(timezone.utc).isoformat()

    # 1. Framing drift check across ordered time buckets
    if len(time_series_points) >= 4:
        ordered_pts = sorted(time_series_points, key=lambda p: p.bucket_start)
        loaded_stream = [p.mean_loaded_language_per_100w for p in ordered_pts]
        drift_res: DriftDetectionResult = detect_stream_drift(
            loaded_stream,
            stream_name="mean_loaded_language_per_100w",
            method="adwin",
            delta=0.05,
        )
        if drift_res.drift_detected:
            ev_ids: list[str] = []
            for p in ordered_pts:
                for aid in p.article_ids:
                    ev_rows = db.query(Evidence).filter(Evidence.article_id == uuid.UUID(aid)).all()
                    ev_ids.extend(str(e.id) for e in ev_rows)

            alerts.append(
                NarrativeChangeAlert(
                    alert_id=f"alert-drift-{uuid.uuid4().hex[:8]}",
                    event_id=str(event_id),
                    alert_type="framing_drift",
                    magnitude=drift_res.shift_magnitude,
                    window_start=ordered_pts[0].bucket_start,
                    window_end=ordered_pts[-1].bucket_end,
                    summary=(
                        f"ADWIN detected a framing shift in loaded language density from "
                        f"{drift_res.pre_shift_mean:.2f} to {drift_res.post_shift_mean:.2f} per 100w."
                    ),
                    evidence_ids=sorted(set(ev_ids)),
                )
            )

    # 2. Article revision alerts
    for rev in revisions or []:
        if rev.revised:
            ev_rows = db.query(Evidence).filter(Evidence.article_id == uuid.UUID(rev.article_id)).all()
            alerts.append(
                NarrativeChangeAlert(
                    alert_id=f"alert-rev-{uuid.uuid4().hex[:8]}",
                    event_id=str(event_id),
                    alert_type="article_revision",
                    magnitude=rev.revision_ratio,
                    window_start=rev.checked_at,
                    window_end=rev.checked_at,
                    summary=(
                        f"Post-publication text revision detected (content hash changed; "
                        f"token diff ratio {rev.revision_ratio:.2f})."
                    ),
                    evidence_ids=[str(e.id) for e in ev_rows],
                )
            )

    # 3. Emerging claims since `last_window_cutoff`
    if last_window_cutoff is not None:
        cutoff = (
            last_window_cutoff.astimezone(timezone.utc)
            if last_window_cutoff.tzinfo
            else last_window_cutoff.replace(tzinfo=timezone.utc)
        )
        new_claim_rows = (
            db.query(Claim, Evidence, Article)
            .join(Evidence, Claim.evidence_id == Evidence.id)
            .join(Article, Evidence.article_id == Article.id)
            .join(ArticleEvent, ArticleEvent.article_id == Article.id)
            .filter(
                ArticleEvent.event_id == event_id,
                Article.published_at.isnot(None),
                Article.published_at > cutoff,
            )
            .all()
        )
        if new_claim_rows:
            alerts.append(
                NarrativeChangeAlert(
                    alert_id=f"alert-claim-{uuid.uuid4().hex[:8]}",
                    event_id=str(event_id),
                    alert_type="emerging_claim",
                    magnitude=float(len(new_claim_rows)),
                    window_start=cutoff.isoformat(),
                    window_end=now_iso,
                    summary=f"{len(new_claim_rows)} emerging claim(s) appeared after {cutoff.isoformat()}.",
                    evidence_ids=sorted({str(ev.id) for _, ev, _ in new_claim_rows}),
                )
            )

    if persist:
        ent_copy = dict(event_row.entities) if isinstance(event_row.entities, dict) else {}
        ent_copy["narrative_alerts"] = [asdict(a) for a in alerts]
        event_row.entities = ent_copy
        db.commit()

    return alerts