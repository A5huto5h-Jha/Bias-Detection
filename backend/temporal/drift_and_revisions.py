from dataclasses import dataclass, field
from datetime import datetime, timezone

from river.drift import ADWIN, PageHinkley
from sqlalchemy.orm import Session

from backend.database.models import Article
from backend.retrieval.deduplication import compute_exact_content_hash


@dataclass
class DriftDetectionResult:
    detector_name: str
    stream_name: str
    drift_detected: bool
    drift_indices: list[int]
    pre_shift_mean: float
    post_shift_mean: float
    shift_magnitude: float


@dataclass
class ArticleRevisionRecord:
    article_id: str
    url: str
    revised: bool
    previous_hash: str
    current_hash: str
    length_delta: int
    revision_ratio: float
    checked_at: str


def detect_stream_drift(
    values: list[float],
    *,
    stream_name: str = "loaded_language_per_100w",
    method: str = "adwin",
    delta: float = 0.01,
    min_instances: int = 10,
) -> DriftDetectionResult:
    """
    Day 10 Hour 3 (River Streaming Drift Detection):
    - Numeric framing stream (`values`) ko sequentially `river.drift.ADWIN` (ya `PageHinkley`)
      se pass karta hai.
    - Stationary data par `drift_detected=False` rehta hai; synthetic/real regime shift aate hi
      `drift_detected=True` aur `drift_indices` + `shift_magnitude` return karta hai.
    """
    if len(values) < 4:
        mean_val = round(sum(values) / len(values), 4) if values else 0.0
        return DriftDetectionResult(
            detector_name=method.upper(),
            stream_name=stream_name,
            drift_detected=False,
            drift_indices=[],
            pre_shift_mean=mean_val,
            post_shift_mean=mean_val,
            shift_magnitude=0.0,
        )

    if method.lower() == "page_hinkley":
        detector = PageHinkley(min_instances=min_instances, delta=delta, threshold=15.0)
        det_label = "PageHinkley"
    else:
        detector = ADWIN(delta=delta, clock=8)
        det_label = "ADWIN"

    drift_indices: list[int] = []
    for idx, val in enumerate(values):
        detector.update(float(val))
        if detector.drift_detected:
            drift_indices.append(idx)

    split_idx = drift_indices[0] if drift_indices else (len(values) // 2)
    pre_slice = values[:split_idx] or values
    post_slice = values[split_idx:] or values
    pre_mean = round(sum(pre_slice) / len(pre_slice), 4)
    post_mean = round(sum(post_slice) / len(post_slice), 4)
    magnitude = round(abs(post_mean - pre_mean), 4)

    return DriftDetectionResult(
        detector_name=det_label,
        stream_name=stream_name,
        drift_detected=len(drift_indices) > 0,
        drift_indices=drift_indices,
        pre_shift_mean=pre_mean,
        post_shift_mean=post_mean,
        shift_magnitude=magnitude,
    )


def detect_and_record_article_revision(
    db: Session,
    article: Article,
    refetched_content: str,
    *,
    refetched_title: str | None = None,
    checked_at: datetime | None = None,
) -> ArticleRevisionRecord:
    """
    Day 10 Hour 3 (Re-Fetch Revision Detection):
    - Pehle se stored `Article` ko dubara fetch karne par naye text ka `SHA-256` hash nikalta hai.
    - Agar `new_hash != article.content_hash`, toh silently overwrite karne ke bajaye:
      1. Revision event (`revised=True`, `previous_hash`, `current_hash`, `revision_ratio`) record karta hai.
      2. `article.content` aur `article.content_hash` ko update karke audit trail preserve karta hai.
    """
    ts = (checked_at or datetime.now(timezone.utc)).isoformat()
    clean_new = (refetched_content or "").strip()
    old_content = (article.content or "").strip()

    old_hash = article.content_hash
    new_hash = compute_exact_content_hash(clean_new or article.canonical_url)

    if new_hash == old_hash:
        return ArticleRevisionRecord(
            article_id=str(article.id),
            url=article.url,
            revised=False,
            previous_hash=old_hash,
            current_hash=new_hash,
            length_delta=0,
            revision_ratio=0.0,
            checked_at=ts,
        )

    old_tokens = set(old_content.lower().split())
    new_tokens = set(clean_new.lower().split())
    union_len = len(old_tokens | new_tokens) or 1
    jaccard_diff = round(1.0 - (len(old_tokens & new_tokens) / union_len), 4)

    article.content = clean_new
    article.content_hash = new_hash
    if refetched_title and refetched_title.strip():
        article.title = refetched_title.strip()
    db.commit()

    return ArticleRevisionRecord(
        article_id=str(article.id),
        url=article.url,
        revised=True,
        previous_hash=old_hash,
        current_hash=new_hash,
        length_delta=len(clean_new) - len(old_content),
        revision_ratio=jaccard_diff,
        checked_at=ts,
    )
