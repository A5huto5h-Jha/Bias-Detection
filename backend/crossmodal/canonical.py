import uuid
from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field

from backend.retrieval.deduplication import compute_exact_content_hash

CanonicalModality = Literal["text", "ocr", "transcript", "image_observation"]


class CanonicalEvidence(BaseModel):
    """
    Day 13 Hour 1 Unified Evidence Contract:
    Chahe input text article ho, screenshot OCR ho, Whisper transcript ho, ya vision-model
    image observation ho — sabhi adapters is single validated schema mein normalize hote hain.
    """

    evidence_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    modality: CanonicalModality
    text: str = Field(min_length=1)
    source_reference: str = Field(min_length=1)
    content_hash: str = Field(min_length=16)
    confidence: float = Field(ge=0.0, le=1.0, default=1.0)
    published_at: datetime | None = None
    time_range_sec: tuple[float, float] | None = None
    frame_reference: str | None = None
    bounding_box: dict[str, int] | None = None
    model_version: str | None = None
    epistemic_label: str = "extracted_evidence"
    metadata: dict = Field(default_factory=dict)


def adapt_text_evidence(
    text: str,
    *,
    source_url: str,
    published_at: datetime | None = None,
    confidence: float = 1.0,
    metadata: dict | None = None,
) -> CanonicalEvidence:
    """Normalizes plain written article/paragraph text into CanonicalEvidence."""
    clean = (text or "").strip()
    return CanonicalEvidence(
        modality="text",
        text=clean,
        source_reference=source_url,
        content_hash=compute_exact_content_hash(clean),
        confidence=round(max(0.0, min(1.0, confidence)), 4),
        published_at=published_at or datetime.now(timezone.utc),
        epistemic_label="published_text",
        metadata=metadata or {},
    )


def adapt_ocr_evidence(
    ocr_text: str,
    *,
    source_ref: str,
    mean_confidence: float = 0.85,
    bounding_box: dict[str, int] | None = None,
    perceptual_hash: str | None = None,
    metadata: dict | None = None,
) -> CanonicalEvidence:
    """Normalizes Tesseract/OpenCV screenshot OCR output into CanonicalEvidence."""
    clean = (ocr_text or "").strip()
    meta = dict(metadata or {})
    if perceptual_hash:
        meta["perceptual_hash"] = perceptual_hash
    return CanonicalEvidence(
        modality="ocr",
        text=clean,
        source_reference=source_ref,
        content_hash=perceptual_hash or compute_exact_content_hash(clean),
        confidence=round(max(0.0, min(1.0, mean_confidence)), 4),
        bounding_box=bounding_box,
        epistemic_label="ocr_extracted_text",
        metadata=meta,
    )


def adapt_transcript_evidence(
    segment_text: str,
    *,
    source_ref: str,
    start_sec: float,
    end_sec: float,
    no_speech_prob: float = 0.05,
    frame_reference: str | None = None,
    model_version: str = "faster-whisper-base-int8",
    metadata: dict | None = None,
) -> CanonicalEvidence:
    """Normalizes Whisper transcript segment + frame alignment into CanonicalEvidence."""
    clean = (segment_text or "").strip()
    time_anchor = f"{source_ref}#t={start_sec:.2f}-{end_sec:.2f}"
    conf = round(max(0.0, min(1.0, 1.0 - no_speech_prob)), 4)
    return CanonicalEvidence(
        modality="transcript",
        text=clean,
        source_reference=time_anchor,
        content_hash=compute_exact_content_hash(f"{clean}-{start_sec:.2f}-{end_sec:.2f}"),
        confidence=conf,
        time_range_sec=(round(start_sec, 2), round(end_sec, 2)),
        frame_reference=frame_reference,
        model_version=model_version,
        epistemic_label="speech_transcript",
        metadata=metadata or {},
    )


def adapt_image_observation(
    observation_text: str,
    *,
    source_ref: str,
    model_version: str = "vision-observer-v1",
    confidence: float = 0.75,
    metadata: dict | None = None,
) -> CanonicalEvidence:
    """
    Normalizes a pretrained vision-model description into CanonicalEvidence.
    Explicitly labeled as an 'observation_not_conclusion' to uphold FramingLens epistemic rules.
    """
    clean = (observation_text or "").strip()
    return CanonicalEvidence(
        modality="image_observation",
        text=clean,
        source_reference=source_ref,
        content_hash=compute_exact_content_hash(f"{clean}-{model_version}"),
        confidence=round(max(0.0, min(1.0, confidence)), 4),
        model_version=model_version,
        epistemic_label="observation_not_conclusion",
        metadata=metadata or {},
    )
