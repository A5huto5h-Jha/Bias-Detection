import time
from dataclasses import dataclass, field
from typing import Literal

from backend.crossmodal.canonical import (
    CanonicalEvidence,
    adapt_image_observation,
    adapt_ocr_evidence,
    adapt_text_evidence,
    adapt_transcript_evidence,
)

SupportedInputType = Literal["url", "text", "image", "screenshot", "audio", "video"]


@dataclass
class PipelineRunLog:
    input_type: SupportedInputType
    status: str
    evidence_count: int
    total_ms: float
    stage_timings_ms: dict[str, float] = field(default_factory=dict)
    canonical_items: list[CanonicalEvidence] = field(default_factory=list)


def run_unified_contextual_pipeline(
    input_type: SupportedInputType,
    payload: dict,
) -> PipelineRunLog:
    """
    Day 13 Hour 4 Unified Pipeline Runner:
    Ek hi endpoint/function ke through sabhi 6 supported input types ko process karta hai:
    - `url`, `text`, `image`, `screenshot`, `audio`, `video`
    Aur har stage ki millisecond timing log return karta hai.
    """
    t0 = time.perf_counter()
    stages: dict[str, float] = {}
    items: list[CanonicalEvidence] = []

    t_adapt = time.perf_counter()
    source_ref = payload.get("source_ref", f"input://{input_type}")

    if input_type in ("url", "text"):
        items.append(
            adapt_text_evidence(
                payload["text"],
                source_url=source_ref,
                metadata={"input_type": input_type},
            )
        )
    elif input_type == "image":
        if payload.get("observation"):
            items.append(
                adapt_image_observation(
                    payload["observation"],
                    source_ref=source_ref,
                    model_version=payload.get("model_version", "vision-observer-v1"),
                )
            )
        if payload.get("caption"):
            items.append(
                adapt_text_evidence(
                    payload["caption"],
                    source_url=f"{source_ref}#caption",
                    metadata={"input_type": "image_caption"},
                )
            )
    elif input_type == "screenshot":
        items.append(
            adapt_ocr_evidence(
                payload["ocr_text"],
                source_ref=source_ref,
                mean_confidence=float(payload.get("ocr_confidence", 0.90)),
                perceptual_hash=payload.get("perceptual_hash"),
            )
        )
    elif input_type == "audio":
        for seg in payload.get("segments", []):
            items.append(
                adapt_transcript_evidence(
                    seg["text"],
                    source_ref=source_ref,
                    start_sec=float(seg["start_sec"]),
                    end_sec=float(seg["end_sec"]),
                    no_speech_prob=float(seg.get("no_speech_prob", 0.05)),
                )
            )
    elif input_type == "video":
        for seg in payload.get("segments", []):
            items.append(
                adapt_transcript_evidence(
                    seg["text"],
                    source_ref=source_ref,
                    start_sec=float(seg["start_sec"]),
                    end_sec=float(seg["end_sec"]),
                    no_speech_prob=float(seg.get("no_speech_prob", 0.05)),
                    frame_reference=seg.get("frame_reference"),
                )
            )
        if payload.get("ocr_text"):
            items.append(
                adapt_ocr_evidence(
                    payload["ocr_text"],
                    source_ref=f"{source_ref}#chyron",
                    mean_confidence=float(payload.get("ocr_confidence", 0.88)),
                )
            )
    else:
        raise ValueError(f"Unsupported input type: {input_type}")

    stages["normalize_to_canonical_ms"] = round((time.perf_counter() - t_adapt) * 1000.0, 3)
    total_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    return PipelineRunLog(
        input_type=input_type,
        status="completed",
        evidence_count=len(items),
        total_ms=total_ms,
        stage_timings_ms=stages,
        canonical_items=items,
    )
