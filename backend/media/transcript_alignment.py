import uuid
from dataclasses import dataclass

from sqlalchemy.orm import Session

from backend.database.models import Article, Claim, Evidence
from backend.media.transcription import TranscriptionResult
from backend.media.video_frames import SampledFrame
from backend.retrieval.deduplication import compute_exact_content_hash


@dataclass
class AlignedTranscriptClaim:
    claim_text: str
    start_sec: float
    end_sec: float
    nearest_frame_path: str | None
    nearest_frame_timestamp_sec: float | None
    evidence_id: str | None = None
    claim_id: str | None = None


def find_nearest_frame(timestamp_sec: float, frames: list[SampledFrame]) -> SampledFrame | None:
    """Finds the sampled keyframe closest in time to a transcript segment midpoint."""
    if not frames:
        return None
    return min(frames, key=lambda f: abs(f.timestamp_sec - timestamp_sec))


def align_transcript_with_frames_and_extract_claims(
    db: Session,
    article: Article,
    transcription: TranscriptionResult,
    frames: list[SampledFrame],
    *,
    persist: bool = True,
) -> list[AlignedTranscriptClaim]:
    """
    Day 12 Hour 4:
    1. Har accepted (non-hallucinated) transcript segment ka midpoint (`(start + end)/2`)
       nikal kar usse sabse close sampled frame (`find_nearest_frame`) se align karta hai.
    2. Har segment ko `Evidence(modality="audio")` aur `Claim` mein persist karta hai jisme
       time range `[start_sec, end_sec]` aur frame reference stored hota hai.
    """
    aligned: list[AlignedTranscriptClaim] = []

    for seg in transcription.segments:
        if seg.filtered_as_hallucination or not seg.text.strip():
            continue

        midpoint = (seg.start_sec + seg.end_sec) / 2.0
        nearest = find_nearest_frame(midpoint, frames)

        ev_id_str: str | None = None
        claim_id_str: str | None = None
        if persist:
            time_ref = f"{article.url}#t={seg.start_sec:.2f}-{seg.end_sec:.2f}"
            if nearest is not None:
                time_ref += f"&frame={nearest.frame_index}@{nearest.timestamp_sec:.2f}s"

            ev_row = Evidence(
                article_id=article.id,
                modality="audio",
                text=seg.text,
                source_reference=time_ref,
                content_hash=compute_exact_content_hash(f"{seg.text}-{seg.start_sec}-{seg.end_sec}"),
                published_at=article.published_at,
            )
            db.add(ev_row)
            db.flush()

            claim_row = Claim(
                evidence_id=ev_row.id,
                claim_text=seg.text,
                verbatim_sentence=seg.text,
                claim_type="fact",
                extraction_confidence=round(max(0.0, min(1.0, 1.0 - seg.no_speech_prob)), 4),
            )
            db.add(claim_row)
            db.flush()

            ev_id_str = str(ev_row.id)
            claim_id_str = str(claim_row.id)

        aligned.append(
            AlignedTranscriptClaim(
                claim_text=seg.text,
                start_sec=seg.start_sec,
                end_sec=seg.end_sec,
                nearest_frame_path=nearest.image_path if nearest else None,
                nearest_frame_timestamp_sec=nearest.timestamp_sec if nearest else None,
                evidence_id=ev_id_str,
                claim_id=claim_id_str,
            )
        )

    if persist:
        db.commit()

    return aligned
