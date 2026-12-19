import uuid
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from backend.database.models import Article, Claim, Evidence, Publisher
from backend.database.session import SessionLocal
from backend.media.audio_pipeline import MediaValidationError, probe_media_file
from backend.media.transcript_alignment import align_transcript_with_frames_and_extract_claims
from backend.media.transcription import transcribe_audio_with_guards
from backend.media.video_frames import SampledFrame
from backend.retrieval.deduplication import compute_exact_content_hash


class _MockWhisperModel:
    def __init__(self, segments):
        self._segments = segments

    def transcribe(self, wav_path, vad_filter=True, word_timestamps=True):
        return self._segments, SimpleNamespace(language="en")


def test_day12_media_guards_whisper_no_speech_and_frame_alignment(tmp_path: Path):
    # --- Hour 1 Done-When: Corrupt file fails cleanly ---
    corrupt_file = tmp_path / "corrupt.mp4"
    corrupt_file.write_bytes(b"NOT_A_REAL_MP4_CONTAINER_HEADER")

    fake_proc = SimpleNamespace(returncode=1, stdout="", stderr="Invalid data found when processing input")
    with patch("backend.media.audio_pipeline.subprocess.run", return_value=fake_proc):
        with pytest.raises(MediaValidationError, match="Corrupt or unreadable"):
            probe_media_file(corrupt_file)

    # --- Hour 2 Done-When: Music-only clip is flagged as no speech ---
    music_segments = [
        SimpleNamespace(start=0.0, end=4.0, text="Thanks for watching", avg_logprob=-1.45, no_speech_prob=0.88),
        SimpleNamespace(start=4.0, end=8.0, text="[music]", avg_logprob=-0.90, no_speech_prob=0.92),
    ]
    music_res = transcribe_audio_with_guards("dummy.wav", whisper_model=_MockWhisperModel(music_segments))
    assert music_res.no_speech_detected is True
    assert music_res.filtered_segment_count == 2
    assert music_res.accepted_text == ""

    # Valid broadcast speech transcript
    speech_segments = [
        SimpleNamespace(
            start=1.0,
            end=5.5,
            text="The finance ministry announced a 4 percent infrastructure grant.",
            avg_logprob=-0.22,
            no_speech_prob=0.04,
        ),
        SimpleNamespace(
            start=12.0,
            end=17.0,
            text="Opposition leaders questioned the timeline in parliament.",
            avg_logprob=-0.31,
            no_speech_prob=0.06,
        ),
    ]
    speech_res = transcribe_audio_with_guards("dummy.wav", whisper_model=_MockWhisperModel(speech_segments))
    assert speech_res.no_speech_detected is False
    assert len(speech_res.segments) == 2

    # --- Hour 4 Done-When: Each transcript claim has a time range & nearby sampled frame ---
    db = SessionLocal()
    tag = uuid.uuid4().hex[:8]
    try:
        pub = Publisher(
            name=f"Broadcast News {tag}",
            domain=f"bnews-{tag}.org",
            region="India",
            outlet_type="broadcast",
        )
        db.add(pub)
        db.flush()

        art = Article(
            publisher_id=pub.id,
            url=f"https://bnews-{tag}.org/video-report",
            canonical_url=f"https://bnews-{tag}.org/video-report",
            title="Parliament Infrastructure Briefing Video",
            content="Video submission for multimodal alignment.",
            content_hash=compute_exact_content_hash(f"video-{tag}"),
            published_at=datetime.now(timezone.utc),
        )
        db.add(art)
        db.commit()
        db.refresh(art)

        frames = [
            SampledFrame(frame_index=0, timestamp_sec=2.5, image_path=str(tmp_path / "frame_000.jpg")),
            SampledFrame(frame_index=1, timestamp_sec=14.0, image_path=str(tmp_path / "frame_001.jpg")),
        ]
        aligned = align_transcript_with_frames_and_extract_claims(db, art, speech_res, frames, persist=True)
        assert len(aligned) == 2
        assert aligned[0].nearest_frame_timestamp_sec == 2.5
        assert aligned[1].nearest_frame_timestamp_sec == 14.0

        saved_ev = db.query(Evidence).filter(Evidence.id == uuid.UUID(aligned[0].evidence_id)).first()
        saved_claim = db.query(Claim).filter(Claim.id == uuid.UUID(aligned[0].claim_id)).first()
        assert saved_ev is not None and "#t=1.00-5.50" in saved_ev.source_reference
        assert saved_claim is not None and saved_claim.claim_type == "fact"
    finally:
        db.close()
