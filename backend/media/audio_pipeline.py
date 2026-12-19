import json
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

MAX_MEDIA_BYTES = 100 * 1024 * 1024   # 100 MB upload cap
MAX_MEDIA_DURATION_SEC = 300.0        # 5-minute duration cap
DEFAULT_SUBPROCESS_TIMEOUT_SEC = 30   # Hard timeout so corrupt streams never hang workers


class MediaValidationError(ValueError):
    """Raised when audio/video fails ffprobe validation, size/duration limits, or ffmpeg extraction."""


@dataclass
class MediaProbeInfo:
    format_name: str
    duration_seconds: float
    size_bytes: int
    has_audio: bool
    has_video: bool
    audio_codec: str | None = None
    video_codec: str | None = None


@dataclass
class ExtractedAudioResult:
    probe: MediaProbeInfo
    wav_path: str
    sample_rate_hz: int = 16000
    channels: int = 1


def probe_media_file(
    file_path: str | Path,
    *,
    max_bytes: int = MAX_MEDIA_BYTES,
    max_duration_sec: float = MAX_MEDIA_DURATION_SEC,
    timeout_sec: int = DEFAULT_SUBPROCESS_TIMEOUT_SEC,
) -> MediaProbeInfo:
    """
    Day 12 Hour 1 (`ffprobe` Container Validation):
    - Size limit check karta hai.
    - `ffprobe` JSON output se container format, duration, aur audio/video streams verify karta hai.
    - Corrupt file, zero-byte file, ya timeout par clean `MediaValidationError` raise karta hai.
    """
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise MediaValidationError(f"Media file not found: {path}")

    size_bytes = path.stat().st_size
    if size_bytes == 0:
        raise MediaValidationError("Empty media file (0 bytes).")
    if size_bytes > max_bytes:
        raise MediaValidationError(f"Media file exceeds max size limit ({size_bytes} > {max_bytes} bytes).")

    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_format",
        "-show_streams",
        "-of", "json",
        str(path),
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise MediaValidationError(f"ffprobe timed out after {timeout_sec}s on '{path.name}'.") from exc
    except FileNotFoundError as exc:
        raise MediaValidationError("ffprobe binary is not installed or not in PATH.") from exc

    if proc.returncode != 0:
        err_msg = (proc.stderr or "invalid container").strip()[:200]
        raise MediaValidationError(f"Corrupt or unreadable media file '{path.name}': {err_msg}")

    try:
        payload = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise MediaValidationError(f"ffprobe returned invalid JSON for '{path.name}'.") from exc

    fmt = payload.get("format") or {}
    streams = payload.get("streams") or []
    try:
        duration = float(fmt.get("duration") or 0.0)
    except (ValueError, TypeError):
        duration = 0.0

    if duration <= 0.0:
        raise MediaValidationError(f"Media file '{path.name}' has invalid or zero duration.")
    if duration > max_duration_sec:
        raise MediaValidationError(
            f"Media duration ({duration:.1f}s) exceeds max allowed cap ({max_duration_sec:.1f}s)."
        )

    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)

    return MediaProbeInfo(
        format_name=str(fmt.get("format_name") or "unknown"),
        duration_seconds=round(duration, 3),
        size_bytes=size_bytes,
        has_audio=audio_stream is not None,
        has_video=video_stream is not None,
        audio_codec=audio_stream.get("codec_name") if audio_stream else None,
        video_codec=video_stream.get("codec_name") if video_stream else None,
    )


def validate_and_extract_audio(
    file_path: str | Path,
    *,
    output_dir: str | Path | None = None,
    max_bytes: int = MAX_MEDIA_BYTES,
    max_duration_sec: float = MAX_MEDIA_DURATION_SEC,
    timeout_sec: int = DEFAULT_SUBPROCESS_TIMEOUT_SEC,
) -> ExtractedAudioResult:
    """
    Validates media with `ffprobe` and extracts 16 kHz mono PCM WAV for `faster-whisper`.
    """
    probe = probe_media_file(
        file_path,
        max_bytes=max_bytes,
        max_duration_sec=max_duration_sec,
        timeout_sec=timeout_sec,
    )
    if not probe.has_audio:
        raise MediaValidationError(f"No audio stream found in '{Path(file_path).name}'.")

    out_base = Path(output_dir) if output_dir else Path(tempfile.gettempdir())
    out_base.mkdir(parents=True, exist_ok=True)
    wav_path = out_base / f"{Path(file_path).stem}_16k_mono.wav"

    cmd = [
        "ffmpeg",
        "-y",
        "-v", "error",
        "-i", str(file_path),
        "-vn",
        "-acodec", "pcm_s16le",
        "-ar", "16000",
        "-ac", "1",
        str(wav_path),
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise MediaValidationError(f"ffmpeg audio extraction timed out after {timeout_sec}s.") from exc
    except FileNotFoundError as exc:
        raise MediaValidationError("ffmpeg binary is not installed or not in PATH.") from exc

    if proc.returncode != 0 or not wav_path.exists():
        err_msg = (proc.stderr or "extraction failed").strip()[:200]
        raise MediaValidationError(f"ffmpeg failed to extract audio: {err_msg}")

    return ExtractedAudioResult(
        probe=probe,
        wav_path=str(wav_path),
        sample_rate_hz=16000,
        channels=1,
    )
