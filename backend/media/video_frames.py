import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from backend.media.audio_pipeline import (
    DEFAULT_SUBPROCESS_TIMEOUT_SEC,
    MAX_MEDIA_DURATION_SEC,
    MediaProbeInfo,
    MediaValidationError,
    probe_media_file,
)


@dataclass
class SampledFrame:
    frame_index: int
    timestamp_sec: float
    image_path: str


@dataclass
class VideoFrameExtractionResult:
    metadata: MediaProbeInfo
    frames: list[SampledFrame]
    scene_threshold: float


def extract_video_metadata_and_frames(
    video_path: str | Path,
    *,
    output_dir: str | Path | None = None,
    scene_threshold: float = 0.30,
    max_frames: int = 20,
    max_duration_sec: float = MAX_MEDIA_DURATION_SEC,
    timeout_sec: int = DEFAULT_SUBPROCESS_TIMEOUT_SEC,
) -> VideoFrameExtractionResult:
    """
    Day 12 Hour 3 (Scene-Based FFmpeg Frame Sampling):
    - Duration cap (default 300s / 5 min) enforce karta hai.
    - FFmpeg `select='gt(scene,0.30)',showinfo` filter chala kar scene changes par keyframes
      save karta hai aur stderr `pts_time:` se har frame ka exact timestamp nikalta hai.
    """
    meta = probe_media_file(video_path, max_duration_sec=max_duration_sec, timeout_sec=timeout_sec)
    if not meta.has_video:
        raise MediaValidationError(f"No video stream found in '{Path(video_path).name}'.")

    out_base = Path(output_dir) if output_dir else Path(tempfile.mkdtemp(prefix="fl_frames_"))
    out_base.mkdir(parents=True, exist_ok=True)
    frame_pattern = str(out_base / "frame_%03d.jpg")

    cmd = [
        "ffmpeg",
        "-y",
        "-i", str(video_path),
        "-vf", f"select='gt(scene,{scene_threshold})',showinfo",
        "-vsync", "vfr",
        "-frames:v", str(max_frames),
        "-q:v", "4",
        frame_pattern,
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
        raise MediaValidationError(f"ffmpeg frame sampling timed out after {timeout_sec}s.") from exc
    except FileNotFoundError as exc:
        raise MediaValidationError("ffmpeg binary is not installed or not in PATH.") from exc

    if proc.returncode != 0:
        raise MediaValidationError(f"ffmpeg frame sampling failed: {(proc.stderr or '')[:200]}")

    # Parse `pts_time:<float>` emitted by the `showinfo` filter
    pts_matches = [round(float(m), 2) for m in re.findall(r"pts_time:([0-9]+(?:\.[0-9]+)?)", proc.stderr or "")]
    frame_files = sorted(out_base.glob("frame_*.jpg"))

    frames: list[SampledFrame] = []
    for idx, fpath in enumerate(frame_files):
        ts = pts_matches[idx] if idx < len(pts_matches) else round((meta.duration_seconds / max(1, len(frame_files))) * idx, 2)
        frames.append(SampledFrame(frame_index=idx, timestamp_sec=ts, image_path=str(fpath)))

    return VideoFrameExtractionResult(
        metadata=meta,
        frames=frames,
        scene_threshold=scene_threshold,
    )
