from dataclasses import dataclass, field

# Common Whisper hallucinations emitted on silence, static, or background music
KNOWN_HALLUCINATION_PHRASES = {
    "thank you for watching",
    "thanks for watching",
    "subtitles by the amara.org community",
    "subscribe to our channel",
    "music",
    "[music]",
    "(music)",
}


@dataclass
class TranscriptSegment:
    segment_id: int
    start_sec: float
    end_sec: float
    text: str
    avg_logprob: float
    no_speech_prob: float
    filtered_as_hallucination: bool = False
    filter_reason: str | None = None


@dataclass
class TranscriptionResult:
    language: str
    model_size: str
    compute_type: str
    segments: list[TranscriptSegment]
    accepted_text: str
    no_speech_detected: bool
    filtered_segment_count: int
    warnings: list[str] = field(default_factory=list)


def is_hallucinated_segment(
    text: str,
    avg_logprob: float,
    no_speech_prob: float,
    *,
    max_no_speech_prob: float = 0.65,
    min_avg_logprob: float = -1.10,
) -> tuple[bool, str | None]:
    """
    Day 12 Hour 2 (Silence & Music Hallucination Guard):
    - `no_speech_prob > 0.65`: Whisper khud bol raha hai ki audio mein speech nahi hai (music/silence).
    - `avg_logprob < -1.10`: Bahut low-confidence decoding (noisy hallucination risk).
    - Known Whisper outro phrases ("Thanks for watching") jab `no_speech_prob > 0.35`.
    """
    clean = (text or "").strip().lower().rstrip(".!")
    if not clean:
        return True, "empty_text"
    if no_speech_prob > max_no_speech_prob:
        return True, f"high_no_speech_prob ({no_speech_prob:.2f} > {max_no_speech_prob:.2f})"
    if avg_logprob < min_avg_logprob:
        return True, f"low_avg_logprob ({avg_logprob:.2f} < {min_avg_logprob:.2f})"
    if clean in KNOWN_HALLUCINATION_PHRASES and no_speech_prob > 0.35:
        return True, f"known_hallucination_phrase ('{clean}')"
    return False, None


def transcribe_audio_with_guards(
    wav_path: str,
    *,
    model_size: str = "base",
    compute_type: str = "int8",
    max_no_speech_prob: float = 0.65,
    min_avg_logprob: float = -1.10,
    whisper_model=None,
) -> TranscriptionResult:
    """
    Runs `faster-whisper` (`base` or `small`, `int8`) with VAD filtering and
    per-segment hallucination guards. Pass a pre-loaded or mock `whisper_model` in tests.
    """
    if whisper_model is None:
        from faster_whisper import WhisperModel

        whisper_model = WhisperModel(model_size, device="cpu", compute_type=compute_type)

    raw_segments, info = whisper_model.transcribe(
        wav_path,
        vad_filter=True,
        word_timestamps=True,
    )

    segments: list[TranscriptSegment] = []
    accepted_texts: list[str] = []
    filtered_count = 0

    for idx, seg in enumerate(raw_segments):
        text = (getattr(seg, "text", "") or "").strip()
        start_sec = round(float(getattr(seg, "start", 0.0)), 2)
        end_sec = round(float(getattr(seg, "end", start_sec)), 2)
        avg_logprob = round(float(getattr(seg, "avg_logprob", 0.0)), 4)
        no_speech_prob = round(float(getattr(seg, "no_speech_prob", 0.0)), 4)

        is_bad, reason = is_hallucinated_segment(
            text,
            avg_logprob,
            no_speech_prob,
            max_no_speech_prob=max_no_speech_prob,
            min_avg_logprob=min_avg_logprob,
        )
        if is_bad:
            filtered_count += 1
        else:
            accepted_texts.append(text)

        segments.append(
            TranscriptSegment(
                segment_id=idx,
                start_sec=start_sec,
                end_sec=end_sec,
                text=text,
                avg_logprob=avg_logprob,
                no_speech_prob=no_speech_prob,
                filtered_as_hallucination=is_bad,
                filter_reason=reason,
            )
        )

    no_speech_detected = len(accepted_texts) == 0
    warnings: list[str] = []
    if no_speech_detected:
        warnings.append("No reliable speech detected; clip may be music-only, silent, or noisy.")

    return TranscriptionResult(
        language=str(getattr(info, "language", "en")),
        model_size=model_size,
        compute_type=compute_type,
        segments=segments,
        accepted_text=" ".join(accepted_texts),
        no_speech_detected=no_speech_detected,
        filtered_segment_count=filtered_count,
        warnings=warnings,
    )
