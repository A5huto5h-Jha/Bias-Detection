from backend.crossmodal.canonical import (
    CanonicalEvidence,
    adapt_image_observation,
    adapt_ocr_evidence,
    adapt_text_evidence,
    adapt_transcript_evidence,
)
from backend.crossmodal.comparator import compare_cross_modal_statement
from backend.crossmodal.matcher import match_claims_cross_modal
from backend.crossmodal.pipeline import run_unified_contextual_pipeline


def test_day13_canonical_adapters_validate():
    t_ev = adapt_text_evidence(
        "The central bank kept interest rates unchanged at 6.5 percent.",
        source_url="https://news.example.org/rbi-rate",
    )
    o_ev = adapt_ocr_evidence(
        "BREAKING: Central Bank Holds Rates at 6.5%",
        source_ref="https://news.example.org/screenshot.png",
        mean_confidence=0.93,
        perceptual_hash="abcdef0123456789",
    )
    tr_ev = adapt_transcript_evidence(
        "The central bank kept the benchmark interest rate unchanged at 6.5 percent today.",
        source_ref="https://news.example.org/briefing.mp4",
        start_sec=12.0,
        end_sec=17.5,
        no_speech_prob=0.04,
        frame_reference="frame_002.jpg",
    )
    im_ev = adapt_image_observation(
        "A press conference podium displaying a chart of quarterly inflation rates.",
        source_ref="https://news.example.org/photo.jpg",
        model_version="vision-observer-v1",
    )

    for item in (t_ev, o_ev, tr_ev, im_ev):
        assert isinstance(item, CanonicalEvidence)
        assert item.content_hash
    assert im_ev.epistemic_label == "observation_not_conclusion"
    assert tr_ev.time_range_sec == (12.0, 17.5)


def test_day13_cross_modal_spoken_matches_written_claim():
    spoken = [
        adapt_transcript_evidence(
            "The ministry announced a 4 percent infrastructure grant for rural highways.",
            source_ref="https://news.example.org/clip.mp4",
            start_sec=2.0,
            end_sec=6.0,
        )
    ]
    written = [
        adapt_text_evidence(
            "A 4 percent infrastructure grant for rural highways was announced by the ministry.",
            source_url="https://news.example.org/article",
        ),
        adapt_text_evidence(
            "Local cricket tournament qualifiers begin next Monday.",
            source_url="https://news.example.org/sports",
        ),
    ]

    matches = match_claims_cross_modal(spoken, written, match_threshold=0.50)
    assert len(matches) == 1
    assert matches[0].matched is True
    assert matches[0].target_id == written[0].evidence_id


def test_day13_three_cross_modal_comparisons():
    # Example 1: Exact quote vs audio transcript
    ex1 = compare_cross_modal_statement(
        "exact_quote_vs_audio",
        "transcript",
        "We will expand solar capacity by twenty percent this year.",
        "text",
        "We will expand solar capacity by twenty percent this year.",
    )
    assert ex1.verdict == "exact_match"

    # Example 2: Quote vs audio wording shift
    ex2 = compare_cross_modal_statement(
        "wording_shift_quote_vs_audio",
        "transcript",
        "The budget may face minor delays depending on state clearances.",
        "text",
        "Minister warns of catastrophic budget collapse across all states.",
    )
    assert ex2.verdict == "wording_shift"

    # Example 3: Caption vs claim contradiction (negation flip)
    ex3 = compare_cross_modal_statement(
        "caption_vs_claim_contradiction",
        "ocr",
        "Committee approved the emergency tariff waiver.",
        "transcript",
        "Committee did not approve the emergency tariff waiver.",
    )
    assert ex3.verdict == "contradiction"
    assert ex3.negation_flip_detected is True


def test_day13_six_end_to_end_input_types_with_timings():
    payloads = {
        "url": {"source_ref": "https://example.org/story", "text": "Inflation eased in Q3."},
        "text": {"source_ref": "input://raw-text", "text": "Parliament passed the clean energy bill."},
        "image": {
            "source_ref": "input://photo.jpg",
            "observation": "Crowd gathered outside city hall with banners.",
            "caption": "Protesters at city hall on Friday.",
        },
        "screenshot": {
            "source_ref": "input://tweet.png",
            "ocr_text": "BREAKING: Rail fares unchanged for 2027.",
            "ocr_confidence": 0.91,
            "perceptual_hash": "1234567890abcdef",
        },
        "audio": {
            "source_ref": "input://briefing.mp3",
            "segments": [
                {"text": "Exports rose six percent year on year.", "start_sec": 0.5, "end_sec": 4.5}
            ],
        },
        "video": {
            "source_ref": "input://clip.mp4",
            "segments": [
                {
                    "text": "The port authority confirmed normal shipping operations.",
                    "start_sec": 1.0,
                    "end_sec": 5.0,
                    "frame_reference": "frame_000.jpg",
                }
            ],
            "ocr_text": "LIVE: Port Operations Update",
        },
    }

    runs = [run_unified_contextual_pipeline(inp_type, data) for inp_type, data in payloads.items()]
    assert len(runs) == 6
    for r in runs:
        assert r.status == "completed"
        assert r.evidence_count >= 1
        assert "normalize_to_canonical_ms" in r.stage_timings_ms
        assert r.total_ms >= 0.0
