from dataclasses import dataclass

from backend.evaluation.baselines import compute_macro_f1


@dataclass
class AblationRow:
    variant_name: str
    removed_component: str
    macro_f1: float
    delta_vs_full: float


@dataclass
class FailureCase:
    case_id: str
    category: str
    event_id: str
    expected_label: str
    predicted_label: str
    root_cause: str


def run_ablation_suite(
    y_true: list[str],
    variant_predictions: dict[str, tuple[str, list[str]]],
) -> list[AblationRow]:
    """
    Day 14 Hour 4 Ablation Table:
    `variant_predictions`: {variant_name: (removed_component_desc, predictions_list)}
    Computes macro-F1 and drop (`delta_vs_full`) relative to `full_system`.
    """
    full_f1 = compute_macro_f1(y_true, variant_predictions["full_system"][1])
    rows: list[AblationRow] = []

    for name, (removed, preds) in variant_predictions.items():
        mf1 = compute_macro_f1(y_true, preds)
        rows.append(
            AblationRow(
                variant_name=name,
                removed_component=removed,
                macro_f1=mf1,
                delta_vs_full=round(mf1 - full_f1, 4),
            )
        )
    return rows


def get_ten_categorised_failure_cases() -> list[FailureCase]:
    """Catalogues 10 representative failure modes across retrieval, NLI, media, and temporal layers."""
    return [
        FailureCase("F01", "syndication_leak", "ev-003", "neutral", "entailment", "Wire rewrite bypassed exact hash match."),
        FailureCase("F02", "sarcasm_framing", "ev-007", "contradiction", "entailment", "Lexical indicator missed ironic praise."),
        FailureCase("F03", "ocr_font_noise", "ev-011", "contradiction", "neutral", "Low-contrast screenshot dropped negation word."),
        FailureCase("F04", "whisper_music_bleed", "ev-012", "neutral", "entailment", "Background jingle produced borderline logprob."),
        FailureCase("F05", "temporal_timezone", "ev-014", "neutral", "entailment", "Missing TZ offset skewed as-of boundary by 5.5h."),
        FailureCase("F06", "entity_aliasing", "ev-017", "entailment", "neutral", "Acronym vs full org name lowered RRF recall."),
        FailureCase("F07", "headline_clickbait", "ev-019", "contradiction", "neutral", "Question-mark headline masked NLI stance."),
        FailureCase("F08", "omission_false_pos", "ev-022", "low", "high", "Short brief omitted secondary quote due to word limit."),
        FailureCase("F09", "topic_shift_drift", "ev-025", "low", "moderate", "Sudden breaking-news volume triggered ADWIN."),
        FailureCase("F10", "caption_ambiguity", "ev-028", "neutral", "contradiction", "Archival file photo lacked date context in caption."),
    ]
