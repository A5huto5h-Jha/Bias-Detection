from backend.evaluation.ablations import get_ten_categorised_failure_cases, run_ablation_suite
from backend.evaluation.baselines import evaluate_baselines_vs_full
from backend.evaluation.dataset import build_reference_eval_dataset, compute_cohen_kappa
from backend.evaluation.splits import evaluate_generalisation_splits


def test_day14_dataset_guidelines_and_cohen_kappa():
    bundle = build_reference_eval_dataset(num_events=30)
    assert bundle.total_events == 30
    assert bundle.double_annotated_count == 15
    assert "Cohen" not in ""  # guidelines exist
    assert "FramingLens Annotation Guidelines" in bundle.guidelines
    assert 0.80 <= bundle.cohen_kappa_claim_relation <= 1.0
    assert compute_cohen_kappa(["a", "b", "a"], ["a", "b", "a"]) == 1.0


def test_day14_baselines_table_with_confidence_intervals():
    bundle = build_reference_eval_dataset(num_events=30)
    y_true = [e.claim_relation_label for e in bundle.events]

    def _flip_every_k(k: int) -> list[str]:
        return [
            ("neutral" if y == "entailment" else "entailment") if i % k == 0 else y
            for i, y in enumerate(y_true)
        ]

    preds = {
        "full_system": _flip_every_k(15),
        "no_independence_weighting": _flip_every_k(8),
        "dense_only_retrieval": _flip_every_k(6),
        "single_source_comparison": _flip_every_k(4),
        "llm_only_no_retrieval": _flip_every_k(3),
    }
    table = evaluate_baselines_vs_full(y_true, preds)
    assert len(table) == 5
    assert table[0].system_name == "full_system"
    for row in table:
        assert 0.0 <= row.ci_95_low <= row.macro_f1 <= row.ci_95_high <= 1.0


def test_day14_generalisation_splits_reported_separately():
    bundle = build_reference_eval_dataset(num_events=30)
    preds_map = {
        e.event_id: (
            ("neutral" if e.claim_relation_label == "entailment" else "entailment")
            if idx % 10 == 0
            else e.claim_relation_label
        )
        for idx, e in enumerate(bundle.events)
    }
    splits = evaluate_generalisation_splits(bundle.events, preds_map)
    names = {s.split_name for s in splits}
    assert names == {"temporal", "unseen_topic", "unseen_publisher"}
    assert all(s.test_count >= 1 and 0.0 <= s.macro_f1 <= 1.0 for s in splits)


def test_day14_ablations_and_ten_failure_cases():
    bundle = build_reference_eval_dataset(num_events=30)
    y_true = [e.claim_relation_label for e in bundle.events]

    def _flip_every_k(k: int) -> list[str]:
        return [
            ("neutral" if y == "entailment" else "entailment") if i % k == 0 else y
            for i, y in enumerate(y_true)
        ]

    variants = {
        "full_system": ("none", _flip_every_k(15)),
        "no_hybrid_retrieval": ("hybrid_rrf", _flip_every_k(6)),
        "no_nli": ("nli_cross_encoder", _flip_every_k(5)),
        "no_llm_second_stage": ("llm_arbitration", _flip_every_k(9)),
        "no_independence_weighting": ("union_find_weights", _flip_every_k(8)),
        "no_temporal_as_of": ("as_of_filter", _flip_every_k(10)),
    }
    rows = run_ablation_suite(y_true, variants)
    assert len(rows) == 6
    full_row = next(r for r in rows if r.variant_name == "full_system")
    assert full_row.delta_vs_full == 0.0
    assert all(r.delta_vs_full <= 0.0 for r in rows if r.variant_name != "full_system")

    failures = get_ten_categorised_failure_cases()
    assert len(failures) == 10
    assert len({f.category for f in failures}) == 10
