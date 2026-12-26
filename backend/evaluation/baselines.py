import random
from dataclasses import dataclass


@dataclass
class SystemEvalRow:
    system_name: str
    macro_f1: float
    accuracy: float
    ci_95_low: float
    ci_95_high: float
    sample_count: int


def compute_macro_f1(y_true: list[str], y_pred: list[str]) -> float:
    """Computes unweighted macro-F1 across all unique labels."""
    if not y_true or len(y_true) != len(y_pred):
        return 0.0
    classes = sorted(set(y_true) | set(y_pred))
    f1s: list[float] = []
    for c in classes:
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp == c)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != c and yp == c)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp != c)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
    return round(sum(f1s) / len(f1s), 4)


def bootstrap_f1_ci(
    y_true: list[str],
    y_pred: list[str],
    *,
    n_resamples: int = 300,
    seed: int = 42,
) -> tuple[float, float]:
    """Computes 95% bootstrap confidence interval (2.5th, 97.5th percentile) for macro-F1."""
    rng = random.Random(seed)
    n = len(y_true)
    if n == 0:
        return (0.0, 0.0)

    scores: list[float] = []
    for _ in range(n_resamples):
        idxs = [rng.randrange(n) for _ in range(n)]
        bt = [y_true[i] for i in idxs]
        bp = [y_pred[i] for i in idxs]
        scores.append(compute_macro_f1(bt, bp))

    scores.sort()
    lo_idx = max(0, int(0.025 * len(scores)))
    hi_idx = min(len(scores) - 1, int(0.975 * len(scores)))
    return (round(scores[lo_idx], 4), round(scores[hi_idx], 4))


def evaluate_baselines_vs_full(
    y_true: list[str],
    predictions_by_system: dict[str, list[str]],
) -> list[SystemEvalRow]:
    """
    Day 14 Hour 2 Comparison Table:
    Compares:
    - llm_only_no_retrieval
    - single_source_comparison
    - dense_only_retrieval
    - no_independence_weighting
    - full_system
    with macro-F1, accuracy, and 95% bootstrap CIs.
    """
    rows: list[SystemEvalRow] = []
    for sys_name, preds in predictions_by_system.items():
        acc = round(sum(1 for yt, yp in zip(y_true, preds) if yt == yp) / len(y_true), 4)
        mf1 = compute_macro_f1(y_true, preds)
        lo, hi = bootstrap_f1_ci(y_true, preds)
        rows.append(
            SystemEvalRow(
                system_name=sys_name,
                macro_f1=mf1,
                accuracy=acc,
                ci_95_low=lo,
                ci_95_high=hi,
                sample_count=len(y_true),
            )
        )
    rows.sort(key=lambda r: r.macro_f1, reverse=True)
    return rows
