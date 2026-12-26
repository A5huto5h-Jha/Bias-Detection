from dataclasses import dataclass

from backend.evaluation.baselines import compute_macro_f1
from backend.evaluation.dataset import EvaluationEventRecord


@dataclass
class SplitEvaluationResult:
    split_name: str  # "temporal" | "unseen_topic" | "unseen_publisher"
    train_count: int
    test_count: int
    macro_f1: float
    held_out_key: str


def evaluate_generalisation_splits(
    events: list[EvaluationEventRecord],
    preds_by_event_id: dict[str, str],
    *,
    unseen_topic: str = "technology",
    unseen_publisher: str = "Deccan Post",
) -> list[SplitEvaluationResult]:
    """
    Day 14 Hour 3 Generalisation Splits:
    1. Temporal split: oldest 70% events train, newest 30% events test.
    2. Unseen-topic split: holds out `unseen_topic`.
    3. Unseen-publisher split: holds out `unseen_publisher`.
    """
    ordered = sorted(events, key=lambda e: e.published_at)
    cut = max(1, int(0.7 * len(ordered)))
    temp_train, temp_test = ordered[:cut], ordered[cut:]

    topic_train = [e for e in events if e.topic != unseen_topic]
    topic_test = [e for e in events if e.topic == unseen_topic]

    pub_train = [e for e in events if e.publisher != unseen_publisher]
    pub_test = [e for e in events if e.publisher == unseen_publisher]

    def _score(subset: list[EvaluationEventRecord]) -> float:
        yt = [e.claim_relation_label for e in subset]
        yp = [preds_by_event_id[e.event_id] for e in subset]
        return compute_macro_f1(yt, yp)

    return [
        SplitEvaluationResult(
            split_name="temporal",
            train_count=len(temp_train),
            test_count=len(temp_test),
            macro_f1=_score(temp_test),
            held_out_key=f"after_{temp_train[-1].published_at[:10]}",
        ),
        SplitEvaluationResult(
            split_name="unseen_topic",
            train_count=len(topic_train),
            test_count=len(topic_test),
            macro_f1=_score(topic_test),
            held_out_key=unseen_topic,
        ),
        SplitEvaluationResult(
            split_name="unseen_publisher",
            train_count=len(pub_train),
            test_count=len(pub_test),
            macro_f1=_score(pub_test),
            held_out_key=unseen_publisher,
        ),
    ]
