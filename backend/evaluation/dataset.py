from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone

ANNOTATION_GUIDELINES = """
FramingLens Annotation Guidelines (v1.0)
1. Claim relation: 'entailment' (supports), 'neutral' (unrelated/adds context), 'contradiction' (conflicts).
2. Omission: True if a key factual actor, number, or counter-perspective present in majority coverage is missing.
3. Framing divergence: 'low', 'moderate', or 'high' based on loaded language, attribution skepticism, and emphasis.
4. Source independence: 'independent' if original reporting; 'dependent' if wire copy/syndication/rewrite.
""".strip()


@dataclass
class EvaluationEventRecord:
    event_id: str
    topic: str
    publisher: str
    published_at: str
    claim_relation_label: str  # "entailment" | "neutral" | "contradiction"
    omission_label: bool
    framing_divergence_label: str  # "low" | "moderate" | "high"
    source_independence_label: str  # "independent" | "dependent"
    article_count: int = 3
    annotator_1: str | None = None
    annotator_2: str | None = None


@dataclass
class EvaluationDatasetBundle:
    guidelines: str
    events: list[EvaluationEventRecord]
    cohen_kappa_claim_relation: float
    total_events: int
    double_annotated_count: int


def compute_cohen_kappa(labels_a: list[str], labels_b: list[str]) -> float:
    """
    Day 14 Hour 1 Inter-Annotator Agreement (Cohen's Kappa):
    kappa = (P_o - P_e) / (1 - P_e)
    - P_o: Observed agreement (kitni baar dono annotators ne exact same label diya)
    - P_e: Expected agreement by chance (label marginals ka product sum)
    """
    if len(labels_a) != len(labels_b) or not labels_a:
        raise ValueError("Annotator label lists must be non-empty and equal length.")

    n = len(labels_a)
    observed = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n

    classes = sorted(set(labels_a) | set(labels_b))
    expected = 0.0
    for c in classes:
        p_a = sum(1 for a in labels_a if a == c) / n
        p_b = sum(1 for b in labels_b if b == c) / n
        expected += p_a * p_b

    if abs(1.0 - expected) < 1e-12:
        return 1.0 if observed == 1.0 else 0.0

    return round((observed - expected) / (1.0 - expected), 4)


def build_reference_eval_dataset(num_events: int = 30) -> EvaluationDatasetBundle:
    """
    Generates a deterministic 30-event (or 30-50) human-labelled evaluation dataset schema
    with multiple articles per event, across multiple topics, publishers, and dates.
    Includes a double-annotated subset to compute Cohen's Kappa.
    """
    topics = ["economy", "climate", "healthcare", "infrastructure", "technology"]
    publishers = ["Metro Wire", "Civic Ledger", "National Herald", "Policy Daily", "Deccan Post"]
    relations = ["entailment", "neutral", "contradiction"]
    divs = ["low", "moderate", "high"]
    base_dt = datetime(2026, 10, 1, 9, 0, tzinfo=timezone.utc)

    events: list[EvaluationEventRecord] = []
    ann1_labels: list[str] = []
    ann2_labels: list[str] = []

    for i in range(num_events):
        rel = relations[i % 3]
        # Double-annotate first 15 events (with 1 intentional disagreement to simulate realistic kappa ~0.90)
        a1 = rel if i < 15 else None
        a2 = (("neutral" if rel == "entailment" else "entailment") if i == 4 else rel) if i < 15 else None
        if a1 is not None and a2 is not None:
            ann1_labels.append(a1)
            ann2_labels.append(a2)

        events.append(
            EvaluationEventRecord(
                event_id=f"ev-{i + 1:03d}",
                topic=topics[i % len(topics)],
                publisher=publishers[i % len(publishers)],
                published_at=(base_dt + timedelta(days=i * 2)).isoformat(),
                claim_relation_label=rel,
                omission_label=(i % 4 == 0),
                framing_divergence_label=divs[i % 3],
                source_independence_label="dependent" if (i % 5 == 0) else "independent",
                article_count=3 + (i % 3),
                annotator_1=a1,
                annotator_2=a2,
            )
        )

    kappa = compute_cohen_kappa(ann1_labels, ann2_labels)
    return EvaluationDatasetBundle(
        guidelines=ANNOTATION_GUIDELINES,
        events=events,
        cohen_kappa_claim_relation=kappa,
        total_events=len(events),
        double_annotated_count=len(ann1_labels),
    )
