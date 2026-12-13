import random
from dataclasses import dataclass, field

from backend.profiling.aggregator import PublisherTopicIndicatorRow

# Guardrail: Never assign reductive one-word political labels across topics
FORBIDDEN_GLOBAL_POLITICAL_LABELS = {"left", "right", "far-left", "far-right", "liberal", "conservative", "centrist"}


@dataclass
class BootstrapDiffEstimate:
    metric: str
    publisher_a_mean: float
    publisher_b_mean: float
    difference_a_minus_b: float
    ci_low: float
    ci_high: float


@dataclass
class PublisherPairTopicComparison:
    topic: str
    publisher_a: str
    publisher_b: str
    n_a: int
    n_b: int
    min_samples_required: int
    status: str  # "ok" | "insufficient data"
    topic_selection_share_a: float
    topic_selection_share_b: float
    metric_diffs: list[BootstrapDiffEstimate] = field(default_factory=list)


@dataclass
class TopicConditionedSlice:
    topic: str
    sample_count: int
    status: str  # "ok" | "insufficient data"
    indicator_means: dict[str, float]
    delta_vs_publisher_general: dict[str, float]
    descriptive_tendency: str


@dataclass
class TopicConditionedPublisherProfile:
    publisher_id: str
    publisher_name: str
    total_articles: int
    general_baseline_means: dict[str, float]
    topic_slices: dict[str, TopicConditionedSlice]
    contains_global_political_label: bool = False


def _bootstrap_mean_diff(
    samples_a: list[float],
    samples_b: list[float],
    *,
    bootstrap_samples: int = 300,
    seed: int = 42,
) -> tuple[float, float]:
    """90% bootstrap confidence interval for `mean(A) - mean(B)`."""
    rng = random.Random(seed)
    na, nb = len(samples_a), len(samples_b)
    if na == 0 or nb == 0:
        return 0.0, 0.0

    diffs: list[float] = []
    for _ in range(bootstrap_samples):
        boot_a = sum(samples_a[rng.randrange(na)] for _ in range(na)) / na
        boot_b = sum(samples_b[rng.randrange(nb)] for _ in range(nb)) / nb
        diffs.append(boot_a - boot_b)

    diffs.sort()
    low = round(diffs[max(0, int(0.05 * bootstrap_samples))], 4)
    high = round(diffs[min(bootstrap_samples - 1, int(0.95 * bootstrap_samples))], 4)
    return low, high


def compare_publishers_on_topic(
    all_rows: list[PublisherTopicIndicatorRow],
    publisher_a_name: str,
    publisher_b_name: str,
    topic: str,
    *,
    min_samples: int = 5,
    bootstrap_samples: int = 300,
) -> PublisherPairTopicComparison:
    """
    Day 9 Hour 3:
    1. Do publishers ke beech ek topic par historical differences nikalta hai:
       - Topic selection share (is topic ko total coverage ka kitna % mila)
       - Language & framing metrics (`loaded_language_per_100w`, `skeptical_attribution_ratio`, etc.)
    2. Minimum-n rule enforce karta hai: agar kisi bhi publisher ke paas us topic par
       `article_count < min_samples` hai, toh `status="insufficient data"` return karta hai.
    3. Sufficient data hone par har metric ke difference par 90% bootstrap CI compute karta hai.
    """
    clean_topic = topic.strip().lower()

    tot_a = sum(r.article_count for r in all_rows if r.publisher_name == publisher_a_name)
    tot_b = sum(r.article_count for r in all_rows if r.publisher_name == publisher_b_name)

    row_a = next((r for r in all_rows if r.publisher_name == publisher_a_name and r.topic == clean_topic), None)
    row_b = next((r for r in all_rows if r.publisher_name == publisher_b_name and r.topic == clean_topic), None)

    na = row_a.article_count if row_a else 0
    nb = row_b.article_count if row_b else 0

    share_a = round(na / tot_a, 4) if tot_a > 0 else 0.0
    share_b = round(nb / tot_b, 4) if tot_b > 0 else 0.0

    # Minimum-n rule check
    if row_a is None or row_b is None or na < min_samples or nb < min_samples:
        return PublisherPairTopicComparison(
            topic=clean_topic,
            publisher_a=publisher_a_name,
            publisher_b=publisher_b_name,
            n_a=na,
            n_b=nb,
            min_samples_required=min_samples,
            status="insufficient data",
            topic_selection_share_a=share_a,
            topic_selection_share_b=share_b,
            metric_diffs=[],
        )

    metrics = [
        "loaded_language_per_100w",
        "skeptical_attribution_ratio",
        "certainty_to_hedging_ratio",
        "quoted_source_balance",
    ]
    diffs: list[BootstrapDiffEstimate] = []
    for m in metrics:
        mean_a = row_a.indicator_means.get(m, 0.0)
        mean_b = row_b.indicator_means.get(m, 0.0)
        ci_low, ci_high = _bootstrap_mean_diff(
            row_a.per_article_samples.get(m, []),
            row_b.per_article_samples.get(m, []),
            bootstrap_samples=bootstrap_samples,
        )
        diffs.append(
            BootstrapDiffEstimate(
                metric=m,
                publisher_a_mean=mean_a,
                publisher_b_mean=mean_b,
                difference_a_minus_b=round(mean_a - mean_b, 4),
                ci_low=ci_low,
                ci_high=ci_high,
            )
        )

    return PublisherPairTopicComparison(
        topic=clean_topic,
        publisher_a=publisher_a_name,
        publisher_b=publisher_b_name,
        n_a=na,
        n_b=nb,
        min_samples_required=min_samples,
        status="ok",
        topic_selection_share_a=share_a,
        topic_selection_share_b=share_b,
        metric_diffs=diffs,
    )


def build_topic_conditioned_publisher_profile(
    publisher_rows: list[PublisherTopicIndicatorRow],
    *,
    min_samples: int = 5,
) -> TopicConditionedPublisherProfile:
    """
    Day 9 Hour 4 (Topic-Conditioned Comparison):
    - Publisher ki general cross-topic baseline tendency ko har topic ki specific tendency se
      alag report karta hai (e.g., koi outlet 'economy' par neutral wire-style ho sakta hai,
      par 'climate' par high-loaded/skeptical framing dikha sakta hai).
    - Kabhi bhi poore publisher par ek single global political label ('Left'/'Right') nahi lagata.
    """
    if not publisher_rows:
        raise ValueError("publisher_rows cannot be empty")

    pub_id = publisher_rows[0].publisher_id
    pub_name = publisher_rows[0].publisher_name
    metrics = [
        "loaded_language_per_100w",
        "skeptical_attribution_ratio",
        "certainty_to_hedging_ratio",
        "quoted_source_balance",
    ]

    total_articles = sum(r.article_count for r in publisher_rows) or 1
    general_means: dict[str, float] = {}
    for m in metrics:
        weighted_sum = sum(r.indicator_means.get(m, 0.0) * r.article_count for r in publisher_rows)
        general_means[m] = round(weighted_sum / total_articles, 4)

    slices: dict[str, TopicConditionedSlice] = {}
    for r in publisher_rows:
        if r.article_count < min_samples:
            slices[r.topic] = TopicConditionedSlice(
                topic=r.topic,
                sample_count=r.article_count,
                status="insufficient data",
                indicator_means=r.indicator_means,
                delta_vs_publisher_general={},
                descriptive_tendency="insufficient data for topic-conditioned baseline",
            )
            continue

        deltas = {
            m: round(r.indicator_means.get(m, 0.0) - general_means[m], 4)
            for m in metrics
        }

        # Empirical, non-ideological description of how this topic differs from the publisher's own baseline
        notes: list[str] = []
        if deltas["loaded_language_per_100w"] > 1.0:
            notes.append("higher emotional/loaded language than outlet baseline")
        elif deltas["loaded_language_per_100w"] < -1.0:
            notes.append("more restrained language than outlet baseline")

        if deltas["skeptical_attribution_ratio"] > 0.15:
            notes.append("more skeptical attribution verbs on this topic")

        if deltas["quoted_source_balance"] < -0.15:
            notes.append("narrower speaker diversity on this topic")
        elif deltas["quoted_source_balance"] > 0.15:
            notes.append("broader multi-speaker balance on this topic")

        tendency_text = "; ".join(notes) if notes else "consistent with outlet cross-topic baseline"

        slices[r.topic] = TopicConditionedSlice(
            topic=r.topic,
            sample_count=r.article_count,
            status="ok",
            indicator_means=r.indicator_means,
            delta_vs_publisher_general=deltas,
            descriptive_tendency=tendency_text,
        )

    return TopicConditionedPublisherProfile(
        publisher_id=pub_id,
        publisher_name=pub_name,
        total_articles=sum(r.article_count for r in publisher_rows),
        general_baseline_means=general_means,
        topic_slices=slices,
        contains_global_political_label=False,
    )