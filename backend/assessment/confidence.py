import random
from dataclasses import dataclass

from backend.assessment.aggregation import IndependenceAggregationResult


@dataclass
class DimensionConfidenceEstimate:
    dimension: str
    point_estimate: float
    ci_low: float
    ci_high: float
    evidence_count: int


@dataclass
class CalibratedAssessmentConfidence:
    overall_confidence: float
    abstained: bool
    abstention_reason: str | None
    component_factors: dict[str, float]
    dimension_intervals: dict[str, DimensionConfidenceEstimate]


def compute_calibrated_confidence_and_intervals(
    agg: IndependenceAggregationResult,
    *,
    abstention_threshold: float = 0.50,
    min_independent_voices: int = 2,
    bootstrap_samples: int = 300,
    seed: int = 42,
) -> CalibratedAssessmentConfidence:
    """
    Day 8 Hour 3:
    - LLM kabhi confidence supply nahi karta; confidence strictly 6 algorithmic signals se banta hai:
      1. Evidence quantity (`raw_source_count` saturation)
      2. Source independence (`effective_independent_sources` saturation)
      3. Retrieval relevance (`avg_relevance`)
      4. NLI probability margin (`avg_nli_margin`)
      5. Cross-source agreement (`agreement_ratio`)
      6. Extraction quality (`avg_extraction_confidence`)
    - Independent voice clusters par non-parametric bootstrap chala kar 90% confidence intervals
      `[ci_low, ci_high]` nikalta hai.
    - Agar confidence `< abstention_threshold` ho ya independent voices `< 2` hon, toh system
      abstain (`abstained=True`) karta hai aur clear explanation deta hai.
    """
    voices = agg.collapsed_voices
    n_indep = len(voices)

    if n_indep == 0:
        empty_intervals = {
            dk: DimensionConfidenceEstimate(dk, 0.0, 0.0, 1.0, 0)
            for dk in agg.aggregated_dimensions
        }
        return CalibratedAssessmentConfidence(
            overall_confidence=0.0,
            abstained=True,
            abstention_reason="Abstained: zero independent corroborating sources were retrieved for this claim.",
            component_factors={
                "quantity_score": 0.0,
                "independence_score": 0.0,
                "relevance_score": 0.0,
                "nli_margin_score": 0.0,
                "agreement_score": 0.0,
                "extraction_quality_score": 0.0,
            },
            dimension_intervals=empty_intervals,
        )

    # 6 algorithmic confidence factors in [0, 1]
    quantity_score = min(1.0, agg.raw_source_count / 6.0)
    independence_score = min(1.0, n_indep / 4.0)
    relevance_score = sum(v.avg_relevance for v in voices) / n_indep
    nli_margin_score = sum(v.avg_nli_margin for v in voices) / n_indep
    agreement_score = agg.agreement_ratio
    extraction_score = sum(v.avg_extraction_confidence for v in voices) / n_indep

    factors = {
        "quantity_score": round(quantity_score, 4),
        "independence_score": round(independence_score, 4),
        "relevance_score": round(relevance_score, 4),
        "nli_margin_score": round(nli_margin_score, 4),
        "agreement_score": round(agreement_score, 4),
        "extraction_quality_score": round(extraction_score, 4),
    }

    overall_conf = round(
        (0.15 * quantity_score)
        + (0.25 * independence_score)
        + (0.15 * relevance_score)
        + (0.15 * nli_margin_score)
        + (0.15 * agreement_score)
        + (0.15 * extraction_score),
        4,
    )

    # Bootstrap over independent voice clusters for 90% intervals [5th percentile, 95th percentile]
    rng = random.Random(seed)
    dim_intervals: dict[str, DimensionConfidenceEstimate] = {}
    for dk, point_est in agg.aggregated_dimensions.items():
        if n_indep == 1:
            # Single source -> wide uncertainty interval
            low = round(max(0.0, point_est - 0.30), 4)
            high = round(min(1.0, point_est + 0.30), 4)
        else:
            boot_means: list[float] = []
            for _ in range(bootstrap_samples):
                sample = [voices[rng.randrange(n_indep)] for _ in range(n_indep)]
                w_tot = sum(s.role_weight for s in sample) or 1.0
                val = sum(s.weighted_dimension_signals.get(dk, 0.0) * s.role_weight for s in sample) / w_tot
                boot_means.append(val)
            boot_means.sort()
            low_idx = max(0, int(0.05 * bootstrap_samples))
            high_idx = min(bootstrap_samples - 1, int(0.95 * bootstrap_samples))
            low = round(boot_means[low_idx], 4)
            high = round(boot_means[high_idx], 4)

        dim_intervals[dk] = DimensionConfidenceEstimate(
            dimension=dk,
            point_estimate=point_est,
            ci_low=low,
            ci_high=high,
            evidence_count=n_indep,
        )

    # Abstention check
    reasons: list[str] = []
    if n_indep < min_independent_voices:
        reasons.append(
            f"only {n_indep} independent source(s) available (minimum {min_independent_voices} required)"
        )
    if overall_conf < abstention_threshold:
        reasons.append(
            f"calibrated confidence {overall_conf:.2f} is below threshold {abstention_threshold:.2f}"
        )

    abstained = len(reasons) > 0
    abstention_reason = f"Abstained: {'; '.join(reasons)}." if abstained else None

    return CalibratedAssessmentConfidence(
        overall_confidence=overall_conf,
        abstained=abstained,
        abstention_reason=abstention_reason,
        component_factors=factors,
        dimension_intervals=dim_intervals,
    )