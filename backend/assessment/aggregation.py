import uuid
from dataclasses import dataclass

# Documented source role weights (Day 8 Hour 2)
SOURCE_ROLE_WEIGHTS: dict[str, float] = {
    "official_data": 1.25,       # Primary government/court/statistical filings
    "original_reporting": 1.00,  # Independent on-the-ground or investigative reporting
    "wire_agency": 0.85,         # Primary wire dispatch (AP, Reuters, PTI, etc.)
    "commentary": 0.60,          # Op-ed / analysis piece
    "syndicated_copy": 0.25,     # Re-published wire copy (also collapsed into wire cluster)
}


@dataclass
class EvidenceVoiceInput:
    evidence_id: str
    article_id: str
    publisher_id: str
    publisher_name: str
    source_role: str  # official_data | original_reporting | wire_agency | syndicated_copy | commentary
    stance: str       # support | contradiction | insufficient_evidence
    dimension_signals: dict[str, float]  # e.g. {"sensationalism": 0.4, "factual_divergence": 0.0, ...}
    relevance_score: float = 0.80
    nli_margin: float = 0.60
    extraction_confidence: float = 0.85


@dataclass
class CollapsedVoiceCluster:
    cluster_id: str
    representative_publisher: str
    member_article_ids: list[str]
    member_count: int
    role_weight: float
    stance: str
    weighted_dimension_signals: dict[str, float]
    avg_relevance: float
    avg_nli_margin: float
    avg_extraction_confidence: float


@dataclass
class IndependenceAggregationResult:
    raw_source_count: int
    effective_independent_sources: float
    collapsed_voices: list[CollapsedVoiceCluster]
    aggregated_dimensions: dict[str, float]
    support_weight: float
    contradiction_weight: float
    agreement_ratio: float


def aggregate_independent_evidence(
    items: list[EvidenceVoiceInput],
    *,
    dependent_pairs: list[tuple[str, str]] | None = None,
) -> IndependenceAggregationResult:
    """
    Day 8 Hour 2:
    1. `dependent_pairs` (`(article_id_a, article_id_b)` jo Day 4 ke `duplicate` ya `syndicated`
       relationships se aate hain) par Connected Components banata hai.
    2. Agar 8 akhbaron ne ek hi wire story copy ki hai, toh woh saare ek hi voice cluster mein
       collapse ho jaate hain -> `effective_independent_sources == 1.0` (8 nahi!).
    3. Har independent voice cluster ko uske highest-authority source role (`SOURCE_ROLE_WEIGHTS`)
       se weight karke 5 bias/divergence dimensions aggregate karta hai.
    """
    if not items:
        return IndependenceAggregationResult(
            raw_source_count=0,
            effective_independent_sources=0.0,
            collapsed_voices=[],
            aggregated_dimensions={
                "sensationalism": 0.0,
                "selectivity": 0.0,
                "attribution": 0.0,
                "framing_divergence": 0.0,
                "factual_divergence": 0.0,
            },
            support_weight=0.0,
            contradiction_weight=0.0,
            agreement_ratio=0.0,
        )

    # Union-Find over article_id to collapse dependent / syndicated / duplicate articles into one voice
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for it in items:
        find(it.article_id)

    for a_id, b_id in dependent_pairs or []:
        if a_id in parent and b_id in parent:
            union(a_id, b_id)

    # Group evidence items by connected component root
    groups: dict[str, list[EvidenceVoiceInput]] = {}
    for it in items:
        root = find(it.article_id)
        groups.setdefault(root, []).append(it)

    collapsed: list[CollapsedVoiceCluster] = []
    dim_keys = ["sensationalism", "selectivity", "attribution", "framing_divergence", "factual_divergence"]

    for idx, (root, members) in enumerate(groups.items(), start=1):
        # Pick highest-authority role inside the cluster (e.g., wire_agency > syndicated_copy)
        best_member = max(
            members,
            key=lambda m: SOURCE_ROLE_WEIGHTS.get(m.source_role, 0.75),
        )
        role_w = SOURCE_ROLE_WEIGHTS.get(best_member.source_role, 0.75)

        # Average signals across copies within this single dependent cluster (so 8 copies = 1 voice)
        avg_dims: dict[str, float] = {}
        for dk in dim_keys:
            vals = [m.dimension_signals.get(dk, 0.0) for m in members]
            avg_dims[dk] = round(sum(vals) / len(vals), 4)

        # Majority stance within cluster
        stance_counts: dict[str, int] = {}
        for m in members:
            stance_counts[m.stance] = stance_counts.get(m.stance, 0) + 1
        cluster_stance = max(stance_counts.items(), key=lambda kv: kv[1])[0]

        collapsed.append(
            CollapsedVoiceCluster(
                cluster_id=f"voice-{idx}",
                representative_publisher=best_member.publisher_name,
                member_article_ids=sorted({m.article_id for m in members}),
                member_count=len(members),
                role_weight=role_w,
                stance=cluster_stance,
                weighted_dimension_signals=avg_dims,
                avg_relevance=round(sum(m.relevance_score for m in members) / len(members), 4),
                avg_nli_margin=round(sum(m.nli_margin for m in members) / len(members), 4),
                avg_extraction_confidence=round(sum(m.extraction_confidence for m in members) / len(members), 4),
            )
        )

    # Effective independent sources = sum of normalized cluster weights (capped at cluster count so 1 cluster of 8 copies = 1.0)
    # Specifically: each collapsed voice contributes 1.0 unit of independence, weighted by role when scoring dimensions
    effective_independent_count = float(len(collapsed))

    total_role_weight = sum(v.role_weight for v in collapsed) or 1.0
    agg_dims: dict[str, float] = {}
    for dk in dim_keys:
        w_sum = sum(v.weighted_dimension_signals.get(dk, 0.0) * v.role_weight for v in collapsed)
        agg_dims[dk] = round(min(1.0, max(0.0, w_sum / total_role_weight)), 4)

    sup_w = round(sum(v.role_weight for v in collapsed if v.stance == "support"), 4)
    con_w = round(sum(v.role_weight for v in collapsed if v.stance == "contradiction"), 4)
    decided_w = sup_w + con_w
    agreement = round(max(sup_w, con_w) / decided_w, 4) if decided_w > 0 else 0.0

    return IndependenceAggregationResult(
        raw_source_count=len(items),
        effective_independent_sources=effective_independent_count,
        collapsed_voices=collapsed,
        aggregated_dimensions=agg_dims,
        support_weight=sup_w,
        contradiction_weight=con_w,
        agreement_ratio=agreement,
    )