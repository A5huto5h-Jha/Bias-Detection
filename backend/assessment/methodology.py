from dataclasses import dataclass


@dataclass(frozen=True)
class DimensionMethodologySpec:
    key: str
    display_name: str
    definition: str
    inputs: list[str]
    score_range: tuple[float, float]
    what_it_does_not_mean: str


DIMENSION_METHODOLOGY: dict[str, DimensionMethodologySpec] = {
    "sensationalism": DimensionMethodologySpec(
        key="sensationalism",
        display_name="Sensationalism",
        definition=(
            "Measures emotional intensity, loaded lexical density, and headline-body exaggeration "
            "relative to neutral wire reporting."
        ),
        inputs=[
            "loaded_language_per_100w",
            "headline_body_mismatch_flag",
            "certainty_to_hedging_ratio",
        ],
        score_range=(0.0, 1.0),
        what_it_does_not_mean=(
            "Does NOT mean the underlying factual claims are false; an accurate report can still use "
            "sensationalist or emotionally charged wording."
        ),
    ),
    "selectivity": DimensionMethodologySpec(
        key="selectivity",
        display_name="Selectivity & Omission",
        definition=(
            "Measures the degree to which multi-source consensus facts and opposing viewpoints are omitted "
            "or concentrated in a single quoted speaker."
        ),
        inputs=[
            "detected_omissions_count",
            "omission_ranking_scores",
            "quoted_source_balance",
        ],
        score_range=(0.0, 1.0),
        what_it_does_not_mean=(
            "Does NOT prove deliberate editorial censorship or malice; space limits, beat focus, or "
            "publication timing can also cause omissions."
        ),
    ),
    "attribution": DimensionMethodologySpec(
        key="attribution",
        display_name="Attribution Framing",
        definition=(
            "Measures how reporting verbs and epistemic qualifiers frame speaker credibility "
            "(distancing/skeptical verbs like 'claimed' vs. factive verbs like 'admitted' vs. neutral 'said')."
        ),
        inputs=[
            "skeptical_attribution_ratio",
            "factive_attribution_share",
            "hedging_density",
        ],
        score_range=(0.0, 1.0),
        what_it_does_not_mean=(
            "Does NOT establish whether the quoted speaker is truthful; cautious attribution may reflect "
            "appropriate journalistic verification standards."
        ),
    ),
    "framing_divergence": DimensionMethodologySpec(
        key="framing_divergence",
        display_name="Framing Divergence",
        definition=(
            "Measures semantic and emphasis distance between the submitted item's headlines/angles and "
            "independent outlets covering the same canonical event."
        ),
        inputs=[
            "cross_publisher_headline_embedding_distance",
            "validated_llm_framing_differences_count",
        ],
        score_range=(0.0, 1.0),
        what_it_does_not_mean=(
            "Does NOT indicate factual error or partisan bias by itself; regional outlets legitimately "
            "emphasize different local impacts of the same event."
        ),
    ),
    "factual_divergence": DimensionMethodologySpec(
        key="factual_divergence",
        display_name="Factual Divergence",
        definition=(
            "Measures the proportion of extracted atomic claims contradicted by independent, primary, "
            "or corroborated reference passages via NLI and passage-grounded verification."
        ),
        inputs=[
            "independent_contradicted_claims_ratio",
            "headline_body_contradiction_flag",
            "corroborated_support_ratio",
        ],
        score_range=(0.0, 1.0),
        what_it_does_not_mean=(
            "Does NOT serve as an omniscient truth oracle; high factual divergence flags contested or "
            "contradicted assertions that require reader inspection of cited primary evidence."
        ),
    ),
}


def render_one_page_methodology_note() -> str:
    """Day 8 Hour 1: Generates the structured one-page methodology note for Person B & audit review."""
    lines = [
        "# FramingLens Assessment Methodology (5-Dimension Evidence-Grounded Model)",
        "",
        "All dimensions are bounded within `[0.0, 1.0]` and computed strictly from cited evidence.",
        "",
    ]
    for spec in DIMENSION_METHODOLOGY.values():
        lines.extend(
            [
                f"## {spec.display_name} (`{spec.key}`)",
                f"- **Definition:** {spec.definition}",
                f"- **Inputs:** {', '.join(f'`{i}`' for i in spec.inputs)}",
                f"- **Range:** `[{spec.score_range[0]:.1f}, {spec.score_range[1]:.1f}]`",
                f"- **What It Does NOT Mean:** {spec.what_it_does_not_mean}",
                "",
            ]
        )
    return "\n".join(lines).strip()