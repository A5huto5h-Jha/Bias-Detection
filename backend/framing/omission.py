import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from backend.retrieval.semantic import cosine_similarity, embed_text
from backend.verification.nli import score_claim_passage_nli

# Optional LLM helper restricted strictly to phrasing & relevance judgment
OmissionPhrasingLlmFn = Callable[[str, list[str]], Awaitable[dict | str]]


@dataclass
class ReferenceClaimCandidate:
    claim_text: str
    publisher_name: str
    source_url: str
    passage_id: str
    passage_text: str
    entities: list[str]


@dataclass
class DetectedOmission:
    label: str  # Always "potentially relevant missing information"
    canonical_claim: str
    phrased_summary: str
    independent_source_count: int
    entity_centrality_score: float
    ranking_score: float
    supporting_evidence: list[dict[str, str]]  # [{"publisher": ..., "source_url": ..., "passage_id": ..., "excerpt": ...}]


def _is_claim_present_in_submitted_article(
    claim_text: str,
    submitted_sentences: list[str],
    submitted_vecs: list[list[float]],
    *,
    embed_threshold: float = 0.55,
    nli_entailment_threshold: float = 0.50,
    use_transformer: bool = True,
    use_cross_encoder: bool = True,
) -> bool:
    """
    Embedding + NLI check:
    True return karta hai agar submitted article mein yeh claim pehle se covered hai;
    False return karta hai agar submitted article ne is claim ko omit kiya hai.
    """
    if not submitted_sentences:
        return False

    c_vec = embed_text(claim_text, use_transformer=use_transformer)
    c_tokens = set(re.findall(r"[a-z0-9]+", claim_text.lower()))

    for sent, s_vec in zip(submitted_sentences, submitted_vecs):
        sim = cosine_similarity(c_vec, s_vec)
        s_tokens = set(re.findall(r"[a-z0-9]+", sent.lower()))
        jaccard = (len(c_tokens & s_tokens) / len(c_tokens | s_tokens)) if (c_tokens | s_tokens) else 0.0

        # Fast-path lexical/embedding check before NLI
        if sim >= embed_threshold or jaccard >= 0.45:
            nli = score_claim_passage_nli(claim_text, sent, use_cross_encoder=use_cross_encoder)
            if nli.entailment >= nli_entailment_threshold and nli.contradiction < 0.35:
                return True

    return False


async def detect_omissions(
    submitted_article_text: str,
    reference_candidates: list[ReferenceClaimCandidate],
    *,
    min_independent_sources: int = 2,
    cluster_similarity_threshold: float = 0.45,
    llm_phraser: OmissionPhrasingLlmFn | None = None,
    use_transformer: bool = True,
    use_cross_encoder: bool = True,
) -> list[DetectedOmission]:
    """
    Day 7 Hour 4 Omission Detection:
    1. Reference claims ko semantic/lexical similarity se cluster karta hai taaki pata chale ki
       kaun sa claim kitne independent publishers (`>= min_independent_sources`) ne report kiya hai.
    2. Submitted article ke sentences ke saath **Embedding + NLI check** karke dekhta hai ki kaun se
       consensus claims submitted article mein absent (omitted) hain.
    3. Omitted claims ko **Prevalence** (independent source count) + **Entity Centrality** se rank karta hai.
    4. LLM ko sirf phrasing aur relevance judgment ke liye allow karta hai (koi naya fact nahi jod sakta).
    5. Output ko `"potentially relevant missing information"` label + evidence citations ke saath return karta hai.
    """
    if not reference_candidates:
        return []

    # 1. Compute entity frequency across all reference candidates (entity centrality)
    entity_freq: dict[str, int] = {}
    for cand in reference_candidates:
        for ent in cand.entities:
            k = ent.strip().lower()
            if k:
                entity_freq[k] = entity_freq.get(k, 0) + 1
    max_ent_freq = max(entity_freq.values()) if entity_freq else 1

    # 2. Cluster equivalent reference claims across independent publishers
    clusters: list[dict] = []
    for cand in reference_candidates:
        c_vec = embed_text(cand.claim_text, use_transformer=use_transformer)
        c_tokens = set(re.findall(r"[a-z0-9]+", cand.claim_text.lower()))
        matched_cluster = None

        for cl in clusters:
            sim = cosine_similarity(c_vec, cl["vec"])
            cl_tokens = cl["tokens"]
            jaccard = (len(c_tokens & cl_tokens) / len(c_tokens | cl_tokens)) if (c_tokens | cl_tokens) else 0.0
            if sim >= cluster_similarity_threshold or jaccard >= 0.45:
                matched_cluster = cl
                break

        if matched_cluster is None:
            clusters.append(
                {
                    "canonical": cand.claim_text,
                    "vec": c_vec,
                    "tokens": c_tokens,
                    "items": [cand],
                    "publishers": {cand.publisher_name},
                }
            )
        else:
            matched_cluster["items"].append(cand)
            matched_cluster["publishers"].add(cand.publisher_name)

    # 3. Prepare submitted article sentences + embeddings
    submitted_sentences = [
        s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", submitted_article_text or "") if len(s.strip()) >= 10
    ]
    submitted_vecs = [embed_text(s, use_transformer=use_transformer) for s in submitted_sentences]

    omissions: list[DetectedOmission] = []
    for cl in clusters:
        indep_count = len(cl["publishers"])
        if indep_count < min_independent_sources:
            continue

        # Check if this consensus claim is already present in submitted article
        if _is_claim_present_in_submitted_article(
            cl["canonical"],
            submitted_sentences,
            submitted_vecs,
            use_transformer=use_transformer,
            use_cross_encoder=use_cross_encoder,
        ):
            continue

        # Compute entity centrality for this cluster
        cluster_ents = {e.strip().lower() for item in cl["items"] for e in item.entities if e.strip()}
        if cluster_ents:
            centrality = sum(entity_freq.get(e, 0) / max_ent_freq for e in cluster_ents) / len(cluster_ents)
        else:
            centrality = 0.25

        # Deduplicate evidence citations per publisher
        seen_pubs: set[str] = set()
        evidence_list: list[dict[str, str]] = []
        for item in cl["items"]:
            if item.publisher_name in seen_pubs:
                continue
            seen_pubs.add(item.publisher_name)
            evidence_list.append(
                {
                    "publisher": item.publisher_name,
                    "source_url": item.source_url,
                    "passage_id": item.passage_id,
                    "excerpt": item.passage_text[:240],
                }
            )

        # Optional LLM phrasing & relevance filter (strictly prohibited from adding new claims)
        phrased = cl["canonical"]
        is_relevant = True
        if llm_phraser is not None:
            try:
                raw_resp = await llm_phraser(cl["canonical"], [e["excerpt"] for e in evidence_list])
                if isinstance(raw_resp, dict):
                    is_relevant = bool(raw_resp.get("is_relevant", True))
                    cand_phrase = str(raw_resp.get("phrased_summary") or "").strip()
                    if cand_phrase:
                        phrased = cand_phrase
            except Exception:
                pass

        if not is_relevant:
            continue

        ranking_score = round((indep_count * 1.0) + (centrality * 0.5), 4)
        omissions.append(
            DetectedOmission(
                label="potentially relevant missing information",
                canonical_claim=cl["canonical"],
                phrased_summary=phrased,
                independent_source_count=indep_count,
                entity_centrality_score=round(centrality, 4),
                ranking_score=ranking_score,
                supporting_evidence=evidence_list,
            )
        )

    omissions.sort(key=lambda o: (-o.ranking_score, -o.independent_source_count, o.canonical_claim))
    return omissions