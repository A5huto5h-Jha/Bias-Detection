import json
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from sqlalchemy.orm import Session

from backend.database.models import Claim, ClaimEvidenceLink, Evidence, SourceRelationship
from backend.verification.nli import NLIProbabilities, score_claim_passage_nli
from backend.verification.retriever import RetrievedPassage, hybrid_retrieve_passages

ALLOWED_VERIFICATION_LABELS = {"support", "contradiction", "insufficient_evidence"}

# LLM second-stage signature: (claim_text, passage_text) -> {"label": ..., "supporting_quote": ...}
LlmSecondStageFn = Callable[[str, str], Awaitable[dict | str]]


@dataclass
class VerificationDecision:
    claim_id: str
    evidence_id: str
    publisher_name: str
    source_url: str
    stance: str  # support | contradiction | insufficient_evidence
    nli_probs: NLIProbabilities
    used_llm_second_stage: bool
    supporting_quote: str | None


def filter_independent_passages(
    db: Session,
    passages: list[RetrievedPassage],
    *,
    origin_article_id: uuid.UUID | None = None,
) -> list[RetrievedPassage]:
    """
    Day 6 Hour 4: Sirf independent sources ke passages rakhta hai â€”
    origin article khud ya `duplicate` / `syndicated` copies ko exclude karta hai
    taaki echo-chamber self-confirmation na ho.
    """
    if not passages:
        return []

    dependent_article_ids: set[uuid.UUID] = set()
    if origin_article_id is not None:
        dependent_article_ids.add(origin_article_id)
        rels = (
            db.query(SourceRelationship)
            .filter(
                SourceRelationship.relationship_type.in_(["duplicate", "syndicated"]),
                (SourceRelationship.source_article_id == origin_article_id)
                | (SourceRelationship.target_article_id == origin_article_id),
            )
            .all()
        )
        for r in rels:
            dependent_article_ids.add(r.source_article_id)
            dependent_article_ids.add(r.target_article_id)

    seen_publishers: set[uuid.UUID] = set()
    independent: list[RetrievedPassage] = []
    for p in passages:
        if p.article_id in dependent_article_ids:
            continue
        if p.publisher_id is not None and p.publisher_id in seen_publishers:
            continue
        if p.publisher_id is not None:
            seen_publishers.add(p.publisher_id)
        independent.append(p)

    return independent


async def verify_claim_against_passage(
    claim_text: str,
    passage_text: str,
    *,
    ambiguity_margin: float = 0.22,
    llm_arbiter: LlmSecondStageFn | None = None,
    use_cross_encoder: bool = True,
) -> tuple[str, NLIProbabilities, bool, str | None]:
    """
    1. Pehle NLI cross-encoder se `(entailment, contradiction, neutral)` nikalta hai
    2. Agar top-2 probabilities close hon (`nli.margin < ambiguity_margin`) aur `llm_arbiter` diya ho,
       toh pair ko LLM second stage par bhejta hai jo sirf usi passage se `label` aur exact
       `supporting_quote` return kar sakta hai (anti-hallucination quote substring check ke saath).
    """
    nli = score_claim_passage_nli(claim_text, passage_text, use_cross_encoder=use_cross_encoder)
    final_label = nli.predicted_label
    used_llm = False
    quote: str | None = None

    if nli.margin < ambiguity_margin and llm_arbiter is not None:
        try:
            raw = await llm_arbiter(claim_text, passage_text)
            parsed = json.loads(raw) if isinstance(raw, str) else raw
            if isinstance(parsed, dict):
                cand_label = str(parsed.get("label") or "").strip().lower()
                cand_quote = str(parsed.get("supporting_quote") or "").strip()
                # Restrict LLM strictly to valid labels and verbatim quotes present inside the passage
                if cand_label in ALLOWED_VERIFICATION_LABELS:
                    if cand_label == "insufficient_evidence" or (cand_quote and cand_quote in passage_text):
                        final_label = cand_label
                        quote = cand_quote if cand_quote in passage_text else None
                        used_llm = True
        except Exception:
            # Keep NLI label cleanly if LLM second stage errors
            pass

    return final_label, nli, used_llm, quote


async def verify_and_link_claim(
    db: Session,
    claim: Claim,
    *,
    candidate_article_ids: list[uuid.UUID] | None = None,
    top_k: int = 5,
    ambiguity_margin: float = 0.22,
    llm_arbiter: LlmSecondStageFn | None = None,
    use_transformer: bool = True,
    use_cross_encoder: bool = True,
) -> list[VerificationDecision]:
    """
    End-to-end Day 6 verification pipeline for a Claim:
    1. Hybrid RRF retrieval se top passages nikalta hai
    2. Dependent/duplicate/syndicated articles filter karke sirf independent sources rakhta hai
    3. Har independent passage par NLI + optional LLM second stage chala kar
       `claim_evidence_links` table mein stance aur probabilities save karta hai.
    """
    origin_ev = db.get(Evidence, claim.evidence_id) if claim.evidence_id else None; origin_article_id = origin_ev.article_id if origin_ev else None
    retrieved = hybrid_retrieve_passages(
        db,
        claim.claim_text,
        article_ids=candidate_article_ids,
        top_k=top_k * 2,
        use_transformer=use_transformer,
    )
    independent_passages = filter_independent_passages(
        db, retrieved, origin_article_id=origin_article_id
    )[:top_k]

    decisions: list[VerificationDecision] = []
    for passage in independent_passages:
        stance, nli, used_llm, quote = await verify_claim_against_passage(
            claim.claim_text,
            passage.text,
            ambiguity_margin=ambiguity_margin,
            llm_arbiter=llm_arbiter,
            use_cross_encoder=use_cross_encoder,
        )

        existing = (
            db.query(ClaimEvidenceLink)
            .filter(
                ClaimEvidenceLink.claim_id == claim.id,
                ClaimEvidenceLink.evidence_id == passage.evidence_id,
            )
            .first()
        )
        if existing is None:
            db.add(
                ClaimEvidenceLink(
                    claim_id=claim.id,
                    evidence_id=passage.evidence_id,
                    stance=stance,
                    entailment_prob=nli.entailment,
                    contradiction_prob=nli.contradiction,
                    neutral_prob=nli.neutral,
                    used_llm_second_stage=used_llm,
                )
            )
        else:
            existing.stance = stance
            existing.entailment_prob = nli.entailment
            existing.contradiction_prob = nli.contradiction
            existing.neutral_prob = nli.neutral
            existing.used_llm_second_stage = used_llm

        decisions.append(
            VerificationDecision(
                claim_id=str(claim.id),
                evidence_id=str(passage.evidence_id),
                publisher_name=passage.publisher_name,
                source_url=passage.source_url,
                stance=stance,
                nli_probs=nli,
                used_llm_second_stage=used_llm,
                supporting_quote=quote,
            )
        )

    db.commit()
    return decisions


def compute_macro_f1(y_true: list[str], y_pred: list[str]) -> float:
    """3-class (`support`, `contradiction`, `insufficient_evidence`) macro-averaged F1 score."""
    labels = sorted(ALLOWED_VERIFICATION_LABELS)
    f1_scores: list[float] = []
    for lbl in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p == lbl)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lbl and p == lbl)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p != lbl)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1_scores.append(f1)
    return round(sum(f1_scores) / len(f1_scores), 4)


async def evaluate_nli_vs_llm_macro_f1(
    labelled_pairs: list[tuple[str, str, str]],
    *,
    llm_arbiter: LlmSecondStageFn | None = None,
    ambiguity_margin: float = 0.22,
    use_cross_encoder: bool = True,
) -> dict[str, float]:
    """
    Day 6 Hour 4 Evaluation Helper:
    30 hand-labelled `(claim, passage, gold_label)` pairs par
    `nli_only_macro_f1` aur `nli_plus_llm_macro_f1` dono compute karta hai.
    """
    y_true = [gold for _, _, gold in labelled_pairs]
    nli_only_preds: list[str] = []
    nli_plus_llm_preds: list[str] = []

    for claim_txt, passage_txt, _ in labelled_pairs:
        nli_only = score_claim_passage_nli(claim_txt, passage_txt, use_cross_encoder=use_cross_encoder)
        nli_only_preds.append(nli_only.predicted_label)

        fused_label, _, _, _ = await verify_claim_against_passage(
            claim_txt,
            passage_txt,
            ambiguity_margin=ambiguity_margin,
            llm_arbiter=llm_arbiter,
            use_cross_encoder=use_cross_encoder,
        )
        nli_plus_llm_preds.append(fused_label)

    return {
        "pair_count": float(len(labelled_pairs)),
        "nli_only_macro_f1": compute_macro_f1(y_true, nli_only_preds),
        "nli_plus_llm_macro_f1": compute_macro_f1(y_true, nli_plus_llm_preds),
    }
