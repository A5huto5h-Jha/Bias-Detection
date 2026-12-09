import hashlib
import json
import logging
import re
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone

from sqlalchemy.orm import Session

from backend.database.models import Claim, Evidence, LlmRun
from backend.intelligence.entities import _load_spacy_nlp

logger = logging.getLogger("framinglens.claims")

ALLOWED_CLAIM_TYPES = {"fact", "quote", "opinion", "prediction"}
CLAIM_TASK_NAME = "atomic_claim_extraction"
PROMPT_TEMPLATE_VERSION = "claims_v1_strict_verbatim"

# LLM callable signature: (source_text, model_version) -> raw dict/list or JSON string
LlmClaimExtractorFn = Callable[[str, str], Awaitable[dict | list | str]]


@dataclass
class CanonicalClaim:
    claim_text: str
    verbatim_sentence: str
    speaker_attribution: str | None
    claim_type: str  # fact | quote | opinion | prediction
    char_start: int
    char_end: int
    extraction_confidence: float
    extractor_source: str  # "llm" | "rule_fallback"


@dataclass
class ClaimExtractionBatchResult:
    evidence_id: str
    claims: list[CanonicalClaim]
    rejected_count: int
    rejection_reasons: list[str]
    cache_hit: bool
    extractor_used: str


def _compute_sha256(payload: str) -> str:
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def find_verbatim_span(source_text: str, verbatim_sentence: str) -> tuple[int, int] | None:
    """
    Anti-hallucination provenance check:
    Verify karta hai ki LLM ka `verbatim_sentence` source text mein exact substring ke roop mein maujood hai,
    aur uske exact `(char_start, char_end)` offsets return karta hai.
    """
    needle = (verbatim_sentence or "").strip()
    if len(needle) < 8:
        return None
    idx = source_text.find(needle)
    if idx != -1:
        return idx, idx + len(needle)
    return None


def compute_algorithmic_confidence(
    *,
    claim_text: str,
    verbatim_sentence: str,
    char_start: int,
    char_end: int,
    claim_type: str,
    speaker_attribution: str | None,
    extractor_source: str,
) -> float:
    """
    Day 5 Hour 4:
    Extraction confidence kabhi LLM ke self-report se nahi liya jata —
    sirf deterministic validation signals se compute hota hai:
    - Exact substring match verified (char_start >= 0 and char_end > char_start)
    - Lexical grounding overlap between normalized claim_text and verbatim_sentence
    - Speaker attribution presence for quote/opinion claims
    - Extractor source bonus (validated LLM schema vs rule fallback)
    """
    if char_start < 0 or char_end <= char_start:
        return 0.0

    score = 0.55 if extractor_source == "llm" else 0.48

    # Exact span verified bonus
    score += 0.20

    # Token grounding overlap between claim_text and verbatim_sentence
    claim_tokens = set(re.findall(r"[a-z0-9]+", claim_text.lower()))
    verb_tokens = set(re.findall(r"[a-z0-9]+", verbatim_sentence.lower()))
    if claim_tokens and verb_tokens:
        overlap = len(claim_tokens & verb_tokens) / len(claim_tokens)
        score += min(0.18, overlap * 0.18)

    # Attribution bonus when quote/opinion has explicit speaker
    if claim_type in {"quote", "opinion"} and speaker_attribution:
        score += 0.05
    elif claim_type == "fact":
        score += 0.04

    return round(min(0.99, max(0.10, score)), 4)


def _classify_sentence_rule_based(sentence: str) -> tuple[str, str | None]:
    """Deterministic speaker + claim_type classifier (spaCy/rule fallback ke liye)."""
    speaker: str | None = None
    speaker_match = re.search(
        r'(?:said|stated|noted|warned|announced|according to)\s+([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+){0,2})',
        sentence,
    )
    if not speaker_match:
        speaker_match = re.search(
            r'([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+){0,2})\s+(?:said|stated|noted|warned|announced)',
            sentence,
        )
    if speaker_match:
        speaker = speaker_match.group(1).strip()

    low = sentence.lower()
    if '"' in sentence or "“" in sentence:
        return "quote", speaker
    if any(w in low for w in ("will ", "expected to", "forecast", "projected", "likely to", "by 202", "by 203")):
        return "prediction", speaker
    if any(w in low for w in ("should ", "must ", "unfair", "reckless", "triumph", "failure", "believe ", "argue ")):
        return "opinion", speaker
    return "fact", speaker


def extract_claims_rule_fallback(source_text: str, max_claims: int = 12) -> list[CanonicalClaim]:
    """
    Day 5 Hour 3 Fallback:
    Jab LLM unavailable ho ya invalid JSON de, tab spaCy sentence segmentation (ya regex split)
    se verbatim sentences nikal kar validated CanonicalClaim objects banata hai.
    """
    nlp = _load_spacy_nlp()
    raw_sentences: list[str] = []

    if nlp is not None:
        doc = nlp(source_text)
        raw_sentences = [sent.text.strip() for sent in doc.sents]
    else:
        raw_sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", source_text)]

    claims: list[CanonicalClaim] = []
    for sent in raw_sentences:
        if len(sent.split()) < 5:
            continue
        span = find_verbatim_span(source_text, sent)
        if span is None:
            continue

        claim_type, speaker = _classify_sentence_rule_based(sent)
        char_start, char_end = span
        conf = compute_algorithmic_confidence(
            claim_text=sent,
            verbatim_sentence=sent,
            char_start=char_start,
            char_end=char_end,
            claim_type=claim_type,
            speaker_attribution=speaker,
            extractor_source="rule_fallback",
        )
        claims.append(
            CanonicalClaim(
                claim_text=sent,
                verbatim_sentence=sent,
                speaker_attribution=speaker,
                claim_type=claim_type,
                char_start=char_start,
                char_end=char_end,
                extraction_confidence=conf,
                extractor_source="rule_fallback",
            )
        )
        if len(claims) >= max_claims:
            break

    return claims


def validate_llm_claims_payload(
    source_text: str,
    raw_payload: dict | list | str,
) -> tuple[list[CanonicalClaim], list[str]]:
    """
    LLM output ko strict schema aur exact substring rule par validate karta hai.
    Hallucinated sentences ya invalid claim_types ko reject karke rejection_reasons mein log karta hai.
    """
    rejections: list[str] = []
    parsed = raw_payload
    if isinstance(raw_payload, str):
        try:
            parsed = json.loads(raw_payload)
        except json.JSONDecodeError as exc:
            return [], [f"invalid_json: {exc}"]

    items = parsed.get("claims") if isinstance(parsed, dict) else parsed
    if not isinstance(items, list):
        return [], ["schema_error: expected list of claims"]

    valid_claims: list[CanonicalClaim] = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            rejections.append(f"item_{idx}: not a JSON object")
            continue

        claim_text = str(item.get("claim") or item.get("claim_text") or "").strip()
        verbatim = str(item.get("verbatim_sentence") or "").strip()
        speaker_raw = item.get("speaker_attribution") or item.get("speaker")
        speaker = str(speaker_raw).strip() if speaker_raw else None
        claim_type = str(item.get("claim_type") or "").strip().lower()

        if not claim_text:
            rejections.append(f"item_{idx}: empty claim_text")
            continue

        if claim_type not in ALLOWED_CLAIM_TYPES:
            rejections.append(f"item_{idx}: invalid claim_type '{claim_type}'")
            continue

        span = find_verbatim_span(source_text, verbatim)
        if span is None:
            rejections.append(f"item_{idx}: verbatim_sentence not found in source text")
            logger.warning(
                "rejected_hallucinated_claim",
                extra={"index": idx, "verbatim_preview": verbatim[:80]},
            )
            continue

        char_start, char_end = span
        conf = compute_algorithmic_confidence(
            claim_text=claim_text,
            verbatim_sentence=verbatim,
            char_start=char_start,
            char_end=char_end,
            claim_type=claim_type,
            speaker_attribution=speaker,
            extractor_source="llm",
        )
        valid_claims.append(
            CanonicalClaim(
                claim_text=claim_text,
                verbatim_sentence=verbatim,
                speaker_attribution=speaker,
                claim_type=claim_type,
                char_start=char_start,
                char_end=char_end,
                extraction_confidence=conf,
                extractor_source="llm",
            )
        )

    return valid_claims, rejections


async def extract_and_store_claims(
    db: Session,
    *,
    evidence: Evidence,
    event_id: uuid.UUID | None = None,
    llm_extractor: LlmClaimExtractorFn | None = None,
    model_version: str = "deterministic-rule-v1",
) -> ClaimExtractionBatchResult:
    """
    Day 5 Hours 3 & 4 End-to-End Claim Extraction Pipeline:
    1. `(input_hash, model_version)` se PostgreSQL `llm_runs` cache check karta hai
    2. Cache hit par wahi reproducible claims return karta hai (LLM dobara call nahi hota)
    3. Cache miss par LLM extractor chalata hai, invalid outputs reject & log karta hai,
       aur agar LLM fail ho ya 0 valid claims de toh spaCy/rule fallback use karta hai
    4. `LlmRun` audit record aur `Claim` rows (with `char_start`, `char_end`) DB mein persist karta hai
    """
    source_text = evidence.text or ""
    input_hash = _compute_sha256(f"{evidence.content_hash}:{source_text}")
    prompt_hash = _compute_sha256(PROMPT_TEMPLATE_VERSION)

    # Step 1: Check PostgreSQL LlmRun deterministic cache
    cached_run = (
        db.query(LlmRun)
        .filter(
            LlmRun.task_name == CLAIM_TASK_NAME,
            LlmRun.input_hash == input_hash,
            LlmRun.model_version == model_version,
            LlmRun.validation_passed.is_(True),
        )
        .order_by(LlmRun.created_at.desc())
        .first()
    )

    if cached_run is not None and isinstance(cached_run.raw_output, dict) and "claims" in cached_run.raw_output:
        cached_claims = [CanonicalClaim(**c) for c in cached_run.raw_output["claims"]]
        return ClaimExtractionBatchResult(
            evidence_id=str(evidence.id),
            claims=cached_claims,
            rejected_count=int(cached_run.raw_output.get("rejected_count", 0)),
            rejection_reasons=list(cached_run.raw_output.get("rejection_reasons", [])),
            cache_hit=True,
            extractor_used=str(cached_run.raw_output.get("extractor_used", "cache")),
        )

    # Step 2: Cache miss -> Run LLM extractor with strict validation & fallback
    final_claims: list[CanonicalClaim] = []
    rejections: list[str] = []
    extractor_used = "rule_fallback"

    if llm_extractor is not None:
        try:
            raw_llm_output = await llm_extractor(source_text, model_version)
            valid_claims, rejections = validate_llm_claims_payload(source_text, raw_llm_output)
            if valid_claims:
                final_claims = valid_claims
                extractor_used = "llm"
            else:
                rejections.append("fallback_triggered: zero valid LLM claims")
                final_claims = extract_claims_rule_fallback(source_text)
                extractor_used = "rule_fallback"
        except Exception as exc:
            rejections.append(f"llm_error_fallback: {exc}")
            logger.warning("llm_claim_extractor_failed_using_fallback", extra={"error": str(exc)})
            final_claims = extract_claims_rule_fallback(source_text)
            extractor_used = "rule_fallback"
    else:
        final_claims = extract_claims_rule_fallback(source_text)
        extractor_used = "rule_fallback"

    # Step 3: Persist LlmRun cache entry
    run_record = LlmRun(
        task_name=CLAIM_TASK_NAME,
        input_hash=input_hash,
        prompt_hash=prompt_hash,
        model_version=model_version,
        parameters={"evidence_id": str(evidence.id)},
        raw_output={
            "claims": [asdict(c) for c in final_claims],
            "rejected_count": len(rejections),
            "rejection_reasons": rejections,
            "extractor_used": extractor_used,
        },
        validation_passed=True,
    )
    db.add(run_record)

    # Step 4: Persist Claim rows with exact character offsets for source provenance
    for c in final_claims:
        db.add(
            Claim(
                event_id=event_id,
                evidence_id=evidence.id,
                claim_text=c.claim_text,
                verbatim_sentence=c.verbatim_sentence,
                speaker_attribution=c.speaker_attribution,
                claim_type=c.claim_type,
                char_start=c.char_start,
                char_end=c.char_end,
                extraction_confidence=c.extraction_confidence,
            )
        )

    db.commit()

    return ClaimExtractionBatchResult(
        evidence_id=str(evidence.id),
        claims=final_claims,
        rejected_count=len(rejections),
        rejection_reasons=rejections,
        cache_hit=False,
        extractor_used=extractor_used,
    )