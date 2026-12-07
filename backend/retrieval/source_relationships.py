import re
import uuid
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy.orm import Session

from backend.database.models import Article, SourceRelationship
from backend.retrieval.deduplication import (
    compute_exact_content_hash,
    compute_simhash,
    hamming_distance,
    normalize_text_for_hashing,
)

# Wire agencies aur common newsroom attribution patterns
WIRE_AGENCIES = {
    "reuters": ("reuters", "thomson reuters"),
    "ap": ("associated press", "(ap)", "â€” ap", "- ap"),
    "afp": ("agence france-presse", "(afp)", "â€” afp"),
    "pti": ("press trust of india", "(pti)", "â€” pti"),
    "ani": ("asian news international", "(ani)"),
    "bloomberg": ("bloomberg news", "(bloomberg)"),
}

# Dateline / parenthetical wire tags jaise "(Reuters)" ya "NEW DELHI (PTI) -"
WIRE_PATTERN = re.compile(
    r"(?:\((?:reuters|ap|afp|pti|ani|bloomberg)\)"
    r"|\b(?:associated press|agence france-presse|press trust of india|thomson reuters)\b"
    r"|(?:reported by|reporting by|compiled by|with inputs from)\s+(?:reuters|ap|afp|pti|ani|bloomberg))",
    flags=re.IGNORECASE,
)


@dataclass
class ArticleNode:
    id: uuid.UUID
    publisher_id: uuid.UUID | None
    publisher_name: str
    title: str
    content: str
    published_at: datetime | None
    content_hash: str | None = None
    simhash: int | None = None


@dataclass
class DetectedRelationship:
    source_article_id: uuid.UUID  # Earlier / original article
    target_article_id: uuid.UUID  # Later / downstream article
    relationship_type: str  # duplicate | syndicated | derivative | independent
    confidence: float
    signals: dict


def extract_wire_attributions(text: str) -> list[str]:
    """Article text mein maujood wire agency attributions (e.g. '(Reuters)', 'PTI') nikalta hai."""
    lowered = text.lower()
    found: list[str] = []
    for canonical_wire, aliases in WIRE_AGENCIES.items():
        if any(alias in lowered for alias in aliases):
            found.append(canonical_wire)
    return sorted(found)


def extract_quoted_segments(text: str) -> set[str]:
    """Double-quoted direct quotes (`"..."`) ko normalize karke extract karta hai."""
    raw_quotes = re.findall(r'["â€œ]([^"â€]{15,300})["â€]', text)
    return {normalize_text_for_hashing(q) for q in raw_quotes if len(normalize_text_for_hashing(q)) >= 12}


def _sentence_overlap_ratio(text_a: str, text_b: str) -> float:
    """Do articles ke beech shared normalized sentences ka Jaccard ratio nikalta hai."""
    sents_a = {
        normalize_text_for_hashing(s)
        for s in re.split(r"[.!?]+", text_a)
        if len(normalize_text_for_hashing(s).split()) >= 5
    }
    sents_b = {
        normalize_text_for_hashing(s)
        for s in re.split(r"[.!?]+", text_b)
        if len(normalize_text_for_hashing(s).split()) >= 5
    }
    if not sents_a or not sents_b:
        return 0.0
    inter = len(sents_a & sents_b)
    union = len(sents_a | sents_b)
    return inter / union if union > 0 else 0.0


def _order_by_publication(a: ArticleNode, b: ArticleNode) -> tuple[ArticleNode, ArticleNode, float | None]:
    """
    Publication timestamp ke hisaab se pehle publish hue article ko `source`
    aur baad wale ko `target` banata hai; time delta (seconds) return karta hai.
    """
    if a.published_at and b.published_at:
        if a.published_at <= b.published_at:
            delta = (b.published_at - a.published_at).total_seconds()
            return a, b, delta
        delta = (a.published_at - b.published_at).total_seconds()
        return b, a, delta
    # Agar ek ke paas timestamp hai aur doosre ke paas nahi, timestamp wale ko source maano
    if a.published_at and not b.published_at:
        return a, b, None
    if b.published_at and not a.published_at:
        return b, a, None
    return a, b, None


def classify_article_pair(article_a: ArticleNode, article_b: ArticleNode) -> DetectedRelationship:
    """
    Do articles ke beech dependence relationship classify karta hai:
    1. `duplicate`: Exact hash match ya near-identical text (Hamming <= 3 / sentence overlap >= 0.80)
    2. `syndicated`: Wire attribution tag (`(Reuters)`, `(AP)`, `(PTI)`) + high lexical/quote overlap
    3. `derivative`: Shared direct quotes + moderate sentence/SimHash overlap (rewrite/aggregation)
    4. `independent`: Alag reporting, no wire copy or heavy overlap
    """
    source, target, time_delta_sec = _order_by_publication(article_a, article_b)

    hash_src = source.content_hash or compute_exact_content_hash(source.content)
    hash_tgt = target.content_hash or compute_exact_content_hash(target.content)

    sh_src = source.simhash if source.simhash is not None else compute_simhash(source.content)
    sh_tgt = target.simhash if target.simhash is not None else compute_simhash(target.content)
    h_dist = hamming_distance(sh_src, sh_tgt)

    sent_overlap = _sentence_overlap_ratio(source.content, target.content)

    quotes_src = extract_quoted_segments(source.content)
    quotes_tgt = extract_quoted_segments(target.content)
    shared_quotes = sorted(quotes_src & quotes_tgt)
    quote_union = len(quotes_src | quotes_tgt)
    quote_jaccard = (len(shared_quotes) / quote_union) if quote_union > 0 else 0.0

    wire_src = extract_wire_attributions(source.content)
    wire_tgt = extract_wire_attributions(target.content)
    shared_wires = sorted(set(wire_src) & set(wire_tgt))
    any_wire = sorted(set(wire_src) | set(wire_tgt))

    signals = {
        "hamming_distance": h_dist,
        "sentence_overlap": round(sent_overlap, 4),
        "quote_jaccard": round(quote_jaccard, 4),
        "shared_quotes_count": len(shared_quotes),
        "wire_tags_source": wire_src,
        "wire_tags_target": wire_tgt,
        "time_delta_seconds": time_delta_sec,
    }

    # Rule 1: Exact or near-identical copy -> duplicate
    if hash_src == hash_tgt or h_dist <= 3 or sent_overlap >= 0.80:
        conf = 0.99 if hash_src == hash_tgt else round(min(0.97, 0.82 + (1.0 - h_dist / 16.0) * 0.15), 4)
        return DetectedRelationship(
            source_article_id=source.id,
            target_article_id=target.id,
            relationship_type="duplicate",
            confidence=conf,
            signals=signals,
        )

    # Rule 2: Wire attribution + overlapping sentences or quotes -> syndicated
    if wire_tgt and (sent_overlap >= 0.25 or quote_jaccard >= 0.30 or h_dist <= 16):
        conf = round(min(0.95, 0.72 + (0.12 if shared_wires else 0.05) + sent_overlap * 0.25 + quote_jaccard * 0.15), 4)
        return DetectedRelationship(
            source_article_id=source.id,
            target_article_id=target.id,
            relationship_type="syndicated",
            confidence=conf,
            signals=signals,
        )

    # Rule 3: Shared direct quotes or moderate rewrite overlap without wire tag -> derivative
    if (len(shared_quotes) >= 1 and (quote_jaccard >= 0.25 or sent_overlap >= 0.18 or h_dist <= 16)) or sent_overlap >= 0.30:
        conf = round(min(0.88, 0.60 + quote_jaccard * 0.25 + sent_overlap * 0.35), 4)
        return DetectedRelationship(
            source_article_id=source.id,
            target_article_id=target.id,
            relationship_type="derivative",
            confidence=conf,
            signals=signals,
        )

    # Rule 4: Distinct reporting -> independent
    independence_conf = round(min(0.96, max(0.65, 1.0 - (sent_overlap * 0.6 + quote_jaccard * 0.3))), 4)
    return DetectedRelationship(
        source_article_id=source.id,
        target_article_id=target.id,
        relationship_type="independent",
        confidence=independence_conf,
        signals=signals,
    )


def detect_and_store_source_relationships(
    db: Session,
    articles: list[Article],
    *,
    event_id: uuid.UUID | None = None,
    store_independent: bool = False,
) -> list[SourceRelationship]:
    """
    Event ke saare articles ke pairwise relationships detect karke PostgreSQL
    `source_relationships` table mein store karta hai.
    """
    nodes = [
        ArticleNode(
            id=art.id,
            publisher_id=art.publisher_id,
            publisher_name=art.publisher.name if art.publisher else "Unknown",
            title=art.title or "",
            content=art.content,
            published_at=art.published_at,
            content_hash=art.content_hash,
            simhash=art.simhash,
        )
        for art in articles
    ]

    stored_rows: list[SourceRelationship] = []
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            rel = classify_article_pair(nodes[i], nodes[j])
            if rel.relationship_type == "independent" and not store_independent:
                continue

            row = SourceRelationship(
                event_id=event_id,
                source_article_id=rel.source_article_id,
                target_article_id=rel.target_article_id,
                relationship_type=rel.relationship_type,
                confidence=rel.confidence,
                signals=rel.signals,
            )
            db.add(row)
            stored_rows.append(row)

    db.commit()
    for r in stored_rows:
        db.refresh(r)
    return stored_rows
