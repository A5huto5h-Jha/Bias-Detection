import re
import uuid
from dataclasses import dataclass, field

from sqlalchemy.orm import Session

from backend.database.models import Article, Evidence, FramingIndicator

LOADED_LEXICON = {
    "slammed", "blasted", "ripped", "attacked", "reckless", "catastrophic", "disaster",
    "radical", "extreme", "regime", "scheme", "crony", "chaos", "crisis", "alarming",
    "shocking", "outrageous", "stunning", "plummeted", "skyrocketed", "soared", "crushed",
    "exploited", "propaganda", "fearmongering", "coverup", "scandal", "betrayal",
}

ATTRIBUTION_NEUTRAL = {"said", "says", "stated", "states", "reported", "reports", "noted", "announced", "explained", "told"}
ATTRIBUTION_SKEPTICAL = {"claimed", "claims", "alleged", "alleges", "insisted", "insists", "purported", "contended", "argued"}
ATTRIBUTION_FACTIVE = {"admitted", "admits", "confessed", "acknowledged", "revealed", "conceded", "confirmed"}

CERTAINTY_WORDS = {"undoubtedly", "clearly", "obviously", "proves", "proven", "certainly", "definitely", "always", "never", "unquestionably"}
HEDGING_WORDS = {"allegedly", "reportedly", "apparently", "may", "might", "could", "possibly", "perhaps", "suggests", "appears", "likely", "unlikely"}


@dataclass
class IndicatorTrigger:
    indicator_type: str
    term: str
    category: str
    evidence_id: str | None
    passage_excerpt: str


@dataclass
class LexicalFramingReport:
    article_id: str
    word_count: int
    loaded_language_count: int
    loaded_language_per_100w: float
    attribution_counts: dict[str, int]
    skeptical_attribution_ratio: float
    certainty_count: int
    hedging_count: int
    certainty_to_hedging_ratio: float
    total_quotes: int
    unique_quoted_speakers: int
    quoted_source_balance: float  # 0.0 = single-voice monopoly / unquoted, 1.0 = evenly balanced speakers
    triggers: list[IndicatorTrigger] = field(default_factory=list)


def _tokenize_with_spans(text: str) -> list[tuple[str, int, int]]:
    return [(m.group(0).lower(), m.start(), m.end()) for m in re.finditer(r"[A-Za-z]+", text or "")]


def _extract_quoted_speakers(text: str) -> list[str]:
    """
    Quoted speech ke aas-paas speaker names nikalta hai:
    e.g., '"..." said Finance Minister Rao' ya 'Rao said, "..."'
    """
    speakers: list[str] = []
    # Pattern 1: "..." said/claimed/noted [Proper Noun(s)]
    for m in re.finditer(
        r'["â€œ][^"â€]{4,}["â€]\s*,?\s*(?:said|stated|claimed|alleged|admitted|noted|argued|added)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})',
        text or "",
    ):
        speakers.append(m.group(1).strip())

    # Pattern 2: [Proper Noun(s)] said/claimed/noted, "..."
    for m in re.finditer(
        r'([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})\s+(?:said|stated|claimed|alleged|admitted|noted|argued|added)\s*,?\s*["â€œ][^"â€]{4,}["â€]',
        text or "",
    ):
        speakers.append(m.group(1).strip())

    return speakers


def analyze_article_lexical_framing(
    article_text: str,
    *,
    article_id: str = "",
    passages: list[tuple[uuid.UUID, str]] | None = None,
) -> LexicalFramingReport:
    """
    Day 7 Hour 1: Article text + indexed passages se 4 lexical framing indicators compute karta hai:
    1. Loaded-language density
    2. Attribution verbs (neutral vs skeptical vs factive)
    3. Certainty vs hedging markers
    4. Quoted-source balance (Shannon/concentration balance across quoted speakers)
    """
    tokens = _tokenize_with_spans(article_text)
    word_count = max(1, len(tokens))

    # Map each token span to its covering passage (for evidence-backed citations)
    passage_spans: list[tuple[str, str, int, int]] = []
    if passages:
        cursor = 0
        for ev_id, p_text in passages:
            pos = (article_text or "").find(p_text, cursor)
            if pos == -1:
                pos = (article_text or "").find(p_text)
            if pos != -1:
                passage_spans.append((str(ev_id), p_text, pos, pos + len(p_text)))
                cursor = pos + len(p_text)

    def _find_trigger_passage(char_idx: int, fallback_start: int, fallback_end: int) -> tuple[str | None, str]:
        for ev_id_str, p_text, p_start, p_end in passage_spans:
            if p_start <= char_idx <= p_end:
                return ev_id_str, p_text[:220]
        snippet = (article_text or "")[max(0, fallback_start - 40) : min(len(article_text or ""), fallback_end + 40)].strip()
        return (passage_spans[0][0] if passage_spans else None), snippet

    loaded_count = 0
    attr_counts = {"neutral": 0, "skeptical": 0, "factive": 0}
    certainty_count = 0
    hedging_count = 0
    triggers: list[IndicatorTrigger] = []

    for tok, s_idx, e_idx in tokens:
        if tok in LOADED_LEXICON:
            loaded_count += 1
            ev_id, excerpt = _find_trigger_passage(s_idx, s_idx, e_idx)
            triggers.append(IndicatorTrigger("loaded_language", tok, "charged", ev_id, excerpt))

        if tok in ATTRIBUTION_NEUTRAL:
            attr_counts["neutral"] += 1
            ev_id, excerpt = _find_trigger_passage(s_idx, s_idx, e_idx)
            triggers.append(IndicatorTrigger("attribution_verb", tok, "neutral", ev_id, excerpt))
        elif tok in ATTRIBUTION_SKEPTICAL:
            attr_counts["skeptical"] += 1
            ev_id, excerpt = _find_trigger_passage(s_idx, s_idx, e_idx)
            triggers.append(IndicatorTrigger("attribution_verb", tok, "skeptical", ev_id, excerpt))
        elif tok in ATTRIBUTION_FACTIVE:
            attr_counts["factive"] += 1
            ev_id, excerpt = _find_trigger_passage(s_idx, s_idx, e_idx)
            triggers.append(IndicatorTrigger("attribution_verb", tok, "factive", ev_id, excerpt))

        if tok in CERTAINTY_WORDS:
            certainty_count += 1
            ev_id, excerpt = _find_trigger_passage(s_idx, s_idx, e_idx)
            triggers.append(IndicatorTrigger("certainty_hedging", tok, "certainty", ev_id, excerpt))
        elif tok in HEDGING_WORDS:
            hedging_count += 1
            ev_id, excerpt = _find_trigger_passage(s_idx, s_idx, e_idx)
            triggers.append(IndicatorTrigger("certainty_hedging", tok, "hedging", ev_id, excerpt))

    total_attr = sum(attr_counts.values())
    skeptical_ratio = round(attr_counts["skeptical"] / total_attr, 4) if total_attr > 0 else 0.0
    cert_hedge_ratio = round((certainty_count + 1.0) / (hedging_count + 1.0), 4)

    # Quoted-source balance: 0.0 if <=1 speaker; higher up to 1.0 when multiple speakers share quotes evenly
    speakers = _extract_quoted_speakers(article_text)
    raw_quote_count = len(re.findall(r'["â€œ][^"â€]{4,}["â€]', article_text or ""))
    total_quotes = max(raw_quote_count, len(speakers))
    unique_speakers = len(set(speakers))

    if unique_speakers <= 1:
        quote_balance = 0.0
    else:
        counts_per_speaker: dict[str, int] = {}
        for sp in speakers:
            counts_per_speaker[sp] = counts_per_speaker.get(sp, 0) + 1
        n_sp = len(speakers)
        # Normalized complement of Herfindahl concentration index: 1 - sum(p_i^2) scaled to [0, 1]
        hhi = sum((c / n_sp) ** 2 for c in counts_per_speaker.values())
        max_diversity = 1.0 - (1.0 / unique_speakers)
        quote_balance = round(min(1.0, (1.0 - hhi) / max_diversity), 4) if max_diversity > 0 else 0.0

    return LexicalFramingReport(
        article_id=article_id,
        word_count=word_count,
        loaded_language_count=loaded_count,
        loaded_language_per_100w=round((loaded_count / word_count) * 100.0, 4),
        attribution_counts=attr_counts,
        skeptical_attribution_ratio=skeptical_ratio,
        certainty_count=certainty_count,
        hedging_count=hedging_count,
        certainty_to_hedging_ratio=cert_hedge_ratio,
        total_quotes=total_quotes,
        unique_quoted_speakers=unique_speakers,
        quoted_source_balance=quote_balance,
        triggers=triggers,
    )


def persist_article_framing_indicators(
    db: Session,
    article: Article,
    *,
    investigation_id: uuid.UUID | None = None,
) -> LexicalFramingReport:
    """
    Article ke indexed `Evidence` passages load karke lexical framing indicators compute karta hai
    aur `framing_indicators` table mein save karta hai.
    """
    ev_rows = (
        db.query(Evidence)
        .filter(Evidence.article_id == article.id, Evidence.modality == "text")
        .order_by(Evidence.published_at.asc(), Evidence.id.asc())
        .all()
    )
    passages = [(ev.id, ev.text or "") for ev in ev_rows]
    report = analyze_article_lexical_framing(
        article.content or "",
        article_id=str(article.id),
        passages=passages,
    )

    if investigation_id is not None:
        # Store aggregate indicator summaries linked to primary passage evidence
        primary_ev_id = ev_rows[0].id if ev_rows else None; cited_excerpt = ((ev_rows[0].text if ev_rows else article.content) or "")[:240]
        summary_rows = [
            ("loaded_language", report.loaded_language_per_100w, {"count": report.loaded_language_count}),
            ("attribution_verbs", report.skeptical_attribution_ratio, report.attribution_counts),
            ("certainty_hedging", report.certainty_to_hedging_ratio, {"certainty": report.certainty_count, "hedging": report.hedging_count}),
            ("quoted_source_balance", report.quoted_source_balance, {"total_quotes": report.total_quotes, "unique_speakers": report.unique_quoted_speakers}),
        ]
        for ind_type, score_val, meta in summary_rows:
            db.add(
                FramingIndicator(
                    investigation_id=investigation_id,
                    evidence_id=primary_ev_id,
                    indicator_type=ind_type, label=ind_type, cited_passage=cited_excerpt, score=score_val,
                    details=meta,
                )
            )
        db.commit()

    return report

