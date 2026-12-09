import uuid
from dataclasses import dataclass
from datetime import datetime, timezone

from sqlalchemy.orm import Session

from backend.database.models import Article, ArticleEvent, Event
from backend.intelligence.entities import entities_to_jsonb, extract_and_normalise_entities
from backend.retrieval.semantic import cosine_similarity, embed_text

DEFAULT_EVENT_MATCH_THRESHOLD = 0.62


@dataclass
class EventAssignmentResult:
    event_id: uuid.UUID
    descriptor: str
    is_new_event: bool
    similarity_score: float
    entities: dict[str, list[str]]


def build_event_descriptor(
    headline: str,
    entities_dict: dict[str, list[str]],
    published_at: datetime | None = None,
    lead_text: str = "",
) -> str:
    """
    Headline + lead sentence + top named entities + date se ek clean canonical event descriptor banata hai.
    """
    clean_headline = (headline or "").strip()
    lead_clean = (lead_text or "").strip()[:160]
    top_entities: list[str] = []
    for etype in ("ORG", "LOC", "PERSON"):
        for name in entities_dict.get(etype, [])[:2]:
            if name not in top_entities:
                top_entities.append(name)

    entity_part = ", ".join(top_entities[:4])
    date_part = published_at.strftime("%Y-%m-%d") if published_at else ""

    parts = [clean_headline]
    if lead_clean:
        parts.append(lead_clean)
    if entity_part:
        parts.append(f"[{entity_part}]")
    if date_part:
        parts.append(f"({date_part})")
    return " ".join(p for p in parts if p).strip()


def assign_article_to_event(
    db: Session,
    article: Article,
    *,
    similarity_threshold: float = DEFAULT_EVENT_MATCH_THRESHOLD,
    max_days_apart: int = 14,
    use_transformer: bool = True,
    use_spacy: bool = True,
) -> EventAssignmentResult:
    """
    Day 5 Hour 1 Event Identification & Matching:
    1. Article ke headline + body se entities extract & normalize karta hai
    2. Event descriptor banata hai aur 384-dim embedding compute karta hai
    3. Existing `Event` rows se cosine similarity compare karta hai
       - Agar best match >= threshold (aur date window ke andar) ho -> existing Event se link karta hai
       - Warna naya `Event` row create karke `ArticleEvent` join table mein link save karta hai
    """
    combined_text = f"{article.title or ''}\n{article.content or ''}".strip()
    extracted_ents = extract_and_normalise_entities(combined_text, use_spacy=use_spacy)
    entities_dict = entities_to_jsonb(extracted_ents)

    lead_sentence = (article.content or "").split(".")[0]
    descriptor = build_event_descriptor(
        headline=article.title or (article.content[:100] if article.content else "Untitled Event"),
        entities_dict=entities_dict,
        published_at=article.published_at,
        lead_text=lead_sentence,
    )
    query_vec = embed_text(descriptor, use_transformer=use_transformer)

    existing_events = db.query(Event).all()
    best_event: Event | None = None
    best_score: float = -1.0

    for ev in existing_events:
        if ev.centroid_embedding is None:
            continue

        if article.published_at is not None and ev.event_date is not None:
            art_dt = article.published_at if article.published_at.tzinfo else article.published_at.replace(tzinfo=timezone.utc)
            ev_dt = ev.event_date if ev.event_date.tzinfo else ev.event_date.replace(tzinfo=timezone.utc)
            if abs((art_dt - ev_dt).total_seconds()) > max_days_apart * 86400:
                continue

        cand_vec = [float(x) for x in ev.centroid_embedding]
        sim = cosine_similarity(query_vec, cand_vec)
        if sim > best_score:
            best_score = sim
            best_event = ev

    if best_event is not None and best_score >= similarity_threshold:
        assigned_event = best_event
        is_new = False
        final_sim = round(best_score, 4)
    else:
        assigned_event = Event(
            descriptor=descriptor,
            entities=entities_dict,
            centroid_embedding=query_vec,
            event_date=article.published_at,
        )
        db.add(assigned_event)
        db.flush()
        is_new = True
        final_sim = 1.0

    existing_link = (
        db.query(ArticleEvent)
        .filter(
            ArticleEvent.article_id == article.id,
            ArticleEvent.event_id == assigned_event.id,
        )
        .first()
    )
    if existing_link is None:
        db.add(
            ArticleEvent(
                article_id=article.id,
                event_id=assigned_event.id,
                similarity_score=final_sim,
            )
        )

    db.commit()
    db.refresh(assigned_event)

    return EventAssignmentResult(
        event_id=assigned_event.id,
        descriptor=assigned_event.descriptor,
        is_new_event=is_new,
        similarity_score=final_sim,
        entities=entities_dict,
    )
