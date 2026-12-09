import re
from dataclasses import dataclass, field
from functools import lru_cache

# Common title/corporate suffixes jo entity normalization mein strip kiye jate hain
STRIP_PREFIXES = ("mr.", "mrs.", "ms.", "dr.", "prof.", "the ")
STRIP_SUFFIXES = (" inc.", " inc", " corp.", " corp", " ltd.", " ltd", " plc", " llc")

# Well-known organizational & geopolitical aliases
CANONICAL_ALIASES: dict[str, str] = {
    "u.s.": "United States",
    "us": "United States",
    "usa": "United States",
    "u.s.a.": "United States",
    "united states of america": "United States",
    "u.k.": "United Kingdom",
    "uk": "United Kingdom",
    "britain": "United Kingdom",
    "great britain": "United Kingdom",
    "rbi": "Reserve Bank of India",
    "reserve bank": "Reserve Bank of India",
    "who": "World Health Organization",
    "un": "United Nations",
    "u.n.": "United Nations",
    "eu": "European Union",
    "e.u.": "European Union",
    "fed": "Federal Reserve",
    "us federal reserve": "Federal Reserve",
}


@dataclass
class ExtractedEntity:
    canonical_name: str
    entity_type: str  # PERSON | ORG | LOC | DATE
    mentions: list[str] = field(default_factory=list)
    count: int = 1


@lru_cache(maxsize=1)
def _load_spacy_nlp():
    """Agar spaCy aur en_core_web_sm installed hon toh load karta hai, warna None."""
    try:
        import spacy

        return spacy.load("en_core_web_sm")
    except Exception:
        return None


def normalize_entity_name(raw_name: str) -> str:
    """Whitespace clean karta hai, honorifics/corporate suffixes hatata hai, aur canonical alias map karta hai."""
    cleaned = re.sub(r"\s+", " ", (raw_name or "").strip(" \t\n\r.,;:!?\"'()[]"))
    if not cleaned:
        return ""

    low = cleaned.lower()
    if low in CANONICAL_ALIASES:
        return CANONICAL_ALIASES[low]

    for pref in STRIP_PREFIXES:
        if low.startswith(pref) and len(cleaned) > len(pref) + 2:
            cleaned = cleaned[len(pref) :].strip()
            low = cleaned.lower()

    for suff in STRIP_SUFFIXES:
        if low.endswith(suff) and len(cleaned) > len(suff) + 2:
            cleaned = cleaned[: -len(suff)].strip()
            low = cleaned.lower()

    if low in CANONICAL_ALIASES:
        return CANONICAL_ALIASES[low]

    return cleaned


def _regex_fallback_ner(text: str) -> list[tuple[str, str]]:
    """Offline fallback NER jab spaCy model weights disk par available na hon."""
    raw_items: list[tuple[str, str]] = []

    # 1. Dates (e.g., "December 8, 2026", "2026-12-08", "Monday", "July 2026")
    for m in re.finditer(
        r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2}(?:,\s*\d{4})?\b"
        r"|\b\d{4}-\d{2}-\d{2}\b",
        text,
    ):
        raw_items.append((m.group(0), "DATE"))

    # 2. Multi-word Proper Nouns & Acronyms
    org_hints = {"bank", "ministry", "council", "organization", "committee", "commission", "union", "board", "agency", "reserve"}
    loc_hints = {"india", "states", "kingdom", "geneva", "delhi", "london", "tokyo", "paris", "europe", "asia", "america"}

    for m in re.finditer(r"\b(?:[A-Z]{2,6}|[A-Z][a-z]+(?:\s+(?:of|for|and|the|[A-Z][a-z]+)){1,4})\b", text):
        phrase = m.group(0).strip()
        if phrase.lower() in {"the", "this", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"}:
            continue
        low_words = set(phrase.lower().split())
        if phrase.isupper() and phrase.lower() in CANONICAL_ALIASES:
            canon = CANONICAL_ALIASES[phrase.lower()]
            etype = "LOC" if canon in {"United States", "United Kingdom"} else "ORG"
        elif low_words & org_hints:
            etype = "ORG"
        elif low_words & loc_hints:
            etype = "LOC"
        elif len(phrase.split()) == 2 and not (low_words & org_hints):
            etype = "PERSON"
        else:
            etype = "ORG"
        raw_items.append((phrase, etype))

    return raw_items


def extract_and_normalise_entities(
    text: str,
    *,
    use_spacy: bool = True,
) -> list[ExtractedEntity]:
    """
    Day 5 Hour 2:
    1. spaCy (ya offline regex NER fallback) se PERSON, ORG, GPE/LOC, DATE nikalta hai
    2. Surface forms ko normalize karta hai (`Mr. Raghuram Rajan` -> `Raghuram Rajan`, `RBI` -> `Reserve Bank of India`)
    3. Short last-name / acronym aliases ko full canonical name ke saath merge karta hai
    """
    raw_mentions: list[tuple[str, str]] = []
    nlp = _load_spacy_nlp() if use_spacy else None

    if nlp is not None:
        doc = nlp(text)
        label_map = {
            "PERSON": "PERSON",
            "ORG": "ORG",
            "GPE": "LOC",
            "LOC": "LOC",
            "FAC": "LOC",
            "DATE": "DATE",
        }
        for ent in doc.ents:
            mapped = label_map.get(ent.label_)
            if mapped:
                raw_mentions.append((ent.text, mapped))
    else:
        raw_mentions = _regex_fallback_ner(text)

    # First pass: group exact normalized forms
    grouped: dict[tuple[str, str], ExtractedEntity] = {}
    for surface, etype in raw_mentions:
        canon = normalize_entity_name(surface)
        if len(canon) < 2:
            continue
        key = (canon.lower(), etype)
        if key not in grouped:
            grouped[key] = ExtractedEntity(canonical_name=canon, entity_type=etype, mentions=[surface], count=1)
        else:
            grouped[key].count += 1
            if surface not in grouped[key].mentions:
                grouped[key].mentions.append(surface)

    # Second pass: merge single-token surname/alias into multi-word canonical entity of same type
    # Example: "Vance" merges into "Elena Vance" (PERSON)
    entities = list(grouped.values())
    entities.sort(key=lambda e: len(e.canonical_name), reverse=True)

    merged: list[ExtractedEntity] = []
    for ent in entities:
        tokens = ent.canonical_name.lower().split()
        target_parent = None
        if len(tokens) == 1 and ent.entity_type in {"PERSON", "ORG"}:
            for existing in merged:
                if existing.entity_type == ent.entity_type and len(existing.canonical_name.split()) > 1:
                    if tokens[0] in existing.canonical_name.lower().split():
                        target_parent = existing
                        break
        if target_parent is not None:
            target_parent.count += ent.count
            for m in ent.mentions:
                if m not in target_parent.mentions:
                    target_parent.mentions.append(m)
        else:
            merged.append(ent)

    merged.sort(key=lambda e: (-e.count, e.canonical_name))
    return merged


def entities_to_jsonb(entities: list[ExtractedEntity]) -> dict[str, list[str]]:
    """PostgreSQL `events.entities` JSONB column ke liye structured dictionary banata hai."""
    bucket: dict[str, list[str]] = {"PERSON": [], "ORG": [], "LOC": [], "DATE": []}
    for ent in entities:
        bucket.setdefault(ent.entity_type, [])
        if ent.canonical_name not in bucket[ent.entity_type]:
            bucket[ent.entity_type].append(ent.canonical_name)
    return bucket