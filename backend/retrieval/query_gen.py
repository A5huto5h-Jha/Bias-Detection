import re  # Import regular expressions module for pattern matching, text cleaning, and splitting
from collections.abc import Awaitable, Callable  # Import type hints for async callback functions
from dataclasses import dataclass  # Import dataclass decorator to cleanly define structured input models
from datetime import datetime  # Import datetime to format publication dates or get the current year

# Sensational/loaded adjectives jo neutral rephrasing mein hataye jayenge
LOADED_WORDS = {  # Set of clickbait/emotional buzzwords to strip out so search queries remain objective
    "shocking",  # Sensational adjective
    "explosive",  # Sensational adjective
    "slams",  # Loaded verb commonly used in biased headlines
    "blasts",  # Loaded verb
    "destroys",  # Loaded verb
    "massive",  # Exaggerated adjective
    "outrageous",  # Emotional adjective
    "secret",  # Clickbait adjective
    "exposed",  # Clickbait verb
    "bombshell",  # Sensational noun/adjective
    "disaster",  # Loaded noun
    "triumph",  # Loaded noun
    "miracle",  # Sensational noun
    "chaos",  # Loaded noun
    "crisis",  # Loaded noun
}

# Optional async LLM rewriter function signature
LlmQueryRewriter = Callable[[str, list[str], str], Awaitable[list[str]]]  # Type alias: an async function taking (headline, entities, description) and returning a list of query strings


@dataclass  # Decorator that auto-generates __init__, __repr__, etc. for ArticleSeedInput
class ArticleSeedInput:  # Data structure holding the source article's core details used to generate search queries
    headline: str  # The original title/headline of the article
    entities: list[str]  # Key people, organizations, or places mentioned in the article
    event_description: str  # A summary or description of the underlying news event
    published_at: datetime | None = None  # Optional publication timestamp used as a date anchor
    key_claim: str | None = None  # Optional specific factual claim to verify


def _strip_loaded_language(text: str) -> str:  # Helper function to remove punctuation and sensational words from text
    """Sensational shabd aur exclamation marks hata kar neutral search terms nikalta hai."""  # Docstring explaining purpose
    cleaned = re.sub(r"[^\w\s\-']", " ", text)  # Replace punctuation/symbols (except letters, digits, whitespace, hyphens, apostrophes) with spaces
    tokens = [tok for tok in cleaned.split() if tok.lower() not in LOADED_WORDS]  # Split into words and filter out any word present in LOADED_WORDS
    return " ".join(tokens).strip()  # Rejoin the clean words with single spaces and trim edges


def _extract_fallback_entities(headline: str, description: str) -> list[str]:  # Fallback extractor when the caller provides an empty entities list
    """Agar caller ne entities list khali bheji ho, toh capitalized proper nouns auto-extract karo."""  # Docstring explaining fallback extraction
    combined = f"{headline} {description}"  # Combine headline and description into a single string to scan
    matches = re.findall(r"\b[A-Z][a-zA-Z0-9]+(?:\s+[A-Z][a-zA-Z0-9]+)*\b", combined)  # Regex to find consecutive capitalized words (likely proper nouns)
    seen: set[str] = set()  # Track already-added entities to avoid duplicates
    entities: list[str] = []  # List to store unique extracted entities in order of appearance
    for m in matches:  # Loop through every capitalized phrase found
        if m.lower() not in {"the", "a", "an", "in", "on", "at", "after", "before", "amid"} and m not in seen:  # Ignore common sentence-starting stopwords and duplicates
            seen.add(m)  # Mark entity as seen
            entities.append(m)  # Add valid entity to the result list
    return entities[:5]  # Return at most the top 5 extracted entities


def _extract_key_claim(seed: ArticleSeedInput) -> str:  # Extract a concise factual claim string from the article input
    """Explicit key_claim use karta hai, ya description ka pehla factual sentence nikalta hai."""  # Docstring explaining claim extraction
    if seed.key_claim and seed.key_claim.strip():  # Check if an explicit non-empty key_claim was passed
        return _strip_loaded_language(seed.key_claim)  # Clean sensational words from the explicit key_claim and return it
    first_sentence = re.split(r"[.!?]", seed.event_description.strip())[0]  # Split event_description on sentence endings and take the first sentence
    words = _strip_loaded_language(first_sentence).split()  # Clean loaded words from that first sentence and split into tokens
    return " ".join(words[:12])  # Return up to the first 12 words as a focused search query


def generate_deterministic_queries(seed: ArticleSeedInput) -> list[str]:  # Rule-based generator that creates multiple distinct search angles without needing an LLM
    """
    Deterministic multi-angle query generator (bina LLM ke bhi hamesha >= 4 distinct queries banata hai):
1. Neutral headline rephrasing
2. Top entities + publication month/year (date anchor)
3. Key-claim factual verification query
4. Entities + core event keywords
5. Broad topic + official report/statement angle
    """  # Docstring listing the 5 query-generation strategies
    entities = [e.strip() for e in seed.entities if e.strip()] or _extract_fallback_entities(  # Use provided non-empty entities, or fall back to auto-extracting proper nouns
        seed.headline, seed.event_description  # Pass headline and description to the fallback extractor if needed
    )
    neutral_headline = _strip_loaded_language(seed.headline)  # Create a de-sensationalized version of the headline
    key_claim = _extract_key_claim(seed)  # Extract the core factual claim string
    date_str = seed.published_at.strftime("%B %Y") if seed.published_at else str(datetime.now().year)  # Format published date as "Month Year", or default to current year

    top_two_entities = " ".join(entities[:2]) if entities else " ".join(neutral_headline.split()[:3])  # Join the top 2 entities, or fall back to the first 3 words of the neutral headline
    desc_keywords = " ".join(_strip_loaded_language(seed.event_description).split()[:8])  # Take the first 8 neutral words from the event description as context keywords

    candidates = [  # Build a list of 5 candidate search queries targeting different retrieval angles
        # Query 1: Neutral rephrasing of headline
        neutral_headline,  # Angle 1: Direct neutral headline search
        # Query 2: Entity + Date
        f"{top_two_entities} {date_str}".strip(),  # Angle 2: Main entities anchored to the publication month/year
        # Query 3: Key-claim query
        key_claim,  # Angle 3: Specific factual claim check
        # Query 4: Entity + Event context
        f"{top_two_entities} {desc_keywords}".strip(),  # Angle 4: Main entities combined with event summary keywords
        # Query 5: Official statement / report coverage query
        f"{top_two_entities} official statement report {date_str}".strip(),  # Angle 5: Official reports or statements around that timeframe
    ]

    # Deduplicate (case-insensitive) aur empty strings hatao
    distinct_queries: list[str] = []  # Final list to hold clean, unique queries
    seen_lower: set[str] = set()  # Set to track lowercase versions of queries for case-insensitive deduplication
    for q in candidates:  # Iterate through all 5 candidate queries
        norm = re.sub(r"\s+", " ", q).strip()  # Collapse multiple consecutive spaces into a single space and trim
        if len(norm) >= 4 and norm.lower() not in seen_lower:  # Keep only queries at least 4 chars long that haven't been added yet
            seen_lower.add(norm.lower())  # Record lowercase query as seen
            distinct_queries.append(norm)  # Add the normalized unique query to the final list

    return distinct_queries  # Return the deduplicated list of deterministic queries


async def build_search_queries(  # Main entry point combining optional LLM query generation with deterministic fallback
    seed: ArticleSeedInput,  # Input article metadata
    *,  # Enforce keyword-only arguments after seed
    llm_rewriter: LlmQueryRewriter | None = None,  # Optional async LLM function to generate smart search queries
    max_queries: int = 5,  # Maximum number of final search queries to return (defaults to 5)
) -> list[str]:  # Returns a list of final search query strings
    """
    Optional LLM query rewrite chalata hai; agar LLM fail ho, timeout ho, ya disabled ho,
    toh deterministic generator par fallback karke >= 4 distinct queries guarantee karta hai.
    """  # Docstring explaining resilience and fallback guarantees
    deterministic = generate_deterministic_queries(seed)  # Always pre-generate deterministic queries first as a reliable baseline

    if llm_rewriter is None:  # If no LLM rewriter function was supplied
        return deterministic[:max_queries]  # Return up to max_queries from the deterministic generator immediately

    try:  # Attempt to generate enhanced queries using the async LLM rewriter
        llm_queries = await llm_rewriter(seed.headline, seed.entities, seed.event_description)  # Call the external LLM rewriter asynchronously
        merged: list[str] = []  # List to hold prioritized LLM queries followed by deterministic backup queries
        seen: set[str] = set()  # Set for case-insensitive deduplication across both sources
        for q in [*(llm_queries or []), *deterministic]:  # Put LLM queries first, followed by deterministic queries to guarantee enough results
            norm = re.sub(r"\s+", " ", q).strip()  # Normalize internal whitespace and trim edges
            if len(norm) >= 4 and norm.lower() not in seen:  # Filter out short/empty strings and duplicates
                seen.add(norm.lower())  # Mark normalized query as seen
                merged.append(norm)  # Append unique query to merged list
        return merged[:max_queries]  # Return at most max_queries unique search queries
    except Exception:  # Catch any LLM error (API failure, rate limit, timeout, bad output)
        # LLM fail hone par pipeline kabhi nahi rukegi — deterministic fallback return hoga
        return deterministic[:max_queries]  # Gracefully fall back to the deterministic queries without crashing