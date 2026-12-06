import hashlib
import json
import logging
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timezone

import trafilatura
from bs4 import BeautifulSoup

from backend.api.schemas.contracts import CanonicalEvidence, Modality
from backend.ingestion.errors import PaywallDetectedError, UnsafeUrlError
from backend.ingestion.fetcher import SafeAsyncFetcher
from backend.ingestion.metadata import ExtractedMetadata, extract_metadata

logger = logging.getLogger("framinglens.article")

# Agar static HTTPX se 350 characters se kam text nikle, tabhi Playwright fallback chalega
MIN_STATIC_TEXT_CHARS = 350

# Cookie aur GDPR consent popups ke CSS selectors jinhe text nikalne se pehle DOM se hatana hai
CONSENT_SELECTORS = (
    "[id*='cookie' i]",
    "[class*='cookie' i]",
    "[id*='consent' i]",
    "[class*='consent' i]",
    "[id*='gdpr' i]",
    "[class*='gdpr' i]",
    "[id*='onetrust' i]",
    "[class*='onetrust' i]",
    "[id*='CybotCookiebot' i]",
    "[id*='didomi' i]",
    "[class*='didomi' i]",
    "[id*='sp_message' i]",
    "[class*='sp_message' i]",
    "[class*='fc-consent' i]",
    "[id*='truste' i]",
    "[class*='privacy-banner' i]",
    "[aria-label*='cookie' i]",
    "[aria-label*='consent' i]",
)

# Paywall phrases — sirf detect karke 'partial' mark karte hain, kabhi bypass nahi karte
PAYWALL_PHRASES = (
    "subscribe to continue reading",
    "subscription required",
    "already a subscriber? log in",
    "create a free account to continue",
    "this article is for subscribers only",
    "unlock this article",
)

# Person B ke Playwright renderer function ka type signature
HeadlessRenderer = Callable[[str], Awaitable[str]]


# Full extraction pipeline ka output structure
@dataclass
class ExtractedArticle:
    requested_url: str
    final_url: str
    canonical_url: str
    title: str | None
    author: str | None
    publisher: str | None
    published_at: datetime | None
    content: str
    extraction_path: str        # "static" (HTTPX) ya "rendered" (Playwright)
    extraction_status: str      # "static", "rendered", "partial", ya "failed"
    content_hash: str           # Duplicate articles pehchanne ke liye SHA-256 hash
    extraction_confidence: float


def strip_consent_banners(html: str) -> str:
    """Cookie/GDPR consent popups ko HTML se remove karta hai taaki article text pollute na ho."""
    soup = BeautifulSoup(html, "lxml")
    for selector in CONSENT_SELECTORS:
        for el in soup.select(selector):
            # Sirf chhote banner/modal containers hatao (<1200 chars), galti se poora <article> ya <body> nahi
            if el.name not in {"html", "body", "main", "article"} and len(el.get_text(strip=True)) < 1200:
                el.decompose()
    return str(soup)


def extract_with_beautifulsoup_baseline(html: str) -> str:
    """Hour 2 comparison ke liye simple BeautifulSoup baseline (saare <p> tags jodta hai)."""
    cleaned_html = strip_consent_banners(html)
    soup = BeautifulSoup(cleaned_html, "lxml")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()
    paragraphs = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
    return "\n\n".join(p for p in paragraphs if p)


def extract_with_trafilatura(html: str, url: str) -> tuple[str, dict]:
    """Trafilatura se navbar/ads hata kar clean main article text aur metadata dictionary nikalta hai."""
    cleaned_html = strip_consent_banners(html)
    raw_json = trafilatura.extract(
        cleaned_html,
        url=url,
        output_format="json",
        include_comments=False,
        include_tables=False,
        favor_precision=True,
    )
    if not raw_json:
        return "", {}
    meta = json.loads(raw_json)
    text = (meta.get("text") or "").strip()
    return text, meta


def detect_paywall(html: str, extracted_text: str) -> bool:
    """Check karta hai ki article paywall ke peeche locked hai ya nahi (bina bypass kiye)."""
    lower_html = html.lower()
    lower_text = extracted_text.lower()

    # 1. Text ya HTML mein paywall phrases check karo
    if any(phrase in lower_text or phrase in lower_html for phrase in PAYWALL_PHRASES):
        return True

    # 2. JSON-LD schema mein "isAccessibleForFree": false check karo
    soup = BeautifulSoup(html, "lxml")
    for script in soup.find_all("script", type="application/ld+json"):
        raw = script.string or ""
        if '"isAccessibleForFree"' in raw:
            try:
                data = json.loads(raw)
                items = data if isinstance(data, list) else [data]
                for item in items:
                    if isinstance(item, dict) and str(item.get("isAccessibleForFree")).lower() == "false":
                        return True
            except json.JSONDecodeError:
                if '"isaccessibleforfree":false' in raw.lower().replace(" ", ""):
                    return True

    return False


def compute_content_hash(text: str) -> str:
    """Extra spaces hata kar text ka unique SHA-256 fingerprint banata hai."""
    normalized = re.sub(r"\s+", " ", text).strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


async def extract_article(
    url: str,
    *,
    fetcher: SafeAsyncFetcher | None = None,
    headless_renderer: HeadlessRenderer | None = None,
    raise_on_paywall: bool = False,
) -> ExtractedArticle:
    """
    Day 2 Main Extraction Pipeline:
    1. SafeAsyncFetcher se page fetch karo (SSRF + redirect guard + rate limit + robots.txt)
    2. Trafilatura se main text nikalo (cookie banners hatane ke baad)
    3. Fallback rule: agar static text < 350 chars hai toh Playwright headless renderer chalao
    4. Metadata extract karo (JSON-LD > Open Graph > Trafilatura)
    5. Paywall check karo (milne par 'partial' mark karo, bypass kabhi mat karo)
    """
    active_fetcher = fetcher or SafeAsyncFetcher()
    fetch_res = await active_fetcher.fetch_html(url)

    html = fetch_res.html
    extraction_path = "static"
    text, traf_meta = extract_with_trafilatura(html, fetch_res.final_url)

    # Fallback rule: sirf tab Playwright renderer chalao jab static extraction se bahut kam text mila ho
    if len(text) < MIN_STATIC_TEXT_CHARS and headless_renderer is not None:
        try:
            rendered_html = await headless_renderer(fetch_res.final_url)
            rendered_text, rendered_meta = extract_with_trafilatura(rendered_html, fetch_res.final_url)
            # Agar rendered HTML se zyada text mila toh usko adopt karo aur path 'rendered' record karo
            if len(rendered_text) > len(text):
                html = rendered_html
                text = rendered_text
                traf_meta = rendered_meta
                extraction_path = "rendered"
        except UnsafeUrlError:
            raise
        except Exception as exc:
            logger.warning(
                "headless_fallback_failed",
                extra={"url": fetch_res.final_url, "reason": str(exc)},
            )
            if not text:
                raise

    is_paywalled = detect_paywall(html, text)
    if is_paywalled and raise_on_paywall:
        raise PaywallDetectedError(fetch_res.final_url, partial_text=text)

    if not text:
        raise ValueError(f"No readable article text could be extracted from {fetch_res.final_url}")

    meta: ExtractedMetadata = extract_metadata(html, fetch_res.final_url, traf_meta)
    is_partial = is_paywalled or len(text) < MIN_STATIC_TEXT_CHARS
    status = "partial" if is_partial else extraction_path
    confidence = 0.55 if is_partial else (0.95 if extraction_path == "static" else 0.85)

    return ExtractedArticle(
        requested_url=url,
        final_url=fetch_res.final_url,
        canonical_url=meta.canonical_url or fetch_res.final_url,
        title=meta.title,
        author=meta.author,
        publisher=meta.publisher,
        published_at=meta.published_at,
        content=text,
        extraction_path=extraction_path,
        extraction_status=status,
        content_hash=compute_content_hash(text),
        extraction_confidence=confidence,
    )


def article_to_canonical_evidence(article: ExtractedArticle) -> CanonicalEvidence:
    """ExtractedArticle ko project ke unified CanonicalEvidence schema mein convert karta hai."""
    return CanonicalEvidence(
        modality=Modality.TEXT,
        text=article.content,
        source_reference=article.canonical_url,
        published_at=article.published_at,
        retrieved_at=datetime.now(timezone.utc),
        location_within_source={
            "char_start": 0,
            "char_end": len(article.content),
            "extraction_path": article.extraction_path,
            "extraction_status": article.extraction_status,
            "title": article.title,
            "author": article.author,
            "publisher": article.publisher,
        },
        extraction_confidence=article.extraction_confidence,
        content_hash=article.content_hash,
    )