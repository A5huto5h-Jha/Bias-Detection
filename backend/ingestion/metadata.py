import json
from dataclasses import dataclass
from datetime import datetime, timezone
from urllib.parse import parse_qsl, urlencode, urljoin, urlparse, urlunparse

from bs4 import BeautifulSoup

# URL se hatane wale marketing/tracking parameters
TRACKING_PARAMS = {
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "utm_term",
    "utm_content",
    "fbclid",
    "gclid",
    "ref",
    "source",
}


# Extracted metadata ka clean structure (koi field na mile toh explicit None rahega)
@dataclass
class ExtractedMetadata:
    title: str | None = None
    author: str | None = None
    published_at: datetime | None = None
    publisher: str | None = None
    canonical_url: str | None = None


def parse_timezone_aware_date(raw_date: str | None) -> datetime | None:
    """Date string ko parse karke timezone-aware UTC datetime object banata hai."""
    if not raw_date or not isinstance(raw_date, str):
        return None
    cleaned = raw_date.strip()
    if not cleaned:
        return None
    try:
        # 'Z' ko '+00:00' mein badlo taaki Python ka fromisoformat easily parse kar sake
        dt = datetime.fromisoformat(cleaned.replace("Z", "+00:00"))
        # Agar date mein timezone nahi tha, toh UTC assume karo; warna UTC mein convert karo
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def clean_canonical_url(raw_url: str, base_url: str) -> str:
    """Relative canonical link ko full URL banata hai aur utm/tracking query params hatata hai."""
    absolute = urljoin(base_url, raw_url.strip())
    parsed = urlparse(absolute)
    clean_query = [(k, v) for k, v in parse_qsl(parsed.query) if k.lower() not in TRACKING_PARAMS]
    normalized = parsed._replace(
        scheme=parsed.scheme.lower(),
        netloc=parsed.netloc.lower(),
        query=urlencode(clean_query, doseq=True),
        fragment="",
    )
    return urlunparse(normalized)


def _extract_from_json_ld(soup: BeautifulSoup) -> dict[str, str | None]:
    """HTML ke <script type='application/ld+json'> blocks se structured article metadata nikalta hai."""
    result: dict[str, str | None] = {
        "title": None,
        "author": None,
        "date": None,
        "publisher": None,
        "canonical_url": None,
    }

    for script in soup.find_all("script", type="application/ld+json"):
        raw = script.string or ""
        if not raw.strip():
            continue
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            continue

        # JSON-LD kabhi list hota hai, kabhi dict, aur kabhi '@graph' ke andar nested hota hai
        nodes: list[dict] = []
        if isinstance(payload, list):
            nodes.extend(item for item in payload if isinstance(item, dict))
        elif isinstance(payload, dict):
            if "@graph" in payload and isinstance(payload["@graph"], list):
                nodes.extend(item for item in payload["@graph"] if isinstance(item, dict))
            else:
                nodes.append(payload)

        for node in nodes:
            node_type = str(node.get("@type", ""))
            # Sirf Article/NewsArticle type ke JSON-LD blocks padho (Organization/Breadcrumb skip karo)
            if not any(t in node_type for t in ("Article", "NewsArticle", "ReportageNewsArticle", "BlogPosting")):
                continue

            if not result["title"]:
                result["title"] = (node.get("headline") or node.get("name") or "").strip() or None

            if not result["date"]:
                result["date"] = (node.get("datePublished") or node.get("dateCreated") or "").strip() or None

            # Author kabhi dict hota hai {"name": "..."}, kabhi list of dicts, aur kabhi plain string
            if not result["author"]:
                author_val = node.get("author")
                if isinstance(author_val, dict):
                    result["author"] = (author_val.get("name") or "").strip() or None
                elif isinstance(author_val, list) and author_val:
                    first = author_val[0]
                    if isinstance(first, dict):
                        result["author"] = (first.get("name") or "").strip() or None
                    elif isinstance(first, str):
                        result["author"] = first.strip() or None
                elif isinstance(author_val, str):
                    result["author"] = author_val.strip() or None

            # Publisher ka naam nikalo
            if not result["publisher"]:
                pub_val = node.get("publisher")
                if isinstance(pub_val, dict):
                    result["publisher"] = (pub_val.get("name") or "").strip() or None
                elif isinstance(pub_val, str):
                    result["publisher"] = pub_val.strip() or None

            # Canonical URL (mainEntityOfPage) nikalo
            if not result["canonical_url"]:
                main_entity = node.get("mainEntityOfPage")
                if isinstance(main_entity, dict):
                    result["canonical_url"] = (main_entity.get("@id") or main_entity.get("url") or "").strip() or None
                elif isinstance(main_entity, str):
                    result["canonical_url"] = main_entity.strip() or None

    return result


def _extract_from_open_graph(soup: BeautifulSoup) -> dict[str, str | None]:
    """Open Graph (<meta property='og:...'>), standard meta tags, aur <link rel='canonical'> padhta hai."""

    def meta_content(*keys: str) -> str | None:
        for key in keys:
            tag = soup.find("meta", attrs={"property": key}) or soup.find("meta", attrs={"name": key})
            if tag and tag.get("content"):
                val = tag["content"].strip()
                if val:
                    return val
        return None

    canonical_tag = soup.find("link", rel=lambda r: r and "canonical" in r)
    canonical_href = canonical_tag["href"].strip() if canonical_tag and canonical_tag.get("href") else None

    return {
        "title": meta_content("og:title", "twitter:title"),
        "author": meta_content("author", "article:author", "byl"),
        "date": meta_content("article:published_time", "og:published_time", "pubdate", "date"),
        "publisher": meta_content("og:site_name", "application-name"),
        "canonical_url": canonical_href or meta_content("og:url"),
    }


def extract_metadata(
    html: str,
    page_url: str,
    trafilatura_meta: dict | None = None,
) -> ExtractedMetadata:
    """Teeno sources (JSON-LD > Open Graph > Trafilatura) ko merge karta hai; missing fields = None."""
    soup = BeautifulSoup(html, "lxml")
    json_ld = _extract_from_json_ld(soup)
    og = _extract_from_open_graph(soup)
    traf = trafilatura_meta or {}
    html_title = soup.title.string.strip() if soup.title and soup.title.string else None

    # Priority order: 1. JSON-LD (sabse reliable) -> 2. Open Graph -> 3. Trafilatura -> None
    title = json_ld["title"] or og["title"] or (traf.get("title") or "").strip() or html_title or None
    author = json_ld["author"] or og["author"] or (traf.get("author") or "").strip() or None
    publisher = json_ld["publisher"] or og["publisher"] or (traf.get("sitename") or "").strip() or None

    raw_date = json_ld["date"] or og["date"] or traf.get("date")
    published_at = parse_timezone_aware_date(raw_date)

    raw_canonical = json_ld["canonical_url"] or og["canonical_url"] or page_url
    canonical_url = clean_canonical_url(raw_canonical, page_url)

    return ExtractedMetadata(
        title=title,
        author=author,
        published_at=published_at,
        publisher=publisher,
        canonical_url=canonical_url,
    )
