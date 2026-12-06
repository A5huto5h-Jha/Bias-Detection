from dataclasses import dataclass
from urllib.parse import urlparse

from backend.retrieval.search_provider import SearchHit

# Documented inclusion rule (Hour 3 requirement):
CURATED_DOMAIN_INCLUSION_RULE = """
Curated Publisher Inclusion Rule (FramingLens v0.1):
1. Verifiable Editorial Masthead: Outlet must publish a public editorial policy, ownership disclosure, and corrections policy URL.
2. Active Registry Status: Publisher must exist in the `publishers` table with `is_active = True` (disabled outlets are filtered out).
3. Domain Normalization: Subdomains (e.g., `www.reuters.com`, `edition.cnn.com`, `m.thehindu.com`) match their registered apex domain (`reuters.com`, `cnn.com`, `thehindu.com`), excluding user-generated subdomains (e.g., `*.blogspot.com`).
4. Geographic & Outlet Diversity: Registry spans wire services, public broadcasters, national newspapers, and regional outlets across multiple regions so retrieval never relies on a single outlet type.
"""


# Registry se load hone wala active publisher record
@dataclass
class RegisteredPublisher:
    id: str
    name: str
    domain: str
    region: str
    outlet_type: str  # e.g., "wire", "public_broadcaster", "newspaper", "digital_native"
    is_active: bool = True


# Filter pass karne ke baad labeled search hit
@dataclass
class LabeledSearchHit:
    hit: SearchHit
    publisher_id: str
    publisher_name: str
    registered_domain: str
    region: str
    outlet_type: str


# Filter ka audit output: kept hits + dropped count + dropped domains list
@dataclass
class FilterAuditResult:
    kept: list[LabeledSearchHit]
    dropped_unregistered_count: int
    dropped_domains: list[str]


def normalize_domain(url_or_domain: str) -> str:
    """URL ya hostname se lowercase domain nikalta hai (www./m. prefixes hata kar)."""
    raw = url_or_domain.strip().lower()
    if "://" in raw:
        host = urlparse(raw).hostname or ""
    else:
        host = raw.split("/")[0].split(":")[0]
    for prefix in ("www.", "m.", "amp."):
        if host.startswith(prefix):
            host = host[len(prefix):]
    return host


def filter_and_label_hits(
    hits: list[SearchHit],
    registry: list[RegisteredPublisher],
) -> FilterAuditResult:
    """
    Curated Source Registry Filter:
    - Sirf active registered domains ke results rakhta hai
    - Har result ko outlet_type, region, aur publisher_name se label karta hai
    - Unregistered ya disabled domains ko drop karke unka exact count return karta hai
    """
    active_by_domain: dict[str, RegisteredPublisher] = {
        normalize_domain(pub.domain): pub for pub in registry if pub.is_active
    }

    kept: list[LabeledSearchHit] = []
    dropped_domains: list[str] = []

    for hit in hits:
        host = normalize_domain(hit.url)
        if not host:
            dropped_domains.append("<invalid-url>")
            continue

        # Exact domain match ya valid subdomain match check karo (e.g., 'edition.cnn.com' -> 'cnn.com')
        matched_pub = active_by_domain.get(host)
        if matched_pub is None:
            for reg_domain, pub in active_by_domain.items():
                if host.endswith(f".{reg_domain}"):
                    matched_pub = pub
                    break

        if matched_pub is None:
            dropped_domains.append(host)
            continue

        hit.source_domain = matched_pub.domain
        kept.append(
            LabeledSearchHit(
                hit=hit,
                publisher_id=matched_pub.id,
                publisher_name=matched_pub.name,
                registered_domain=matched_pub.domain,
                region=matched_pub.region,
                outlet_type=matched_pub.outlet_type,
            )
        )

    return FilterAuditResult(
        kept=kept,
        dropped_unregistered_count=len(dropped_domains),
        dropped_domains=dropped_domains,
    )