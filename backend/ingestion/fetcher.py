import asyncio
import ipaddress
import logging
import socket
import time
from dataclasses import dataclass
from urllib.parse import urljoin,urlparse
from urllib.robotparser import RobotFileParser

import httpx

from backend.ingestion.errors import (
    ResponseTooLargeError,
    TooManyRedirectsError,
    UnsafeUrlError,
    UnsupportedContentTypeError,
    UpstreamHttpError,
    UpstreamTimeoutError,
)


logger = logging.getLogger("framinglens.fetcher")

USER_AGENT = "FramingLensBot/0.1 (+https://framinglens.local/bot)"
ALLOWED_SCHEMES = {"http", "https"}
ALLOWED_CONTENT_TYPES = ("text/html", "application/xhtml+xml")
MAX_REDIRECTS = 5                     # Max 5 redirect hops allow honge
MAX_RESPONSE_BYTES = 5 * 1024 * 1024  # Max 5 MB HTML download limit
ROBOTS_CACHE_TTL_SECONDS = 600        # robots.txt ko 10 minute tak memory mein cache rakho
DEFAULT_MIN_DOMAIN_INTERVAL = 1.0     # Ek hi website par har request ke beech kam se kam 1 second gap


# Fetch successful hone ke baad return hone wala clean result object

@dataclass
class FetchResult:
    requested_url: str
    final_url: str
    status_code: int
    content_type: str
    html: str
    redirect_chain: list[str]


def _is_forbidden_ip(ip_str: str) -> bool:
    """Check karta hai ki IP address localhost (127.0.0.1), private Wi-Fi, ya cloud internal network ka toh nahi."""
    ip = ipaddress.ip_address(ip_str)
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )



async def validate_public_url(url: str) -> str:
    """SSRF Guard: URL scheme check karta hai aur DNS se asli IP nikal kar internal IPs block karta hai."""
    clean_url = url.strip()
    parsed = urlparse(clean_url)

    if parsed.scheme.lower() not in ALLOWED_SCHEMES:
        reason = f"Blocked disallowed URL scheme: '{parsed.scheme}'"
        logger.warning("ssrf_blocked", extra={"url": clean_url, "reason": reason})
        raise UnsafeUrlError(reason)


    if not parsed.hostname:
        reason = "URL missing hostname"
        logger.warning("ssrf_blocked", extra={"url": clean_url, "reason": reason})
        raise UnsafeUrlError(reason)

    # 3. Direct localhost ya .local domains ko yahin rok do
    hostname = parsed.hostname.lower()
    if hostname in {"localhost", "localhost.localdomain"} or hostname.endswith(".local"):
        reason = f"Blocked internal hostname: '{hostname}'"
        logger.warning("ssrf_blocked", extra={"url": clean_url, "reason": reason})
        raise UnsafeUrlError(reason)

    # 4. Async DNS lookup se domain ka asli IP address nikalo
    loop = asyncio.get_running_loop()
    port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
    try:
        addr_infos = await loop.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        reason = f"DNS resolution failed for '{hostname}': {exc}"
        logger.warning("ssrf_dns_failed", extra={"url": clean_url, "reason": reason})
        raise UnsafeUrlError(reason) from exc

    if not addr_infos:
        reason = f"No DNS records returned for '{hostname}'"
        logger.warning("ssrf_dns_empty", extra={"url": clean_url, "reason": reason})
        raise UnsafeUrlError(reason)

    # 5. Har resolved IP ko check karo ki kahin koi domain chhup kar internal IP par point toh nahi kar raha
    for info in addr_infos:
        resolved_ip = info[4][0]
        if _is_forbidden_ip(resolved_ip):
            reason = f"Blocked non-public IP '{resolved_ip}' resolved for host '{hostname}'"
            logger.warning("ssrf_blocked", extra={"url": clean_url, "resolved_ip": resolved_ip, "reason": reason})
            raise UnsafeUrlError(reason)


    return clean_url






class PerDomainRateLimiter:
    """Ek hi website par ek saath bahut saari requests bhejne se rokne ke liye rate limiter."""

    def __init__(self, min_interval_seconds: float = DEFAULT_MIN_DOMAIN_INTERVAL):
        self.min_interval = min_interval_seconds
        self._last_request_time: dict[str, float] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    async def wait_for_slot(self, url: str) -> None:
        # Domain name nikalo (e.g., 'www.bbc.com')
        domain = urlparse(url).netloc.lower()
        # Har domain ka apna async lock hota hai taaki parallel requests queue ho jayein
        lock = self._locks.setdefault(domain, asyncio.Lock())
        async with lock:
            now = time.monotonic()
            last = self._last_request_time.get(domain)
            if last is not None:
                elapsed = now - last
                # Agar pichhli request ko 1 second nahi hua hai, toh bacha hua time sleep karo
                if elapsed < self.min_interval:
                    await asyncio.sleep(self.min_interval - elapsed)
            self._last_request_time[domain] = time.monotonic()





class RobotsTxtCache:
    """Website ki robots.txt file ko download karke memory mein cache rakhta hai."""

    def __init__(self, ttl_seconds: int = ROBOTS_CACHE_TTL_SECONDS):
        self.ttl = ttl_seconds
        # Cache structure: { "https://example.com": (timestamp, RobotFileParser) }
        self._cache: dict[str, tuple[float, RobotFileParser | None]] = {}

    async def check_allowed(self, url: str, client: httpx.AsyncClient) -> None:
        parsed = urlparse(url)
        origin = f"{parsed.scheme.lower()}://{parsed.netloc.lower()}"
        robots_url = f"{origin}/robots.txt"

        now = time.monotonic()
        cached = self._cache.get(origin)
        # Agar cache mein fresh entry hai (10 min se purani nahi), toh wahi use karo
        if cached and (now - cached[0]) < self.ttl:
            parser = cached[1]
        else:
            # Pehle robots_url par bhi SSRF check chalao, phir fetch karke cache mein daalo
            await validate_public_url(robots_url)
            parser = await self._fetch_and_parse(robots_url, client)
            self._cache[origin] = (now, parser)

        # Check karo ki hamare bot ko is URL path ko padhne ki permission hai ya nahi
        if parser is not None and not parser.can_fetch(USER_AGENT, url):
            reason = f"Disallowed by robots.txt at {robots_url} for path '{parsed.path or '/'}'"
            logger.warning("robots_disallowed", extra={"url": url, "robots_url": robots_url, "reason": reason})
            raise UnsafeUrlError(reason)

    async def _fetch_and_parse(self, robots_url: str, client: httpx.AsyncClient) -> RobotFileParser | None:
        rp = RobotFileParser()
        rp.set_url(robots_url)
        try:
            resp = await client.get(robots_url, follow_redirects=False)
            # Agar website robots.txt par 401/403 de rahi hai toh crawl mat karo
            if resp.status_code in {401, 403}:
                reason = f"Access denied ({resp.status_code}) reading {robots_url}"
                logger.warning("robots_denied", extra={"robots_url": robots_url, "reason": reason})
                raise UnsafeUrlError(reason)
            # Agar robots.txt file hi nahi hai (404), toh crawling allowed maani jaati hai
            if resp.status_code >= 400:
                return None
            rp.parse(resp.text.splitlines())
            return rp
        except UnsafeUrlError:
            raise
        except httpx.HTTPError:
            return None





class SafeAsyncFetcher:
    """Main async HTTP fetcher: SSRF guard + redirect re-check + rate limit + robots.txt + size cap."""

    def __init__(
        self,
        *,
        timeout_seconds: float = 15.0,
        max_redirects: int = MAX_REDIRECTS,
        max_bytes: int = MAX_RESPONSE_BYTES,
        min_domain_interval: float = DEFAULT_MIN_DOMAIN_INTERVAL,
    ):
        self.timeout = httpx.Timeout(timeout_seconds, connect=5.0)
        self.max_redirects = max_redirects
        self.max_bytes = max_bytes
        self.rate_limiter = PerDomainRateLimiter(min_interval_seconds=min_domain_interval)
        self.robots_cache = RobotsTxtCache()

    async def fetch_html(self, url: str, client: httpx.AsyncClient | None = None) -> FetchResult:
        owns_client = client is None
        if owns_client:
            client = httpx.AsyncClient(
                timeout=self.timeout,
                headers={"User-Agent": USER_AGENT, "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.8"},
            )

        try:
            current_url = url.strip()
            redirect_chain: list[str] = []

            # Manual redirect loop: taaki har redirect hop par SSRF aur robots.txt dubara check ho sake
            for hop in range(self.max_redirects + 1):
                # Step 1: Har hop par SSRF, rate limit, aur robots.txt check karo
                current_url = await validate_public_url(current_url)
                await self.rate_limiter.wait_for_slot(current_url)
                await self.robots_cache.check_allowed(current_url, client)

                # Step 2: Stream response taaki download beech mein hi roka ja sake agar size 5 MB cross kare
                try:
                    async with client.stream("GET", current_url, follow_redirects=False) as resp:
                        # Agar server 301/302 redirect bheje toh naye Location URL par agle loop mein jao
                        if resp.status_code in {301, 302, 303, 307, 308}:
                            location = resp.headers.get("location")
                            if not location:
                                raise UpstreamHttpError(current_url, resp.status_code)
                            if hop >= self.max_redirects:
                                raise TooManyRedirectsError(url, self.max_redirects)
                            redirect_chain.append(current_url)
                            # Relative redirect (e.g. '/new-path') ko full URL mein badlo
                            current_url = urljoin(current_url, location)
                            continue

                        # Agar 4xx ya 5xx error aaye toh typed UpstreamHttpError raise karo
                        if resp.status_code >= 400:
                            raise UpstreamHttpError(current_url, resp.status_code)

                        # Content-Type check karo: PDF ya image file ko HTML ki tarah mat padho
                        content_type = resp.headers.get("content-type", "").split(";")[0].strip().lower()
                        if content_type and not any(content_type.startswith(ct) for ct in ALLOWED_CONTENT_TYPES):
                            raise UnsupportedContentTypeError(current_url, content_type)

                        # Chunk-by-chunk bytes padho aur 5 MB limit cross hote hi connection band karo
                        chunks: list[bytes] = []
                        total_bytes = 0
                        async for chunk in resp.aiter_bytes():
                            total_bytes += len(chunk)
                            if total_bytes > self.max_bytes:
                                raise ResponseTooLargeError(current_url, self.max_bytes)
                            chunks.append(chunk)

                        encoding = resp.encoding or "utf-8"
                        html = b"".join(chunks).decode(encoding, errors="replace")

                        return FetchResult(
                            requested_url=url,
                            final_url=current_url,
                            status_code=resp.status_code,
                            content_type=content_type or "text/html",
                            html=html,
                            redirect_chain=redirect_chain,
                        )
                except httpx.TimeoutException as exc:
                    raise UpstreamTimeoutError(current_url, exc.__class__.__name__) from exc
                except httpx.HTTPError as exc:
                    raise UpstreamTimeoutError(current_url, str(exc) or exc.__class__.__name__) from exc

            raise TooManyRedirectsError(url, self.max_redirects)
        finally:
            if owns_client:
                await client.aclose()