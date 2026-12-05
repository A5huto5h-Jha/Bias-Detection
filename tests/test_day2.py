import httpx
import pytest

from backend.api.schemas.contracts import Modality
from backend.ingestion.article import article_to_canonical_evidence, extract_article
from backend.ingestion.errors import (
    PaywallDetectedError,
    ResponseTooLargeError,
    TooManyRedirectsError,
    UnsafeUrlError,
    UnsupportedContentTypeError,
    UpstreamHttpError,
)
from backend.ingestion.fetcher import SafeAsyncFetcher, validate_public_url
from backend.ingestion.metadata import extract_metadata

# Complete news article ka sample HTML (JSON-LD + Open Graph + cookie banner ke saath)
FULL_STATIC_HTML = """
<!doctype html>
<html>
<head>
  <title>Global Grid Storage Capacity Doubles in 2026</title>
  <meta property="og:site_name" content="Energy Daily" />
  <link rel="canonical" href="https://energydaily.example.org/grid-storage-2026" />
  <script type="application/ld+json">
  {
    "@context": "https://schema.org",
    "@type": "NewsArticle",
    "headline": "Global Grid Storage Capacity Doubles in 2026",
    "datePublished": "2026-12-05T07:30:00+05:30",
    "author": {"@type": "Person", "name": "Aarav Sharma"},
    "publisher": {"@type": "Organization", "name": "Energy Daily"}
  }
  </script>
</head>
<body>
  <div id="onetrust-consent-sdk" class="cookie-banner">Accept all cookies to continue browsing our site.</div>
  <article>
    <h1>Global Grid Storage Capacity Doubles in 2026</h1>
    <p>Utility-scale battery storage installations doubled across major power grids this year, driven by falling lithium-iron-phosphate pack costs and streamlined interconnection queues.</p>
    <p>Grid operators reported that four-hour battery systems significantly reduced evening peak fossil generation while stabilizing wholesale electricity prices during heatwaves.</p>
    <p>Industry analysts expect annual deployments to expand another forty percent next year as domestic manufacturing plants reach full capacity.</p>
  </article>
</body>
</html>
"""

# JS-heavy Single Page App (SPA) ka khali shell HTML
JS_SHELL_HTML = "<html><head><title>SPA App</title></head><body><div id='root'>Loading...</div></body></html>"


# Test 1: Check karta hai ki localhost, private IPs, aur galat schemes block hon
@pytest.mark.anyio
@pytest.mark.parametrize(
    "bad_url",
    [
        "file:///etc/passwd",
        "ftp://example.org/archive.zip",
        "http://localhost:8000/health",
        "http://127.0.0.1:5432/",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.1.2.3/internal",
        "http://192.168.0.10/admin",
    ],
)
async def test_ssrf_blocks_private_loopback_and_bad_schemes(bad_url: str):
    with pytest.raises(UnsafeUrlError) as exc_info:
        await validate_public_url(bad_url)
    assert exc_info.value.user_message


# Test 2: Check karta hai ki agar public URL redirect hokar 127.0.0.1 par bheje toh wo bhi block ho
@pytest.mark.anyio
async def test_redirect_rechecks_ssrf_and_blocks_internal_hop(monkeypatch):
    async def fake_validate(url: str) -> str:
        if "127.0.0.1" in url:
            raise UnsafeUrlError("Blocked redirect to loopback 127.0.0.1")
        return url

    monkeypatch.setattr("backend.ingestion.fetcher.validate_public_url", fake_validate)

    # Fake server jo 302 redirect dekar 127.0.0.1 par bhejta hai
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            return httpx.Response(404)
        return httpx.Response(302, headers={"Location": "http://127.0.0.1:8000/secret"})

    fetcher = SafeAsyncFetcher(min_domain_interval=0.0)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(UnsafeUrlError, match="127.0.0.1"):
            await fetcher.fetch_html("https://public.example.org/start", client=client)


# Test 3: Check karta hai ki robots.txt disallowed path ko roke aur cache kaam kare
@pytest.mark.anyio
async def test_robots_txt_disallow_and_caching(monkeypatch):
    monkeypatch.setattr("backend.ingestion.fetcher.validate_public_url", lambda url: _async_return(url))
    robots_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal robots_calls
        if request.url.path == "/robots.txt":
            robots_calls += 1
            return httpx.Response(200, text="User-agent: *\nDisallow: /blocked/\n")
        return httpx.Response(200, text=FULL_STATIC_HTML, headers={"content-type": "text/html"})

    fetcher = SafeAsyncFetcher(min_domain_interval=0.0)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        # Pehli request /blocked/ par hai -> block honi chahiye
        with pytest.raises(UnsafeUrlError):
            await fetcher.fetch_html("https://news.example.org/blocked/item-1", client=client)
        # Doosri request /allowed/ par hai -> cache se robots.txt padhega (robots_calls 1 hi rahega)
        res = await fetcher.fetch_html("https://news.example.org/allowed/item-2", client=client)
        assert res.status_code == 200
        assert robots_calls == 1


# Test 4: Har typed error class (redirect loop, 404, PDF content-type, >max_bytes) ko verify karta hai
@pytest.mark.anyio
async def test_typed_errors_have_user_readable_messages(monkeypatch):
    monkeypatch.setattr("backend.ingestion.fetcher.validate_public_url", lambda url: _async_return(url))

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            return httpx.Response(404)
        if request.url.path == "/loop":
            return httpx.Response(302, headers={"Location": "https://news.example.org/loop"})
        if request.url.path == "/not-found":
            return httpx.Response(404)
        if request.url.path == "/pdf":
            return httpx.Response(200, content=b"%PDF-1.4", headers={"content-type": "application/pdf"})
        if request.url.path == "/huge":
            return httpx.Response(200, content=b"x" * 2048, headers={"content-type": "text/html"})
        return httpx.Response(200, text=FULL_STATIC_HTML, headers={"content-type": "text/html"})

    fetcher = SafeAsyncFetcher(max_redirects=2, max_bytes=1024, min_domain_interval=0.0)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(TooManyRedirectsError) as e1:
            await fetcher.fetch_html("https://news.example.org/loop", client=client)
        assert "redirected too many times" in e1.value.user_message

        with pytest.raises(UpstreamHttpError) as e2:
            await fetcher.fetch_html("https://news.example.org/not-found", client=client)
        assert "HTTP 404" in e2.value.user_message

        with pytest.raises(UnsupportedContentTypeError) as e3:
            await fetcher.fetch_html("https://news.example.org/pdf", client=client)
        assert "application/pdf" in e3.value.user_message

        with pytest.raises(ResponseTooLargeError) as e4:
            await fetcher.fetch_html("https://news.example.org/huge", client=client)
        assert "too large" in e4.value.user_message


# Test 5: Check karta hai ki Playwright fallback sirf JS-heavy page par chale, static page par nahi
@pytest.mark.anyio
async def test_fallback_triggers_only_on_js_heavy_page_and_strips_cookie_banner(monkeypatch):
    monkeypatch.setattr("backend.ingestion.fetcher.validate_public_url", lambda url: _async_return(url))

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            return httpx.Response(404)
        if request.url.path == "/js-page":
            return httpx.Response(200, text=JS_SHELL_HTML, headers={"content-type": "text/html"})
        return httpx.Response(200, text=FULL_STATIC_HTML, headers={"content-type": "text/html"})

    fetcher = SafeAsyncFetcher(min_domain_interval=0.0)
    renderer_called = 0

    async def fake_playwright_renderer(url: str) -> str:
        nonlocal renderer_called
        renderer_called += 1
        return FULL_STATIC_HTML

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        orig_fetch = fetcher.fetch_html
        monkeypatch.setattr(fetcher, "fetch_html", lambda u: orig_fetch(u, client=client))

        # 1. Static page par Playwright renderer bilkul nahi chalna chahiye
        static_art = await extract_article(
            "https://news.example.org/static?utm_source=x",
            fetcher=fetcher,
            headless_renderer=fake_playwright_renderer,
        )
        assert static_art.extraction_path == "static"
        assert static_art.extraction_status == "static"
        assert renderer_called == 0
        assert "Accept all cookies" not in static_art.content
        assert static_art.author == "Aarav Sharma"
        assert static_art.published_at is not None and static_art.published_at.tzinfo is not None

        # 2. JS-shell page par Playwright renderer trigger hona chahiye
        rendered_art = await extract_article(
            "https://news.example.org/js-page",
            fetcher=fetcher,
            headless_renderer=fake_playwright_renderer,
        )
        assert rendered_art.extraction_path == "rendered"
        assert rendered_art.extraction_status == "rendered"
        assert renderer_called == 1

        # CanonicalEvidence conversion check
        evidence = article_to_canonical_evidence(rendered_art)
        assert evidence.modality == Modality.TEXT
        assert len(evidence.content_hash) == 64


# Test 6: Check karta hai ki missing metadata fields explicitly None return karein
def test_metadata_explicit_nulls_for_missing_fields():
    minimal_html = "<html><head><title>Only Title Present</title></head><body><p>Body</p></body></html>"
    meta = extract_metadata(minimal_html, "https://example.org/minimal")
    assert meta.title == "Only Title Present"
    assert meta.author is None
    assert meta.published_at is None
    assert meta.publisher is None


# Test 7: Check karta hai ki paywall detect hone par status 'partial' rahe aur bypass na ho
@pytest.mark.anyio
async def test_paywall_marked_partial_and_raises_typed_error_when_requested(monkeypatch):
    monkeypatch.setattr("backend.ingestion.fetcher.validate_public_url", lambda url: _async_return(url))
    paywall_html = """
    <html><head><title>Subscriber Report</title></head>
    <body><article><p>Preview paragraph.</p><p>Subscribe to continue reading this report.</p></article></body></html>
    """

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            return httpx.Response(404)
        return httpx.Response(200, text=paywall_html, headers={"content-type": "text/html"})

    fetcher = SafeAsyncFetcher(min_domain_interval=0.0)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        orig_fetch = fetcher.fetch_html
        monkeypatch.setattr(fetcher, "fetch_html", lambda u: orig_fetch(u, client=client))

        art = await extract_article("https://news.example.org/paywalled", fetcher=fetcher)
        assert art.extraction_status == "partial"

        with pytest.raises(PaywallDetectedError) as exc_info:
            await extract_article("https://news.example.org/paywalled", fetcher=fetcher, raise_on_paywall=True)
        assert "behind a paywall" in exc_info.value.user_message


async def _async_return(val):
    return val