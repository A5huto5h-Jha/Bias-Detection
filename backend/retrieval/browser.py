import logging
from urllib.parse import urlparse

from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Route, async_playwright

from backend.ingestion.errors import IngestionError, UnsafeUrlError
from backend.ingestion.fetcher import USER_AGENT, validate_public_url

logger = logging.getLogger("framinglens.browser")

DEFAULT_RENDER_TIMEOUT_MS = 15_000
DEFAULT_SETTLE_DELAY_MS = 1_200
SKIPPED_RESOURCE_TYPES = {"media", "font"}


async def render_page_html(
    url: str,
    *,
    timeout_ms: int = DEFAULT_RENDER_TIMEOUT_MS,
    settle_ms: int = DEFAULT_SETTLE_DELAY_MS,
) -> str:
    """
    Playwright headless Chromium fallback renderer for JS-heavy pages.
    Enforces SSRF validation before launch and on every HTTP(S) navigation/sub-request.
    """
    clean_url = await validate_public_url(url)
    host_cache: dict[str, bool] = {}
    blocked_nav_error: UnsafeUrlError | None = None

    async def handle_route(route: Route) -> None:
        nonlocal blocked_nav_error
        req = route.request
        parsed = urlparse(req.url)
        scheme = parsed.scheme.lower()

        if scheme in {"data", "blob", "about"}:
            await route.continue_()
            return

        if scheme not in {"http", "https"}:
            err = UnsafeUrlError(f"Blocked disallowed browser scheme: '{scheme}'")
            if req.is_navigation_request():
                blocked_nav_error = err
            await route.abort("blockedbyclient")
            return

        host_key = f"{scheme}://{parsed.netloc.lower()}"
        allowed = host_cache.get(host_key)
        if allowed is None:
            try:
                await validate_public_url(req.url)
                host_cache[host_key] = True
                allowed = True
            except UnsafeUrlError as exc:
                host_cache[host_key] = False
                allowed = False
                if req.is_navigation_request():
                    blocked_nav_error = exc

        if not allowed:
            await route.abort("blockedbyclient")
            return

        if req.resource_type in SKIPPED_RESOURCE_TYPES:
            await route.abort()
            return

        await route.continue_()

    async with async_playwright() as pw:
        browser = await pw.chromium.launch(headless=True)
        context = await browser.new_context(
            user_agent=USER_AGENT,
            ignore_https_errors=False,
        )
        try:
            page = await context.new_page()
            page.set_default_timeout(timeout_ms)
            await page.route("**/*", handle_route)

            try:
                await page.goto(clean_url, wait_until="domcontentloaded", timeout=timeout_ms)
            except PlaywrightError as exc:
                if blocked_nav_error is not None:
                    raise blocked_nav_error from exc
                raise IngestionError(
                    f"Headless browser failed to load {clean_url}: {exc}",
                    user_message="The page could not be rendered in the headless browser.",
                    status_code=502,
                ) from exc

            if blocked_nav_error is not None:
                raise blocked_nav_error

            # Wait briefly for client-side hydration / XHR without failing on long-lived analytics
            try:
                await page.wait_for_load_state("networkidle", timeout=min(4_000, timeout_ms))
            except PlaywrightError:
                pass

            if settle_ms > 0:
                await page.wait_for_timeout(settle_ms)

            final_page_url = page.url
            if final_page_url.startswith(("http://", "https://")):
                await validate_public_url(final_page_url)

            return await page.content()
        finally:
            await context.close()
            await browser.close()
