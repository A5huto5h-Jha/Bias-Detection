from fastapi.testclient import TestClient
import pytest

from backend.api.routes import investigations as inv_routes
from backend.ingestion.errors import UnsafeUrlError
from backend.ingestion.fetcher import FetchResult
from backend.main import app
from backend.retrieval.browser import render_page_html

client = TestClient(app)

SAMPLE_HTML = """
<!doctype html>
<html>
<head>
  <title>City Council Passes Grid Modernization Plan</title>
  <meta property="og:site_name" content="Civic Wire" />
  <meta name="author" content="Maya Lin" />
  <meta property="article:published_time" content="2026-12-05T10:00:00Z" />
  <link rel="canonical" href="https://civicwire.example.org/grid-plan" />
</head>
<body>
  <article>
    <h1>City Council Passes Grid Modernization Plan</h1>
    <p>Lawmakers approved a multi-year modernization package aimed at expanding neighborhood microgrids and battery storage hubs across the metropolitan area.</p>
    <p>Utility planners said the initial rollout will prioritize high-demand transit corridors and municipal emergency facilities before residential feeder upgrades begin next spring.</p>
    <p>Independent oversight reports will be published quarterly to track procurement milestones and cost benchmarks.</p>
  </article>
</body>
</html>
"""


def test_url_investigation_runs_day2_extraction_pipeline(monkeypatch):
    async def fake_fetch_html(url: str) -> FetchResult:
        return FetchResult(
            requested_url=url,
            final_url="https://civicwire.example.org/grid-plan",
            status_code=200,
            content_type="text/html",
            html=SAMPLE_HTML,
            redirect_chain=[],
        )

    monkeypatch.setattr(inv_routes._SHARED_FETCHER, "fetch_html", fake_fetch_html)

    create_resp = client.post(
        "/investigations",
        json={"input_type": "url", "submitted_url": "https://civicwire.example.org/grid-plan?utm_source=test"},
    )
    assert create_resp.status_code == 201
    created = create_resp.json()
    assert created["status"] == "queued"

    get_resp = client.get(f"/investigations/{created['id']}")
    assert get_resp.status_code == 200
    data = get_resp.json()
    assert data["status"] == "done"
    assert data["progress"] == 100
    assert len(data["evidence"]) == 1

    ev = data["evidence"][0]
    assert ev["modality"] == "text"
    assert ev["source_reference"] == "https://civicwire.example.org/grid-plan"
    assert ev["location_within_source"]["title"] == "City Council Passes Grid Modernization Plan"
    assert ev["location_within_source"]["author"] == "Maya Lin"
    assert ev["location_within_source"]["publisher"] == "Civic Wire"
    assert ev["location_within_source"]["extraction_status"] == "static"
    assert "microgrids" in ev["text"]

    list_resp = client.get("/investigations")
    assert list_resp.status_code == 200
    assert any(item["id"] == created["id"] for item in list_resp.json())


def test_url_investigation_records_ssrf_error_cleanly(monkeypatch):
    async def fake_fetch_html(url: str) -> FetchResult:
        raise UnsafeUrlError("Blocked non-public IP '127.0.0.1'")

    monkeypatch.setattr(inv_routes._SHARED_FETCHER, "fetch_html", fake_fetch_html)

    create_resp = client.post(
        "/investigations",
        json={"input_type": "url", "submitted_url": "http://127.0.0.1:8000/health"},
    )
    assert create_resp.status_code == 201
    inv_id = create_resp.json()["id"]

    get_resp = client.get(f"/investigations/{inv_id}")
    assert get_resp.status_code == 200
    data = get_resp.json()
    assert data["status"] == "failed"
    assert "security or robots.txt restrictions" in data["error_message"]


def test_text_investigation_creates_canonical_evidence():
    create_resp = client.post(
        "/investigations",
        json={
            "input_type": "text",
            "submitted_text": "Transit Headline\n\nOfficials confirmed phase one begins next month.",
        },
    )
    assert create_resp.status_code == 201
    inv_id = create_resp.json()["id"]

    get_resp = client.get(f"/investigations/{inv_id}")
    assert get_resp.status_code == 200
    data = get_resp.json()
    assert data["status"] == "done"
    assert len(data["evidence"]) == 1
    assert data["evidence"][0]["location_within_source"]["title"] == "Transit Headline"
    assert data["evidence"][0]["location_within_source"]["extraction_path"] == "direct_text"


JS_SHELL_HTML = "<html><head><title>JS Article</title></head><body><div id='root'>Loading...</div></body></html>"
RENDERED_HTML = """
<!doctype html>
<html>
<head>
  <title>Client Rendered Report</title>
  <meta property="og:site_name" content="Modern News" />
  <meta name="author" content="Priya Nair" />
  <meta property="article:published_time" content="2026-12-06T06:00:00Z" />
</head>
<body>
  <div id="CybotCookiebotDialog" class="consent-modal">We use cookies and partner trackers. Accept all cookies.</div>
  <article>
    <h1>Client Rendered Report</h1>
    <p>Engineers deployed upgraded battery inverters across three regional substations to improve grid resilience during peak evening demand.</p>
    <p>Municipal regulators confirmed that automated telemetry cut outage restoration times in half compared with last winter's baseline.</p>
    <p>Additional field audits are scheduled for next quarter to validate long-duration storage dispatch curves.</p>
  </article>
</body>
</html>
"""


def test_js_shell_triggers_headless_fallback_and_strips_consent(monkeypatch):
    async def fake_fetch_html(url: str) -> FetchResult:
        return FetchResult(
            requested_url=url,
            final_url="https://modern.example.org/spa-story",
            status_code=200,
            content_type="text/html",
            html=JS_SHELL_HTML,
            redirect_chain=[],
        )

    async def fake_render(url: str) -> str:
        return RENDERED_HTML

    monkeypatch.setattr(inv_routes._SHARED_FETCHER, "fetch_html", fake_fetch_html)
    monkeypatch.setattr(inv_routes, "render_page_html", fake_render)

    create_resp = client.post(
        "/investigations",
        json={"input_type": "url", "submitted_url": "https://modern.example.org/spa-story"},
    )
    assert create_resp.status_code == 201
    inv_id = create_resp.json()["id"]

    data = client.get(f"/investigations/{inv_id}").json()
    assert data["status"] == "done"
    ev = data["evidence"][0]
    assert ev["location_within_source"]["extraction_path"] == "rendered"
    assert ev["location_within_source"]["extraction_status"] == "rendered"
    assert ev["location_within_source"]["publisher"] == "Modern News"
    assert "Accept all cookies" not in ev["text"]
    assert "upgraded battery inverters" in ev["text"]


@pytest.mark.anyio
async def test_playwright_renderer_blocks_ssrf_before_launch():
    with pytest.raises(UnsafeUrlError):
        await render_page_html("http://127.0.0.1:8000/health")
