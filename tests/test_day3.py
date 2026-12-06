import uuid
from datetime import datetime, timezone

import httpx
import pytest

from backend.database.models import Article, Evidence, Investigation, Publisher, RetrievalRun
from backend.database.session import SessionLocal
from backend.ingestion.fetcher import SafeAsyncFetcher
from backend.retrieval.pipeline import run_reference_retrieval
from backend.retrieval.query_gen import ArticleSeedInput, build_search_queries
from backend.retrieval.search_provider import SearchCache, SearchHit, SearchProvider
from backend.retrieval.source_filter import RegisteredPublisher, filter_and_label_hits


class FakeSearchProvider(SearchProvider):
    provider_name = "fake_tavily"

    def __init__(self, hits_by_query: dict[str, list[SearchHit]], cache: SearchCache | None = None):
        super().__init__(cache=cache)
        self.hits_by_query = hits_by_query
        self.api_calls = 0

    async def _execute_search(self, query: str, max_results: int) -> list[SearchHit]:
        self.api_calls += 1
        return self.hits_by_query.get(query, self.hits_by_query.get("__default__", []))[:max_results]


# Hour 1 Done-When: Query returns results through interface and repeats hit cache
@pytest.mark.anyio
async def test_hour1_search_provider_caches_repeat_queries():
    hit = SearchHit(url="https://reuters.com/world/story-1", title="Story 1", snippet="Snippet 1")
    provider = FakeSearchProvider({"global climate summit": [hit]})

    first = await provider.search("global climate summit")
    assert first.cached is False
    assert len(first.hits) == 1
    assert provider.api_calls == 1

    second = await provider.search("  GLOBAL CLIMATE SUMMIT ")
    assert second.cached is True
    assert len(second.hits) == 1
    assert provider.api_calls == 1


# Hour 2 Done-When: 5 sample articles each produce >= 4 distinct queries (including fallback when LLM fails)
@pytest.mark.anyio
async def test_hour2_five_sample_articles_produce_four_or_more_distinct_queries():
    samples = [
        ArticleSeedInput(
            headline="Central Bank Holds Interest Rates Amid Inflation Concerns",
            entities=["Reserve Bank", "Monetary Policy Committee"],
            event_description="Policymakers voted to maintain benchmark lending rates at 6.5 percent during the quarterly review.",
            published_at=datetime(2026, 12, 1, tzinfo=timezone.utc),
        ),
        ArticleSeedInput(
            headline="Shocking New Report Slams Port Infrastructure Delays",
            entities=["Ministry of Shipping", "National Logistics Board"],
            event_description="Audit findings reveal cargo turnaround times increased by eighteen percent across three coastal terminals.",
            published_at=datetime(2026, 11, 20, tzinfo=timezone.utc),
        ),
        ArticleSeedInput(
            headline="European Grid Operators Expand Cross-Border Solar Transmission",
            entities=["ENTSO-E", "North Sea Grid"],
            event_description="High-voltage interconnectors will link offshore wind farms with southern solar hubs by 2028.",
            published_at=datetime(2026, 12, 4, tzinfo=timezone.utc),
        ),
        ArticleSeedInput(
            headline="Tech Regulator Announces Semiconductor Supply Chain Grant",
            entities=["Semiconductor Mission", "Electronics Ministry"],
            event_description="Approved fabrication facilities will receive capital subsidies for packaging and testing plants.",
            published_at=datetime(2026, 10, 15, tzinfo=timezone.utc),
        ),
        ArticleSeedInput(
            headline="WHO Releases Updated Air Quality Monitoring Guidelines",
            entities=["World Health Organization", "UN Environment Programme"],
            event_description="New urban sensor standards require real-time PM2.5 reporting across metropolitan districts.",
            published_at=datetime(2026, 12, 2, tzinfo=timezone.utc),
        ),
    ]

    async def broken_llm(headline: str, entities: list[str], desc: str) -> list[str]:
        raise RuntimeError("Simulated LLM outage")

    for seed in samples:
        queries = await build_search_queries(seed, llm_rewriter=broken_llm)
        assert len(queries) >= 4
        assert len({q.lower() for q in queries}) == len(queries)


# Hour 3 Done-When: Results from unregistered domains are dropped and counted; kept results labeled with outlet_type
def test_hour3_curated_source_filter_drops_unregistered_and_labels_outlet_type():
    registry = [
        RegisteredPublisher(id="1", name="Reuters", domain="reuters.com", region="Global", outlet_type="wire", is_active=True),
        RegisteredPublisher(id="2", name="BBC News", domain="bbc.com", region="UK", outlet_type="public_broadcaster", is_active=True),
        RegisteredPublisher(id="3", name="Disabled Outlet", domain="disabled.org", region="US", outlet_type="newspaper", is_active=False),
    ]
    hits = [
        SearchHit(url="https://www.reuters.com/world/a", title="A", snippet="..."),
        SearchHit(url="https://bbc.com/news/b", title="B", snippet="..."),
        SearchHit(url="https://random-unverified-blog.xyz/post", title="C", snippet="..."),
        SearchHit(url="https://disabled.org/story", title="D", snippet="..."),
    ]

    audit = filter_and_label_hits(hits, registry)
    assert len(audit.kept) == 2
    assert audit.kept[0].outlet_type == "wire"
    assert audit.kept[1].outlet_type == "public_broadcaster"
    assert audit.dropped_unregistered_count == 2
    assert set(audit.dropped_domains) == {"random-unverified-blog.xyz", "disabled.org"}


# Hour 4 Done-When: 1 submission yields 8-15 stored articles from >= 4 publishers & records retrieval_run
@pytest.mark.anyio
async def test_hour4_concurrent_retrieval_stores_8_to_15_articles_from_4_plus_publishers(monkeypatch):
    monkeypatch.setattr("backend.ingestion.fetcher.validate_public_url", lambda url: _async_val(url))

    db = SessionLocal()
    run_tag = uuid.uuid4().hex[:8]
    domains = [
        (f"wire-{run_tag}.org", "Global Wire", "Global", "wire"),
        (f"bbc-{run_tag}.co.uk", "UK Broadcaster", "Europe", "public_broadcaster"),
        (f"hindu-{run_tag}.in", "National Daily", "South Asia", "newspaper"),
        (f"nikkei-{run_tag}.com", "Asia Financial", "East Asia", "newspaper"),
        (f"npr-{run_tag}.org", "Public Radio", "North America", "public_broadcaster"),
    ]

    try:
        for dom, name, reg, otype in domains:
            db.add(Publisher(name=name, domain=dom, region=reg, outlet_type=otype, is_active=True))

        inv = Investigation(input_type="url", submitted_url="https://example.org/seed", status="queued")
        db.add(inv)
        db.commit()
        db.refresh(inv)

        hits: list[SearchHit] = []
        for idx in range(10):
            dom = domains[idx % len(domains)][0]
            hits.append(
                SearchHit(
                    url=f"https://{dom}/article-{idx}",
                    title=f"Verified Report {idx}",
                    snippet="Policy summary",
                    published_at=datetime(2026, 12, 5, tzinfo=timezone.utc),
                )
            )
        hits.insert(0, SearchHit(url="https://unregistered-site.net/noise-1", title="Noise 1", snippet="..."))
        hits.insert(1, SearchHit(url="https://unregistered-site.net/noise-2", title="Noise 2", snippet="..."))

        provider = FakeSearchProvider({"__default__": hits})

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/robots.txt":
                return httpx.Response(404)
            html = f"""
            <html><head><title>Coverage on {request.url.host}{request.url.path}</title></head>
            <body><article>
              <h1>Coverage on {request.url.host}{request.url.path}</h1>
              <p>Detailed reporting from {request.url.host} covering regulatory benchmarks and international trade agreements for article {request.url.path}.</p>
              <p>Independent economists reviewed fiscal disclosures and confirmed multi-year infrastructure commitments across participating regions.</p>
              <p>Further committee briefings are scheduled next week to publish standardized audit metrics.</p>
            </article></body></html>
            """
            return httpx.Response(200, text=html, headers={"content-type": "text/html"})

        fetcher = SafeAsyncFetcher(min_domain_interval=0.0)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            orig_fetch = fetcher.fetch_html
            monkeypatch.setattr(fetcher, "fetch_html", lambda u: orig_fetch(u, client=client))

            seed = ArticleSeedInput(
                headline="Global Trade Committee Approves Infrastructure Accord",
                entities=["Global Trade Committee", "Infrastructure Council"],
                event_description="Delegates finalized cross-border transit funding rules during the winter session.",
                published_at=datetime(2026, 12, 5, tzinfo=timezone.utc),
            )

            summary = await run_reference_retrieval(
                db,
                investigation_id=inv.id,
                seed=seed,
                search_provider=provider,
                fetcher=fetcher,
                max_concurrency=4,
                target_articles=10,
            )

        assert 8 <= summary.stored_articles_count <= 15
        assert summary.distinct_publishers_count >= 4
        assert summary.dropped_unregistered_count >= 2

        db_run = db.query(RetrievalRun).filter(RetrievalRun.id == uuid.UUID(summary.retrieval_run_id)).first()
        assert db_run is not None
        assert db_run.provider == "fake_tavily"
        assert db_run.filtered_out_count == summary.dropped_unregistered_count

        stored_evidence = db.query(Evidence).filter(Evidence.investigation_id == inv.id).all()
        assert len(stored_evidence) == summary.stored_articles_count

        article_ids = [ev.article_id for ev in stored_evidence if ev.article_id is not None]
        stored_articles = db.query(Article).filter(Article.id.in_(article_ids)).all()
        assert len(stored_articles) == summary.stored_articles_count
    finally:
        db.close()


async def _async_val(v):
    return v
