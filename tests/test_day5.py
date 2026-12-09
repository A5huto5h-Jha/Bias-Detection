import uuid
from datetime import datetime, timezone

import pytest

from backend.database.models import Article, Claim, Evidence, LlmRun, Publisher
from backend.database.session import SessionLocal
from backend.intelligence.claims import (
    compute_algorithmic_confidence,
    extract_and_store_claims,
)
from backend.intelligence.entities import extract_and_normalise_entities
from backend.intelligence.events import assign_article_to_event
from backend.retrieval.deduplication import compute_exact_content_hash


# Hour 1 Done-When: 10 test articles assigned to existing event or new event
def test_hour1_ten_articles_assigned_to_existing_or_new_events():
    db = SessionLocal()
    tag = uuid.uuid4().hex[:8]
    t0 = datetime(2026, 12, 8, 9, 0, tzinfo=timezone.utc)

    # 3 distinct real-world event clusters across 10 articles
    articles_spec = [
        # Cluster A (4 articles about central bank interest rates)
        ("Central Bank Holds Interest Rates Steady at 6.5 Percent", "The Reserve Bank Monetary Policy Committee held interest rates steady amid food inflation."),
        ("Monetary Policy Committee Keeps Benchmark Interest Rates Unchanged", "Central bank policymakers maintained interest rates at 6.5 percent during the quarterly review."),
        ("Reserve Bank Maintains Repo Interest Rates Steady in Policy Review", "Central bank officials kept interest rates unchanged citing persistent food inflation."),
        ("Interest Rates Held Steady by Central Bank Monetary Committee", "The Monetary Policy Committee voted to hold benchmark interest rates at 6.5 percent."),
        # Cluster B (3 articles about offshore wind grid)
        ("European Grid Operators Expand North Sea Offshore Wind Interconnector", "High-voltage cables will connect North Sea offshore wind farms to continental grids."),
        ("North Sea Offshore Wind Grid Expansion Approved by European Regulators", "European grid operators finalized plans to expand offshore wind transmission capacity."),
        ("Offshore Wind Transmission Link in North Sea Cleared by Grid Operators", "Regulators approved the North Sea offshore wind interconnector project."),
        # Cluster C (3 articles about semiconductor fabrication grant)
        ("Electronics Ministry Approves Semiconductor Fabrication Plant Subsidy", "Approved semiconductor fabrication facilities will receive capital grants for wafer packaging."),
        ("Semiconductor Fabrication Subsidy Cleared by Electronics Ministry", "The Electronics Ministry announced capital grants for domestic semiconductor fabrication plants."),
        ("Capital Grants Approved for Semiconductor Wafer Fabrication Facilities", "Semiconductor fabrication plants secured subsidy approval from the Electronics Ministry."),
    ]

    try:
        from backend.database.models import ArticleEvent, Event, SourceRelationship
        db.query(SourceRelationship).delete()
        db.query(ArticleEvent).delete()
        db.query(Event).delete()
        db.commit()
        pub = Publisher(name=f"Test Pub {tag}", domain=f"pub-{tag}.org", region="Global", outlet_type="wire")
        db.add(pub)
        db.flush()

        assigned_event_ids: list[uuid.UUID] = []
        new_event_count = 0

        for idx, (title, body) in enumerate(articles_spec):
            art = Article(
                publisher_id=pub.id,
                url=f"https://pub-{tag}.org/art-{idx}",
                canonical_url=f"https://pub-{tag}.org/art-{idx}",
                title=title,
                content=body,
                content_hash=compute_exact_content_hash(f"{body}-{idx}-{tag}"),
                published_at=t0,
            )
            db.add(art)
            db.flush()

            res = assign_article_to_event(
                db,
                art,
                similarity_threshold=0.22,
                use_transformer=False,
                use_spacy=False,
            )
            assigned_event_ids.append(res.event_id)
            if res.is_new_event:
                new_event_count += 1

        assert len(assigned_event_ids) == 10
        # 10 articles must collapse into 3-5 events (not 10 separate events and not 1 giant blob)
        distinct_events = set(assigned_event_ids)
        assert 3 <= len(distinct_events) <= 5
        assert new_event_count == len(distinct_events)
    finally:
        db.close()


# Hour 2 Done-When: Entity extraction & alias normalization across 5 articles
def test_hour2_entity_extraction_and_alias_merging_across_five_articles():
    sample_texts = [
        "Dr. Elena Vance met officials from the RBI and Reserve Bank of India in New Delhi on December 8, 2026. Vance praised the coordination.",
        "The U.S. Department of Energy partnered with United States grid operators in Geneva.",
        "World Health Organization and WHO experts issued updated sensor rules in London on 2026-12-05.",
        "Federal Reserve Chair Jerome Powell addressed banking leaders; Powell noted steady liquidity.",
        "European Union regulators and EU commissioners met in Paris to review digital trade rules.",
    ]

    for idx, text in enumerate(sample_texts):
        ents = extract_and_normalise_entities(text, use_spacy=False)
        names = {e.canonical_name for e in ents}
        assert len(names) >= 1
        if idx == 0:
            # "RBI" -> "Reserve Bank of India", "Dr. Elena Vance" + "Vance" -> merged into "Elena Vance"
            assert "Reserve Bank of India" in names
            assert "Elena Vance" in names
            assert "Vance" not in names
        elif idx == 1:
            assert "United States" in names
        elif idx == 2:
            assert "World Health Organization" in names


# Hours 3 & 4 Done-When: Invalid LLM claims rejected & logged, 20 articles processed, algorithmic confidence + DB cache hit
@pytest.mark.anyio
async def test_hour3_and_4_claim_extraction_validation_fallback_and_cache_hit():
    db = SessionLocal()
    tag = uuid.uuid4().hex[:8]
    t0 = datetime(2026, 12, 8, 10, 0, tzinfo=timezone.utc)

    try:
        from backend.database.models import ArticleEvent, Event, SourceRelationship
        db.query(SourceRelationship).delete()
        db.query(ArticleEvent).delete()
        db.query(Event).delete()
        db.commit()
        pub = Publisher(name=f"Claims Pub {tag}", domain=f"claims-{tag}.org", region="Global", outlet_type="newspaper")
        db.add(pub)
        db.flush()

        # Article 0: Test LLM extractor returning 1 valid claim + 1 hallucinated claim
        text_0 = (
            'Trade ministers signed the digital customs accord on Monday in Geneva. '
            '"This agreement eliminates paper manifests at border crossings," said Elena Vance. '
            'Analysts expect port dwell times to drop by 25 percent by 2027.'
        )
        art_0 = Article(
            publisher_id=pub.id,
            url=f"https://claims-{tag}.org/0",
            canonical_url=f"https://claims-{tag}.org/0",
            title="Customs Accord Signed",
            content=text_0,
            content_hash=compute_exact_content_hash(text_0),
            published_at=t0,
        )
        db.add(art_0)
        db.flush()

        ev_0 = Evidence(
            article_id=art_0.id,
            modality="text",
            text=text_0,
            source_reference=art_0.url,
            content_hash=art_0.content_hash,
            published_at=t0,
        )
        db.add(ev_0)
        db.commit()
        db.refresh(ev_0)

        llm_call_count = 0

        async def mock_llm(source_text: str, model_version: str) -> dict:
            nonlocal llm_call_count
            llm_call_count += 1
            return {
                "claims": [
                    {
                        "claim": "Trade ministers signed the digital customs accord in Geneva.",
                        "verbatim_sentence": "Trade ministers signed the digital customs accord on Monday in Geneva.",
                        "speaker_attribution": None,
                        "claim_type": "fact",
                        # Deliberately bogus self-reported confidence to verify algorithmic override
                        "confidence": 0.9999,
                    },
                    {
                        "claim": "Ministers also abolished all import tariffs worldwide.",
                        "verbatim_sentence": "This sentence was completely hallucinated by the LLM.",
                        "speaker_attribution": None,
                        "claim_type": "fact",
                    },
                ]
            }

        # First run -> cache miss, 1 valid claim kept, 1 hallucinated claim rejected & logged
        res_first = await extract_and_store_claims(
            db,
            evidence=ev_0,
            llm_extractor=mock_llm,
            model_version=f"test-llm-{tag}",
        )
        assert res_first.cache_hit is False
        assert res_first.extractor_used == "llm"
        assert len(res_first.claims) == 1
        assert res_first.rejected_count == 1
        assert llm_call_count == 1

        # Verify exact substring provenance offsets
        c0 = res_first.claims[0]
        assert text_0[c0.char_start : c0.char_end] == c0.verbatim_sentence
        assert c0.extraction_confidence != 0.9999
        assert c0.extraction_confidence == compute_algorithmic_confidence(
            claim_text=c0.claim_text,
            verbatim_sentence=c0.verbatim_sentence,
            char_start=c0.char_start,
            char_end=c0.char_end,
            claim_type=c0.claim_type,
            speaker_attribution=c0.speaker_attribution,
            extractor_source="llm",
        )

        # Re-run on identical evidence + model_version -> MUST hit LlmRun DB cache (0 new LLM calls)
        res_repeat = await extract_and_store_claims(
            db,
            evidence=ev_0,
            llm_extractor=mock_llm,
            model_version=f"test-llm-{tag}",
        )
        assert res_repeat.cache_hit is True
        assert llm_call_count == 1
        assert res_repeat.claims == res_first.claims

        # Process remaining 19 articles (total 20 articles) using fallback when LLM is unavailable
        for idx in range(1, 20):
            body = (
                f'Regional port authority {idx} reported higher container throughput on Tuesday. '
                f'"Automated clearance cut waiting times significantly," said Director Arjun Mehta. '
                f'Officials expect full digital adoption across coastal terminals by 2028.'
            )
            art = Article(
                publisher_id=pub.id,
                url=f"https://claims-{tag}.org/{idx}",
                canonical_url=f"https://claims-{tag}.org/{idx}",
                title=f"Port Report {idx}",
                content=body,
                content_hash=compute_exact_content_hash(body),
                published_at=t0,
            )
            db.add(art)
            db.flush()

            ev = Evidence(
                article_id=art.id,
                modality="text",
                text=body,
                source_reference=art.url,
                content_hash=art.content_hash,
                published_at=t0,
            )
            db.add(ev)
            db.commit()
            db.refresh(ev)

            batch = await extract_and_store_claims(
                db,
                evidence=ev,
                llm_extractor=None,
                model_version=f"rule-fallback-{tag}",
            )
            assert len(batch.claims) >= 2
            for cl in batch.claims:
                assert body[cl.char_start : cl.char_end] == cl.verbatim_sentence

        total_db_claims = db.query(Claim).count()
        total_llm_runs = db.query(LlmRun).filter(LlmRun.model_version.like(f"%-{tag}")).count()
        assert total_db_claims >= 39
        assert total_llm_runs == 20
    finally:
        db.close()

