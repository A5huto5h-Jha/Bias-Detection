import uuid
from datetime import datetime, timedelta, timezone

import pytest

from backend.database.models import Article, Event, Publisher, SourceRelationship
from backend.database.session import SessionLocal
from backend.retrieval.deduplication import (
    canonicalize_url,
    compute_exact_content_hash,
    compute_minhash_signature,
    compute_simhash,
    evaluate_simhash_threshold,
    minhash_similarity,
)
from backend.retrieval.ranking import rank_articles_hybrid
from backend.retrieval.source_relationships import (
    ArticleNode,
    classify_article_pair,
    detect_and_store_source_relationships,
)


# Hour 1 Done-When: 10 known variant URLs collapse to their canonical forms
def test_hour1_ten_variant_urls_collapse_to_canonical_form():
    expected = "https://reuters.com/world/asia-pacific/trade-summit-2026"
    variants = [
        "https://www.reuters.com/world/asia-pacific/trade-summit-2026/",
        "http://www.reuters.com/world/asia-pacific/trade-summit-2026",
        "https://m.reuters.com/world/asia-pacific/trade-summit-2026/",
        "https://amp.reuters.com/world/asia-pacific/trade-summit-2026",
        "https://www.reuters.com/world/asia-pacific/trade-summit-2026/amp/",
        "https://www.reuters.com/world/asia-pacific/trade-summit-2026.amp.html",
        "https://www.reuters.com/world/asia-pacific/trade-summit-2026?utm_source=twitter&utm_medium=social",
        "https://www.reuters.com/world/asia-pacific/trade-summit-2026/?fbclid=IwAR12345&gclid=999",
        "https://www.reuters.com/world/asia-pacific/trade-summit-2026?amp=1&ref=homepage#top",
        "HTTPS://WWW.REUTERS.COM/world/asia-pacific/trade-summit-2026///",
    ]
    assert len(variants) == 10
    for v in variants:
        assert canonicalize_url(v) == expected


# Hour 2 Done-When: Precision and recall reported on >= 40 labelled pairs (+ MinHash comparison)
def test_hour2_simhash_precision_and_recall_on_44_labelled_pairs():
    pairs: list[tuple[str, str, bool]] = []

    # 22 positive near-duplicate pairs (minor syndication header / word-level edits)
    for i in range(22):
        base = (
            f"Central bank officials announced on Tuesday that benchmark interest rates in sector {i} "
            f"will remain unchanged at six point five percent following quarterly inflation reviews across major ports."
        )
        near_dup = (
            f"Central bank officials announced on Tuesday that benchmark interest rates in sector {i} "
            f"will remain unchanged at six point five percent following quarterly inflation reviews across key ports."
        )
        pairs.append((base, near_dup, True))

    # 22 negative distinct-story pairs
    for i in range(22):
        story_a = (
            f"Marine biologists discovered three deep-sea coral reefs near archipelago {i} "
            f"using autonomous underwater sonar mapping vehicles during a six-week expedition."
        )
        story_b = (
            f"Semiconductor manufacturers expanded wafer fabrication capacity in district {i} "
            f"after securing multi-year renewable power purchase agreements from grid operators."
        )
        pairs.append((story_a, story_b, False))

    assert len(pairs) >= 40
    metrics = evaluate_simhash_threshold(pairs, threshold=6)
    assert metrics.precision >= 0.90
    assert metrics.recall >= 0.90

    # MinHash comparison sanity check on first positive vs first negative pair
    pos_sim = minhash_similarity(compute_minhash_signature(pairs[0][0]), compute_minhash_signature(pairs[0][1]))
    neg_sim = minhash_similarity(compute_minhash_signature(pairs[22][0]), compute_minhash_signature(pairs[22][1]))
    assert pos_sim > neg_sim


# Hour 3 Done-When: Semantic + SimHash hybrid ranking evaluated across 5 events
def test_hour3_hybrid_semantic_simhash_ranking_on_five_events():
    events = [
        (
            "Monetary policy committee holds interest rates steady amid food inflation",
            "Central bank monetary committee maintains interest rates steady amid food inflation",
            "Offshore wind turbine installation reaches record capacity in North Sea",
        ),
        (
            "High-speed rail corridor approved between western industrial hubs",
            "Transport ministry approves high-speed rail corridor linking western industrial hubs",
            "Archaeologists uncover bronze-age pottery kilns in Mediterranean valley",
        ),
        (
            "Cybersecurity agency issues zero-day patch advisory for enterprise routers",
            "Cybersecurity agency urges immediate zero-day patch for enterprise routers",
            "National cricket board announces winter test series schedule",
        ),
        (
            "Drought-resistant wheat variety cleared for smallholder farms",
            "Agricultural council clears drought-resistant wheat variety for smallholder farms",
            "Space telescope captures infrared spectra of distant exoplanet atmosphere",
        ),
        (
            "Port authority automates customs clearance for container terminals",
            "Port authority launches automated customs clearance across container terminals",
            "Symphony orchestra debuts contemporary percussion concerto in Vienna",
        ),
    ]

    for seed_text, relevant_title, unrelated_title in events:
        ranked = rank_articles_hybrid(
            seed_text,
            [
                {"id": "unrelated", "title": unrelated_title, "content": unrelated_title},
                {"id": "relevant", "title": relevant_title, "content": relevant_title},
            ],
            use_transformer=False,
        )
        assert ranked[0].article_id == "relevant"
        assert ranked[0].hybrid_score > ranked[1].hybrid_score


# Hour 4 Done-When: Wire attribution, quote overlap & pub order -> duplicate/syndicated/derivative stored in DB
def test_hour4_source_dependence_detection_and_db_persistence():
    t0 = datetime(2026, 12, 7, 8, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(hours=1)
    t2 = t0 + timedelta(hours=3)

    wire_origin = ArticleNode(
        id=uuid.uuid4(),
        publisher_id=uuid.uuid4(),
        publisher_name="Reuters",
        title="GENEVA (Reuters) - Trade ministers sign digital customs accord",
        content=(
            'GENEVA (Reuters) - Trade ministers from forty countries signed a digital customs accord on Monday. '
            '"This agreement eliminates paper manifests at border crossings," said Director Elena Vance. '
            'The pact takes effect in July across participating maritime ports.'
        ),
        published_at=t0,
    )

    syndicated_copy = ArticleNode(
        id=uuid.uuid4(),
        publisher_id=uuid.uuid4(),
        publisher_name="National Daily",
        title="Trade ministers sign digital customs accord",
        content=(
            'GENEVA (Reuters) - Trade ministers from forty countries signed a digital customs accord on Monday. '
            '"This agreement eliminates paper manifests at border crossings," said Director Elena Vance. '
            'Local exporters welcomed the announcement in early trading.'
        ),
        published_at=t1,
    )

    derivative_article = ArticleNode(
        id=uuid.uuid4(),
        publisher_id=uuid.uuid4(),
        publisher_name="Policy Review",
        title="What the new customs pact means for regional supply chains",
        content=(
            'Industry analysts expect faster turnaround at coastal terminals following Monday\'s signing in Geneva. '
            '"This agreement eliminates paper manifests at border crossings," said Director Elena Vance. '
            'Small logistics firms will need software upgrades before the July rollout.'
        ),
        published_at=t2,
    )

    independent_article = ArticleNode(
        id=uuid.uuid4(),
        publisher_id=uuid.uuid4(),
        publisher_name="Science Weekly",
        title="Astronomers map methane plumes on icy Saturn moon",
        content=(
            'Spectrograph observations from orbital flybys revealed seasonal ice geysers erupting from south polar fractures. '
            '"The plume chemistry points to hydrothermal activity beneath the crust," lead investigator Dr. Kenji Sato noted.'
        ),
        published_at=t2,
    )

    rel_syn = classify_article_pair(syndicated_copy, wire_origin)
    assert rel_syn.relationship_type == "syndicated"
    assert rel_syn.source_article_id == wire_origin.id
    assert rel_syn.target_article_id == syndicated_copy.id
    assert rel_syn.confidence >= 0.75

    rel_der = classify_article_pair(derivative_article, wire_origin)
    assert rel_der.relationship_type == "derivative"
    assert rel_der.confidence >= 0.60

    rel_ind = classify_article_pair(independent_article, wire_origin)
    assert rel_ind.relationship_type == "independent"

    # Persist into PostgreSQL `source_relationships`
    db = SessionLocal()
    tag = uuid.uuid4().hex[:8]
    try:
        pub1 = Publisher(name="Wire Orig", domain=f"wire-{tag}.org", region="Global", outlet_type="wire")
        pub2 = Publisher(name="Daily Paper", domain=f"daily-{tag}.com", region="Asia", outlet_type="newspaper")
        ev = Event(descriptor=f"Customs Accord {tag}")
        db.add_all([pub1, pub2, ev])
        db.flush()

        art1 = Article(
            publisher_id=pub1.id,
            url=f"https://wire-{tag}.org/1",
            canonical_url=f"https://wire-{tag}.org/1",
            title=wire_origin.title,
            content=wire_origin.content,
            content_hash=compute_exact_content_hash(wire_origin.content),
            simhash=compute_simhash(wire_origin.content),
            published_at=t0,
        )
        art2 = Article(
            publisher_id=pub2.id,
            url=f"https://daily-{tag}.com/2",
            canonical_url=f"https://daily-{tag}.com/2",
            title=syndicated_copy.title,
            content=syndicated_copy.content,
            content_hash=compute_exact_content_hash(syndicated_copy.content),
            simhash=compute_simhash(syndicated_copy.content),
            published_at=t1,
        )
        db.add_all([art1, art2])
        db.commit()
        db.refresh(art1)
        db.refresh(art2)

        stored = detect_and_store_source_relationships(db, [art2, art1], event_id=ev.id)
        assert len(stored) == 1
        assert stored[0].relationship_type == "syndicated"
        assert stored[0].source_article_id == art1.id
        assert stored[0].target_article_id == art2.id

        db_check = db.query(SourceRelationship).filter(SourceRelationship.event_id == ev.id).first()
        assert db_check is not None
    finally:
        db.close()

