import uuid
from datetime import datetime, timezone

import pytest

from backend.database.models import Article, Claim, ClaimEvidenceLink, Evidence, Publisher, SourceRelationship
from backend.database.session import SessionLocal
from backend.retrieval.deduplication import compute_exact_content_hash
from backend.retrieval.semantic import embed_text
from backend.verification.bm25 import OkapiBM25Index
from backend.verification.nli import score_claim_passage_nli
from backend.verification.retriever import hybrid_retrieve_passages
from backend.verification.verifier import evaluate_nli_vs_llm_macro_f1, verify_and_link_claim


def test_hour1_custom_bm25_matches_reference_ranking():
    docs = [
        "Offshore wind turbines in the North Sea reached record power output.",
        "Central bank held benchmark interest rates steady at 6.5 percent amid food inflation.",
        "Benchmark interest rates remained unchanged after central bank inflation review.",
        "Semiconductor wafer plants received capital grants for cleanroom expansion.",
    ]
    index = OkapiBM25Index(docs, doc_ids=["d0", "d1", "d2", "d3"])
    results = index.search("central bank interest rates inflation", top_k=4)

    assert [r.doc_id for r in results[:2]] == ["d2", "d1"]
    assert results[0].score > results[1].score > 0.0
    assert results[2].score == 0.0


def test_hour2_and_3_hybrid_retrieval_per_system_ranks_and_nli_probs():
    db = SessionLocal()
    tag = uuid.uuid4().hex[:8]
    t0 = datetime(2026, 12, 9, 10, 0, tzinfo=timezone.utc)

    try:
        pub = Publisher(name=f"Hybrid Pub {tag}", domain=f"hyb-{tag}.org", region="Global", outlet_type="newspaper")
        db.add(pub)
        db.flush()

        passages_text = [
            f"Port authority automated customs clearance for container terminals in sector {tag}.",
            f"Digital manifest system reduced container dwell time at coastal shipping ports {tag}.",
            f"Astronomers mapped seasonal methane plumes erupting on Saturn moon Enceladus {tag}.",
        ]
        created_article_ids: list[uuid.UUID] = []

        for idx, p_text in enumerate(passages_text):
            art = Article(
                publisher_id=pub.id,
                url=f"https://hyb-{tag}.org/p-{idx}",
                canonical_url=f"https://hyb-{tag}.org/p-{idx}",
                title=f"Report {idx}",
                content=p_text,
                content_hash=compute_exact_content_hash(p_text),
                published_at=t0,
            )
            db.add(art)
            db.flush()
            created_article_ids.append(art.id)

            ev = Evidence(
                article_id=art.id,
                modality="text",
                text=p_text,
                embedding=embed_text(p_text, use_transformer=False),
                source_reference=art.url,
                content_hash=art.content_hash,
                published_at=t0,
            )
            db.add(ev)

        db.commit()

        hits = hybrid_retrieve_passages(
            db,
            f"automated customs clearance container terminals {tag}",
            article_ids=created_article_ids,
            top_k=3,
            use_transformer=False,
        )
        assert len(hits) == 3
        assert "customs clearance" in hits[0].text
        assert hits[0].bm25_rank == 1
        assert hits[0].semantic_rank == 1
        assert hits[0].rrf_score > hits[2].rrf_score

        nli_sup = score_claim_passage_nli(
            "Port authority automated customs clearance for container terminals.",
            passages_text[0],
            use_cross_encoder=False,
        )
        assert pytest.approx(nli_sup.entailment + nli_sup.contradiction + nli_sup.neutral, abs=1e-3) == 1.0
        assert nli_sup.predicted_label == "support"

        nli_con = score_claim_passage_nli(
            "Port authority rejected automated customs clearance for container terminals.",
            passages_text[0],
            use_cross_encoder=False,
        )
        assert nli_con.predicted_label == "contradiction"
    finally:
        db.close()


@pytest.mark.anyio
async def test_hour4_independent_verification_llm_second_stage_and_30_pair_macro_f1():
    db = SessionLocal()
    tag = uuid.uuid4().hex[:8]
    t0 = datetime(2026, 12, 9, 12, 0, tzinfo=timezone.utc)

    try:
        pub_origin = Publisher(name=f"Origin Wire {tag}", domain=f"orig-{tag}.org", region="Global", outlet_type="wire")
        pub_synd = Publisher(name=f"Syndicated Copy {tag}", domain=f"synd-{tag}.org", region="Asia", outlet_type="newspaper")
        pub_indep = Publisher(name=f"Independent Audit {tag}", domain=f"indep-{tag}.org", region="Europe", outlet_type="newspaper")
        db.add_all([pub_origin, pub_synd, pub_indep])
        db.flush()

        claim_sentence = "Central bank held benchmark interest rates steady at 6.5 percent."
        art_origin = Article(
            publisher_id=pub_origin.id,
            url=f"https://orig-{tag}.org/1",
            canonical_url=f"https://orig-{tag}.org/1",
            title="Rates Held Steady",
            content=claim_sentence,
            content_hash=compute_exact_content_hash(f"{claim_sentence}-{tag}-1"),
            published_at=t0,
        )
        art_synd = Article(
            publisher_id=pub_synd.id,
            url=f"https://synd-{tag}.org/2",
            canonical_url=f"https://synd-{tag}.org/2",
            title="Rates Held Steady Copy",
            content=claim_sentence,
            content_hash=compute_exact_content_hash(f"{claim_sentence}-{tag}-2"),
            published_at=t0,
        )
        indep_passage = (
            "Central bank policymakers voted to hold benchmark interest rates steady at 6.5 percent on Tuesday."
        )
        art_indep = Article(
            publisher_id=pub_indep.id,
            url=f"https://indep-{tag}.org/3",
            canonical_url=f"https://indep-{tag}.org/3",
            title="Independent Monetary Report",
            content=indep_passage,
            content_hash=compute_exact_content_hash(f"{indep_passage}-{tag}-3"),
            published_at=t0,
        )
        db.add_all([art_origin, art_synd, art_indep])
        db.flush()

        db.add(
            SourceRelationship(
                source_article_id=art_origin.id,
                target_article_id=art_synd.id,
                relationship_type="syndicated",
                confidence=0.92,
                signals={},
            )
        )

        ev_origin = Evidence(
            article_id=art_origin.id,
            modality="text",
            text=claim_sentence,
            embedding=embed_text(claim_sentence, use_transformer=False),
            source_reference=art_origin.url,
            content_hash=art_origin.content_hash,
            published_at=t0,
        )
        ev_synd = Evidence(
            article_id=art_synd.id,
            modality="text",
            text=claim_sentence,
            embedding=embed_text(claim_sentence, use_transformer=False),
            source_reference=art_synd.url,
            content_hash=art_synd.content_hash,
            published_at=t0,
        )
        ev_indep = Evidence(
            article_id=art_indep.id,
            modality="text",
            text=indep_passage,
            embedding=embed_text(indep_passage, use_transformer=False),
            source_reference=art_indep.url,
            content_hash=art_indep.content_hash,
            published_at=t0,
        )
        db.add_all([ev_origin, ev_synd, ev_indep])
        db.flush()

        claim_row = Claim(
            evidence_id=ev_origin.id,
            claim_text=claim_sentence,
            verbatim_sentence=claim_sentence,
            claim_type="fact",
            char_start=0,
            char_end=len(claim_sentence),
            extraction_confidence=0.92,
        )
        db.add(claim_row)
        db.commit()
        db.refresh(claim_row)

        decisions = await verify_and_link_claim(
            db,
            claim_row,
            candidate_article_ids=[art_origin.id, art_synd.id, art_indep.id],
            use_transformer=False,
            use_cross_encoder=False,
        )
        assert len(decisions) == 1
        assert decisions[0].publisher_name == f"Independent Audit {tag}"
        assert decisions[0].stance == "support"

        saved_link = db.query(ClaimEvidenceLink).filter(ClaimEvidenceLink.claim_id == claim_row.id).first()
        assert saved_link is not None
        assert saved_link.stance == "support"

        # 30 hand-labelled pairs across all 3 classes: NLI-only vs NLI + LLM second stage
        labelled_30: list[tuple[str, str, str]] = []
        # 10 clear support pairs
        for i in range(10):
            labelled_30.append(
                (
                    f"Transport ministry approved high-speed rail corridor {i}.",
                    f"The transport ministry officially approved high-speed rail corridor {i} on Monday.",
                    "support",
                )
            )
        # 10 clear contradiction pairs
        for i in range(10):
            labelled_30.append(
                (
                    f"Transport ministry approved high-speed rail corridor {i}.",
                    f"The transport ministry rejected high-speed rail corridor {i} over budget concerns.",
                    "contradiction",
                )
            )
        # 5 clear insufficient_evidence pairs
        for i in range(5):
            labelled_30.append(
                (
                    f"Transport ministry approved high-speed rail corridor {i}.",
                    f"Astronomers observed seasonal dust storms across Martian basin {i}.",
                    "insufficient_evidence",
                )
            )
        # 5 nuanced paraphrase pairs where NLI probabilities are close (`margin < 0.22`) and LLM resolves to support
        for i in range(5):
            labelled_30.append(
                (
                    f"Grid operator completed phase {i} offshore wind connection.",
                    f"Engineers finished marine cable laying for phase {i} offshore wind link ahead of schedule.",
                    "support",
                )
            )

        async def mock_llm_second_stage(claim_txt: str, passage_txt: str) -> dict:
            if "finished marine cable laying" in passage_txt:
                return {
                    "label": "support",
                    "supporting_quote": passage_txt,
                }
            return {"label": "insufficient_evidence", "supporting_quote": ""}

        report = await evaluate_nli_vs_llm_macro_f1(
            labelled_30,
            llm_arbiter=mock_llm_second_stage,
            use_cross_encoder=False,
        )
        assert report["pair_count"] == 30.0
        assert report["nli_plus_llm_macro_f1"] > report["nli_only_macro_f1"]
        assert report["nli_plus_llm_macro_f1"] >= 0.90
    finally:
        db.close()
