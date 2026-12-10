import math
import re
from dataclasses import dataclass


def tokenize_bm25(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer matching standard BM25 preprocessing."""
    return re.findall(r"[a-z0-9]+", (text or "").lower())


@dataclass
class BM25DocumentScore:
    doc_index: int
    doc_id: str
    score: float
    rank: int


class OkapiBM25Index:
    """
    Day 6 Hour 1: Custom Okapi BM25 implementation (`rank_bm25.BM25Okapi` mathematical equivalent).
    - IDF(q) = log((N - df(q) + 0.5) / (df(q) + 0.5) + 1)
    - Score(D, Q) = sum_{q in Q} IDF(q) * (tf(q, D) * (k1 + 1)) / (tf(q, D) + k1 * (1 - b + b * |D| / avgdl))
    """

    def __init__(self, documents: list[str], doc_ids: list[str] | None = None, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_ids = doc_ids if doc_ids is not None else [str(i) for i in range(len(documents))]
        self.corpus_tokens: list[list[str]] = [tokenize_bm25(doc) for doc in documents]
        self.num_docs = len(self.corpus_tokens)
        self.doc_lengths = [len(toks) for toks in self.corpus_tokens]
        self.avgdl = (sum(self.doc_lengths) / self.num_docs) if self.num_docs > 0 else 0.0

        self.term_freqs: list[dict[str, int]] = []
        self.doc_freqs: dict[str, int] = {}

        for toks in self.corpus_tokens:
            tf: dict[str, int] = {}
            for tok in toks:
                tf[tok] = tf.get(tok, 0) + 1
            self.term_freqs.append(tf)
            for unique_tok in tf:
                self.doc_freqs[unique_tok] = self.doc_freqs.get(unique_tok, 0) + 1

        self.idf: dict[str, float] = {}
        for term, df in self.doc_freqs.items():
            # Standard Robertson-Sparck Jones IDF with +1 floor (matches rank_bm25.BM25Okapi)
            self.idf[term] = math.log(((self.num_docs - df + 0.5) / (df + 0.5)) + 1.0)

    def score_document(self, query_tokens: list[str], doc_idx: int) -> float:
        if self.num_docs == 0 or self.avgdl == 0.0:
            return 0.0
        tf_map = self.term_freqs[doc_idx]
        doc_len = self.doc_lengths[doc_idx]
        score = 0.0
        for q_tok in query_tokens:
            if q_tok not in tf_map:
                continue
            tf = tf_map[q_tok]
            idf = self.idf.get(q_tok, 0.0)
            denom = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / self.avgdl))
            score += idf * ((tf * (self.k1 + 1.0)) / denom)
        return score

    def search(self, query: str, top_k: int = 10) -> list[BM25DocumentScore]:
        q_tokens = tokenize_bm25(query)
        raw_scores = [(idx, self.score_document(q_tokens, idx)) for idx in range(self.num_docs)]
        raw_scores.sort(key=lambda item: (-item[1], item[0]))

        results: list[BM25DocumentScore] = []
        for rank_idx, (doc_idx, sc) in enumerate(raw_scores[:top_k], start=1):
            results.append(
                BM25DocumentScore(
                    doc_index=doc_idx,
                    doc_id=self.doc_ids[doc_idx],
                    score=round(sc, 6),
                    rank=rank_idx,
                )
            )
        return results