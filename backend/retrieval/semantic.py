import hashlib
import math
import re
from functools import lru_cache

from backend.core.config import get_settings

DEFAULT_DIM = get_settings().embedding_dim  # 384 (matches all-MiniLM-L6-v2 & pgvector column)


@lru_cache(maxsize=1)
def _load_st_model():
    """Agar sentence-transformers installed ho toh all-MiniLM-L6-v2 load karta hai, warna None."""
    try:
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer("all-MiniLM-L6-v2")
    except Exception:
        return None


def _deterministic_hash_embedding(text: str, dim: int = DEFAULT_DIM) -> list[float]:
    """
    Offline/CI deterministic 384-dim L2-normalized semantic projection:
    word unigrams + bigrams ko signed random projection buckets mein hash karta hai
    taaki bina model download ke bhi cosine similarity accurate aur fast chale.
    """
    vec = [0.0] * dim
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    if not tokens:
        vec[0] = 1.0
        return vec

    features = list(tokens) + [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]
    for feat in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        h = int.from_bytes(digest, "big", signed=False)
        idx = h % dim
        sign = 1.0 if ((h >> 17) & 1) else -1.0
        vec[idx] += sign

    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        vec[0] = 1.0
        return vec
    return [v / norm for v in vec]


def embed_text(text: str, *, use_transformer: bool = True) -> list[float]:
    """
    Text ko 384-dimensional L2-normalized embedding vector mein convert karta hai
    (pgvector `Vector(384)` column ke saath 100% compatible).
    """
    clean = (text or "").strip()
    if use_transformer:
        model = _load_st_model()
        if model is not None:
            raw = model.encode(clean, normalize_embeddings=True)
            return [float(x) for x in raw.tolist()]
    return _deterministic_hash_embedding(clean, dim=DEFAULT_DIM)


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Do embedding vectors ke beech cosine similarity (-1.0 .. 1.0) compute karta hai."""
    if not vec_a or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)