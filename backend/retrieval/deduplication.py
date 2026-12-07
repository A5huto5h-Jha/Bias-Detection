import hashlib
import re
from dataclasses import dataclass
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

# Marketing, analytics, aur AMP query parameters jo URL canonicalisation mein hataye jayenge
STRIP_QUERY_PARAMS = {
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "utm_term",
    "utm_content",
    "utm_id",
    "fbclid",
    "gclid",
    "msclkid",
    "mc_cid",
    "mc_eid",
    "ref",
    "ref_src",
    "source",
    "amp",
    "outputtype",
}

# Standard 64-bit signed integer range (PostgreSQL BIGINT compatibility)
INT64_MAX = (1 << 63) - 1
UINT64_MOD = 1 << 64


# ==============================================================================
# HOUR 1: URL CANONICALISATION & EXACT-CONTENT HASHING
# ==============================================================================


def canonicalize_url(raw_url: str) -> str:
    """
    URL ke saare cosmetic variants ko ek single canonical URL mein collapse karta hai:
    1. Scheme aur host ko lowercase karta hai; `www.`, `m.`, `amp.` subdomains hatata hai
    2. Tracking query parameters (`utm_*`, `fbclid`, `gclid`, `ref`, `amp=1`) hatata hai
    3. AMP path variants (`/amp`, `/amp/`, `.amp`, `/amp.html`) strip karta hai
    4. Trailing slash (`/`) aur URL fragment (`#section`) hatata hai
    """
    cleaned = raw_url.strip()
    if not cleaned:
        return ""
    if "://" not in cleaned:
        cleaned = f"https://{cleaned}"

    parsed = urlparse(cleaned)
    scheme = (parsed.scheme or "https").lower()
    if scheme == "http":
        scheme = "https"

    # Hostname normalize karo (www., m., amp. prefixes hatao)
    host = (parsed.hostname or "").lower()
    for prefix in ("www.", "m.", "amp."):
        if host.startswith(prefix):
            host = host[len(prefix) :]

    # Default ports (:80, :443) hatao
    port = parsed.port
    netloc = f"{host}:{port}" if port and port not in (80, 443) else host

    # Path se AMP suffixes aur trailing slashes hatao
    path = parsed.path or "/"
    path = re.sub(r"/amp/?$", "", path, flags=re.IGNORECASE)
    path = re.sub(r"\.amp(\.html?)?$", "", path, flags=re.IGNORECASE)
    path = re.sub(r"/{2,}", "/", path)
    if path != "/" and path.endswith("/"):
        path = path.rstrip("/")
    if not path:
        path = "/"

    # Tracking aur AMP query params filter karke baaki params sort karo
    filtered_params = sorted(
        (k.lower(), v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if k.lower() not in STRIP_QUERY_PARAMS and not k.lower().startswith("utm_")
    )
    query = urlencode(filtered_params, doseq=True)

    return urlunparse((scheme, netloc, path, "", query, ""))


def normalize_text_for_hashing(text: str) -> str:
    """
    Text ko lowercase, punctuation-stripped, aur single-spaced banata hai
    taaki minor whitespace ya formatting edits se exact hash na badle.
    """
    lowered = text.lower()
    alnum_only = re.sub(r"[^\w\s]", " ", lowered)
    return re.sub(r"\s+", " ", alnum_only).strip()


def compute_exact_content_hash(text: str) -> str:
    """Normalised text ka 64-character SHA-256 hex digest return karta hai."""
    norm = normalize_text_for_hashing(text)
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


# ==============================================================================
# HOUR 2: 64-BIT SIMHASH & MINHASH NEAR-DUPLICATE DETECTION
# ==============================================================================


def _tokenize_shingles(text: str, shingle_size: int = 1) -> list[str]:
    """Normalised text se word n-gram shingles banata hai (word order preserve karne ke liye)."""
    words = normalize_text_for_hashing(text).split()
    if len(words) < shingle_size:
        return words if words else [""]
    return [" ".join(words[i : i + shingle_size]) for i in range(len(words) - shingle_size + 1)]


def _hash64(token: str) -> int:
    """Token ka deterministic unsigned 64-bit integer hash nikalta hai."""
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, byteorder="big", signed=False)


def unsigned_to_signed_int64(val: int) -> int:
    """Unsigned 64-bit int ko PostgreSQL BIGINT (-2^63 .. 2^63-1) mein convert karta hai."""
    val &= UINT64_MOD - 1
    return val - UINT64_MOD if val > INT64_MAX else val


def signed_to_unsigned_int64(val: int) -> int:
    """Signed PostgreSQL BIGINT ko wapas unsigned 64-bit int banata hai."""
    return val & (UINT64_MOD - 1)


def compute_simhash(text: str, shingle_size: int = 1) -> int:
    """
    64-bit SimHash fingerprint compute karta hai (signed int64 format mein,
    taaki seedha PostgreSQL `articles.simhash` BigInteger column mein save ho sake).
    """
    shingles = _tokenize_shingles(text, shingle_size=shingle_size)
    bit_weights = [0] * 64

    for shingle in shingles:
        h = _hash64(shingle)
        for bit_idx in range(64):
            if (h >> bit_idx) & 1:
                bit_weights[bit_idx] += 1
            else:
                bit_weights[bit_idx] -= 1

    fingerprint = 0
    for bit_idx in range(64):
        if bit_weights[bit_idx] > 0:
            fingerprint |= 1 << bit_idx

    return unsigned_to_signed_int64(fingerprint)


def hamming_distance(simhash_a: int, simhash_b: int) -> int:
    """Do 64-bit SimHash values ke beech kitne bits alag hain (0..64) return karta hai."""
    ua = signed_to_unsigned_int64(simhash_a)
    ub = signed_to_unsigned_int64(simhash_b)
    return (ua ^ ub).bit_count()


def is_near_duplicate_simhash(simhash_a: int, simhash_b: int, max_hamming_distance: int = 6) -> bool:
    """Default threshold <= 3 bits par near-duplicate check karta hai."""
    return hamming_distance(simhash_a, simhash_b) <= max_hamming_distance


def compute_minhash_signature(text: str, num_perm: int = 64, shingle_size: int = 1) -> list[int]:
    """
    Comparison baseline ke liye 64-permutation MinHash signature compute karta hai.
    """
    shingles = set(_tokenize_shingles(text, shingle_size=shingle_size))
    signature: list[int] = []
    for perm_idx in range(num_perm):
        salt = f"perm_{perm_idx}_".encode("utf-8")
        min_val = UINT64_MOD - 1
        for sh in shingles:
            digest = hashlib.blake2b(salt + sh.encode("utf-8"), digest_size=8).digest()
            h = int.from_bytes(digest, byteorder="big", signed=False)
            if h < min_val:
                min_val = h
        signature.append(min_val)
    return signature


def minhash_similarity(sig_a: list[int], sig_b: list[int]) -> float:
    """Do MinHash signatures ke beech estimated Jaccard similarity (0.0 .. 1.0) nikalta hai."""
    if not sig_a or len(sig_a) != len(sig_b):
        return 0.0
    matches = sum(1 for a, b in zip(sig_a, sig_b) if a == b)
    return matches / len(sig_a)


@dataclass
class ThresholdEvalMetrics:
    threshold: int
    tp: int
    fp: int
    fn: int
    tn: int
    precision: float
    recall: float
    f1: float


def evaluate_simhash_threshold(
    pairs: list[tuple[str, str, bool]],
    threshold: int = 6,
) -> ThresholdEvalMetrics:
    """Labelled pairs `(text_a, text_b, is_duplicate)` par precision, recall, aur F1 compute karta hai."""
    tp = fp = fn = tn = 0
    for text_a, text_b, expected_dup in pairs:
        pred_dup = is_near_duplicate_simhash(
            compute_simhash(text_a),
            compute_simhash(text_b),
            max_hamming_distance=threshold,
        )
        if pred_dup and expected_dup:
            tp += 1
        elif pred_dup and not expected_dup:
            fp += 1
        elif not pred_dup and expected_dup:
            fn += 1
        else:
            tn += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return ThresholdEvalMetrics(
        threshold=threshold,
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(f1, 4),
    )
