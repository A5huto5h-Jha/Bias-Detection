import io
from dataclasses import dataclass

from PIL import Image

from backend.multimodal.image_validation import SanitizedImageResult
from backend.multimodal.ocr_engine import OcrExtractionResult


@dataclass
class VisualEvidenceBundle:
    perceptual_hash_hex: str
    visible_text: str
    ocr_lines: list[str]
    caption_text: str
    exif_metadata: dict[str, str]
    dimensions: tuple[int, int]
    mean_ocr_confidence: float


@dataclass
class PerceptualMatchResult:
    candidate_id: str
    query_dhash: str
    candidate_dhash: str
    hamming_distance: int
    similarity_score: float
    is_same_image: bool


def compute_image_dhash(image_bytes: bytes, hash_size: int = 8) -> str:
    """
    Day 11 Hour 3 Perceptual Hash (`dHash` — 64-bit):
    1. Image ko grayscale mein convert karke `(hash_size + 1) x hash_size` (`9 x 8`) par resize karta hai.
    2. Har row mein adjacent pixels ke brightness gradient (`left_pixel > right_pixel`) se 64 bits banata hai.
    3. Resized, cropped-slightly, ya re-compressed JPEG/PNG copies ka `dHash` lagbhag identical rehta hai!
    """
    with Image.open(io.BytesIO(image_bytes)) as img:
        gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
        pixels = list(gray.getdata())

    bits: list[str] = []
    row_width = hash_size + 1
    for row in range(hash_size):
        row_start = row * row_width
        for col in range(hash_size):
            left_px = pixels[row_start + col]
            right_px = pixels[row_start + col + 1]
            bits.append("1" if left_px > right_px else "0")

    bit_string = "".join(bits)
    return f"{int(bit_string, 2):016x}"


def hamming_distance_hex(hash_a: str, hash_b: str) -> int:
    """Counts differing bit positions between two equal-length hex perceptual hashes."""
    val_a = int(hash_a, 16)
    val_b = int(hash_b, 16)
    return (val_a ^ val_b).bit_count()


def find_perceptual_image_matches(
    query_dhash: str,
    corpus_hashes: dict[str, str],
    *,
    max_hamming_distance: int = 6,
) -> list[PerceptualMatchResult]:
    """
    Corpus ke stored image hashes mein se resized/re-saved matches dhundhta hai:
    - 64 bits mein se `<= 6` bits ka difference (`>= 90.6%` visual similarity) same image signal karta hai.
    """
    matches: list[PerceptualMatchResult] = []
    for cid, cand_hash in corpus_hashes.items():
        dist = hamming_distance_hex(query_dhash, cand_hash)
        sim = round(max(0.0, 1.0 - (dist / 64.0)), 4)
        if dist <= max_hamming_distance:
            matches.append(
                PerceptualMatchResult(
                    candidate_id=cid,
                    query_dhash=query_dhash,
                    candidate_dhash=cand_hash,
                    hamming_distance=dist,
                    similarity_score=sim,
                    is_same_image=True,
                )
            )
    matches.sort(key=lambda m: (m.hamming_distance, m.candidate_id))
    return matches


def build_visual_evidence_bundle(
    sanitized: SanitizedImageResult,
    ocr_res: OcrExtractionResult,
    *,
    provided_caption: str = "",
) -> VisualEvidenceBundle:
    """Combines perceptual hash, OCR visible text, caption, and EXIF metadata into one unit."""
    dhash = compute_image_dhash(sanitized.sanitized_bytes)
    inferred_caption = provided_caption.strip() or (ocr_res.lines[-1] if ocr_res.lines else "")
    return VisualEvidenceBundle(
        perceptual_hash_hex=dhash,
        visible_text=ocr_res.full_text,
        ocr_lines=ocr_res.lines,
        caption_text=inferred_caption,
        exif_metadata=sanitized.extracted_exif,
        dimensions=(sanitized.width, sanitized.height),
        mean_ocr_confidence=ocr_res.mean_confidence,
    )
