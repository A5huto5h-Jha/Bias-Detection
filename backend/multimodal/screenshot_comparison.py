import re
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from difflib import SequenceMatcher

from sqlalchemy.orm import Session

from backend.database.models import Article, Evidence
from backend.multimodal.ocr_engine import OcrExtractionResult
from backend.multimodal.perceptual_hash import VisualEvidenceBundle

# Optional async NLI verifier: (premise_original_headline, hypothesis_screenshot_headline) -> {"label", "score"}
HeadlineNliFn = Callable[[str, str], Awaitable[dict]]


@dataclass
class ScreenshotHeadlineAuditResult:
    parsed_screenshot_headline: str
    original_article_headline: str
    fuzzy_similarity: float
    nli_label: str              # "entailment" | "neutral" | "contradiction"
    nli_confidence: float
    headline_edited_flagged: bool
    flag_reason: str | None
    persisted_evidence_id: str | None = None


def parse_headline_from_ocr(ocr_res: OcrExtractionResult) -> str:
    """
    Screenshot OCR output se main headline parse karta hai:
    - Sabse bade font height (`box.height`) wale word boxes ki line ko headline maanta hai
      (kyunki news/tweet screenshots mein headline body text se bade font mein hoti hai).
    - Fallback ke taur par pehli non-trivial OCR line leta hai.
    """
    if not ocr_res.word_boxes:
        return ocr_res.lines[0].strip() if ocr_res.lines else ""

    line_heights: dict[int, list[int]] = {}
    line_words: dict[int, list[str]] = {}
    for box in ocr_res.word_boxes:
        line_heights.setdefault(box.line_num, []).append(box.height)
        line_words.setdefault(box.line_num, []).append(box.text)

    best_line_num = max(
        line_heights.keys(),
        key=lambda ln: (sum(line_heights[ln]) / len(line_heights[ln]), -ln),
    )
    return " ".join(line_words[best_line_num]).strip()


def _normalize_headline_tokens(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9\s]", " ", (text or "").lower())
    return " ".join(cleaned.split())


async def compare_screenshot_to_article(
    db: Session,
    article: Article,
    bundle: VisualEvidenceBundle,
    ocr_res: OcrExtractionResult,
    *,
    nli_fn: HeadlineNliFn | None = None,
    fuzzy_edit_threshold: float = 0.82,
    persist_evidence: bool = True,
) -> ScreenshotHeadlineAuditResult:
    """
    Day 11 Hour 4 Screenshot-to-Article Forensics:
    1. OCR output se screenshot ki headline parse karta hai.
    2. Original `Article.title` ke saath normalized fuzzy similarity (`SequenceMatcher`) nikalta hai.
    3. Agar `nli_fn` diya gaya ho, toh original headline (premise) vs. screenshot headline (hypothesis)
       par NLI check chala kar semantic distortion / contradiction pakadta hai.
    4. Agar fuzzy similarity `< 0.82` ho YA NLI `"contradiction"` aaye, toh `headline_edited_flagged=True`
       flag karta hai aur `Evidence(modality="image")` DB mein store karta hai.
    """
    parsed_hl = parse_headline_from_ocr(ocr_res) or (bundle.ocr_lines[0] if bundle.ocr_lines else "")
    orig_hl = (article.title or "").strip()

    norm_a = _normalize_headline_tokens(orig_hl)
    norm_b = _normalize_headline_tokens(parsed_hl)
    fuzzy_sim = round(SequenceMatcher(None, norm_a, norm_b).ratio(), 4) if (norm_a and norm_b) else 0.0

    nli_label = "neutral"
    nli_conf = 0.50
    if nli_fn is not None and orig_hl and parsed_hl:
        nli_out = await nli_fn(orig_hl, parsed_hl)
        nli_label = str(nli_out.get("label", "neutral")).lower()
        nli_conf = float(nli_out.get("score", 0.50))

    reasons: list[str] = []
    if fuzzy_sim < fuzzy_edit_threshold:
        reasons.append(
            f"Headline text differs from original article (fuzzy similarity {fuzzy_sim:.2f} < {fuzzy_edit_threshold:.2f})"
        )
    if nli_label == "contradiction" and nli_conf >= 0.60:
        reasons.append(
            f"NLI detected semantic contradiction between original and screenshot headline (conf={nli_conf:.2f})"
        )

    flagged = len(reasons) > 0
    reason_str = "; ".join(reasons) if reasons else None

    ev_id_str: str | None = None
    if persist_evidence:
        ev_row = Evidence(
            article_id=article.id,
            modality="image",
            text=bundle.visible_text or parsed_hl,
            source_reference=f"{article.url}#screenshot-{bundle.perceptual_hash_hex}",
            content_hash=bundle.perceptual_hash_hex,
            published_at=article.published_at,
        )
        db.add(ev_row)
        db.commit()
        db.refresh(ev_row)
        ev_id_str = str(ev_row.id)

    return ScreenshotHeadlineAuditResult(
        parsed_screenshot_headline=parsed_hl,
        original_article_headline=orig_hl,
        fuzzy_similarity=fuzzy_sim,
        nli_label=nli_label,
        nli_confidence=nli_conf,
        headline_edited_flagged=flagged,
        flag_reason=reason_str,
        persisted_evidence_id=ev_id_str,
    )
