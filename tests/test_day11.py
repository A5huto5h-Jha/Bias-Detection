import io
import uuid
from datetime import datetime, timezone
from unittest.mock import patch

import pytest
from PIL import Image, ImageDraw

from backend.database.models import Article, Evidence, Publisher
from backend.database.session import SessionLocal
from backend.multimodal.image_validation import ImageValidationError, validate_and_sanitize_image
from backend.multimodal.ocr_engine import extract_ocr_with_word_boxes
from backend.multimodal.perceptual_hash import (
    build_visual_evidence_bundle,
    compute_image_dhash,
    find_perceptual_image_matches,
)
from backend.multimodal.screenshot_comparison import compare_screenshot_to_article
from backend.retrieval.deduplication import compute_exact_content_hash


def _make_sample_screenshot_png(headline_text: str, subtext: str = "Published 10:15 AM") -> bytes:
    """Creates a clean synthetic news/tweet screenshot PNG in memory."""
    img = Image.new("RGB", (800, 300), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    # Top banner stripe so perceptual hash has rich spatial structure
    draw.rectangle([0, 0, 800, 45], fill=(20, 40, 90))
    draw.text((24, 70), headline_text, fill=(10, 10, 10))
    draw.text((24, 150), subtext, fill=(80, 80, 80))

    # Attach dummy EXIF Software tag to verify Hour 1 EXIF read + strip
    exif = img.getexif()
    exif[0x0131] = "Adobe Photoshop 25.0"  # Software tag
    buf = io.BytesIO()
    img.save(buf, format="PNG", exif=exif)
    return buf.getvalue()


@pytest.mark.anyio
async def test_day11_multimodal_forensics_ocr_dhash_and_edited_headline_flag():
    db = SessionLocal()
    tag = uuid.uuid4().hex[:8]

    try:
        # --- Hour 1 Done-When: Renamed non-image file MUST be rejected ---
        spoofed_exe_as_png = b"MZ\x90\x00This is an executable renamed to fake.png"
        with pytest.raises(ImageValidationError, match="magic bytes"):
            validate_and_sanitize_image(spoofed_exe_as_png, filename="fake.png")

        # Valid PNG with EXIF metadata -> accepted, EXIF read, and stripped from output bytes
        orig_png = _make_sample_screenshot_png("Minister Announces Rural Grid Expansion")
        sanitized = validate_and_sanitize_image(orig_png, filename="news_capture.png")
        assert sanitized.detected_format == "PNG"
        assert sanitized.extracted_exif.get("Software") == "Adobe Photoshop 25.0"
        assert sanitized.exif_stripped is True
        with Image.open(io.BytesIO(sanitized.sanitized_bytes)) as clean_img:
            assert len(clean_img.getexif()) == 0

        # --- Hour 2 Done-When: OpenCV preprocessing + OCR yields text with word boxes & confidences ---
        # Mock `image_to_data` so test runs identically whether Tesseract.exe is in PATH or not
        fake_tesseract_dict = {
            "text": ["", "Minister", "Admits", "Secret", "Bailout", "Scandal", "Published", "10:15", "AM"],
            "conf": [-1, 96, 94, 95, 92, 97, 89, 88, 91],
            "left": [0, 48, 220, 360, 490, 640, 48, 210, 320],
            "top": [0, 140, 140, 140, 140, 140, 300, 300, 300],
            "width": [0, 150, 120, 115, 130, 145, 140, 95, 60],
            "height": [0, 48, 48, 48, 48, 48, 24, 24, 24],  # Headline line has height=48 (> body height=24)
            "block_num": [0, 1, 1, 1, 1, 1, 2, 2, 2],
            "par_num": [0, 1, 1, 1, 1, 1, 1, 1, 1],
            "line_num": [0, 1, 1, 1, 1, 1, 2, 2, 2],
        }
        with patch("backend.multimodal.ocr_engine.pytesseract.image_to_data", return_value=fake_tesseract_dict):
            ocr_res = extract_ocr_with_word_boxes(sanitized.sanitized_bytes)

        assert "Minister Admits Secret Bailout Scandal" in ocr_res.full_text
        assert len(ocr_res.word_boxes) == 8
        assert all(0.0 <= b.confidence <= 1.0 for b in ocr_res.word_boxes)

        # --- Hour 3 Done-When: Perceptual hash (`dHash`) matches a resized copy of the image ---
        orig_dhash = compute_image_dhash(sanitized.sanitized_bytes)
        with Image.open(io.BytesIO(sanitized.sanitized_bytes)) as im:
            resized_im = im.resize((320, 120), Image.Resampling.BILINEAR)
            resized_buf = io.BytesIO()
            resized_im.save(resized_buf, format="JPEG", quality=75)
        resized_dhash = compute_image_dhash(resized_buf.getvalue())

        matches = find_perceptual_image_matches(
            resized_dhash,
            {"orig-capture": orig_dhash, "unrelated": "0000000000000000"},
            max_hamming_distance=6,
        )
        assert len(matches) >= 1
        assert matches[0].candidate_id == "orig-capture"
        assert matches[0].is_same_image is True

        # --- Hour 4 Done-When: Edited-headline screenshot is flagged via Fuzzy + NLI & stored as Evidence ---
        pub = Publisher(
            name=f"National Herald {tag}",
            domain=f"herald-{tag}.org",
            region="India",
            outlet_type="newspaper",
        )
        db.add(pub)
        db.flush()

        art = Article(
            publisher_id=pub.id,
            url=f"https://herald-{tag}.org/rural-grid",
            canonical_url=f"https://herald-{tag}.org/rural-grid",
            title="Minister Announces Rural Grid Expansion",
            content="The power ministry announced a rural grid expansion plan on Tuesday.",
            content_hash=compute_exact_content_hash(f"rural-grid-{tag}"),
            published_at=datetime.now(timezone.utc),
        )
        db.add(art)
        db.commit()
        db.refresh(art)

        bundle = build_visual_evidence_bundle(sanitized, ocr_res)

        async def mock_headline_nli(premise: str, hypothesis: str) -> dict:
            return {"label": "contradiction", "score": 0.94}

        audit = await compare_screenshot_to_article(
            db,
            art,
            bundle,
            ocr_res,
            nli_fn=mock_headline_nli,
            persist_evidence=True,
        )
        assert audit.headline_edited_flagged is True
        assert audit.parsed_screenshot_headline == "Minister Admits Secret Bailout Scandal"
        assert audit.fuzzy_similarity < 0.82
        assert audit.nli_label == "contradiction"
        assert audit.persisted_evidence_id is not None

        saved_ev = db.query(Evidence).filter(Evidence.id == uuid.UUID(audit.persisted_evidence_id)).first()
        assert saved_ev is not None
        assert saved_ev.modality == "image"
    finally:
        db.close()
