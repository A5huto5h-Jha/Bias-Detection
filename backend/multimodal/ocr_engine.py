import io
from dataclasses import dataclass, field

import cv2
import numpy as np
import pytesseract
from PIL import Image


@dataclass
class OcrWordBox:
    text: str
    confidence: float  # Normalized 0.0 to 1.0
    x: int
    y: int
    width: int
    height: int
    line_num: int


@dataclass
class OcrExtractionResult:
    full_text: str
    lines: list[str]
    word_boxes: list[OcrWordBox]
    mean_confidence: float
    preprocessing_steps: list[str] = field(default_factory=list)


def preprocess_screenshot_for_ocr(image_bytes: bytes) -> np.ndarray:
    """
    OpenCV preprocessing pipeline for news & social-media screenshots:
    1. Decode bytes -> BGR array
    2. Convert to Grayscale (`COLOR_BGR2GRAY`)
    3. Upscale 2x (`INTER_CUBIC`) taaki chhote tweet/headline fonts crisp hon
    4. Denoise + Otsu binary thresholding (`THRESH_BINARY | THRESH_OTSU`)
    """
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("OpenCV failed to decode image bytes.")

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    upscaled = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    blurred = cv2.GaussianBlur(upscaled, (3, 3), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return thresh


def extract_ocr_with_word_boxes(
    image_bytes: bytes,
    *,
    min_confidence: float = 0.25,
) -> OcrExtractionResult:
    """
    Day 11 Hour 2 OCR Engine:
    - OpenCV preprocessing ke baad Tesseract `image_to_data` se har word ka text,
      bounding box (`x, y, width, height`), aur confidence score (`0.0 - 1.0`) nikalta hai.
    - Bounding boxes ko original image scale (`// 2`) par wapas map karta hai taaki
      Frontend UI screenshot par exact highlight overlay draw kar sake.
    """
    processed = preprocess_screenshot_for_ocr(image_bytes)
    steps = ["grayscale", "upscale_2x_cubic", "gaussian_blur_3x3", "otsu_threshold"]

    pil_proc = Image.fromarray(processed)
    data = pytesseract.image_to_data(pil_proc, output_type=pytesseract.Output.DICT)

    word_boxes: list[OcrWordBox] = []
    lines_map: dict[tuple[int, int, int], list[str]] = {}

    n_items = len(data.get("text", []))
    for i in range(n_items):
        raw_word = (data["text"][i] or "").strip()
        if not raw_word:
            continue

        try:
            raw_conf = float(data["conf"][i])
        except (ValueError, TypeError):
            raw_conf = -1.0

        if raw_conf < 0:
            continue

        norm_conf = round(max(0.0, min(1.0, raw_conf / 100.0)), 4)
        if norm_conf < min_confidence:
            continue

        box = OcrWordBox(
            text=raw_word,
            confidence=norm_conf,
            x=int(data["left"][i]) // 2,
            y=int(data["top"][i]) // 2,
            width=max(1, int(data["width"][i]) // 2),
            height=max(1, int(data["height"][i]) // 2),
            line_num=int(data.get("line_num", [0] * n_items)[i]),
        )
        word_boxes.append(box)

        line_key = (
            int(data.get("block_num", [0] * n_items)[i]),
            int(data.get("par_num", [0] * n_items)[i]),
            box.line_num,
        )
        lines_map.setdefault(line_key, []).append(raw_word)

    ordered_lines = [" ".join(words) for _, words in sorted(lines_map.items())]
    full_text = "\n".join(ordered_lines)
    mean_conf = (
        round(sum(w.confidence for w in word_boxes) / len(word_boxes), 4)
        if word_boxes
        else 0.0
    )

    return OcrExtractionResult(
        full_text=full_text,
        lines=ordered_lines,
        word_boxes=word_boxes,
        mean_confidence=mean_conf,
        preprocessing_steps=steps,
    )
