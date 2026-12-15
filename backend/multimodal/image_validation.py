import io
from dataclasses import dataclass, field

from PIL import ExifTags, Image

MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB hard upload cap
MAX_IMAGE_PIXELS = 25_000_000       # 25 MP decompression bomb guard

# Magic-byte signatures for supported web image formats
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
JPEG_MAGIC = b"\xff\xd8\xff"
WEBP_RIFF = b"RIFF"
WEBP_MARKER = b"WEBP"


class ImageValidationError(ValueError):
    """Raised when uploaded bytes fail magic-byte, size, or structural image checks."""


@dataclass
class SanitizedImageResult:
    detected_format: str          # "PNG" | "JPEG" | "WEBP"
    width: int
    height: int
    original_byte_size: int
    sanitized_byte_size: int
    extracted_exif: dict[str, str] = field(default_factory=dict)
    exif_stripped: bool = True
    sanitized_bytes: bytes = b""


def detect_image_magic_bytes(raw_bytes: bytes) -> str | None:
    """
    File extension par bharosa karne ke bajaye raw header bytes check karta hai:
    - PNG: 89 50 4E 47 0D 0A 1A 0A
    - JPEG: FF D8 FF
    - WEBP: 'RIFF' at offset 0..4 AND 'WEBP' at offset 8..12
    """
    if len(raw_bytes) < 12:
        return None
    if raw_bytes.startswith(PNG_MAGIC):
        return "PNG"
    if raw_bytes.startswith(JPEG_MAGIC):
        return "JPEG"
    if raw_bytes[:4] == WEBP_RIFF and raw_bytes[8:12] == WEBP_MARKER:
        return "WEBP"
    return None


def validate_and_sanitize_image(
    raw_bytes: bytes,
    *,
    filename: str = "upload.png",
    max_bytes: int = MAX_IMAGE_BYTES,
) -> SanitizedImageResult:
    """
    Day 11 Hour 1 Image Ingestion & Forensic Validation:
    1. Byte-size limit check karta hai.
    2. Magic-byte signature check karta hai — agar kisi `.txt` ya `.exe` file ko rename karke
       `.png` bana diya gaya ho, toh `ImageValidationError` raise karke reject karta hai.
    3. Pillow se image verify & decode karke EXIF tags read karta hai.
    4. Privacy & security ke liye saara EXIF/GPS metadata strip karke clean image bytes return karta hai.
    """
    if not raw_bytes:
        raise ImageValidationError("Empty image payload.")

    if len(raw_bytes) > max_bytes:
        raise ImageValidationError(f"Image exceeds maximum allowed size of {max_bytes} bytes.")

    magic_fmt = detect_image_magic_bytes(raw_bytes)
    if magic_fmt is None:
        raise ImageValidationError(
            f"Unsupported or spoofed file '{filename}': magic bytes do not match PNG, JPEG, or WebP."
        )

    # Verify structural integrity and decode pixels
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.verify()

        with Image.open(io.BytesIO(raw_bytes)) as img:
            width, height = img.size
            if width <= 0 or height <= 0 or (width * height) > MAX_IMAGE_PIXELS:
                raise ImageValidationError(f"Invalid or oversized image dimensions: {width}x{height}.")

            # Extract readable EXIF tags before stripping
            exif_dict: dict[str, str] = {}
            raw_exif = img.getexif()
            if raw_exif:
                for tag_id, val in raw_exif.items():
                    tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
                    exif_dict[str(tag_name)] = str(val)[:200]

            # Re-encode pixel data without EXIF/GPS metadata
            clean_mode = "RGBA" if img.mode in ("RGBA", "LA", "P") else "RGB"
            converted = img.convert(clean_mode)
            out_buf = io.BytesIO()
            save_fmt = "PNG" if magic_fmt == "PNG" else ("WEBP" if magic_fmt == "WEBP" else "JPEG")
            if save_fmt == "JPEG" and clean_mode == "RGBA":
                converted = converted.convert("RGB")
            converted.save(out_buf, format=save_fmt)
            clean_bytes = out_buf.getvalue()
    except ImageValidationError:
        raise
    except Exception as exc:
        raise ImageValidationError(f"Corrupted image stream in '{filename}': {exc}") from exc

    return SanitizedImageResult(
        detected_format=magic_fmt,
        width=width,
        height=height,
        original_byte_size=len(raw_bytes),
        sanitized_byte_size=len(clean_bytes),
        extracted_exif=exif_dict,
        exif_stripped=True,
        sanitized_bytes=clean_bytes,
    )
