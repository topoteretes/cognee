import asyncio
import os
import threading
from functools import lru_cache
from typing import Any

from cognee.infrastructure.files.storage import get_file_storage, get_storage_config
from cognee.infrastructure.files.utils.get_file_metadata import get_file_metadata_sync
from cognee.infrastructure.llm.config import get_llm_config
from cognee.infrastructure.llm.LLMGateway import LLMGateway
from cognee.infrastructure.llm.prompts import render_prompt
from cognee.infrastructure.loaders.LoaderInterface import LoaderInterface, LoaderResult
from cognee.infrastructure.loaders.store_derived_text import store_derived_text
from cognee.infrastructure.loaders.utils.require_llm import require_llm_for_media
from cognee.shared.logging_utils import get_logger

logger = get_logger(__name__)

MAX_OCR_TEXT_LENGTH = 8000


class ImageLoader(LoaderInterface):
    """
    Core image file loader.

    Transcribes images with a vision LLM using an extraction-oriented prompt (disable via
    IMAGE_EXTRACTION_ENABLED=false). When IMAGE_OCR_ENABLED is set, text from a local OCR pass
    (rapidocr-onnxruntime) is appended to the transcription.
    Supports optional EXIF metadata extraction and perceptual-hash deduplication
    when the corresponding env vars are enabled.
    """

    loader_name = "image_loader"

    @property
    def supported_extensions(self) -> list[str]:
        """Supported image file extensions."""
        return [
            "png",
            "dwg",
            "xcf",
            "jpg",
            "jpe",
            "jpeg",
            "jpx",
            "apng",
            "gif",
            "webp",
            "cr2",
            "tif",
            "tiff",
            "bmp",
            "jxr",
            "psd",
            "ico",
            "heic",
            "avif",
        ]

    @property
    def supported_mime_types(self) -> list[str]:
        """Supported MIME types for image content."""
        return [
            "image/png",
            "image/vnd.dwg",
            "image/x-xcf",
            "image/jpeg",
            "image/jpx",
            "image/apng",
            "image/gif",
            "image/webp",
            "image/x-canon-cr2",
            "image/tiff",
            "image/bmp",
            "image/jxr",
            "image/vnd.adobe.photoshop",
            "image/vnd.microsoft.icon",
            "image/heic",
            "image/avif",
        ]

    def can_handle(self, extension: str, mime_type: str) -> bool:
        """Check if file can be handled by this loader."""
        return bool(
            extension in self.supported_extensions and mime_type in self.supported_mime_types
        )

    def _prepare(self, file_path: str) -> str:
        with open(file_path, "rb") as f:
            file_metadata = get_file_metadata_sync(f)
        return "text_" + file_metadata["content_hash"] + ".txt"

    async def load(self, file_path: str, **kwargs: Any) -> "str | LoaderResult":
        """
        Transcribe the image and return the extracted text.

        When IMAGE_EXIF_ENABLED=true, extracts EXIF metadata (timestamp, camera
        make/model, GPS coordinates) from the image and appends it to the
        transcribed content.

        When IMAGE_PERCEPTUAL_HASH_ENABLED=true, computes a perceptual hash
        of the image using PIL. The hash can be used downstream for near-duplicate
        detection; a basic dedup check against previously-ingested hashes is
        performed when this flag is on.

        Args:
            file_path: Path to the image file
            **kwargs: Additional arguments (e.g. persist)

        Returns:
            Path to the stored text file, or the text itself when persist=False

        Raises:
            FileNotFoundError: If the file does not exist
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        require_llm_for_media(
            "Image", "cognee describes images with a vision model before indexing them"
        )

        storage_file_name = await asyncio.to_thread(self._prepare, file_path)
        content_parts = []

        # --- Step 1: Vision-LLM transcription ---
        prompt, max_completion_tokens, reasoning_effort = self._transcription_overrides()
        result = await LLMGateway.transcribe_image(
            file_path,
            prompt=prompt,
            max_completion_tokens=max_completion_tokens,
            reasoning_effort=reasoning_effort,
        )
        content = result.choices[0].message.content or ""
        if not content:
            logger.warning(
                f"Empty image transcription for {file_path}; "
                "try raising IMAGE_TRANSCRIPTION_MAX_COMPLETION_TOKENS."
            )

        if self._ocr_enabled():
            ocr_text = await self._extract_ocr_text(file_path)
            if ocr_text:
                content = f"{content}\n\n[OCR extracted text]\n{ocr_text}"

        content_parts.append(content)

        # --- Step 2: Optional EXIF metadata extraction ---
        if os.environ.get("IMAGE_EXIF_ENABLED", "false").lower() == "true":
            exif_text = await asyncio.to_thread(self._extract_exif_metadata, file_path)
            if exif_text:
                content_parts.append(f"\n\n[EXIF Metadata]\n{exif_text}")

        # --- Step 3: Optional perceptual-hash dedup ---
        image_hash: str | None = None
        if os.environ.get("IMAGE_PERCEPTUAL_HASH_ENABLED", "false").lower() == "true":
            image_hash = await asyncio.to_thread(self._compute_perceptual_hash, file_path)
            if image_hash is not None:
                content_parts.append(f"\n[Perceptual Hash: {image_hash}]")
                # Basic in-memory dedup check
                if self._is_duplicate(image_hash):
                    # Still return the content but flag it
                    content_parts.append(
                        "[Duplicate: visually similar to a previously ingested image]"
                    )

        combined_content = "".join(content_parts)

        if not kwargs.get("persist", True):
            return combined_content

        storage_config = get_storage_config()
        data_root_directory = storage_config["data_root_directory"]
        storage = get_file_storage(data_root_directory)

        result = await store_derived_text(storage, storage_file_name, combined_content)

        # If dedup is enabled, store the hash for future comparison
        if (
            os.environ.get("IMAGE_PERCEPTUAL_HASH_ENABLED", "false").lower() == "true"
            and image_hash is not None
        ):
            self._store_hash(image_hash)

        return result

    def _ocr_enabled(self) -> bool:
        """Whether OCR extraction is enabled via the IMAGE_OCR_ENABLED env flag."""
        return os.getenv("IMAGE_OCR_ENABLED", "false").lower() == "true"

    def _transcription_overrides(self) -> tuple[str | None, int | None, str | None]:
        """Return the configured extraction prompt, token cap, and reasoning effort (on by
        default); set IMAGE_EXTRACTION_ENABLED=false for (None, None, None) to keep the legacy
        caption prompt."""
        if os.getenv("IMAGE_EXTRACTION_ENABLED", "true").lower() == "false":
            return None, None, None
        llm_config = get_llm_config()
        prompt_path = llm_config.image_transcription_prompt_path
        if os.path.isabs(prompt_path):
            base_directory = os.path.dirname(prompt_path)
            prompt_path = os.path.basename(prompt_path)
        else:
            base_directory = None
        prompt = render_prompt(prompt_path, {}, base_directory=base_directory)
        return (
            prompt,
            llm_config.image_transcription_max_completion_tokens,
            llm_config.image_transcription_reasoning_effort,
        )

    @staticmethod
    @lru_cache(maxsize=1)
    def _get_ocr_engine() -> Any:
        """Build the RapidOCR engine once (cached). Requires the rapidocr-onnxruntime dependency."""
        try:
            from rapidocr_onnxruntime import RapidOCR  # ty: ignore[unresolved-import]
        except ImportError as e:
            raise ImportError(
                "rapidocr-onnxruntime is required for image OCR. "
                'Install with: pip install "cognee[rapidocr]"'
            ) from e

        # Disable the 180-degree angle classifier: it only helps fully upside-down text
        # (rare for screenshots/charts/scans) and otherwise false-flips upright lines.
        return RapidOCR(use_cls=False)

    async def _extract_ocr_text(self, file_path: str) -> str:
        """Run local OCR on the image, returning extracted text (empty string on OCR failure)."""
        engine = self._get_ocr_engine()
        try:
            # RapidOCR is blocking CPU work; offload it so the event loop stays free.
            ocr_result, _ = await asyncio.to_thread(engine, file_path)
        except Exception:
            logger.exception(f"OCR failed for {file_path}")
            return ""
        if not ocr_result:
            return ""
        # Each result row is [bounding_box, text, confidence]; keep the recognized text.
        text = "\n".join(line[1] for line in ocr_result).strip()
        if len(text) > MAX_OCR_TEXT_LENGTH:
            text = text[: MAX_OCR_TEXT_LENGTH - 3] + "..."
        return text

    # ------------------------------------------------------------------
    #  EXIF extraction helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_exif_metadata(file_path: str) -> str | None:
        """
        Extract human-readable EXIF metadata from an image file.

        Returns a formatted string with datetime, camera info, and GPS
        coordinates when available, or None if the image has no EXIF data.
        """
        try:
            from PIL import Image
            from PIL.ExifTags import TAGS
        except ImportError:
            return None

        try:
            with Image.open(file_path) as img:
                # _getexif exists only on the JPEG plugin; other formats fall through to None
                # exactly as the AttributeError did before.
                get_exif = getattr(img, "_getexif", None)
                exif_data = get_exif() if callable(get_exif) else None
        except Exception:
            logger.debug(
                "Falling back to None after error in ImageLoader._extract_exif_metadata",
                exc_info=True,
            )
            return None

        if exif_data is None:
            return None

        interesting_tags = {
            271: "Camera Make",
            272: "Camera Model",
            36867: "Date Taken",
            37500: "Maker Note",
            34853: "GPS Info",
            33434: "Exposure Time",
            33437: "F Number",
            34855: "ISO Speed",
            37386: "Focal Length",
        }

        lines = []
        for tag_id, tag_name in interesting_tags.items():
            raw_value = exif_data.get(tag_id)
            if raw_value is None:
                continue

            if tag_id == 34853 and isinstance(raw_value, dict):
                # GPS Info – extract coordinates
                gps_text = _format_gps_info(raw_value)
                if gps_text:
                    lines.append(f"{tag_name}: {gps_text}")
            elif tag_id == 36867:
                # DateTimeOriginal – keep as-is
                lines.append(f"{tag_name}: {raw_value}")
            else:
                lines.append(f"{tag_name}: {raw_value}")

        if not lines:
            return None

        return "\n".join(lines)

    # ------------------------------------------------------------------
    #  Perceptual hash helpers
    # ------------------------------------------------------------------

    _seen_hashes: set[str] = set()
    _seen_hashes_lock: threading.Lock = threading.Lock()

    @staticmethod
    def _compute_perceptual_hash(file_path: str) -> str | None:
        """
        Compute a 64-bit perceptual (difference) hash for the image using
        only PIL — no external ``imagehash`` dependency required.

        Returns the hash as a hex string, or None on failure.
        """
        try:
            from PIL import Image
        except ImportError:
            return None

        try:
            with Image.open(file_path) as img:
                return _dhash(img)
        except Exception:
            logger.debug(
                "Falling back to None after error in ImageLoader._compute_perceptual_hash",
                exc_info=True,
            )
            return None

    @classmethod
    def _is_duplicate(cls, image_hash: str) -> bool:
        """Check whether this hash has been seen before (in-session)."""
        with cls._seen_hashes_lock:
            return image_hash in cls._seen_hashes

    @classmethod
    def _store_hash(cls, image_hash: str) -> None:
        """Record a hash value for future duplicate checks."""
        with cls._seen_hashes_lock:
            cls._seen_hashes.add(image_hash)

    @classmethod
    def reset_hashes(cls) -> None:
        """Clear the seen-hash set (mainly for testing)."""
        with cls._seen_hashes_lock:
            cls._seen_hashes.clear()


# ------------------------------------------------------------------
#  Module-level helpers (no Pillow/exif dep needed at import time)
# ------------------------------------------------------------------


def _dhash(image, hash_size: int = 8) -> str:
    """
    Difference hash: resize to (hash_size+1 x hash_size), convert to
    grayscale, compare adjacent columns, and pack bits into a hex string.
    """
    from PIL import Image

    image = image.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    pixels = list(image.getdata())
    # pixels now has (hash_size+1) * hash_size entries, row-major
    bits: list[str] = []
    for row in range(hash_size):
        row_start = row * (hash_size + 1)
        for col in range(hash_size):
            left = pixels[row_start + col]
            right = pixels[row_start + col + 1]
            bits.append("1" if left > right else "0")
    # Pack bits into hex
    hex_digits: list[str] = []
    for i in range(0, len(bits), 4):
        nibble = bits[i : i + 4]
        hex_digits.append(f"{int(''.join(nibble), 2):x}")
    return "".join(hex_digits)


def _format_gps_info(gps_dict: dict) -> str | None:
    """Format GPSInfo dict (tag 34853) into human-readable coordinates."""
    try:
        from PIL.ExifTags import GPSTAGS
    except ImportError:
        return None

    def _to_decimal(values, ref: str) -> float | None:
        """Convert (degrees, minutes, seconds) tuple to decimal degrees."""
        if not values or len(values) < 3:
            return None
        try:
            d, m, s = float(values[0]), float(values[1]), float(values[2])
            decimal = d + m / 60.0 + s / 3600.0
            if ref in ("S", "W"):
                decimal *= -1
            return decimal
        except (TypeError, ValueError):
            return None

    try:
        lat = _to_decimal(gps_dict.get(2), gps_dict.get(1, "N"))  # GPSLatitude, GPSLatitudeRef
        lon = _to_decimal(gps_dict.get(4), gps_dict.get(3, "E"))  # GPSLongitude, GPSLongitudeRef
    except Exception:
        logger.debug("Falling back to None after error in _format_gps_info", exc_info=True)
        return None

    parts = []
    if lat is not None:
        parts.append(f"{lat:.6f}°{'N' if lat >= 0 else 'S'}")
    if lon is not None:
        parts.append(f"{lon:.6f}°{'E' if lon >= 0 else 'W'}")
    if not parts:
        return None
    return ", ".join(parts)
