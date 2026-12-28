"""
OCR engine for Arabic legal PDFs — EasyOCR Primary Policy.

Architecture decision (confirmed by diagnostic 2026-07-24):
  Tesseract consistently misreads Arabic numerals inside parentheses,
  silently drops 'مادة' keywords, and hallucinates Latin characters for
  Arabic digits. It is NOT suitable as a primary engine for Arabic legal text.

Policy:
  - EasyOCR is the SOLE OCR engine for any page requiring OCR.
  - Tesseract is NOT used in this pipeline.
  - EasyOCR is initialized once (lazy) and reused across pages.
  - CPU-only mode is the default (GPU supported via `gpu=True` if available).
"""

import logging
import time
from pathlib import Path

from app.services.parsing.arabic_text_utils import normalize_arabic, assess_ocr_quality

logger = logging.getLogger(__name__)


class EasyOCREngine:
    """
    High-accuracy Arabic OCR using EasyOCR.
    Initialized once and reused to avoid model reload overhead per page.
    """

    def __init__(self, gpu: bool = False):
        import easyocr
        logger.info("Initializing EasyOCR reader (ara, en) — this is a one-time cost...")
        self.reader = easyocr.Reader(['ar', 'en'], gpu=gpu)
        logger.info("EasyOCR reader ready.")

    def extract_text_from_page(self, page) -> tuple[str, str, float]:
        """
        Extract Arabic text from a PyMuPDF page object using EasyOCR.

        Returns:
            (raw_text, cleaned_text, quality_score)
        """
        try:
            t0 = time.time()
            pix = page.get_pixmap(dpi=300)
            img_data = pix.tobytes("png")
            results = self.reader.readtext(img_data, detail=0, paragraph=True)
            raw_text = "\n".join(results)
            cleaned_text = normalize_arabic(raw_text)
            quality = assess_ocr_quality(cleaned_text)
            elapsed = time.time() - t0
            logger.debug(f"EasyOCR: {len(cleaned_text)} chars, quality={quality:.2f}, time={elapsed:.1f}s")
            return raw_text, cleaned_text, quality
        except Exception as e:
            logger.warning(f"EasyOCR extraction failed: {e}")
            return "", "", 0.0


class ArabicOCRFallback:
    """
    Primary OCR orchestrator for Arabic legal PDFs.

    Uses EasyOCR exclusively — Tesseract is NOT used because it:
    - Misreads Arabic digits inside parentheses (e.g. (49) → 494)
    - Hallucitanes Latin letters for Arabic digits (e.g. (7) → (V))
    - Silently drops the word 'مادة' on many pages, causing regex to miss articles

    EasyOCR is initialized once (lazy) and shared across all pages in a document.
    """

    def __init__(self, gpu: bool = False):
        self._gpu = gpu
        self._engine: EasyOCREngine | None = None  # Lazy-loaded on first use

    def _get_engine(self) -> EasyOCREngine:
        if self._engine is None:
            self._engine = EasyOCREngine(gpu=self._gpu)
        return self._engine

    def extract_text_from_page(self, page) -> tuple[str, str, float, str]:
        """
        Extract text from a PyMuPDF page using EasyOCR.

        Returns:
            (raw_text, cleaned_text, quality_score, engine_name)
        """
        raw, cleaned, quality = self._get_engine().extract_text_from_page(page)
        return raw, cleaned, quality, "easyocr"
