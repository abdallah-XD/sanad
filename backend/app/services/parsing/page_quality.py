"""
Centralized page quality checker for PDF extraction.

Determines whether a page needs OCR based on the quality of its directly
extracted text. All OCR-trigger heuristics are in one place so they can be
independently tested and tuned without touching the parser logic.
"""

import re
import logging

from app.services.parsing.arabic_text_utils import (
    arabic_density,
    ARTICLE_MARKER_PATTERN,
)

logger = logging.getLogger(__name__)

# Minimum meaningful characters for a body page in an Arabic legal document.
# Header/footer-only pages often have 20-60 characters of text but no content.
MIN_MEANINGFUL_CHARS = 0

# A valid Arabic body page should have at least 25% Arabic characters.
MIN_ARABIC_DENSITY = 0.25

# Maximum tolerated Latin character ratio in an Arabic-primary document.
MAX_LATIN_RATIO = 0.08


class PageQualityChecker:
    """
    Evaluates whether a page's extracted text is good enough to use directly,
    or whether OCR should be run instead.

    Use `needs_ocr(raw_text)` as the single entry point.
    """

    def needs_ocr(self, raw_text: str) -> bool:
        """
        Return True if the page requires OCR, False if the text is usable.

        Checks (in order):
        1. Empty / too short — likely a scanned page with no text layer.
        2. Low Arabic density — font-mapping corruption produces Latin garbage.
        3. High Latin ratio — reversed font encoding.
        4. Header/footer only — technically non-empty but has no body content.
        """
        reason = self._ocr_reason(raw_text)
        if reason:
            logger.debug(f"OCR needed: {reason} (text length={len(raw_text)})")
            return True
        return False

    def _ocr_reason(self, text: str) -> str | None:
        """Return a reason string if OCR is needed, None if text is OK."""

        # 1. Empty or near-empty
        stripped = text.strip()
        if len(stripped) < MIN_MEANINGFUL_CHARS:
            return f"too short ({len(stripped)} chars < {MIN_MEANINGFUL_CHARS})"

        total = len(text)

        # 2. Arabic density check
        density = arabic_density(text)
        if density < MIN_ARABIC_DENSITY:
            # Allow exception: if article markers are present, accept low density
            # (could be a mixed Arabic/table page)
            has_markers = bool(ARTICLE_MARKER_PATTERN.search(text))
            if not has_markers:
                return f"low Arabic density ({density:.2f} < {MIN_ARABIC_DENSITY})"

        # 3. Latin character ratio check
        latin_chars = sum(1 for c in text if c.isascii() and c.isalpha())
        latin_ratio = latin_chars / total if total > 0 else 0
        if latin_ratio > MAX_LATIN_RATIO:
            return f"high Latin ratio ({latin_ratio:.2f} > {MAX_LATIN_RATIO})"

        # 4. Junk symbol ratio
        junk = re.findall(r"[^\w\s\.\,\;\:\-\(\)\[\]\%\/\"\'\'،؛؟!\u0600-\u06FF0-9]", text)
        junk_ratio = len(junk) / total if total > 0 else 0
        if junk_ratio > 0.10:
            return f"high junk ratio ({junk_ratio:.2f})"

        # 5. Header/footer only: text has content but no Arabic words longer than 2 chars
        arabic_words = re.findall(r"[\u0600-\u06FF]{3,}", text)
        if len(arabic_words) < 5:
            return f"too few meaningful Arabic words ({len(arabic_words)})"

        return None

    def quality_report(self, raw_text: str) -> dict:
        """Return a structured quality report for debugging/audit."""
        stripped = raw_text.strip()
        total = len(raw_text) if raw_text else 0
        latin_chars = sum(1 for c in raw_text if c.isascii() and c.isalpha()) if raw_text else 0
        junk = re.findall(r"[^\w\s\.\,\;\:\-\(\)\[\]\%\/\"\'\'،؛؟!\u0600-\u06FF0-9]", raw_text) if raw_text else []
        arabic_words = re.findall(r"[\u0600-\u06FF]{3,}", raw_text) if raw_text else []

        return {
            "char_count": len(stripped),
            "arabic_density": round(arabic_density(raw_text), 3) if raw_text else 0.0,
            "latin_ratio": round(latin_chars / total, 3) if total > 0 else 0.0,
            "junk_ratio": round(len(junk) / total, 3) if total > 0 else 0.0,
            "arabic_word_count": len(arabic_words),
            "has_article_markers": bool(ARTICLE_MARKER_PATTERN.search(raw_text)) if raw_text else False,
            "needs_ocr": self.needs_ocr(raw_text),
            "ocr_reason": self._ocr_reason(raw_text),
        }
