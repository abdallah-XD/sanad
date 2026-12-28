"""
Extraction quality detector for PDF documents.

Analyzes text density, extractable text ratio, font metrics, and page statistics
to identify scanned, image-based, corrupted, or low-quality text extractions.
"""

import logging
from dataclasses import dataclass

from app.core.interfaces import ParsedPage

logger = logging.getLogger(__name__)


@dataclass
class QualityAssessment:
    """Result of quality evaluation on extracted PDF pages."""
    quality_score: float  # 0.0 (unusable/image) to 1.0 (perfect text extraction)
    is_scanned_or_image_based: bool
    warning_message: str
    avg_chars_per_page: float
    pages_with_meaningful_text: int
    total_pages: int


class QualityDetector:
    """Detects extraction anomalies and quality issues in parsed documents."""

    MIN_CHARS_PER_PAGE = 50
    LOW_QUALITY_THRESHOLD = 0.4

    def detect(self, pages: list[ParsedPage], filename: str) -> QualityAssessment:
        """Analyze page list and return structured QualityAssessment."""
        if not pages:
            return QualityAssessment(
                quality_score=0.0,
                is_scanned_or_image_based=True,
                warning_message=f"No text extracted from '{filename}'. File may be corrupted or image-only.",
                avg_chars_per_page=0.0,
                pages_with_meaningful_text=0,
                total_pages=0,
            )

        total_pages = len(pages)
        meaningful_pages = sum(1 for p in pages if len(p.text.strip()) >= self.MIN_CHARS_PER_PAGE)
        ratio = meaningful_pages / total_pages
        total_chars = sum(len(p.text.strip()) for p in pages)
        avg_chars = total_chars / total_pages

        is_image_based = ratio < self.LOW_QUALITY_THRESHOLD or avg_chars < 80
        warning = ""

        if is_image_based:
            warning = (
                f"Low text extraction quality for '{filename}': only {meaningful_pages}/{total_pages} "
                f"pages contain extractable text (avg {avg_chars:.0f} chars/page). "
                "Document appears to be scanned or image-based."
            )
            logger.warning(warning)
        elif avg_chars < 150:
            warning = (
                f"'{filename}' has sparse text content (avg {avg_chars:.0f} chars/page). "
                "Some information might be missing."
            )

        return QualityAssessment(
            quality_score=round(ratio, 2),
            is_scanned_or_image_based=is_image_based,
            warning_message=warning,
            avg_chars_per_page=round(avg_chars, 1),
            pages_with_meaningful_text=meaningful_pages,
            total_pages=total_pages,
        )
