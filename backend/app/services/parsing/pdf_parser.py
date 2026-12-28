"""
PDF parser — Arabic-first, EasyOCR-primary extraction pipeline.

Strategy:
1. Try PyMuPDF direct text extraction (fast).
2. Run PageQualityChecker — if quality fails, run EasyOCR (primary, not Tesseract).
3. Detect TOC pages dynamically (dot-leaders, page-ref patterns) and flag them.
4. Store both raw_text (original) and text (cleaned) per page.
5. Never discard a page — always produce some output even if empty.

Design decision:
  EasyOCR is the ONLY OCR engine used. Tesseract is not in this pipeline.
  See ocr_fallback.py for full rationale.
"""

import logging
import re
from pathlib import Path

import pymupdf  # fitz

from app.core.interfaces import DocumentParser, ParsedDocument, ParsedPage
from app.services.parsing.arabic_text_utils import normalize_arabic, normalize_article_markers
from app.services.parsing.page_quality import PageQualityChecker
from app.services.parsing.quality_detector import QualityDetector

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# TOC Detection Patterns
# ---------------------------------------------------------------------------

# Dot-leaders: 3+ consecutive dots or Arabic-style dot leaders (.............)
_TOC_DOT_LEADER = re.compile(r'\.{4,}|…{2,}|\u00B7{4,}')

# Page reference at end of TOC line: line ending with a number (page number)
_TOC_PAGE_REF = re.compile(r'\d+\s*$', re.MULTILINE)

# "مادة N: short title" with NO body paragraph following — typical TOC entry
_TOC_ARTICLE_ENTRY = re.compile(
    r'(?:مادة|المادة)\s*[\(]?\s*[٠-٩0-9]+\s*[\)]?\s*[:\-]\s*[^\n]{5,60}\n',
)

# Filler lines common in TOC pages: "الصفحة", "رقم", "الموضوع", etc.
_TOC_HEADER_WORDS = re.compile(r'(الصفحة|رقم الصفحة|المحتويات|فهرس|رقم المادة|الموضوع)')


def _is_toc_page(page_text: str) -> bool:
    """
    Determine if a page is a Table of Contents page.

    Returns True if 2+ strong signals are detected:
      1. Multiple dot-leader lines (.........)
      2. Many lines ending with a number (page references)
      3. Multiple short مادة N: title entries
      4. TOC header words present (فهرس, المحتويات, etc.)
      5. Very high ratio of short lines
    """
    if not page_text or len(page_text.strip()) < 50:
        return False

    signals = 0
    lines = [l.strip() for l in page_text.splitlines() if l.strip()]

    # Signal 1: dot leaders — lines containing 4+ consecutive dots
    dot_leader_lines = sum(1 for l in lines if _TOC_DOT_LEADER.search(l))
    if dot_leader_lines >= 3:
        signals += 3  # Very strong indicator
    elif dot_leader_lines >= 1:
        signals += 1

    # Signal 2: lines ending with a number (page references) — short lines only
    page_ref_lines = sum(
        1 for l in lines
        if _TOC_PAGE_REF.search(l) and len(l) < 120
    )
    if page_ref_lines >= 5:
        signals += 2
    elif page_ref_lines >= 3:
        signals += 1

    # Signal 3: مادة N: short title entries (TOC style — title is short)
    article_entries = sum(
        1 for l in lines
        if re.search(r'(?:مادة|المادة)\s*[\(]?\s*[٠-٩0-9]+\s*[\)]?\s*[:‒\-]', l)
        and len(l) < 100
    )
    if article_entries >= 4:
        signals += 2
    elif article_entries >= 2:
        signals += 1

    # Signal 4: TOC header words
    if _TOC_HEADER_WORDS.search(page_text):
        signals += 1

    # Signal 5: very high ratio of short lines (TOC = many short lines)
    if lines:
        short_ratio = sum(1 for l in lines if len(l) < 100) / len(lines)
        if short_ratio > 0.85 and len(lines) >= 5:
            signals += 1

    return signals >= 2


class PyMuPDFParser(DocumentParser):
    """Arabic-first PDF parser — EasyOCR primary, dynamic TOC detection."""

    SUPPORTED_EXTENSIONS = [".pdf"]

    def parse(self, file_path: str) -> ParsedDocument:
        """Parse a PDF file into structured pages with quality assessment."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        if path.suffix.lower() not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file type: {path.suffix}")

        logger.info(f"Parsing PDF: {path.name}")

        pages = self._extract_pages(str(path))

        # Build markdown summary (excluding TOC pages)
        markdown_content = "\n\n".join(p.text for p in pages if p.text and not p.is_toc)

        detected_headings = self._extract_headings(markdown_content)

        quality_assessment = QualityDetector().detect(pages, path.name)
        quality_score = quality_assessment.quality_score
        quality_warning = quality_assessment.warning_message

        toc_pages = sum(1 for p in pages if p.is_toc)
        ocr_pages = sum(1 for p in pages if "easyocr" in p.extraction_method.lower())
        logger.info(
            f"Parsed {path.name}: {len(pages)} pages total, "
            f"{toc_pages} TOC pages excluded, "
            f"{ocr_pages} EasyOCR pages, "
            f"quality={quality_score:.2f}"
        )

        return ParsedDocument(
            filename=path.name,
            pages=pages,
            total_pages=len(pages),
            detected_headings=detected_headings,
            markdown_content=markdown_content,
            quality_score=quality_score,
            quality_warning=quality_warning,
        )

    def supported_extensions(self) -> list[str]:
        return self.SUPPORTED_EXTENSIONS

    def _extract_pages(self, file_path: str) -> list[ParsedPage]:
        """
        Extract text per page.

        For each page:
        1. Try PyMuPDF direct text extraction.
        2. Run PageQualityChecker — if quality fails, run EasyOCR.
        3. Detect TOC pages and flag with is_toc=True.
        4. Normalize and store both raw and cleaned text.
        """
        pages: list[ParsedPage] = []
        quality_checker = PageQualityChecker()
        ocr_engine = None  # Lazy-loaded on first OCR page

        try:
            doc = pymupdf.open(file_path)
            total_pages = len(doc)

            for page_num in range(total_pages):
                page = doc[page_num]
                raw_text = page.get_text("text").strip()

                extraction_method = "pymupdf_text"
                ocr_confidence = 1.0
                final_raw = raw_text
                final_cleaned = ""

                # --- Quality gate ---
                if quality_checker.needs_ocr(raw_text):
                    report = quality_checker.quality_report(raw_text)
                    logger.info(
                        f"Page {page_num + 1}/{total_pages}: OCR needed "
                        f"({report['ocr_reason']}, chars={report['char_count']})"
                    )

                    if ocr_engine is None:
                        from app.services.parsing.ocr_fallback import ArabicOCRFallback
                        ocr_engine = ArabicOCRFallback()

                    ocr_raw, ocr_cleaned, quality, engine_name = ocr_engine.extract_text_from_page(page)

                    if ocr_cleaned and len(ocr_cleaned.strip()) >= 50:
                        final_raw = ocr_raw
                        final_cleaned = ocr_cleaned
                        extraction_method = engine_name
                        ocr_confidence = quality
                        logger.info(
                            f"Page {page_num + 1}: OCR ({engine_name}) produced "
                            f"{len(ocr_cleaned)} chars, quality={quality:.2f}"
                        )
                    else:
                        final_cleaned = normalize_arabic(raw_text) if raw_text else ""
                        extraction_method = "pymupdf_text_low_quality"
                        ocr_confidence = 0.2
                        logger.warning(
                            f"Page {page_num + 1}: both direct extraction and OCR produced "
                            f"poor results. Proceeding with low-quality text."
                        )
                else:
                    # Direct extraction passed quality check
                    final_cleaned = normalize_arabic(raw_text)
                    logger.debug(f"Page {page_num + 1}/{total_pages}: direct extraction OK ({len(raw_text)} chars)")

                # Normalize article markers (fix EasyOCR RTL artifacts)
                if final_cleaned:
                    final_cleaned = normalize_article_markers(final_cleaned)

                # Detect TOC page
                is_toc = _is_toc_page(final_cleaned)
                if is_toc:
                    logger.info(f"Page {page_num + 1}: detected as TOC — will be excluded from article parsing.")

                headings = self._detect_page_headings(page)
                pages.append(ParsedPage(
                    page_number=page_num + 1,
                    text=final_cleaned,
                    raw_text=final_raw,
                    extraction_method=extraction_method,
                    ocr_confidence=ocr_confidence,
                    headings=headings,
                    is_toc=is_toc,
                ))

            doc.close()

        except Exception as e:
            logger.error(f"PyMuPDF page extraction failed: {e}", exc_info=True)

        return pages

    def _detect_page_headings(self, page) -> list[str]:
        """Detect headings on a page by analyzing font sizes."""
        headings: list[str] = []
        try:
            blocks = page.get_text("dict")["blocks"]
            font_sizes: list[float] = []
            text_spans: list[tuple[str, float]] = []

            for block in blocks:
                if "lines" not in block:
                    continue
                for line in block["lines"]:
                    for span in line["spans"]:
                        text = span["text"].strip()
                        size = span["size"]
                        if text and len(text) > 2:
                            font_sizes.append(size)
                            text_spans.append((text, size))

            if not font_sizes:
                return headings

            avg_size = sum(font_sizes) / len(font_sizes)
            heading_threshold = avg_size * 1.15

            for text, size in text_spans:
                if size >= heading_threshold and len(text) < 200:
                    headings.append(text)
        except Exception:
            pass

        return headings

    def _extract_headings(self, markdown_content: str) -> list[str]:
        """Extract heading texts from markdown content."""
        heading_pattern = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)
        return [match.group(2).strip() for match in heading_pattern.finditer(markdown_content)]
