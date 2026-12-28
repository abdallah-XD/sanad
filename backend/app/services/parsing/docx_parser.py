"""
DOCX Parser — Arabic-first document extraction for Word (.docx) files.

Strategy:
1. Extract all text paragraphs and tables in document order.
2. Clean and normalize Arabic text while preserving legal structure and digits.
3. Segment document into virtual pages (~1800 characters or ~25 paragraphs per page)
   so that downstream chunking (StructureAwareChunker) and UI citations receive
   logical page coordinates.
4. Detect and flag Table of Contents (TOC) virtual pages so they are excluded
   from article boundary detection.
5. Provide quality_score = 1.0 since digital DOCX text is inherently high quality.
"""

import logging
import re
from pathlib import Path

import docx

from app.core.interfaces import DocumentParser, ParsedDocument, ParsedPage
from app.services.parsing.arabic_text_utils import normalize_arabic, normalize_article_markers

logger = logging.getLogger(__name__)

# TOC Detection patterns for Word documents
_TOC_TITLE_STANDALONE = re.compile(r'^\s*(?:الفهرس|فهرس|فهرس المحتويات|جدول المحتويات)\s*$', re.MULTILINE)
_TOC_ARTICLE_RANGE = re.compile(r'\(?\s*(?:مادة|المادة)\s*[٠-٩0-9]+\s*[-–—]\s*[٠-٩0-9]+\s*\)?')
_TOC_DOT_LEADER = re.compile(r'\.{4,}|…{2,}|\u00B7{4,}')
_TOC_PAGE_REF = re.compile(r'\d+\s*$', re.MULTILINE)


def _is_toc_page(page_text: str) -> bool:
    """
    Determine if a virtual page is a Table of Contents (TOC) page.
    Requires strong TOC indicators like article ranges (مادة X-Y), dot leaders, or standalone TOC title.
    """
    if not page_text or len(page_text.strip()) < 30:
        return False

    lines = [l.strip() for l in page_text.splitlines() if l.strip()]
    signals = 0

    # Signal 1: Standalone TOC title line
    if _TOC_TITLE_STANDALONE.search(page_text):
        signals += 2

    # Signal 2: Range of articles like (مادة 1-2) or (مادة 19-31)
    range_lines = sum(1 for l in lines if _TOC_ARTICLE_RANGE.search(l))
    if range_lines >= 2:
        signals += 3
    elif range_lines >= 1:
        signals += 1

    # Signal 3: dot leaders (.........)
    if sum(1 for l in lines if _TOC_DOT_LEADER.search(l)) >= 2:
        signals += 2

    # Signal 4: short lines ending with page numbers (only count if we already have another signal)
    if signals > 0:
        if sum(1 for l in lines if _TOC_PAGE_REF.search(l) and len(l) < 100) >= 3:
            signals += 1

    return signals >= 2


class DocxParser(DocumentParser):
    """Arabic-first DOCX parser with virtual pagination and TOC detection."""

    SUPPORTED_EXTENSIONS = [".docx"]  # legacy .doc is NOT supported by python-docx
    CHARS_PER_VIRTUAL_PAGE = 1800  # Approx Standard A4 page character count in Arabic Word docs

    def parse(self, file_path: str) -> ParsedDocument:
        """Parse a DOCX file into structured virtual pages."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        if path.suffix.lower() not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file type: {path.suffix}")

        logger.info(f"Parsing DOCX: {path.name}")

        try:
            doc = docx.Document(str(path))
        except Exception as e:
            logger.error(f"Failed to open DOCX file '{file_path}': {e}", exc_info=True)
            raise ValueError(f"Could not parse DOCX file: {e}") from e

        blocks, detected_headings = self._extract_blocks_and_headings(doc)

        pages = self._create_virtual_pages(blocks)

        # Build markdown summary (excluding TOC pages)
        markdown_content = "\n\n".join(p.text for p in pages if p.text and not p.is_toc)

        toc_pages = sum(1 for p in pages if p.is_toc)
        logger.info(
            f"Parsed DOCX {path.name}: {len(pages)} virtual pages total, "
            f"{toc_pages} TOC pages excluded, {len(detected_headings)} headings detected, "
            f"quality=1.00"
        )

        return ParsedDocument(
            filename=path.name,
            pages=pages,
            total_pages=len(pages),
            detected_headings=detected_headings,
            markdown_content=markdown_content,
            quality_score=1.0,
            quality_warning="",
        )

    def supported_extensions(self) -> list[str]:
        return self.SUPPORTED_EXTENSIONS

    def _extract_blocks_and_headings(self, doc: docx.Document) -> tuple[list[str], list[str]]:
        """Extract text blocks (paragraphs/tables) in document order and identify headings."""
        blocks: list[str] = []
        headings: list[str] = []

        p_map = {}
        for p in doc.paragraphs:
            txt = p.text.strip()
            if txt:
                p_map[p._element] = txt
                # Detect headings: check style name or bold formatting for short lines
                style_name = p.style.name.lower() if p.style and p.style.name else ""
                is_bold = any(r.bold for r in p.runs if r.bold is not None)
                if ("heading" in style_name or "title" in style_name or is_bold) and len(txt) < 150:
                    if txt not in headings:
                        headings.append(txt)
                elif re.match(r"^(?:الباب|الفصل|مقدمة|المادة|مادة|الفهرس)\s*", txt):
                    if txt not in headings and len(txt) < 150:
                        headings.append(txt)

        t_map = {}
        for t in doc.tables:
            rows_txt = []
            for row in t.rows:
                row_vals = [c.text.strip() for c in row.cells if c.text.strip()]
                if row_vals:
                    rows_txt.append(" | ".join(row_vals))
            if rows_txt:
                table_str = "\n".join(rows_txt)
                t_map[t._element] = table_str

        for child in doc.element.body:
            if child in p_map and p_map[child]:
                blocks.append(p_map[child])
            elif child in t_map and t_map[child]:
                blocks.append(t_map[child])

        # Fallback if body iteration missed anything
        if not blocks:
            for p in doc.paragraphs:
                txt = p.text.strip()
                if txt:
                    blocks.append(txt)

        return blocks, headings

    def _create_virtual_pages(self, blocks: list[str]) -> list[ParsedPage]:
        """Group text blocks into virtual pages, breaking on major sections or ~1800 characters."""
        pages: list[ParsedPage] = []
        current_page_blocks: list[str] = []
        current_chars = 0
        page_num = 1
        in_toc = False

        for block in blocks:
            b_strip = block.strip()
            if not b_strip:
                continue

            # Track TOC boundaries: starts at "الفهرس", ends when the first actual article appears
            is_toc_start = (b_strip == "الفهرس" or (b_strip.startswith("الفهرس") and len(b_strip) < 30))
            is_article_1 = bool(re.match(r"^(?:مادة|المادة)\s*\(?[1١]\)?", b_strip))

            if is_toc_start and not in_toc:
                # Flush preamble/cover page before starting the TOC
                if current_page_blocks:
                    self._push_page(pages, current_page_blocks, page_num, force_toc=False)
                    page_num += 1
                    current_page_blocks = []
                    current_chars = 0
                in_toc = True
            elif in_toc and is_article_1:
                # Flush TOC page before starting document body
                if current_page_blocks:
                    self._push_page(pages, current_page_blocks, page_num, force_toc=True)
                    page_num += 1
                    current_page_blocks = []
                    current_chars = 0
                in_toc = False

            is_heading = bool(re.match(r"^(?:المادة|مادة)\s*(?:رقم)?\s*\(?[٠-٩0-9]+\)?", b_strip))
            is_major_section = bool(re.match(r"^(?:الباب|الفصل|مقدمة|لائحة المشتريات)\b", b_strip))

            # Determine whether to break to a new virtual page:
            should_break = False
            if current_page_blocks:
                if in_toc:
                    # Inside TOC: group entries together, break only if size exceeds limit
                    should_break = (current_chars + len(b_strip) > self.CHARS_PER_VIRTUAL_PAGE)
                else:
                    # Outside TOC:
                    # Avoid orphan headings: if an article starts and current page already has substantial text
                    if is_heading and current_chars > 1000:
                        should_break = True
                    elif is_major_section and current_chars > 500:
                        should_break = True
                    elif current_chars + len(b_strip) > self.CHARS_PER_VIRTUAL_PAGE:
                        should_break = True

            if should_break:
                self._push_page(pages, current_page_blocks, page_num, force_toc=in_toc)
                page_num += 1
                current_page_blocks = [block]
                current_chars = len(block)
            else:
                current_page_blocks.append(block)
                current_chars += len(block) + 1

        if current_page_blocks:
            self._push_page(pages, current_page_blocks, page_num, force_toc=in_toc)

        return pages

    def _push_page(self, pages: list[ParsedPage], blocks: list[str], page_num: int, force_toc: bool = False) -> None:
        raw_text = "\n".join(blocks)
        cleaned_text = normalize_arabic(raw_text)
        if cleaned_text:
            cleaned_text = normalize_article_markers(cleaned_text)

        is_toc = force_toc or _is_toc_page(cleaned_text)
        if is_toc:
            logger.info(f"Virtual Page {page_num}: detected as TOC — will be excluded from article parsing.")

        pages.append(ParsedPage(
            page_number=page_num,
            text=cleaned_text,
            raw_text=raw_text,
            extraction_method="docx_text",
            ocr_confidence=1.0,
            headings=[],
            is_toc=is_toc,
        ))
