"""
Structure-aware document chunker for Arabic legal documents.

Primary strategy: Parse strictly by legal articles (مادة) and subclauses.
Preserves rich metadata: article numbers, titles, extraction quality, and exact pages.

Key fixes applied:
- ARTICLE_PATTERN tightened to require actual digits (not optional)
- Pre-processing pipeline applied before regex (normalize_article_markers)
- Flipped-paren EasyOCR artifact handled in pre-processing, not in regex
- Number inference limited to gap=1 only (avoids false inference across page breaks)
- Subclause detection extended with letter-based (أ/ب/ج) subclauses
- Fallback chunkers fully implemented for non-legal documents
"""

import logging
import re
from datetime import datetime

from app.core.interfaces import ChunkingStrategy, ParsedDocument, Chunk

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Patterns
# ----------------------------------------------------------------# Primary article boundary detector.
# Requires at least one digit (Western or Eastern Arabic) after مادة.
# Handles optional parentheses: مادة 4 / مادة (4) / المادة 4
ARTICLE_PATTERN = re.compile(
    r"^[#\s]*(?:المادة|مادة)\s*(?:رقم)?\s*\(?\s*([٠-٩0-9]+)\s*\)?\s*[-:：]?\s*([^\n]*)",
    re.MULTILINE
)

# Named ordinal subclauses: أولاً, ثانياً, ... عاشراً
SUBCLAUSE_ORDINAL_PATTERN = re.compile(
    r"^[#\s]*(أولاً|ثانياً|ثالثاً|رابعاً|خامساً|سادساً|سابعاً|ثامناً|تاسعاً|عاشراً)\s*[-:]?\s*",
    re.MULTILINE
)

# Letter-based subclauses: (أ), (ب), (ج), (د), (هـ), (و)
SUBCLAUSE_LETTER_PATTERN = re.compile(
    r"^\s*[\(\(]\s*([أبجدهوزحطيك]|هـ)\s*[\)\)]\s*",
    re.MULTILINE
)

# Chapter heading: a short line such as "الباب الثالث: طرق الشراء", directly above an article,
# another heading or a page break. The look-ahead keeps sentences that merely start with
# "الباب الثاني ..." from being read as headings.
CHAPTER_PATTERN = re.compile(
    r"^[#\s]*((?:الباب|الفصل)\s+[^\n]{2,100}?)\s*$"
    r"(?=\s*(?:[#\s]*(?:المادة|مادة|الباب|الفصل)\b|\[PAGE_MARKER:|\Z))",
    re.MULTILINE,
)

SALES_WORDS = ("بيع", "تأجير", "تاجير", "تخريد", "مزايدة", "مزاد", "تكهين", "راكد")
PURCHASE_WORDS = ("شراء", "مشتريات", "مناقصة", "ممارسة", "أمر مباشر", "الأمر المباشر", "مورد", "عروض", "ترسية")

# Page markers embedded in combined text
PAGE_MARKER_PATTERN = re.compile(r"\[PAGE_MARKER:\s*(\d+)\s*\|\s*([^|]+)\s*\|\s*([\d\.]+)\]")


def clean_ocr_number(num_str: str) -> str:
    """Convert Eastern Arabic digits to Western and strip whitespace."""
    num_str = re.sub(r'\s+', '', num_str)
    eastern_map = {
        '٠': '0', '١': '1', '٢': '2', '٣': '3', '٤': '4',
        '٥': '5', '٦': '6', '٧': '7', '٨': '8', '٩': '9'
    }
    for k, v in eastern_map.items():
        num_str = num_str.replace(k, v)
    return num_str


class StructureAwareChunker(ChunkingStrategy):
    """Chunks documents by structure (articles/sections) with exact legal metadata."""

    APPROX_CHARS_PER_TOKEN = 3

    def __init__(
        self,
        target_tokens: int = 512,
        max_tokens: int = 768,
        overlap_ratio: float = 0.15,
    ):
        self.target_chars = target_tokens * self.APPROX_CHARS_PER_TOKEN
        self.max_chars = max_tokens * self.APPROX_CHARS_PER_TOKEN
        self.overlap_chars = int(self.target_chars * overlap_ratio)

    def chunk(self, parsed_doc: ParsedDocument, document_id: str) -> list[Chunk]:
        """Split a parsed document into chunks using structure-aware strategy."""
        chunks = self._parse_legal_articles(parsed_doc, document_id)

        if chunks:
            article_nums = sorted({c.article_number for c in chunks if c.article_number})
            logger.info(
                f"Generated {len(chunks)} legal chunks for '{parsed_doc.filename}' "
                f"covering {len(article_nums)} articles: {article_nums[:10]}{'...' if len(article_nums) > 10 else ''}"
            )
            return chunks

        # Fallback: no legal articles found — try heading-based, then page-based
        logger.warning(
            f"No article boundaries detected in '{parsed_doc.filename}'. "
            "Falling back to page-based chunking."
        )
        return self._chunk_by_pages(parsed_doc, document_id)

    # ------------------------------------------------------------------
    # Core: Legal article parser
    # ------------------------------------------------------------------

    def _parse_legal_articles(self, parsed_doc: ParsedDocument, document_id: str) -> list[Chunk]:
        """Parse clean Arabic text into distinct structured articles and subclauses."""
        # Build combined text with embedded page markers — SKIP TOC PAGES
        combined_text = ""
        toc_skipped = 0
        for p in parsed_doc.pages:
            if p.is_toc:
                toc_skipped += 1
                logger.info(f"Chunker: skipping TOC page {p.page_number}")
                continue
            if not p.text.strip():
                continue
            marker = f"\n[PAGE_MARKER:{p.page_number}|{p.extraction_method}|{p.ocr_confidence}]\n"
            combined_text += marker + p.text + "\n"
        if toc_skipped:
            logger.info(f"Chunker: excluded {toc_skipped} TOC pages from article parsing.")

        if not combined_text.strip():
            return []

        # Pre-processing: normalize article markers before running regex
        combined_text = self._preprocess_for_chunking(combined_text)

        matches = list(ARTICLE_PATTERN.finditer(combined_text))
        if not matches:
            logger.warning("ARTICLE_PATTERN found 0 matches after pre-processing.")
            return []

        chunks: list[Chunk] = []
        global_chunk_index = 0

        # Intro text before first article (preamble, definitions, etc.)
        first_chapter = CHAPTER_PATTERN.search(combined_text)
        intro_end = min(matches[0].start(), first_chapter.start()) if first_chapter else matches[0].start()
        intro_text = combined_text[:intro_end].strip()
        if len(PAGE_MARKER_PATTERN.sub("", intro_text).strip()) > 50:
            intro_chunks = self._sliding_window_with_markers(
                text=intro_text,
                document_id=document_id,
                document_name=parsed_doc.filename,
                article_number="",
                article_number_raw="",
                article_title="مقدمة / ديباجة",
                start_index=global_chunk_index,
                parent_article_id="",
                default_page=1,
                default_ext="unknown",
                default_conf=0.0,
            )
            chunks.extend(intro_chunks)
            global_chunk_index += len(intro_chunks)

        last_valid_article_num = 0
        chapters = list(CHAPTER_PATTERN.finditer(combined_text))

        for i, match in enumerate(matches):
            start = match.start()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(combined_text)
            first_new_chunk = len(chunks)

            # An article belongs to the last chapter above it, and ends where the next one starts
            chapter = next((c.group(1).strip() for c in reversed(chapters) if c.start() < start), "")
            end = min([end, *(c.start() for c in chapters if start < c.start() < end)])

            raw_article_number = match.group(1).strip() if match.group(1) else ""
            article_number_raw_norm = clean_ocr_number(raw_article_number)

            # Resolve page context for logging
            pre_text_for_page = combined_text[:match.start()]
            pre_page_markers = list(PAGE_MARKER_PATTERN.finditer(pre_text_for_page))
            match_page = int(pre_page_markers[-1].group(1)) if pre_page_markers else 0

            # Validate and sanitize the article number
            article_number, article_number_is_inferred = self._validate_article_number(
                raw_ocr=raw_article_number,
                normalized=article_number_raw_norm,
                last_valid=last_valid_article_num,
                page=match_page,
            )
            if article_number and not article_number_is_inferred:
                try:
                    last_valid_article_num = int(article_number)
                except ValueError:
                    pass

            article_title = match.group(2).strip() if match.group(2) else ""
            # Clean page markers and stray Latin from title
            article_title = PAGE_MARKER_PATTERN.sub("", article_title).strip()
            article_title = re.sub(r"\b[A-Za-z]{4,}\b", "", article_title).strip()

            article_text = combined_text[start:end].strip()

            # Resolve active page for this article
            pre_text = combined_text[:start]
            last_markers = list(PAGE_MARKER_PATTERN.finditer(pre_text))
            if last_markers:
                def_page = int(last_markers[-1].group(1))
                def_ext = last_markers[-1].group(2)
                def_conf = float(last_markers[-1].group(3))
            else:
                def_page, def_ext, def_conf = 1, "unknown", 0.0

            parent_article_id = self._make_id(document_id, global_chunk_index)

            # Detect subclauses (ordinal + letter-based)
            ord_matches = list(SUBCLAUSE_ORDINAL_PATTERN.finditer(article_text))
            let_matches = list(SUBCLAUSE_LETTER_PATTERN.finditer(article_text))
            sub_matches = sorted(ord_matches + let_matches, key=lambda m: m.start())

            if not sub_matches or len(PAGE_MARKER_PATTERN.sub("", article_text).strip()) < self.max_chars:
                # Single block — no need to split by subclause
                article_chunks = self._sliding_window_with_markers(
                    text=article_text,
                    document_id=document_id,
                    document_name=parsed_doc.filename,
                    article_number=article_number,
                    article_number_raw=raw_article_number,
                    article_title=article_title,
                    start_index=global_chunk_index,
                    parent_article_id=parent_article_id,
                    default_page=def_page,
                    default_ext=def_ext,
                    default_conf=def_conf,
                )
                chunks.extend(article_chunks)
                global_chunk_index += len(article_chunks)
            else:
                # First create the parent_article chunk representing the whole article
                parent_chunk = self._create_chunk(
                    document_id=document_id,
                    document_name=parsed_doc.filename,
                    article_number=article_number,
                    article_number_raw=raw_article_number,
                    article_title=article_title,
                    subclause_label="",
                    text=article_text,
                    chunk_idx=global_chunk_index,
                    parent_article_id=parent_article_id,
                    idx_within_article=0,
                    page_start=def_page,
                    page_end=def_page,
                    extraction_method=def_ext,
                    ocr_confidence=def_conf,
                )
                parent_chunk.chunk_id = parent_article_id
                parent_chunk.chunk_level = "parent_article"
                chunks.append(parent_chunk)
                global_chunk_index += 1

                # Split by subclauses, keeping intro text before first subclause
                sub_intro = article_text[:sub_matches[0].start()].strip()
                if sub_intro:
                    sub_intro_chunks = self._sliding_window_with_markers(
                        text=sub_intro,
                        document_id=document_id,
                        document_name=parsed_doc.filename,
                        article_number=article_number,
                        article_number_raw=raw_article_number,
                        article_title=article_title,
                        start_index=global_chunk_index,
                        parent_article_id=parent_article_id,
                        subclause_label="مقدمة المادة",
                        default_page=def_page,
                        default_ext=def_ext,
                        default_conf=def_conf,
                    )
                    chunks.extend(sub_intro_chunks)
                    global_chunk_index += len(sub_intro_chunks)

                for j, sub_match in enumerate(sub_matches):
                    sub_start = sub_match.start()
                    sub_end = sub_matches[j + 1].start() if j + 1 < len(sub_matches) else len(article_text)
                    sub_text = article_text[sub_start:sub_end].strip()
                    # Handle both ordinal (group 1) and letter (group 1) patterns
                    sub_label = sub_match.group(1).strip() if sub_match.group(1) else ""

                    sub_chunks = self._sliding_window_with_markers(
                        text=sub_text,
                        document_id=document_id,
                        document_name=parsed_doc.filename,
                        article_number=article_number,
                        article_number_raw=raw_article_number,
                        article_title=article_title,
                        start_index=global_chunk_index,
                        parent_article_id=parent_article_id,
                        subclause_label=sub_label,
                        default_page=def_page,
                        default_ext=def_ext,
                        default_conf=def_conf,
                    )
                    chunks.extend(sub_chunks)
                    global_chunk_index += len(sub_chunks)

            for chunk in chunks[first_new_chunk:]:
                chunk.chapter_heading = chapter
                chunk.legal_scope = self._scope_of(article_title, chapter)

        return chunks

    @staticmethod
    def _scope_of(article_title: str, chapter: str) -> str:
        """Which side of the rules an article is on. The title decides, then the chapter."""
        for heading in (article_title, chapter):
            if any(word in heading for word in SALES_WORDS):
                return "sales_leasing"
            if any(word in heading for word in PURCHASE_WORDS):
                return "procurement"
        return "general"

    # ------------------------------------------------------------------
    # Pre-processing
    # ------------------------------------------------------------------

    @staticmethod
    def _preprocess_for_chunking(text: str) -> str:
        """
        Normalize article markers before running ARTICLE_PATTERN.

        Fixes handled here (not in regex) for clarity and testability:
        1. Flipped parentheses: 'مادة )4(' → 'مادة (4)'   [EasyOCR RTL artifact]
        2. Number on next line: 'مادة\n4' → 'مادة 4'
        3. Missing space: 'مادة4' → 'مادة 4'
        4. Joined المادة+number at end of line
        """
        # Fix flipped parentheses (EasyOCR RTL artifact): مادة )N( → مادة (N)
        text = re.sub(
            r"((?:المادة|مادة))\s*\)\s*([٠-٩0-9]+)\s*\(",
            lambda m: f"{m.group(1)} ({m.group(2)})",
            text
        )

        # Fix number on next line: مادة\n(62) or مادة\n62
        text = re.sub(
            r"((?:المادة|مادة))\s*\n\s*(\(?\s*[٠-٩0-9]+\s*\)?)",
            lambda m: f"{m.group(1)} {m.group(2).strip()}",
            text
        )

        # Fix missing space: مادة62 → مادة 62
        text = re.sub(
            r"((?:المادة|مادة))([٠-٩0-9])",
            r"\1 \2",
            text
        )

        return text

    @staticmethod
    def _validate_article_number(
        raw_ocr: str,
        normalized: str,
        last_valid: int,
        page: int,
        max_article: int = 99,
    ) -> tuple[str, bool]:
        """
        Validate and sanitize an article number extracted from OCR.

        Rejects phantom numbers (outside 1â€“max_article).
        Attempts to fix bracket-absorbed digits (e.g. "494" â†’ "49").
        Logs every rejection with raw OCR text and page number.

        Returns:
            (article_number, is_inferred)
            - article_number: validated number string, or "" if rejected/invalid
            - is_inferred: True if we inferred the number (gap=1 from last valid)
        """
        if not normalized:
            # Empty — infer if gap is exactly 1
            if last_valid > 0:
                inferred = str(last_valid + 1)
                logger.info(f"  Article number: empty raw OCR, inferred as {inferred} (page {page})")
                return inferred, True
            return "", False

        try:
            num = int(normalized)
        except ValueError:
            logger.warning(
                f"  Article number REJECTED [non-numeric]: raw='{raw_ocr}' norm='{normalized}' page={page}"
            )
            return "", False

        # Accept if within valid range
        if 1 <= num <= max_article:
            return str(num), False

        # --- Phantom number recovery: try stripping extra digit from bracket misread ---
        # Tesseract/EasyOCR sometimes absorbs ')' as an extra digit:
        #   '(49)' â†’ '494'  (absorbs trailing ')')
        #   '(51)' â†’ '514'  (absorbs trailing ')')
        # Strategy: if num > max_article, try removing the LAST digit and check if valid
        num_str = normalized
        for strip_pos in (len(num_str) - 1, 0):  # try stripping last digit, then first
            candidate = num_str[:strip_pos] + num_str[strip_pos + 1:]
            if candidate:
                try:
                    cand_num = int(candidate)
                    if 1 <= cand_num <= max_article:
                        logger.warning(
                            f"  Article number RECOVERED: raw='{raw_ocr}' phantom={num} â†’ fixed={cand_num} "
                            f"(bracket-absorbed digit removed) page={page}"
                        )
                        return str(cand_num), False
                except ValueError:
                    pass

        # Could not recover — reject
        logger.warning(
            f"  Article number REJECTED [phantom {num} outside 1-{max_article}]: "
            f"raw='{raw_ocr}' page={page}"
        )
        return "", False

    # ------------------------------------------------------------------
    # Sliding window (marker-aware)
    # ------------------------------------------------------------------


    def _sliding_window_with_markers(
        self,
        text: str,
        document_id: str,
        document_name: str,
        article_number: str,
        article_number_raw: str,
        article_title: str,
        start_index: int,
        parent_article_id: str,
        subclause_label: str = "",
        default_page: int = 1,
        default_ext: str = "unknown",
        default_conf: float = 0.0,
    ) -> list[Chunk]:
        """Split text into chunks while tracking page markers."""
        chunks: list[Chunk] = []
        clean_full_text = PAGE_MARKER_PATTERN.sub("", text).strip()
        if not clean_full_text:
            return chunks

        markers = list(PAGE_MARKER_PATTERN.finditer(text))
        page_start = int(markers[0].group(1)) if markers else default_page
        page_end = int(markers[-1].group(1)) if markers else page_start
        extraction_method = markers[0].group(2) if markers else default_ext
        ocr_conf = float(markers[0].group(3)) if markers else default_conf

        paragraphs = re.split(r"\n\s*\n", clean_full_text)
        current_text = ""
        chunk_idx = start_index
        idx_within_article = 0

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            if len(current_text) + len(para) + 1 <= self.target_chars:
                current_text = f"{current_text}\n{para}" if current_text else para
            else:
                if current_text:
                    chunks.append(self._create_chunk(
                        document_id=document_id,
                        document_name=document_name,
                        article_number=article_number,
                        article_number_raw=article_number_raw,
                        article_title=article_title,
                        subclause_label=subclause_label,
                        text=current_text,
                        chunk_idx=chunk_idx,
                        parent_article_id=parent_article_id,
                        idx_within_article=idx_within_article,
                        page_start=page_start,
                        page_end=page_end,
                        extraction_method=extraction_method,
                        ocr_confidence=ocr_conf,
                    ))
                    chunk_idx += 1
                    idx_within_article += 1
                    overlap_text = current_text[-self.overlap_chars:] if self.overlap_chars > 0 else ""
                    current_text = f"{overlap_text}\n{para}" if overlap_text else para
                else:
                    current_text = para

        if current_text.strip():
            chunks.append(self._create_chunk(
                document_id=document_id,
                document_name=document_name,
                article_number=article_number,
                article_number_raw=article_number_raw,
                article_title=article_title,
                subclause_label=subclause_label,
                text=current_text,
                chunk_idx=chunk_idx,
                parent_article_id=parent_article_id,
                idx_within_article=idx_within_article,
                page_start=page_start,
                page_end=page_end,
                extraction_method=extraction_method,
                ocr_confidence=ocr_conf,
            ))

        return chunks

    # ------------------------------------------------------------------
    # Chunk factory
    # ------------------------------------------------------------------

    def _create_chunk(
        self,
        document_id: str,
        document_name: str,
        article_number: str,
        article_number_raw: str,
        article_title: str,
        subclause_label: str,
        text: str,
        chunk_idx: int,
        parent_article_id: str,
        idx_within_article: int,
        page_start: int,
        page_end: int,
        extraction_method: str,
        ocr_confidence: float,
    ) -> Chunk:
        """Create a Chunk with full legal structured metadata."""
        clean_text = text.strip()

        # Build section heading for backward compat (used by UI citations)
        heading = f"\u0627\u0644\u0645\u0627\u062f\u0629 {article_number}" if article_number else ""
        if article_title:
            heading += f" \u2014 {article_title}" if heading else article_title
        if subclause_label:
            heading += f" ({subclause_label})"

        # Prepend section header so the LLM knows which article this chunk belongs to
        full_text = f"[Section: {heading}]\n{clean_text}" if heading else clean_text

        # Determine chunk_level and parent_id
        is_def = "تعريف" in article_title
        level = "definition" if is_def else ("child_clause" if subclause_label else "parent_article")
        p_id = parent_article_id if parent_article_id else self._make_id(document_id, chunk_idx)

        # Detect external references
        ext_refs = [ref for ref in ["جدول الصلاحيات", "لائحة شؤون العاملين", "قانون المناقصات", "لائحة المخازن"] if ref in clean_text]

        # Detect financial limits
        has_limits = bool(re.search(r"(\d+)\s*(ألف|مليون|جنيه|دولار|%|فالمائة)", clean_text) or "نصاب" in clean_text or "حدود مالية" in clean_text)

        return Chunk(
            chunk_id=self._make_id(document_id, chunk_idx),
            text=full_text,
            raw_text=clean_text,
            document_id=document_id,
            document_name=document_name,
            page_number=page_start,
            article_number=article_number,
            article_number_raw=article_number_raw,
            article_title=article_title,
            subclause_label=subclause_label,
            page_start=page_start,
            page_end=page_end,
            parent_article_id=parent_article_id,
            chunk_index_within_article=idx_within_article,
            extraction_method=extraction_method,
            ocr_confidence=ocr_confidence,
            section_heading=heading,
            parent_chunk_id=parent_article_id,
            chunk_index=chunk_idx,
            source_type="pdf",
            chunk_level=level,
            parent_id=p_id,
            is_definition=is_def,
            is_toc=False,
            external_references=ext_refs,
            has_financial_limits=has_limits,
        )

    # ------------------------------------------------------------------
    # Fallback chunkers
    # ------------------------------------------------------------------

    def _chunk_by_pages(self, parsed_doc: ParsedDocument, document_id: str) -> list[Chunk]:
        """Create one bounded chunk per page while retaining extracted headings."""
        chunks: list[Chunk] = []
        for i, page in enumerate(parsed_doc.pages):
            if not page.text.strip():
                continue
            page_headings = getattr(page, "headings", None) or []
            page_heading = page_headings[0].strip() if page_headings else ""
            chunks.append(self._create_chunk(
                document_id=document_id,
                document_name=parsed_doc.filename,
                article_number="",
                article_number_raw="",
                article_title=page_heading,
                subclause_label="",
                text=page.text,
                chunk_idx=i,
                parent_article_id="",
                idx_within_article=0,
                page_start=page.page_number,
                page_end=page.page_number,
                extraction_method=page.extraction_method,
                ocr_confidence=page.ocr_confidence,
            ))
        return chunks

    def _has_headings(self, markdown: str) -> bool:
        return bool(re.search(r"^#{1,6}\s+", markdown, re.MULTILINE))

    @staticmethod
    def _make_id(document_id: str, index: int) -> str:
        return f"{document_id}_chunk_{index:04d}"

