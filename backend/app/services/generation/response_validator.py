"""
Response validator for post-generation quality checks.

Validates that citations in the generated answer match the retrieved chunks,
detects potential hallucinations, and determines confidence level based on
structured evidence rather than superficial heuristics.

Confidence scoring follows the documented thresholds in app/schemas/confidence.py.
"""

import logging
import re

from app.core.interfaces import ScoredChunk
from app.schemas.common import ConfidenceLevel
from app.schemas.query import Citation
from app.schemas.confidence import (
    ConfidenceInputs,
    SCORE_HIGH, SCORE_MEDIUM,
    GROUNDING_HIGH, GROUNDING_MEDIUM,
    OCR_HIGH, ANSWER_LEN_MIN,
)
from app.prompts.system_prompts import FALLBACK_RESPONSE

logger = logging.getLogger(__name__)


class ResponseValidator:
    """Validates generated answers for citation consistency and groundedness."""

    INSUFFICIENT_PHRASES = [
        "do not contain enough information",
        "does not contain enough information",
        "not enough information",
        "cannot answer",
        "no relevant information",
        "unable to find",
        "no information found",
        "not mentioned in the",
        "لا تحتوي المستندات المرفوعة على معلومات كافية",
        "لا تحتوي المستندات",
        "لا تحتوي اللائحة المرفقة على أحكام واضحة أو نصوص كافية",
        "لا تحتوي اللائحة المرفقة",
        "لا تحتوي اللائحة",
        "نصوص كافية للإجابة",
        "معلومات كافية للإجابة",
        "غير متوفرة في المستندات",
        "لم يتم العثور على",
        "لا توجد معلومات",
    ]

    def validate(
        self,
        answer: str,
        used_chunks: list[ScoredChunk],
        confidence_inputs: ConfidenceInputs | None = None,
    ) -> tuple[list[Citation], ConfidenceLevel, bool, str | None]:
        """Validate the generated answer against source chunks.

        Args:
            answer: The LLM-generated text answer.
            used_chunks: Scored chunks sent to the LLM as context.
            confidence_inputs: Pre-computed retrieval evidence. If None, a
                minimal one is derived from used_chunks (backward-compatible).

        Returns:
            (citations, confidence, insufficient_information, warning)
        """
        # Check for insufficient-information response
        insufficient = self._check_insufficient(answer)
        if insufficient:
            return [], ConfidenceLevel.LOW, True, None

        # Extract citations — track whether they are explicit or fallback
        explicit_citations = self._extract_explicit_citations(answer, used_chunks)
        has_explicit = len(explicit_citations) > 0

        # If LLM produced no explicit citations, inject fallback citations from
        # used chunks — but mark them so they do NOT inflate confidence.
        if not has_explicit:
            fallback_citations = self._build_fallback_citations(used_chunks)
            citations = fallback_citations
            citation_grounding_ratio = self._compute_grounding(fallback_citations, used_chunks)
        else:
            citations = explicit_citations
            citation_grounding_ratio = self._compute_grounding(explicit_citations, used_chunks)

        # Build ConfidenceInputs if caller didn't supply one
        if confidence_inputs is None:
            confidence_inputs = self._derive_inputs_from_chunks(used_chunks)

        # Fill in citation signals the query engine cannot compute (only validator has them)
        confidence_inputs.has_explicit_citations = has_explicit
        confidence_inputs.citation_grounding_ratio = citation_grounding_ratio
        confidence_inputs.answer_length = len(answer)

        # Score confidence
        confidence = self._assess_confidence(confidence_inputs)

        # Warning for hallucinated citations
        warning = self._check_citation_consistency(citations, used_chunks)

        return citations, confidence, False, warning

    def verify_rules(
        self,
        answer: str,
        used_chunks: list[ScoredChunk],
        query_meta: dict | None = None,
    ) -> tuple[bool, str | None]:
        """
        Level 4 Verification Gate (Rule-based claims check):
        1. Numerical Enforcement: check if answer mentions numbers not in context.
        2. Citation Requirement: check if answer mentions article/chapter.
        3. External Reference Disclosure: check if financial limit question discloses external reference.
        4. Out of scope check.
        """
        if self._check_insufficient(answer):
            return True, None

        if query_meta and query_meta.get("intent") == "out_of_scope":
            return False, "Out of scope query must return universal fallback."

        # Structure and Citation Requirement for article/explanation intents
        is_article_intent = (
            query_meta
            and (
                query_meta.get("intent") in ["article", "article_explanation", "explanation"]
                or query_meta.get("extracted_article_number")
                or query_meta.get("extracted_article_numbers")
            )
        )
        if is_article_intent:
            if "المواد المستند إليها" not in answer and "المادة" not in answer and "مادة" not in answer:
                return False, "Answer rejected: Failed to follow mandatory legal structure (missing 'المواد المستند إليها' or article citation)."

        # 1. Citation Requirement: reject if no article or chapter mentioned
        has_article_ref = bool(re.search(r"(المادة|مادة|الباب|الفصل|بند|لائحة)\s*\(?[\u0660-\u06690-9]+", answer) or "المواد المستند إليها" in answer or "جدول الصلاحيات" in answer)
        if not has_article_ref:
            return False, "Answer rejected: No legal article or chapter cited."

        # 2. Numerical Enforcement: check multi-digit numbers in answer against context
        #    NOTE: The source DOCX mixes Western digits (18) and Eastern Arabic-Indic
        #    digits (١٨). Normalize BOTH sides to Western digits before comparing,
        #    otherwise correctly-grounded answers get falsely rejected.
        eastern_to_western = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
        context_text = " ".join([sc.chunk.text for sc in used_chunks])
        context_norm = context_text.translate(eastern_to_western)
        allowed_nums = ["2024", "2025", "2026"]
        if query_meta:
            if query_meta.get("extracted_article_number"):
                allowed_nums.append(str(query_meta.get("extracted_article_number")))
            if query_meta.get("extracted_article_numbers"):
                allowed_nums.extend([str(n) for n in query_meta.get("extracted_article_numbers", [])])

        ans_nums = re.findall(r"\b([0-9]{2,})\b", answer.translate(eastern_to_western))
        for num in ans_nums:
            if num not in context_norm and num not in allowed_nums:
                return False, f"Answer rejected: Hallucinated number '{num}' not found in retrieved context."

        # 3. External Reference Disclosure
        if query_meta and query_meta.get("target_focus") == "financial_limits":
            if any("جدول الصلاحيات" in sc.chunk.text for sc in used_chunks):
                if "جدول الصلاحيات" not in answer and "إحالة" not in answer and "تنويه" not in answer:
                    return False, "Answer rejected: Failed to disclose external reference to 'جدول الصلاحيات' for financial limit query."

        return True, None

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _check_insufficient(self, answer: str) -> bool:
        """Check if the answer indicates insufficient information."""
        answer_lower = answer.lower()
        return any(phrase in answer_lower for phrase in self.INSUFFICIENT_PHRASES)

    def _extract_explicit_citations(
        self, answer: str, used_chunks: list[ScoredChunk]
    ) -> list[Citation]:
        """Extract [Source: …] tags or Arabic article citations that the LLM produced."""
        citations: list[Citation] = []
        seen_keys: set[str] = set()

        pattern = re.compile(
            r"\[(?:Source:\s*)?([^,\]]+?)(?:,\s*(?:Page|p\.)\s*(\d+))?\s*\]",
            re.IGNORECASE,
        )

        for match in pattern.finditer(answer):
            doc_name = match.group(1).strip()
            
            # Ignore section headers that the LLM might enclose in brackets
            if doc_name in [
                "الرد المباشر",
                "الرد المباشر:",
                "المواد المستند إليها",
                "النص المستند إليه",
                "الشرح والتحليل القانوني",
                "الشرح والتحليل",
                "ما لم يرد في اللائحة والإحالات الخارجية",
            ]:
                continue

            page_str = match.group(2)
            page_num = int(page_str) if page_str else 0

            key = f"{doc_name}:{page_num}"
            if key in seen_keys:
                continue
            seen_keys.add(key)

            snippet, section, chunk_id = "", "", ""
            for sc in used_chunks:
                chunk = sc.chunk
                name_match = (
                    doc_name.lower() in chunk.document_name.lower()
                    or chunk.document_name.lower() in doc_name.lower()
                )
                page_match = page_num == 0 or chunk.page_number == page_num
                if name_match and page_match:
                    snippet = chunk.text[:500].strip()
                    section = chunk.section_heading
                    chunk_id = chunk.chunk_id
                    break

            citations.append(Citation(
                document_name=doc_name,
                page_number=page_num,
                section_heading=section,
                chunk_id=chunk_id,
                quoted_snippet=snippet,
            ))

        # Check Arabic article mentions (e.g. المادة 78, مادة (35), المادة (40))
        for sc in used_chunks:
            chunk = sc.chunk
            if chunk.article_number:
                art_pat = r"(?:المادة|مادة|الباب|الفصل)\s*\(?\s*" + re.escape(str(chunk.article_number)) + r"\s*\)?"
                if re.search(art_pat, answer):
                    key = f"{chunk.document_name}:{chunk.page_number}:{chunk.chunk_id}"
                    if key not in seen_keys:
                        seen_keys.add(key)
                        citations.append(Citation(
                            document_name=chunk.document_name,
                            page_number=chunk.page_number,
                            section_heading=chunk.section_heading,
                            chunk_id=chunk.chunk_id,
                            quoted_snippet=chunk.text[:500].strip(),
                        ))

        return citations

    def _build_fallback_citations(self, used_chunks: list[ScoredChunk]) -> list[Citation]:
        """Build citations from the top chunks when the LLM didn't produce [Source:] tags.

        These citations are shown to the user for reference but are NOT treated
        as explicit evidence when computing confidence.
        """
        citations: list[Citation] = []
        seen_keys: set[str] = set()
        for sc in used_chunks[:5]:
            chunk = sc.chunk
            key = f"{chunk.document_name}:{chunk.page_number}"
            if key not in seen_keys:
                seen_keys.add(key)
                citations.append(Citation(
                    document_name=chunk.document_name,
                    page_number=chunk.page_number,
                    section_heading=chunk.section_heading,
                    chunk_id=chunk.chunk_id,
                    quoted_snippet=chunk.text[:500].strip(),
                ))
        return citations

    def _compute_grounding(
        self, citations: list[Citation], used_chunks: list[ScoredChunk]
    ) -> float:
        """Fraction of citations that can be traced back to retrieved chunks."""
        if not citations:
            return 0.0
        chunk_docs = {sc.chunk.document_name.lower() for sc in used_chunks}
        grounded = sum(
            1 for c in citations
            if any(c.document_name.lower() in doc or doc in c.document_name.lower()
                   for doc in chunk_docs)
        )
        return grounded / len(citations)

    @staticmethod
    def _derive_inputs_from_chunks(used_chunks: list[ScoredChunk]) -> ConfidenceInputs:
        """Backward-compatible: derive ConfidenceInputs from chunks alone when
        the query engine doesn't supply them (e.g. in unit tests)."""
        if not used_chunks:
            return ConfidenceInputs()
        scores = [sc.score for sc in used_chunks]
        ocr_vals = [sc.chunk.ocr_confidence for sc in used_chunks]
        return ConfidenceInputs(
            avg_rerank_score=sum(scores) / len(scores),
            top_rerank_score=max(scores),
            avg_ocr_confidence=sum(ocr_vals) / len(ocr_vals) if ocr_vals else 1.0,
            min_ocr_confidence=min(ocr_vals) if ocr_vals else 1.0,
            used_chunk_count=len(used_chunks),
        )

    @staticmethod
    def _assess_confidence(ci: ConfidenceInputs) -> ConfidenceLevel:
        """
        Score confidence based on structured retrieval evidence.

        HIGH requires:
          - (avg_rerank_score >= SCORE_HIGH  OR  exact_article_matched)
          - (has_explicit_citations OR exact_article_matched)  ← exact_article_matched alone is sufficient
          - (citation_grounding_ratio >= GROUNDING_HIGH OR exact_article_matched)
          - avg_ocr_confidence >= OCR_HIGH
          - answer_length >= ANSWER_LEN_MIN

        MEDIUM requires:
          - (avg_rerank_score >= SCORE_MEDIUM  OR  exact_article_matched)
          - answer_length >= ANSWER_LEN_MIN

        LOW = everything else.
        """
        if ci.is_fallback_response or ci.used_chunk_count == 0:
            return ConfidenceLevel.LOW

        answer_ok = ci.answer_length >= ANSWER_LEN_MIN
        score_high = ci.avg_rerank_score >= SCORE_HIGH or ci.exact_article_matched
        score_medium = ci.avg_rerank_score >= SCORE_MEDIUM or ci.exact_article_matched
        ocr_ok = ci.avg_ocr_confidence >= OCR_HIGH
        grounding_high = ci.citation_grounding_ratio >= GROUNDING_HIGH or ci.exact_article_matched
        grounding_medium = (ci.citation_grounding_ratio >= GROUNDING_MEDIUM and ci.used_chunk_count > 0) or ci.exact_article_matched

        # --- HIGH ---
        # When exact_article_matched is True the system already located the
        # exact requested article; that constitutes strong evidence on its own
        # so we do NOT also require has_explicit_citations (the LLM doesn't
        # always echo [Source:] tags even when answering correctly).
        citations_ok = ci.has_explicit_citations or ci.exact_article_matched
        if answer_ok and score_high and citations_ok and grounding_high and ocr_ok:
            return ConfidenceLevel.HIGH

        # --- MEDIUM ---
        if answer_ok and score_medium and grounding_medium:
            return ConfidenceLevel.MEDIUM

        return ConfidenceLevel.LOW

    def _check_citation_consistency(
        self, citations: list[Citation], used_chunks: list[ScoredChunk]
    ) -> str | None:
        """Return a warning string if any citation references documents not in retrieved chunks."""
        if not citations:
            return None

        chunk_docs = {sc.chunk.document_name.lower() for sc in used_chunks}
        warnings: list[str] = []
        for citation in citations:
            cited_doc = citation.document_name.lower()
            if not any(cited_doc in doc or doc in cited_doc for doc in chunk_docs):
                warnings.append(
                    f"Citation references '{citation.document_name}' "
                    "which was not in retrieved sources."
                )

        return "; ".join(warnings) if warnings else None
