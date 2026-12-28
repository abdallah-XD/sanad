"""
Context builder for assembling retrieved chunks into a structured prompt context.

Orders chunks logically, deduplicates overlapping content, and formats
each chunk with citation markers for the LLM.

Phase 4a: Article-ordered context — when is_article_query=True, chunks are
          ordered by (article_number, chunk_index_within_article) instead of
          page number to ensure subclauses stay in their correct reading order.
"""

import logging
from difflib import SequenceMatcher

from app.core.interfaces import ScoredChunk

logger = logging.getLogger(__name__)


class ContextBuilder:
    """Assembles retrieved chunks into a formatted context string for the LLM."""

    SIMILARITY_THRESHOLD = 0.85  # Chunks with >85% text overlap are deduplicated

    def build(
        self,
        scored_chunks: list[ScoredChunk],
        is_article_query: bool = False,
        article_number: str | None = None,
    ) -> str:
        """Build a formatted context string from scored chunks.

        Args:
            scored_chunks: Ranked list of retrieved chunks.
            is_article_query: If True, order by article structure instead of page number.
            article_number: The requested article number (used for header generation).

        Steps:
        1. Deduplicate overlapping chunks
        2. Order by article structure (if article query) or page/chunk index
        3. Format each chunk with citation markers
        4. Join with clear separators
        """
        if not scored_chunks:
            return ""

        # 1. Deduplicate
        deduped = self._deduplicate(scored_chunks)

        # 2. Order logically
        if is_article_query and article_number:
            # For exact article queries: primary order by article number,
            # then by chunk_index_within_article to preserve subclause order
            ordered = sorted(
                deduped,
                key=lambda sc: (
                    sc.chunk.article_number != article_number,  # target article first
                    sc.chunk.chunk_index_within_article,
                    sc.chunk.chunk_index,
                ),
            )
        else:
            # Default: order by document → page → chunk position
            ordered = sorted(
                deduped,
                key=lambda sc: (
                    sc.chunk.document_name,
                    sc.chunk.page_number,
                    sc.chunk.chunk_index,
                ),
            )

        # 3. Format each chunk
        context_parts: list[str] = []

        # For article queries: add a document-level header
        if is_article_query and article_number and ordered:
            doc_name = ordered[0].chunk.document_name
            article_title = ordered[0].chunk.article_title
            header_line = f"[المادة {article_number}"
            if article_title:
                header_line += f" — {article_title}"
            header_line += f" | المستند: {doc_name}]"
            context_parts.append(header_line)

        for sc in ordered:
            chunk = sc.chunk
            # Build source line
            source_line = f"[المستند: {chunk.document_name}, صفحة {chunk.page_number}]"
            if chunk.section_heading:
                source_line += f"\n{chunk.section_heading}"

            # For article queries with subclauses, label each subclause
            if is_article_query and chunk.subclause_label:
                formatted = f"{source_line}\n[{chunk.subclause_label}]\n{chunk.text}"
            else:
                formatted = f"{source_line}\n{chunk.text}"

            context_parts.append(formatted)

        # 4. Join with separators
        context = "\n\n---\n\n".join(context_parts)

        logger.debug(
            f"Built context from {len(ordered)} chunks "
            f"({len(scored_chunks)} before dedup), "
            f"{len(context)} chars, article_query={is_article_query}"
        )

        return context

    def _deduplicate(self, chunks: list[ScoredChunk]) -> list[ScoredChunk]:
        """Remove chunks with highly similar text, keeping the higher-scored one."""
        if len(chunks) <= 1:
            return chunks

        keep: list[ScoredChunk] = []
        for candidate in chunks:
            is_duplicate = False
            for existing in keep:
                similarity = self._text_similarity(
                    candidate.chunk.text[:500],
                    existing.chunk.text[:500],
                )
                if similarity > self.SIMILARITY_THRESHOLD:
                    is_duplicate = True
                    break
            if not is_duplicate:
                keep.append(candidate)

        if len(keep) < len(chunks):
            logger.debug(
                f"Deduplicated {len(chunks)} → {len(keep)} chunks "
                f"(removed {len(chunks) - len(keep)} near-duplicates)"
            )

        return keep

    @staticmethod
    def _text_similarity(text_a: str, text_b: str) -> float:
        """Compute similarity ratio between two text strings."""
        return SequenceMatcher(None, text_a.lower(), text_b.lower()).ratio()
