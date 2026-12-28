"""
Confidence scoring inputs — passed from the query engine to the response validator.

Keeps all evidence about retrieval quality, OCR quality, and citation grounding
in one place so confidence assessment is traceable and auditable.
"""

from dataclasses import dataclass, field


@dataclass
class ConfidenceInputs:
    """
    Structured evidence inputs used to determine the final ConfidenceLevel.

    All fields are populated by the query engine and passed into ResponseValidator.
    This avoids the validator having to re-derive facts it doesn't have direct access to.
    """

    # --- Retrieval quality ---
    exact_article_matched: bool = False
    """True if the query contained an explicit article number and chunks
    were found with a matching article_number metadata filter."""

    avg_rerank_score: float = 0.0
    """Mean relevance score across the top-K reranked/fused chunks (0–1)."""

    top_rerank_score: float = 0.0
    """Maximum relevance score from the top chunk (0–1)."""

    used_chunk_count: int = 0
    """Number of chunks actually sent to the LLM as context."""

    # --- OCR quality ---
    avg_ocr_confidence: float = 1.0
    """Mean OCR confidence across the used chunks (0–1). 1.0 = native PDF text."""

    min_ocr_confidence: float = 1.0
    """Minimum OCR confidence across the used chunks — catches one bad page."""

    # --- Coverage ---
    coverage_ratio: float = 0.0
    """Fraction of retrieved chunks that contain the target article number
    (or 1.0 for non-article queries where all retrieved chunks are treated as relevant)."""

    # --- Citation grounding ---
    has_explicit_citations: bool = False
    """True if the LLM produced at least one [Source:…] tag in its answer.
    False means any citations were auto-injected from top chunks."""

    citation_grounding_ratio: float = 0.0
    """Fraction of produced citations (explicit or fallback) that can be traced
    back to an actual retrieved chunk. 0 = hallucinated, 1 = fully grounded."""

    # --- Answer quality signals ---
    answer_length: int = 0
    """Length in characters of the generated answer."""

    is_fallback_response: bool = False
    """True if the answer is the standard 'insufficient information' fallback."""


# ---------------------------------------------------------------------------
# Confidence thresholds — documented here as the single source of truth
# ---------------------------------------------------------------------------

# HIGH requires ALL of:
#   - avg_rerank_score >= SCORE_HIGH  OR exact_article_matched
#   - citation_grounding_ratio >= GROUNDING_HIGH
#   - avg_ocr_confidence >= OCR_HIGH
#   - answer_length >= ANSWER_LEN_MIN

# MEDIUM requires ALL of:
#   - avg_rerank_score >= SCORE_MEDIUM  OR exact_article_matched
#   - citation_grounding_ratio >= GROUNDING_MEDIUM
#   - answer_length >= ANSWER_LEN_MIN

# LOW = everything else

SCORE_HIGH = 0.65        # avg_rerank_score threshold for HIGH
SCORE_MEDIUM = 0.35      # avg_rerank_score threshold for MEDIUM

GROUNDING_HIGH = 0.6     # citation_grounding_ratio for HIGH
GROUNDING_MEDIUM = 0.0   # any grounded citation counts for MEDIUM

OCR_HIGH = 0.65          # avg_ocr_confidence threshold for HIGH

ANSWER_LEN_MIN = 40      # answers shorter than this are treated as incomplete
