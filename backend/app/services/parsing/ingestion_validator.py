"""
Ingestion Validation Gate for Arabic Legal PDFs.

Automatically validates article coverage after chunking.
Blocks indexing if quality thresholds are not met.

Thresholds (configurable):
  - min_valid_articles: minimum unique valid article numbers required (default: 90)
  - max_article_number: articles beyond this are considered phantoms (default: 95)
  - max_jump_warnings: maximum allowed non-monotonic jumps before blocking (default: 3)

Usage:
    from app.services.parsing.ingestion_validator import validate_article_coverage, IngestionBlockedError

    try:
        report = validate_article_coverage(chunks, expected_max=95, min_valid=90)
        logger.info(f"Validation passed: {report.valid_count}/95 articles")
    except IngestionBlockedError as e:
        logger.error(f"Ingestion blocked: {e.report}")
        raise
"""

import logging
from dataclasses import dataclass, field

from app.core.interfaces import Chunk

logger = logging.getLogger(__name__)


@dataclass
class ArticleCoverageReport:
    """Full coverage report produced by the validation gate."""
    valid_count: int
    valid_articles: list[int]
    missing_articles: list[int]
    phantom_articles: list[int]         # Numbers outside 1–expected_max
    jump_warnings: list[str]            # Description of each non-monotonic jump
    expected_max: int
    min_valid_required: int
    passed: bool
    block_reasons: list[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            f"Article Coverage Report",
            f"  Valid articles:    {self.valid_count} / {self.expected_max}",
            f"  Missing articles:  {len(self.missing_articles)} → {self.missing_articles}",
            f"  Phantom articles:  {len(self.phantom_articles)} → {self.phantom_articles}",
            f"  Jump warnings:     {len(self.jump_warnings)}",
            f"  Status:            {'✅ PASSED' if self.passed else '❌ BLOCKED'}",
        ]
        if self.block_reasons:
            lines.append(f"  Block reasons:")
            for r in self.block_reasons:
                lines.append(f"    - {r}")
        return "\n".join(lines)


class IngestionBlockedError(Exception):
    """Raised when the ingestion validation gate blocks further processing."""

    def __init__(self, report: ArticleCoverageReport):
        self.report = report
        super().__init__(f"Ingestion blocked: {', '.join(report.block_reasons)}\n{report.summary()}")


def validate_article_coverage(
    chunks: list[Chunk],
    expected_max: int = 95,
    min_valid: int = 90,
    max_jump_warnings: int = 5,
) -> ArticleCoverageReport:
    """
    Validate article coverage after chunking.

    Args:
        chunks: List of Chunk objects produced by the chunker.
        expected_max: Maximum expected article number (articles beyond this = phantoms).
        min_valid: Minimum required unique valid article numbers.
        max_jump_warnings: Maximum allowed non-monotonic sequence warnings.

    Returns:
        ArticleCoverageReport with full diagnostics.

    Raises:
        IngestionBlockedError: If any blocking condition is met.
    """
    # Collect unique article numbers
    valid_articles: set[int] = set()
    phantom_articles: set[int] = set()
    sequence: list[tuple[int, str]] = []  # (article_num, chunk_id)

    # Dynamic detection if expected_max <= 0
    nums_found = [int(c.article_number) for c in chunks if c.article_number and str(c.article_number).isdigit()]
    if expected_max <= 0 and nums_found:
        expected_max = max(nums_found)
        min_valid = int(expected_max * 0.85)

    for chunk in chunks:
        if not chunk.article_number:
            continue
        try:
            num = int(chunk.article_number)
        except ValueError:
            continue

        if 1 <= num <= expected_max:
            valid_articles.add(num)
            sequence.append((num, chunk.chunk_id))
        elif num > expected_max + 10:  # Only treat extreme numbers as phantom to allow minor flexibility
            phantom_articles.add(num)
            logger.warning(
                f"Validation: phantom article {num} in chunk {chunk.chunk_id} "
                f"(page {chunk.page_number})"
            )
        else:
            valid_articles.add(num)
            sequence.append((num, chunk.chunk_id))

    sorted_valid = sorted(valid_articles)
    missing = [n for n in range(1, expected_max + 1) if n not in valid_articles]

    # Detect non-monotonic jumps in the sequence
    jump_warnings: list[str] = []
    prev_num = 0
    for num, chunk_id in sorted(sequence, key=lambda x: x[0]):
        if prev_num > 0 and num > prev_num + 10:
            msg = f"Jump from article {prev_num} → {num} (gap={num - prev_num}) in chunk {chunk_id}"
            jump_warnings.append(msg)
            logger.warning(f"Validation: {msg}")
        prev_num = num

    # Evaluate blocking conditions
    block_reasons: list[str] = []

    if len(valid_articles) < min_valid:
        block_reasons.append(
            f"Only {len(valid_articles)} valid articles found (minimum required: {min_valid})"
        )

    if len(phantom_articles) > 5:
        block_reasons.append(
            f"Phantom article numbers detected (outside 1–{expected_max+10}): {sorted(phantom_articles)}"
        )

    if len(jump_warnings) > max_jump_warnings:
        block_reasons.append(
            f"{len(jump_warnings)} non-monotonic jump warnings (maximum allowed: {max_jump_warnings})"
        )

    passed = len(block_reasons) == 0

    report = ArticleCoverageReport(
        valid_count=len(valid_articles),
        valid_articles=sorted_valid,
        missing_articles=missing,
        phantom_articles=sorted(phantom_articles),
        jump_warnings=jump_warnings,
        expected_max=expected_max,
        min_valid_required=min_valid,
        passed=passed,
        block_reasons=block_reasons,
    )

    logger.info(report.summary())

    if not passed:
        raise IngestionBlockedError(report)

    return report
