"""
Structured audit logging for the RAG query pipeline.

AuditLogger writes one JSONL entry per query to a rolling daily log file
when AUDIT_MODE is enabled. Each entry is a complete, self-contained record
of everything that happened during a single RAG query.

Production safety:
  - AuditLogger is a no-op when audit_mode=False.
  - Raw audit entries are NEVER included in API responses to end users.
  - Only available through the admin debug_trace mechanism when debug_rag=True.
"""

import json
import logging
import uuid
from dataclasses import dataclass, asdict, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.schemas.confidence import ConfidenceInputs

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# AuditEntry — structured record of one complete RAG query
# ---------------------------------------------------------------------------

@dataclass
class ChunkTrace:
    """Minimal trace of one retrieved chunk for audit purposes."""
    chunk_id: str
    article_number: str
    page_number: int
    score: float
    source: str          # "dense", "sparse", "fused", "reranked"
    ocr_confidence: float
    text_preview: str    # first 120 chars


@dataclass
class AuditEntry:
    """
    Complete, structured record of one RAG pipeline execution.

    Stored as a single JSONL line in the daily audit log.
    Also returned in QueryResponse.debug_trace when debug_rag=True.
    """

    # Identification
    query_id: str = ""
    timestamp: str = ""

    # Query
    question_raw: str = ""
    question_normalized: str = ""
    extracted_article_filter: str | None = None

    # Retrieval
    dense_hits: int = 0
    sparse_hits: int = 0
    fused_hits: int = 0
    reranked_hits: int = 0
    top_chunks: list[ChunkTrace] = field(default_factory=list)

    # Context
    context_chars: int = 0

    # Confidence inputs (all evidence factors)
    confidence_inputs: dict = field(default_factory=dict)

    # Final outputs
    final_confidence: str = ""
    citations_count: int = 0
    has_explicit_citations: bool = False
    answer_length: int = 0
    insufficient_information: bool = False
    warning: str | None = None

    # Timing
    retrieval_time_ms: float = 0.0
    generation_time_ms: float = 0.0
    total_time_ms: float = 0.0

    def to_dict(self) -> dict:
        """Serialize to a plain dict (suitable for JSON output)."""
        d = asdict(self)
        # Ensure top_chunks list is serializable
        return d


# ---------------------------------------------------------------------------
# AuditLogger
# ---------------------------------------------------------------------------

class AuditLogger:
    """
    Writes structured AuditEntry objects to a rolling JSONL file.

    One log file is created per day: audit_YYYY-MM-DD.jsonl
    Each line is a JSON-encoded AuditEntry.

    Usage:
        audit = AuditLogger(audit_log_dir="/path/to/audit", enabled=True)
        entry = AuditEntry(query_id=..., ...)
        audit.log(entry)
    """

    def __init__(self, audit_log_dir: str, enabled: bool = False):
        self.enabled = enabled
        self._log_dir = Path(audit_log_dir)
        if enabled:
            self._log_dir.mkdir(parents=True, exist_ok=True)
            logger.info(f"AuditLogger enabled — writing to {self._log_dir}")

    def new_entry(self, question_raw: str) -> AuditEntry:
        """Create a fresh AuditEntry with a unique query_id and current timestamp."""
        return AuditEntry(
            query_id=str(uuid.uuid4()),
            timestamp=datetime.now(timezone.utc).isoformat(),
            question_raw=question_raw,
        )

    def log(self, entry: AuditEntry) -> None:
        """Write the entry to today's JSONL log file. No-op when disabled."""
        if not self.enabled:
            return
        try:
            today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            log_path = self._log_dir / f"audit_{today}.jsonl"
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry.to_dict(), ensure_ascii=False) + "\n")
        except Exception as exc:
            # Never let audit logging break the main request path
            logger.warning(f"AuditLogger write failed: {exc}")

    def entry_to_debug_trace(self, entry: AuditEntry) -> dict | None:
        """
        Return the entry as a dict for inclusion in QueryResponse.debug_trace.
        Returns None if debug_rag is disabled (caller should check).
        """
        return entry.to_dict()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def build_chunk_traces(scored_chunks: list[Any], max_chunks: int = 10) -> list[ChunkTrace]:
    """Convert ScoredChunk objects to lightweight ChunkTrace records."""
    traces = []
    for sc in scored_chunks[:max_chunks]:
        traces.append(ChunkTrace(
            chunk_id=sc.chunk.chunk_id,
            article_number=sc.chunk.article_number,
            page_number=sc.chunk.page_number,
            score=round(sc.score, 4),
            source=sc.source,
            ocr_confidence=round(sc.chunk.ocr_confidence, 3),
            text_preview=sc.chunk.text[:120].strip(),
        ))
    return traces
