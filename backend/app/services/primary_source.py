"""Bootstrap the configured primary knowledge document into the local RAG index."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

async def ensure_primary_source(*, settings: Any, container: Any) -> None:
    """Index the primary DOCX once when the local index is empty or missing it."""
    if not settings.primary_source_enabled:
        return

    source = Path(settings.primary_source_path).expanduser().resolve()
    if not source.exists():
        logger.error("Primary source file does not exist: %s", source)
        return
    if source.suffix.lower() != ".docx":
        logger.error("Primary source must be a DOCX file: %s", source)
        return

    manager = container.get_document_manager()
    for document in manager.list_documents():
        original = str(getattr(document, "original_filename", ""))
        if getattr(document, "state", "") == "indexed" and original in {settings.primary_source_filename, source.name}:
            logger.info("Primary source already indexed: %s", original)
            return

    logger.info("Indexing primary source: %s", source)
    ingestion = container.get_ingestion_service()
    try:
        metadata = await ingestion.ingest_file(
            file_path=str(source),
            original_filename=settings.primary_source_filename,
            file_size=source.stat().st_size,
        )
    except Exception as error:  # the app must still open, for example when Ollama is not running yet
        logger.error("Primary source was not indexed, and will be tried again on the next start: %s", error)
        return
    if str(getattr(getattr(metadata, "state", ""), "value", getattr(metadata, "state", ""))).lower() != "indexed":
        logger.error("Primary source indexing finished with state: %s", getattr(metadata, "state", "unknown"))
    else:
        logger.info("Primary source indexed successfully: %s", settings.primary_source_filename)
