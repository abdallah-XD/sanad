"""
Application lifespan events for startup and shutdown.

Handles pre-warming of models, directory creation, and service verification.
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.config.settings import get_settings
from app.core.container import ServiceContainer
from app.schemas.common import DocumentState
from app.services.primary_source import ensure_primary_source

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan: startup initialization and shutdown cleanup."""
    settings = get_settings()

    # --- Startup ---
    logger.info("Starting RAG Document Assistant...")

    # Ensure all data directories exist
    settings.get_data_path()
    settings.get_upload_path()
    settings.get_chroma_path()
    settings.get_bm25_path()

    # Initialize service container (lazy — models loaded on first use)
    container = ServiceContainer(settings)
    app.state.container = container

    # Verify LLM provider readiness
    try:
        llm = container.get_llm_provider()
        available = await llm.is_available()
        if settings.llm_provider.lower() == "api":
            if available:
                logger.info(f"API Provider active. Model: {settings.api_model} (API Key configured)")
            else:
                logger.warning("API Provider warning: API_KEY is missing in backend/.env")
        else:
            if available:
                logger.info(f"Ollama is reachable. Generation model: {settings.generation_model}")
            else:
                logger.warning(
                    f"Ollama is not reachable at {settings.ollama_base_url}. "
                    "Start Ollama and pull the required models before querying."
                )
    except Exception as e:
        logger.warning(f"Could not verify LLM availability: {e}")

    logger.info("RAG Document Assistant started successfully.")

    # --- Crash recovery: documents stuck in a transient state from a previous
    # run (e.g. killed mid-ingestion) would otherwise stay "parsing" forever. ---
    try:
        doc_manager = container.get_document_manager()
        for document in doc_manager.list_documents():
            if document.state not in (DocumentState.INDEXED, DocumentState.ERROR):
                document.state = DocumentState.ERROR
                note = "Ingestion was interrupted by an application restart — please re-index."
                document.extraction_warning = f"{document.extraction_warning} {note}".strip()
                doc_manager.save_document(document)
                logger.warning(
                    "Recovered stuck document '%s' (was in transient state) → error",
                    document.original_filename,
                )
    except Exception as e:
        logger.warning(f"Stuck-document recovery failed: {e}")

    await ensure_primary_source(settings=settings, container=container)

    yield

    # --- Shutdown ---
    logger.info("Shutting down RAG Document Assistant...")
    container.cleanup()
    logger.info("Shutdown complete.")
