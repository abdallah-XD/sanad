"""
Health and diagnostics API endpoints.
"""

import logging

import httpx
from fastapi import APIRouter, Request

from app.config.settings import get_settings

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/health", tags=["health"])


@router.get("")
async def health_check(request: Request):
    """Overall system health check."""
    settings = get_settings()
    container = request.app.state.container

    # Check Ollama only if provider is set to ollama
    is_api = settings.llm_provider.lower() == "api"
    ollama_ok = False
    ollama_models: list[str] = []
    if not is_api:
        try:
            async with httpx.AsyncClient(timeout=1.5) as client:
                resp = await client.get(f"{settings.ollama_base_url}/api/tags")
                if resp.status_code == 200:
                    ollama_ok = True
                    data = resp.json()
                    ollama_models = [m.get("name", "") for m in data.get("models", [])]
        except Exception:
            pass

    # Check vector store stats if initialized
    vector_stats = {}
    if "vector_store" in container._instances:
        try:
            vector_store = container.get_vector_store()
            vector_stats = vector_store.get_collection_stats()
        except Exception:
            pass

    # Check BM25 if initialized
    bm25_stats = {}
    if "bm25" in container._instances:
        try:
            bm25 = container.get_bm25_retriever()
            bm25_stats = bm25.get_stats()
        except Exception:
            pass

    # Document count
    doc_count = 0
    try:
        doc_manager = container.get_document_manager()
        doc_count = doc_manager.get_document_count()
    except Exception:
        pass

    # System status calculation
    is_api = settings.llm_provider.lower() == "api"
    system_healthy = (is_api and bool(settings.api_key)) or (not is_api and ollama_ok)

    gen_model_available = True if is_api else any(settings.generation_model.split(":")[0] in m for m in ollama_models)
    embed_model_available = True if is_api else any(settings.embedding_model in m for m in ollama_models)

    return {
        "status": "healthy" if system_healthy else "degraded",
        "provider": {
            "type": settings.llm_provider,
            "api_key_configured": bool(settings.api_key),
            "model": settings.api_model if is_api else settings.generation_model,
        },
        "ollama": {
            "reachable": ollama_ok,
            "url": settings.ollama_base_url,
            "models": ollama_models,
            "generation_model": settings.generation_model,
            "generation_model_available": gen_model_available,
            "embedding_model": settings.embedding_model,
            "embedding_model_available": embed_model_available,
        },
        "vector_store": vector_stats,
        "bm25": bm25_stats,
        "documents": {"total_count": doc_count},
        "voice": {
            "stt_enabled": settings.enable_voice_input,
            "tts_enabled": settings.enable_voice_output,
        },
        "settings": {
            "low_resource_mode": settings.low_resource_mode,
            "reranker_enabled": settings.enable_reranker,
        },
    }


@router.get("/models")
async def list_models():
    """List available Ollama models."""
    settings = get_settings()
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"{settings.ollama_base_url}/api/tags")
            resp.raise_for_status()
            return resp.json()
    except Exception as e:
        return {"error": str(e), "models": []}
