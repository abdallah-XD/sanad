"""
RAG Document Assistant — FastAPI Application Entry Point.

Local-first, privacy-first AI document assistant for PDF question answering
with text and voice input/output.
"""

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.router import api_router
from app.core.events import lifespan
from app.config.settings import get_settings

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

settings = get_settings()

app = FastAPI(
    title="RAG Document Assistant",
    description="Local AI-powered PDF document question answering with text and voice I/O",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins_list,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)

# Mount all API routes
app.include_router(api_router)


@app.get("/")
async def root():
    return {
        "app": "RAG Document Assistant",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/api/health",
    }


@app.get("/health")
async def health_alias():
    """Platform health-check alias (SnapDeploy/Render probe /health)."""
    return {"status": "healthy"}
