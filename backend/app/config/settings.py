"""
RAG Document Assistant — Centralized Configuration.

All application settings loaded from environment variables with sensible defaults.
Uses pydantic-settings for validation and type coercion.
"""

from pathlib import Path
from functools import lru_cache

from pydantic_settings import BaseSettings
from pydantic import Field, model_validator

# Directory containing the backend package (…/backend).
# Used to pin all relative storage paths so behavior does not depend on
# the working directory uvicorn was launched from.
BACKEND_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Application configuration loaded from .env file and environment variables."""

    # --- Provider Selection ---
    llm_provider: str = Field(default="ollama", description="LLM provider: 'api' or 'ollama'")
    api_key: str = Field(default="", description="Secret API Key for remote LLM API")
    api_base_url: str = Field(
        default="https://api.groq.com/openai/v1", description="API Base URL for LLM generation"
    )
    api_model: str = Field(default="llama-3.3-70b-versatile", description="Model name for API provider")

    # --- Ollama / Embeddings ---
    ollama_base_url: str = Field(default="http://localhost:11434", description="Ollama API base URL")
    generation_model: str = Field(default="qwen2.5:1.5b-instruct", description="Ollama generation model")
    embedding_model: str = Field(default="nomic-embed-text", description="Ollama Embedding model name")
    embedding_model_local: str = Field(default="paraphrase-multilingual-MiniLM-L12-v2", description="Local sentence-transformers embedding model")
    embedding_allow_download: bool = Field(default=True, description="Fetch the local embedding model on first use when it is not cached")

    # --- Retrieval ---
    dense_top_k: int = Field(default=30, ge=1, le=200, description="Top-K for dense retrieval")
    sparse_top_k: int = Field(default=30, ge=1, le=200, description="Top-K for BM25 retrieval")
    rerank_top_k: int = Field(default=6, ge=1, le=50, description="Top-K after reranking")
    final_top_k: int = Field(default=6, ge=1, le=50, description="Final chunks sent to LLM")
    rrf_k: int = Field(default=60, ge=1, description="RRF constant (standard: 60)")
    enable_reranker: bool = Field(default=False, description="Cross-encoder reranking. The default model reads English only")
    reranker_model: str = Field(
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
        description="Cross-encoder reranker model name (English-only; disabled by default because the corpus is Arabic — hybrid BM25+dense retrieval is used instead)",
    )

    # --- Chunking ---
    chunk_target_tokens: int = Field(default=768, ge=128, le=2048, description="Target chunk size in tokens")
    chunk_max_tokens: int = Field(default=1024, ge=256, le=4096, description="Maximum chunk size in tokens")
    chunk_overlap_ratio: float = Field(default=0.12, ge=0.0, le=0.5, description="Overlap ratio between chunks")

    # --- Voice ---
    enable_voice_input: bool = Field(default=True, description="Enable speech-to-text")
    enable_voice_output: bool = Field(default=True, description="Enable text-to-speech")
    whisper_model_size: str = Field(default="small", description="Faster-whisper model size (small recommended for Arabic)")
    whisper_compute_type: str = Field(default="int8", description="Whisper compute type")
    whisper_device: str = Field(default="cpu", description="Whisper device")
    tts_rate: int = Field(default=175, description="TTS speech rate")
    tts_volume: float = Field(default=0.9, ge=0.0, le=1.0, description="TTS volume")

    # --- Primary Knowledge Source ---
    primary_source_enabled: bool = Field(default=True, description="Automatically index the canonical DOCX source on startup")
    primary_source_path: str = Field(default=str(BACKEND_DIR.parent / "samples" / "sample_regulation.docx"), description="Document indexed on first start")
    primary_source_filename: str = Field(default="لائحة تجريبية.docx", description="Display name used in citations")
    primary_source_only: bool = Field(
        default=False,
        description="When true, only the canonical primary DOCX may be uploaded/indexed and it "
        "cannot be deleted (single-document knowledge mode). Default false = general RAG.",
    )

    # --- Ingestion coverage gate (article-coverage validation) ---
    ingestion_coverage_gate: bool = Field(
        default=False,
        description="Block ingestion of documents whose detected article coverage is insufficient. "
        "OFF by default, so any document can be indexed.",
    )
    ingestion_expected_max_articles: int = Field(
        default=0,
        ge=0,
        description="Expected maximum article number for the coverage gate (0 = auto-detect from the document)",
    )
    ingestion_min_valid_articles: int = Field(
        default=0,
        ge=0,
        description="Minimum unique valid articles required by the gate (0 = 85% of expected max)",
    )

    # --- Storage Paths (pinned to the backend directory, independent of cwd) ---
    data_dir: str = Field(default=str(BACKEND_DIR / "data"), description="General data directory")
    upload_dir: str = Field(default=str(BACKEND_DIR / "uploads"), description="Uploaded file storage")
    chroma_db_dir: str = Field(default=str(BACKEND_DIR / "chroma_db"), description="ChromaDB persistence directory")
    bm25_index_dir: str = Field(default=str(BACKEND_DIR / "bm25_index"), description="BM25 index persistence directory")
    documents_metadata_file: str = Field(
        default=str(BACKEND_DIR / "data" / "documents.json"), description="Document metadata JSON file"
    )

    # --- Performance ---
    low_resource_mode: bool = Field(
        default=False,
        description="Low-resource mode: disables reranker, uses smaller whisper model",
    )

    # --- Observability / Audit ---
    audit_mode: bool = Field(
        default=False,
        description="Enable structured audit logging of every RAG query (developer/admin only)",
    )
    audit_log_dir: str = Field(
        default="./data/audit",
        description="Directory for rolling JSONL audit log files (one per day)",
    )
    debug_rag: bool = Field(
        default=False,
        description="Expose per-chunk scores and confidence inputs in API responses (admin only)",
    )

    # --- Security and deployment ---
    environment: str = Field(default="development", description="Runtime environment")
    allowed_origins: str = Field(default="http://localhost:5173", description="Comma-separated browser origins")
    app_access_token: str = Field(default="", description="Bearer token for protected API routes")
    allow_unauthenticated_local: bool = Field(default=False, description="Only enable for explicit local development")
    max_upload_bytes: int = Field(default=25 * 1024 * 1024, ge=1_048_576, le=100 * 1024 * 1024)
    max_audio_bytes: int = Field(default=10 * 1024 * 1024, ge=262_144, le=50 * 1024 * 1024)
    # --- Server ---
    backend_host: str = Field(default="127.0.0.1", description="Backend bind host")
    backend_port: int = Field(default=8000, description="Backend bind port")
    frontend_url: str = Field(default="http://localhost:5173", description="Frontend URL for CORS")

    model_config = {"env_file": str(BACKEND_DIR / ".env"), "env_file_encoding": "utf-8", "case_sensitive": False, "extra": "ignore"}

    @property
    def allowed_origins_list(self) -> list[str]:
        return [origin.strip() for origin in self.allowed_origins.split(",") if origin.strip()]

    @model_validator(mode="after")
    def validate_runtime_security(self) -> "Settings":
        if self.environment.lower() == "production":
            if not self.allowed_origins_list:
                raise ValueError("ALLOWED_ORIGINS is required in production")
            if not self.app_access_token:
                raise ValueError("APP_ACCESS_TOKEN is required in production")
            if self.allow_unauthenticated_local:
                raise ValueError("ALLOW_UNAUTHENTICATED_LOCAL cannot be enabled in production")
        return self

    def get_data_path(self) -> Path:
        """Return resolved data directory path, creating it if needed."""
        path = Path(self.data_dir).resolve()
        path.mkdir(parents=True, exist_ok=True)
        return path

    def get_upload_path(self) -> Path:
        """Return resolved upload directory path, creating it if needed."""
        path = Path(self.upload_dir).resolve()
        path.mkdir(parents=True, exist_ok=True)
        return path

    def get_chroma_path(self) -> Path:
        """Return resolved ChromaDB directory path, creating it if needed."""
        path = Path(self.chroma_db_dir).resolve()
        path.mkdir(parents=True, exist_ok=True)
        return path

    def get_bm25_path(self) -> Path:
        """Return resolved BM25 index directory path, creating it if needed."""
        path = Path(self.bm25_index_dir).resolve()
        path.mkdir(parents=True, exist_ok=True)
        return path

    def get_effective_settings(self) -> "Settings":
        """Apply low-resource overrides if low_resource_mode is enabled."""
        if self.low_resource_mode:
            self.enable_reranker = False
            self.whisper_model_size = "tiny"
            self.dense_top_k = 15
            self.sparse_top_k = 15
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached singleton access to application settings."""
    settings = Settings()
    return settings.get_effective_settings()
