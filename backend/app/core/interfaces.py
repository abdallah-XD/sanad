"""
Abstract interfaces (ports) defining the contracts for all pluggable services.

These ABCs form the core of the dependency inversion layer. All application
and orchestration logic depends only on these interfaces, never on concrete
implementations. This enables swapping ChromaDB→Qdrant, Ollama→another LLM,
or any provider without touching business logic.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class ParsedPage:
    """A single extracted page from a document."""
    page_number: int
    text: str  # The cleaned and normalized text
    raw_text: str = ""  # The original extracted text
    extraction_method: str = "unknown"  # "pymupdf_text", "tesseract_ocr", "easyocr"
    ocr_confidence: float = 0.0
    headings: list[str] = field(default_factory=list)
    is_toc: bool = False  # True if page is a Table of Contents — excluded from article parsing


@dataclass
class ParsedDocument:
    """Result of parsing a document file."""
    filename: str
    pages: list[ParsedPage]
    total_pages: int
    detected_headings: list[str] = field(default_factory=list)
    markdown_content: str = ""
    quality_score: float = 1.0
    quality_warning: str = ""


@dataclass
class Chunk:
    """A semantically meaningful segment of a document."""
    chunk_id: str
    text: str  # Cleaned text
    raw_text: str = ""
    document_id: str = ""
    document_name: str = ""
    page_number: int = 0
    page_range: str = ""
    article_number: str = ""
    article_number_raw: str = ""
    article_title: str = ""
    subclause_label: str = ""
    page_start: int = 0
    page_end: int = 0
    parent_article_id: str = ""
    chunk_index_within_article: int = 0
    extraction_method: str = "unknown"
    ocr_confidence: float = 0.0
    section_heading: str = ""  # Keep for backward compatibility/general headings
    parent_chunk_id: str = ""
    chunk_index: int = 0
    source_type: str = "pdf"
    legal_scope: str = "general"
    chapter_heading: str = ""
    chunk_level: str = "child_clause"
    parent_id: str = ""
    is_definition: bool = False
    is_toc: bool = False
    external_references: list[str] = field(default_factory=list)
    has_financial_limits: bool = False


@dataclass
class ScoredChunk:
    """A chunk with an associated relevance score from retrieval or reranking."""
    chunk: Chunk
    score: float
    source: str = ""  # "dense", "sparse", "fused", "reranked"


class DocumentParser(ABC):
    """Interface for parsing documents into structured text."""

    @abstractmethod
    def parse(self, file_path: str) -> ParsedDocument:
        """Parse a document file and return structured content."""
        ...

    @abstractmethod
    def supported_extensions(self) -> list[str]:
        """Return list of supported file extensions (e.g., ['.pdf'])."""
        ...


class ChunkingStrategy(ABC):
    """Interface for splitting parsed documents into indexed chunks."""

    @abstractmethod
    def chunk(self, parsed_doc: ParsedDocument, document_id: str) -> list[Chunk]:
        """Split a parsed document into chunks with metadata."""
        ...


class EmbeddingProvider(ABC):
    """Interface for generating text embeddings."""

    @abstractmethod
    async def embed_text(self, text: str) -> list[float]:
        """Generate an embedding vector for a single text."""
        ...

    @abstractmethod
    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Generate embedding vectors for a batch of texts."""
        ...

    @abstractmethod
    def get_dimension(self) -> int:
        """Return the embedding vector dimension."""
        ...


class VectorStoreProvider(ABC):
    """Interface for dense vector storage and retrieval."""

    @abstractmethod
    def add_chunks(
        self,
        chunk_ids: list[str],
        embeddings: list[list[float]],
        texts: list[str],
        metadatas: list[dict],
    ) -> None:
        """Store chunks with their embeddings and metadata."""
        ...

    @abstractmethod
    def search(
        self,
        query_embedding: list[float],
        top_k: int = 10,
        filter_dict: dict | None = None,
    ) -> list[ScoredChunk]:
        """Search for similar chunks by embedding vector."""
        ...

    @abstractmethod
    def delete_document(self, document_id: str) -> int:
        """Remove all chunks belonging to a document. Returns count deleted."""
        ...

    @abstractmethod
    def get_collection_stats(self) -> dict:
        """Return statistics about the stored collection."""
        ...

    @abstractmethod
    def document_exists(self, document_id: str) -> bool:
        """Check whether any chunks exist for a given document_id."""
        ...


class LLMProvider(ABC):
    """Interface for local language model generation."""

    @abstractmethod
    async def generate(self, prompt: str, system_prompt: str = "") -> str:
        """Generate a text response from the given prompt."""
        ...

    @abstractmethod
    async def is_available(self) -> bool:
        """Check if the LLM service is reachable and the model is loaded."""
        ...


class RerankerProvider(ABC):
    """Interface for reranking retrieved chunks by relevance to a query."""

    @abstractmethod
    def rerank(
        self, query: str, chunks: list[ScoredChunk], top_k: int = 6
    ) -> list[ScoredChunk]:
        """Rerank chunks by cross-encoder relevance, returning top_k best."""
        ...


class SpeechToTextProvider(ABC):
    """Interface for local speech-to-text transcription."""

    @abstractmethod
    def transcribe(self, audio_bytes: bytes, language: str | None = None) -> str:
        """Transcribe audio bytes to text."""
        ...

    @abstractmethod
    def is_available(self) -> bool:
        """Check if the STT model is loaded and ready."""
        ...


class TextToSpeechProvider(ABC):
    """Interface for local text-to-speech synthesis."""

    @abstractmethod
    def synthesize(self, text: str) -> bytes:
        """Convert text to audio bytes (WAV format)."""
        ...

    @abstractmethod
    def is_available(self) -> bool:
        """Check if TTS engine is ready."""
        ...


class RetrievalStrategy(ABC):
    """Interface for a single retrieval method (dense or sparse)."""

    @abstractmethod
    async def retrieve(self, query: str, top_k: int = 10) -> list[ScoredChunk]:
        """Retrieve top-k relevant chunks for the given query."""
        ...
