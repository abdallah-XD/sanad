"""
Service container / dependency injection factory.

Creates and wires all service instances based on configuration.
Supports both Local (Ollama / SentenceTransformers) and Remote API providers.
"""

import logging

from app.config.settings import Settings
from app.core.interfaces import (
    DocumentParser,
    ChunkingStrategy,
    EmbeddingProvider,
    VectorStoreProvider,
    LLMProvider,
    RerankerProvider,
    SpeechToTextProvider,
    TextToSpeechProvider,
)
from app.services.parsing.pdf_parser import PyMuPDFParser
from app.services.parsing.multi_parser import MultiFormatParser
from app.services.chunking.structure_aware_chunker import StructureAwareChunker
from app.services.embeddings.ollama_embedder import OllamaEmbedder
from app.services.embeddings.sentence_transformer_embedder import SentenceTransformerEmbedder
from app.services.retrieval.chroma_store import ChromaVectorStore
from app.services.retrieval.bm25_retriever import BM25Retriever
from app.services.retrieval.dense_retriever import DenseRetriever
from app.services.retrieval.hybrid_fusion import HybridFusion
from app.services.reranking.cross_encoder_reranker import CrossEncoderReranker
from app.services.generation.context_builder import ContextBuilder
from app.services.generation.ollama_generator import OllamaGenerator
from app.services.generation.api_generator import APILLMGenerator
from app.services.generation.response_validator import ResponseValidator
from app.services.speech.whisper_stt import WhisperSTT
from app.services.speech.edge_tts import EdgeTTS
from app.services.document_manager import DocumentManager
from app.services.ingestion.ingestion_service import IngestionService
from app.services.query_engine import QueryEngine
from app.services.observability.audit_logger import AuditLogger

logger = logging.getLogger(__name__)


class ServiceContainer:
    """Central factory that creates and holds all service instances."""

    def __init__(self, settings: Settings):
        self._settings = settings
        self._instances: dict[str, object] = {}
        logger.info("Initializing service container...")

    def cleanup(self) -> None:
        """Release resources on shutdown."""
        self._instances.clear()

    # --- Provider Factories ---

    def get_parser(self) -> DocumentParser:
        if "parser" not in self._instances:
            self._instances["parser"] = MultiFormatParser()
        return self._instances["parser"]

    def get_chunker(self) -> ChunkingStrategy:
        if "chunker" not in self._instances:
            self._instances["chunker"] = StructureAwareChunker(
                target_tokens=self._settings.chunk_target_tokens,
                max_tokens=self._settings.chunk_max_tokens,
                overlap_ratio=self._settings.chunk_overlap_ratio,
            )
        return self._instances["chunker"]

    def get_embedding_provider(self) -> EmbeddingProvider:
        if "embedder" not in self._instances:
            if self._settings.llm_provider.lower() == "ollama":

                # --- OLLAMA EMBEDDING PROVIDER (COMMENTED OUT / OPTIONAL) ---
                # self._instances["embedder"] = OllamaEmbedder(
                #     base_url=self._settings.ollama_base_url,
                #     model=self._settings.embedding_model,
                # )

                self._instances["embedder"] = OllamaEmbedder(
                    base_url=self._settings.ollama_base_url,
                    model=self._settings.embedding_model,
                )
            else:
                # Default: Use local sentence-transformers
                self._instances["embedder"] = SentenceTransformerEmbedder(
                    model_name=self._settings.embedding_model_local,
                    allow_download=self._settings.embedding_allow_download,
                )
        return self._instances["embedder"]

    def get_vector_store(self) -> VectorStoreProvider:
        """Factory: returns ChromaDB by default. Swap to Qdrant by changing this method."""
        if "vector_store" not in self._instances:
            self._instances["vector_store"] = ChromaVectorStore(
                persist_directory=str(self._settings.get_chroma_path()),
            )
        return self._instances["vector_store"]

    def get_bm25_retriever(self) -> BM25Retriever:
        if "bm25" not in self._instances:
            self._instances["bm25"] = BM25Retriever(
                persist_directory=str(self._settings.get_bm25_path()),
            )
        return self._instances["bm25"]

    def get_dense_retriever(self) -> DenseRetriever:
        if "dense_retriever" not in self._instances:
            self._instances["dense_retriever"] = DenseRetriever(
                embedding_provider=self.get_embedding_provider(),
                vector_store=self.get_vector_store(),
            )
        return self._instances["dense_retriever"]

    def get_hybrid_fusion(self) -> HybridFusion:
        if "fusion" not in self._instances:
            self._instances["fusion"] = HybridFusion(k=self._settings.rrf_k)
        return self._instances["fusion"]

    def get_reranker(self) -> RerankerProvider | None:
        if not self._settings.enable_reranker:
            return None
        if "reranker" not in self._instances:
            self._instances["reranker"] = CrossEncoderReranker(
                model_name=self._settings.reranker_model,
            )
        return self._instances["reranker"]

    def get_context_builder(self) -> ContextBuilder:
        if "context_builder" not in self._instances:
            self._instances["context_builder"] = ContextBuilder()
        return self._instances["context_builder"]

    def get_llm_provider(self) -> LLMProvider:
        if self._settings.llm_provider.lower() == "ollama":
            return OllamaGenerator(
                base_url=self._settings.ollama_base_url,
                model=self._settings.generation_model,
            )
        else:
            # Active API Provider using secured API_KEY from environment
            return APILLMGenerator(
                api_key=self._settings.api_key,
                api_base_url=self._settings.api_base_url,
                model=self._settings.api_model,
            )

    def get_response_validator(self) -> ResponseValidator:
        if "validator" not in self._instances:
            self._instances["validator"] = ResponseValidator()
        return self._instances["validator"]

    def get_stt_provider(self) -> SpeechToTextProvider | None:
        if not self._settings.enable_voice_input:
            return None
        if "stt" not in self._instances:
            self._instances["stt"] = WhisperSTT(
                model_size=self._settings.whisper_model_size,
                device=self._settings.whisper_device,
                compute_type=self._settings.whisper_compute_type,
            )
        return self._instances["stt"]

    def get_tts_provider(self) -> TextToSpeechProvider | None:
        if not self._settings.enable_voice_output:
            return None
        if "tts" not in self._instances:
            self._instances["tts"] = EdgeTTS(
                voice="ar-SA-ZariyahNeural",  # Microsoft Arabic neural voice (Saudi female)
                rate="+0%",
                volume="+0%",
            )
        return self._instances["tts"]

    def get_document_manager(self) -> DocumentManager:
        if "doc_manager" not in self._instances:
            self._instances["doc_manager"] = DocumentManager(
                metadata_file=self._settings.documents_metadata_file,
            )
        return self._instances["doc_manager"]

    # --- Composite Service Factories ---

    def get_ingestion_service(self) -> IngestionService:
        if "ingestion" not in self._instances:
            self._instances["ingestion"] = IngestionService(
                parser=self.get_parser(),
                chunker=self.get_chunker(),
                embedder=self.get_embedding_provider(),
                vector_store=self.get_vector_store(),
                bm25_retriever=self.get_bm25_retriever(),
                document_manager=self.get_document_manager(),
                upload_dir=str(self._settings.get_upload_path()),
            )
        return self._instances["ingestion"]

    def get_query_engine(self) -> QueryEngine:
        if "query_engine" not in self._instances:
            audit_logger = AuditLogger(
                audit_log_dir=str(self._settings.audit_log_dir),
                enabled=self._settings.audit_mode,
            )
            # get_vector_store() returns ChromaVectorStore which also has get_all_for_article()
            chroma_store = self.get_vector_store()
            self._instances["query_engine"] = QueryEngine(
                dense_retriever=self.get_dense_retriever(),
                bm25_retriever=self.get_bm25_retriever(),
                hybrid_fusion=self.get_hybrid_fusion(),
                reranker=self.get_reranker(),
                context_builder=self.get_context_builder(),
                llm_provider=self.get_llm_provider(),
                response_validator=self.get_response_validator(),
                audit_logger=audit_logger,
                debug_rag=self._settings.debug_rag,
                dense_top_k=self._settings.dense_top_k,
                sparse_top_k=self._settings.sparse_top_k,
                rerank_top_k=self._settings.rerank_top_k,
                enable_reranker=self._settings.enable_reranker,
                chroma_store=chroma_store,
                primary_source_only=self._settings.primary_source_only,
                primary_source_filename=self._settings.primary_source_filename,
            )
        return self._instances["query_engine"]
