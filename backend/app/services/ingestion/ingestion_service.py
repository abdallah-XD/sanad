"""
Document ingestion orchestrator.

Coordinates the full pipeline: validate → parse → assess quality →
chunk → embed → store in vector DB → index in BM25 → persist metadata.
Reports progress at each stage.
"""

import asyncio
import logging
import uuid
import shutil
from datetime import datetime
from pathlib import Path
from typing import Callable

from app.core.interfaces import (
    DocumentParser,
    ChunkingStrategy,
    EmbeddingProvider,
    VectorStoreProvider,
    Chunk,
)
from app.core.exceptions import IngestionError, ExtractionError
from app.schemas.document import DocumentMetadata
from app.schemas.common import DocumentState
from app.config.settings import get_settings
from app.services.retrieval.bm25_retriever import BM25Retriever
from app.services.document_manager import DocumentManager
from app.services.parsing.ingestion_validator import validate_article_coverage, IngestionBlockedError

logger = logging.getLogger(__name__)


# Progress callback type: (document_id, state, progress_pct, message)
ProgressCallback = Callable[[str, DocumentState, float, str], None]


class IngestionService:
    """Orchestrates the full document ingestion pipeline."""

    SUPPORTED_EXTENSIONS = {".pdf", ".docx"}  # legacy .doc is NOT supported

    def __init__(
        self,
        parser: DocumentParser,
        chunker: ChunkingStrategy,
        embedder: EmbeddingProvider,
        vector_store: VectorStoreProvider,
        bm25_retriever: BM25Retriever,
        document_manager: "DocumentManager",
        upload_dir: str,
    ):
        self._parser = parser
        self._chunker = chunker
        self._embedder = embedder
        self._vector_store = vector_store
        self._bm25 = bm25_retriever
        self._doc_manager = document_manager
        self._upload_dir = Path(upload_dir).resolve()
        self._upload_dir.mkdir(parents=True, exist_ok=True)

    async def ingest_file(
        self,
        file_path: str,
        original_filename: str,
        file_size: int = 0,
        progress_cb: ProgressCallback | None = None,
    ) -> DocumentMetadata:
        """Run the full ingestion pipeline for a single file.

        Steps:
        1. Validate file type
        2. Generate document ID and copy to upload dir
        3. Parse document → structured content
        4. Assess extraction quality
        5. Chunk using structure-aware strategy
        6. Generate embeddings for all chunks
        7. Store in vector store (ChromaDB)
        8. Index in BM25
        9. Persist document metadata

        Returns:
            DocumentMetadata with final state.
        """
        document_id = str(uuid.uuid4())

        def _progress(state: DocumentState, pct: float, msg: str):
            if progress_cb:
                progress_cb(document_id, state, pct, msg)

        try:
            # 1. Validate
            _progress(DocumentState.UPLOADING, 0.05, "Validating file type...")
            ext = Path(original_filename).suffix.lower()
            supported_exts = set(self._parser.supported_extensions()) if hasattr(self._parser, "supported_extensions") else self.SUPPORTED_EXTENSIONS
            if ext not in supported_exts and ext not in self.SUPPORTED_EXTENSIONS:
                raise IngestionError(original_filename, "validation", f"Unsupported file type: {ext}")

            # 2. Copy to uploads directory
            _progress(DocumentState.UPLOADING, 0.10, "Saving file...")
            dest_filename = f"{document_id}{ext}"
            dest_path = self._upload_dir / dest_filename
            shutil.copy2(file_path, dest_path)

            # Initialize metadata
            metadata = DocumentMetadata(
                document_id=document_id,
                filename=dest_filename,
                original_filename=original_filename,
                file_size_bytes=file_size or dest_path.stat().st_size,
                state=DocumentState.PARSING,
                file_path=str(dest_path),
            )
            self._doc_manager.save_document(metadata)

            # 3. Parse — offloaded to a worker thread so CPU-heavy work (OCR,
            # PDF extraction) does not block the single asyncio event loop
            # and freeze every other API endpoint.
            _progress(DocumentState.PARSING, 0.20, "Extracting text from document...")
            parsed = await asyncio.to_thread(self._parser.parse, str(dest_path))
            parsed.filename = original_filename
            metadata.page_count = parsed.total_pages
            metadata.extraction_quality = parsed.quality_score
            metadata.extraction_warning = parsed.quality_warning

            if parsed.quality_score == 0.0:
                raise ExtractionError(original_filename, "No text could be extracted from this document.")

            # 4. Chunk
            _progress(DocumentState.CHUNKING, 0.40, "Creating chunks...")
            chunks = self._chunker.chunk(parsed, document_id)
            metadata.chunk_count = len(chunks)

            if not chunks:
                raise IngestionError(original_filename, "chunking", "No chunks were created.")

            # 4b. Optional validation gate — article coverage is configurable in
            # settings. The previous hard-coded 90/95-article gate blocked
            # ingestion of ANY document other than the primary regulation.
            gate = get_settings()
            if gate.ingestion_coverage_gate:
                _progress(DocumentState.CHUNKING, 0.48, "Validating article coverage...")
                expected_max = gate.ingestion_expected_max_articles
                min_valid = gate.ingestion_min_valid_articles or (
                    int(expected_max * 0.85) if expected_max else 0
                )
                try:
                    coverage_report = validate_article_coverage(
                        chunks, expected_max=expected_max, min_valid=min_valid
                    )
                    logger.info(
                        f"Coverage gate PASSED: {coverage_report.valid_count} valid articles. "
                        f"Missing: {coverage_report.missing_articles}"
                    )
                except IngestionBlockedError as block_err:
                    logger.error(
                        f"Ingestion BLOCKED for '{original_filename}':\n"
                        f"{block_err.report.summary()}"
                    )
                    raise IngestionError(
                        original_filename,
                        "validation",
                        f"Article coverage insufficient. {'; '.join(block_err.report.block_reasons)}",
                    ) from block_err
            else:
                logger.debug("Article coverage gate disabled — skipping validation.")

            # 5. Embed
            _progress(DocumentState.EMBEDDING, 0.55, f"Generating embeddings for {len(chunks)} chunks...")
            chunk_texts = [c.text for c in chunks]

            # Batch embeddings in groups to manage memory
            batch_size = 50
            all_embeddings: list[list[float]] = []
            for i in range(0, len(chunk_texts), batch_size):
                batch = chunk_texts[i : i + batch_size]
                batch_embeddings = await self._embedder.embed_batch(batch)
                all_embeddings.extend(batch_embeddings)
                pct = 0.55 + (0.25 * min(i + batch_size, len(chunk_texts)) / len(chunk_texts))
                _progress(DocumentState.EMBEDDING, pct, f"Embedded {min(i + batch_size, len(chunk_texts))}/{len(chunk_texts)} chunks...")

            # 6. Store in vector store
            _progress(DocumentState.INDEXING, 0.82, "Storing in vector database...")
            chunk_ids = [c.chunk_id for c in chunks]
            metadatas = [self._chunk_to_metadata_dict(c) for c in chunks]
            self._vector_store.add_chunks(chunk_ids, all_embeddings, chunk_texts, metadatas)

            # 7. Index in BM25
            _progress(DocumentState.INDEXING, 0.90, "Building keyword index...")
            self._bm25.add_chunks(chunks)

            # 8. Finalize metadata
            metadata.state = DocumentState.INDEXED
            metadata.index_time = datetime.now().isoformat()
            self._doc_manager.save_document(metadata)

            _progress(DocumentState.INDEXED, 1.0, "Indexing complete!")
            logger.info(
                f"Successfully ingested '{original_filename}': "
                f"{parsed.total_pages} pages, {len(chunks)} chunks"
            )

            return metadata

        except (IngestionError, ExtractionError):
            # Persist the failure so the document does not stay "parsing" forever
            # (root cause of stuck documents observed in production data).
            try:
                meta = self._doc_manager.get_document(document_id)
                if meta:
                    meta.state = DocumentState.ERROR
                    self._doc_manager.save_document(meta)
            except Exception:
                pass
            raise
        except Exception as e:
            logger.error(f"Ingestion failed for '{original_filename}': {e}")
            # Save error state
            try:
                error_meta = self._doc_manager.get_document(document_id)
                if error_meta:
                    error_meta.state = DocumentState.ERROR
                    self._doc_manager.save_document(error_meta)
            except Exception:
                pass
            raise IngestionError(original_filename, "unknown", str(e))

    @staticmethod
    def _chunk_to_metadata_dict(chunk: Chunk) -> dict:
        """Convert a Chunk to a flat dict for vector store metadata."""
        return {
            "document_id": chunk.document_id,
            "document_name": chunk.document_name,
            "page_number": chunk.page_number,
            "page_range": chunk.page_range,
            "section_heading": chunk.section_heading,
            "parent_chunk_id": chunk.parent_chunk_id,
            "chunk_index": chunk.chunk_index,
            "source_type": chunk.source_type,
            "article_number": chunk.article_number,
            "article_number_raw": chunk.article_number_raw,
            "article_title": chunk.article_title,
            "subclause_label": chunk.subclause_label,
            "page_start": chunk.page_start,
            "page_end": chunk.page_end,
            "parent_article_id": chunk.parent_article_id,
            "chunk_index_within_article": chunk.chunk_index_within_article,
            "legal_scope": chunk.legal_scope or "general",
            "chapter_heading": chunk.chapter_heading or "",
            "chunk_level": chunk.chunk_level or "child_clause",
            "parent_id": chunk.parent_id or chunk.parent_article_id or "",
            "is_definition": chunk.is_definition,
            "is_toc": chunk.is_toc,
            "external_references": ", ".join(chunk.external_references) if chunk.external_references else "",
            "has_financial_limits": chunk.has_financial_limits,
            "ocr_confidence": chunk.ocr_confidence,
            "extraction_method": chunk.extraction_method,
        }
