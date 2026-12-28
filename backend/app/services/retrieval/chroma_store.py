"""
ChromaDB vector store provider.

Implements the VectorStoreProvider interface using ChromaDB's PersistentClient.
Abstracted behind the interface so it can be swapped for Qdrant later.
"""

import logging
from pathlib import Path

import chromadb

from app.core.interfaces import VectorStoreProvider, ScoredChunk, Chunk

logger = logging.getLogger(__name__)


class ChromaVectorStore(VectorStoreProvider):
    """Dense vector storage and retrieval using ChromaDB."""

    COLLECTION_NAME = "rag_chunks"

    def __init__(self, persist_directory: str):
        self.persist_directory = str(Path(persist_directory).resolve())
        Path(self.persist_directory).mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=self.persist_directory)
        self._collection = self._client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            f"ChromaDB initialized at {self.persist_directory}, "
            f"collection '{self.COLLECTION_NAME}' has {self._collection.count()} chunks"
        )

    def add_chunks(
        self,
        chunk_ids: list[str],
        embeddings: list[list[float]],
        texts: list[str],
        metadatas: list[dict],
    ) -> None:
        """Store chunks with embeddings and metadata."""
        if not chunk_ids:
            return

        # ChromaDB has a batch size limit; process in batches
        batch_size = 500
        for i in range(0, len(chunk_ids), batch_size):
            end = min(i + batch_size, len(chunk_ids))
            self._collection.add(
                ids=chunk_ids[i:end],
                embeddings=embeddings[i:end],
                documents=texts[i:end],
                metadatas=metadatas[i:end],
            )

        logger.info(f"Added {len(chunk_ids)} chunks to ChromaDB")

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 10,
        filter_dict: dict | None = None,
    ) -> list[ScoredChunk]:
        """Search for similar chunks by cosine similarity."""
        if self._collection.count() == 0:
            return []

        query_params = {
            "query_embeddings": [query_embedding],
            "n_results": min(top_k, self._collection.count()),
            "include": ["documents", "metadatas", "distances"],
        }
        if filter_dict:
            query_params["where"] = filter_dict

        results = self._collection.query(**query_params)

        scored_chunks: list[ScoredChunk] = []
        if not results["ids"] or not results["ids"][0]:
            return scored_chunks

        for i, chunk_id in enumerate(results["ids"][0]):
            meta = results["metadatas"][0][i] if results["metadatas"] else {}
            text = results["documents"][0][i] if results["documents"] else ""
            distance = results["distances"][0][i] if results["distances"] else 1.0

            # ChromaDB returns cosine distance; convert to similarity
            similarity = 1.0 - distance

            chunk = Chunk(
                chunk_id=chunk_id,
                text=text,
                document_id=meta.get("document_id", ""),
                document_name=meta.get("document_name", ""),
                page_number=int(meta.get("page_number", 0)),
                page_range=meta.get("page_range", ""),
                section_heading=meta.get("section_heading", ""),
                parent_chunk_id=meta.get("parent_chunk_id", ""),
                chunk_index=int(meta.get("chunk_index", 0)),
                source_type=meta.get("source_type", "pdf"),
                article_number=meta.get("article_number", ""),
                article_number_raw=meta.get("article_number_raw", ""),
                article_title=meta.get("article_title", ""),
                subclause_label=meta.get("subclause_label", ""),
                page_start=int(meta.get("page_start", 0)),
                page_end=int(meta.get("page_end", 0)),
                parent_article_id=meta.get("parent_article_id", ""),
                chunk_index_within_article=int(meta.get("chunk_index_within_article", 0)),
                legal_scope=meta.get("legal_scope", "general"),
                chapter_heading=meta.get("chapter_heading", ""),
                chunk_level=meta.get("chunk_level", "child_clause"),
                parent_id=meta.get("parent_id", ""),
                is_definition=bool(meta.get("is_definition", False)),
                is_toc=bool(meta.get("is_toc", False)),
                external_references=[r.strip() for r in meta.get("external_references", "").split(",") if r.strip()],
                has_financial_limits=bool(meta.get("has_financial_limits", False)),
                ocr_confidence=float(meta.get("ocr_confidence", 0.0)),
                extraction_method=meta.get("extraction_method", "unknown"),
            )
            scored_chunks.append(ScoredChunk(chunk=chunk, score=similarity, source="dense"))

        return scored_chunks

    def delete_document(self, document_id: str) -> int:
        """Remove all chunks belonging to a document."""
        try:
            existing = self._collection.get(
                where={"document_id": document_id},
                include=[],
            )
            ids_to_delete = existing["ids"]
            if ids_to_delete:
                self._collection.delete(ids=ids_to_delete)
                logger.info(f"Deleted {len(ids_to_delete)} chunks for document {document_id}")
                return len(ids_to_delete)
        except Exception as e:
            logger.error(f"Error deleting document {document_id}: {e}")

        return 0

    def get_all_for_article(self, article_number: str) -> list[ScoredChunk]:
        """Fetch ALL chunks for a given article number via metadata filter.

        Bypasses vector similarity entirely — returns exact structural matches
        ordered by chunk_index_within_article. Used for complete article retrieval
        so no subclause is missed due to a poor embedding score.
        """
        try:
            results = self._collection.get(
                where={"article_number": article_number},
                include=["documents", "metadatas"],
            )
        except Exception as e:
            logger.error(f"ChromaDB get_all_for_article error: {e}")
            return []

        if not results["ids"]:
            return []

        scored_chunks: list[ScoredChunk] = []
        for i, chunk_id in enumerate(results["ids"]):
            meta = results["metadatas"][i] if results["metadatas"] else {}
            text = results["documents"][i] if results["documents"] else ""
            chunk = Chunk(
                chunk_id=chunk_id,
                text=text,
                document_id=meta.get("document_id", ""),
                document_name=meta.get("document_name", ""),
                page_number=int(meta.get("page_number", 0)),
                page_range=meta.get("page_range", ""),
                section_heading=meta.get("section_heading", ""),
                parent_chunk_id=meta.get("parent_chunk_id", ""),
                chunk_index=int(meta.get("chunk_index", 0)),
                source_type=meta.get("source_type", "pdf"),
                article_number=meta.get("article_number", ""),
                article_number_raw=meta.get("article_number_raw", ""),
                article_title=meta.get("article_title", ""),
                subclause_label=meta.get("subclause_label", ""),
                page_start=int(meta.get("page_start", 0)),
                page_end=int(meta.get("page_end", 0)),
                parent_article_id=meta.get("parent_article_id", ""),
                chunk_index_within_article=int(meta.get("chunk_index_within_article", 0)),
                legal_scope=meta.get("legal_scope", "general"),
                chapter_heading=meta.get("chapter_heading", ""),
                chunk_level=meta.get("chunk_level", "child_clause"),
                parent_id=meta.get("parent_id", ""),
                is_definition=bool(meta.get("is_definition", False)),
                is_toc=bool(meta.get("is_toc", False)),
                external_references=[r.strip() for r in meta.get("external_references", "").split(",") if r.strip()],
                has_financial_limits=bool(meta.get("has_financial_limits", False)),
                ocr_confidence=float(meta.get("ocr_confidence", 0.0)),
                extraction_method=meta.get("extraction_method", "unknown"),
            )
            scored_chunks.append(ScoredChunk(chunk=chunk, score=1.0, source="exact_article_chroma"))

        # Order by structural position
        scored_chunks.sort(key=lambda sc: (
            sc.chunk.chunk_index_within_article,
            sc.chunk.chunk_index,
        ))

        logger.info(f"get_all_for_article({article_number}): returned {len(scored_chunks)} chunks")
        return scored_chunks

    def get_collection_stats(self) -> dict:
        """Return collection statistics."""
        return {
            "total_chunks": self._collection.count(),
            "persist_directory": self.persist_directory,
            "collection_name": self.COLLECTION_NAME,
        }

    def document_exists(self, document_id: str) -> bool:
        """Check if any chunks exist for the given document_id."""
        try:
            result = self._collection.get(
                where={"document_id": document_id},
                include=[],
                limit=1,
            )
            return bool(result["ids"])
        except Exception:
            return False
