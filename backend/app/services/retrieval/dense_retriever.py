"""
Dense retrieval service.

Wraps the EmbeddingProvider and VectorStoreProvider to perform
embedding-based semantic search.
"""

import logging

from app.core.interfaces import (
    EmbeddingProvider,
    VectorStoreProvider,
    ScoredChunk,
)

logger = logging.getLogger(__name__)


class DenseRetriever:
    """Dense semantic retrieval using embeddings and vector store."""

    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        vector_store: VectorStoreProvider,
    ):
        self._embedder = embedding_provider
        self._store = vector_store

    async def retrieve(
        self,
        query: str,
        top_k: int = 30,
        filter_dict: dict | None = None,
    ) -> list[ScoredChunk]:
        """Embed query and search vector store for similar chunks."""
        # Without a real model the vectors only compare hashed words, which BM25 already does better
        if not getattr(self._embedder, "is_semantic", True):
            return []
        query_embedding = await self._embedder.embed_text(query)
        results = self._store.search(
            query_embedding=query_embedding,
            top_k=top_k,
            filter_dict=filter_dict,
        )
        logger.debug(f"Dense retrieval returned {len(results)} results for query: {query[:80]}...")
        return results
