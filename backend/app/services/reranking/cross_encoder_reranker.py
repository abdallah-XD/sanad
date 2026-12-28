"""
Cross-encoder reranker for retrieval results.

Uses a multilingual cross-encoder model that supports Arabic text properly.
Falls back to BM25-like score normalization if model fails.
"""

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

from app.core.interfaces import RerankerProvider, ScoredChunk

logger = logging.getLogger(__name__)

# Thread pool for parallel batch scoring
_rerank_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="reranker")


class CrossEncoderReranker(RerankerProvider):
    """
    Cross-encoder reranker.

    Uses 'cross-encoder/mmarco-mMiniLMv2-L12-H384-v1' by default — a
    multilingual MS MARCO cross-encoder that handles Arabic, English, and
    other languages natively.

    Falls back gracefully to original scores if the model cannot be loaded.
    """

    # Multilingual cross-encoder — handles Arabic natively
    DEFAULT_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"

    def __init__(self, model_name: str | None = None):
        self._model_name = model_name or self.DEFAULT_MODEL
        self._model = None
        self._load_failed = False

    def _load_model(self):
        """Lazy-load the cross-encoder model."""
        if self._model is not None or self._load_failed:
            return
        try:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self._model_name)
            logger.info(f"Cross-encoder reranker loaded: {self._model_name}")
        except Exception as e:
            logger.warning(
                f"Could not load cross-encoder '{self._model_name}': {e}. "
                "Reranking will use original scores."
            )
            self._load_failed = True

    def rerank(
        self,
        query: str,
        chunks: list[ScoredChunk],
        top_k: int = 6,
    ) -> list[ScoredChunk]:
        """
        Rerank chunks by cross-encoder score, return top_k.

        If model loading fails or scoring errors, returns chunks sorted by
        original retrieval score (graceful degradation).
        """
        if not chunks:
            return []

        self._load_model()

        if self._model is None or self._load_failed:
            # Graceful degradation: sort by original score
            logger.warning("Reranker unavailable — using original retrieval scores.")
            return sorted(chunks, key=lambda x: x.score, reverse=True)[:top_k]

        try:
            pairs = [(query, sc.chunk.text[:512]) for sc in chunks]
            scores = self._model.predict(pairs, show_progress_bar=False)

            # Normalize scores to [0, 1] using sigmoid
            import math
            def sigmoid(x):
                return 1 / (1 + math.exp(-x))

            reranked = [
                ScoredChunk(
                    chunk=sc.chunk,
                    score=sigmoid(float(score)),
                    source=f"reranked({sc.source})",
                )
                for sc, score in zip(chunks, scores)
            ]
            reranked.sort(key=lambda x: x.score, reverse=True)
            logger.info(
                f"Reranked {len(chunks)} chunks → top score: {reranked[0].score:.4f}"
                if reranked else "Reranked 0 chunks"
            )
            return reranked[:top_k]

        except Exception as e:
            logger.error(f"Reranking failed: {e} — falling back to original scores.")
            return sorted(chunks, key=lambda x: x.score, reverse=True)[:top_k]

    def is_available(self) -> bool:
        """Check if the reranker model can be loaded."""
        self._load_model()
        return self._model is not None and not self._load_failed
