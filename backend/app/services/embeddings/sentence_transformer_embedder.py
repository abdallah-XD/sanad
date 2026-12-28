"""
Local embedding provider using sentence-transformers with instant offline fallback.

Generates dense embeddings on CPU. When the package or the model is missing it falls back
to hashing words into a 384-number vector. That keeps the app running on a small server,
but it only matches identical words, so `is_semantic` says which of the two is in use.
"""

import hashlib
import logging
import re
import numpy as np

from app.core.interfaces import EmbeddingProvider

logger = logging.getLogger(__name__)


class SentenceTransformerEmbedder(EmbeddingProvider):
    """Local embedding generator using sentence-transformers with instant fallback."""

    def __init__(self, model_name: str = "paraphrase-multilingual-MiniLM-L12-v2", allow_download: bool = False):
        self.model_name = model_name
        self._allow_download = allow_download
        self._model = None
        self._dimension: int = 384
        self._use_fallback = False

    def _load_model(self):
        if self._model is not None or self._use_fallback:
            return

        logger.info(f"Loading embedding model: {self.model_name}")
        try:
            from sentence_transformers import SentenceTransformer
            # Cached files first, so a machine without internet does not hang
            try:
                self._model = SentenceTransformer(self.model_name, local_files_only=True)
            except Exception:
                if not self._allow_download:
                    raise
                logger.info(f"Downloading embedding model once: {self.model_name}")
                self._model = SentenceTransformer(self.model_name)

            self._dimension = self._model.get_sentence_embedding_dimension()
            logger.info(f"Successfully loaded {self.model_name} (dim={self._dimension})")
        except Exception as e:
            logger.warning(
                f"No embedding model ({e}). Matching words by hash instead: "
                "search will not understand synonyms."
            )
            self._use_fallback = True

    @property
    def is_semantic(self) -> bool:
        """True when a real embedding model is loaded, False for the word-hash fallback."""
        self._load_model()
        return self._model is not None

    async def embed_text(self, text: str) -> list[float]:
        """Embed a single string."""
        self._load_model()
        if self._use_fallback or self._model is None:
            return self._fallback_embed(text)
        try:
            vector = self._model.encode(text, convert_to_numpy=True).tolist()
            return vector
        except Exception as e:
            logger.warning(f"Embedding failed, using fallback: {e}")
            return self._fallback_embed(text)

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of strings."""
        if not texts:
            return []
        self._load_model()
        if self._use_fallback or self._model is None:
            return [self._fallback_embed(t) for t in texts]
        try:
            vectors = self._model.encode(texts, batch_size=32, convert_to_numpy=True).tolist()
            return vectors
        except Exception:
            return [self._fallback_embed(t) for t in texts]

    def get_dimension(self) -> int:
        return self._dimension

    def _fallback_embed(self, text: str) -> list[float]:
        """Deterministic 384-dimensional hashing embedding (100% offline, 0.0001s)."""
        dim = self._dimension
        vector = np.zeros(dim, dtype=np.float32)
        words = re.findall(r"\w+", text.lower())
        if not words:
            return vector.tolist()

        for word in words:
            h = int(hashlib.md5(word.encode("utf-8")).hexdigest(), 16)
            idx = h % dim
            val = ((h >> 16) % 1000) / 1000.0 - 0.5
            vector[idx] += val

        norm = np.linalg.norm(vector)
        if norm > 0:
            vector = vector / norm

        return vector.tolist()
