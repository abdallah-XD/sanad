"""
Embedding provider using Ollama's local /api/embed endpoint.

Generates dense embeddings for text using nomic-embed-text or any
Ollama-compatible embedding model. Supports batching for efficiency.
"""

import logging

import httpx

from app.core.interfaces import EmbeddingProvider

logger = logging.getLogger(__name__)


class OllamaEmbedder(EmbeddingProvider):
    """Generates embeddings using a local Ollama instance."""

    # nomic-embed-text produces 768-dimensional vectors
    DEFAULT_DIMENSION = 768

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "nomic-embed-text",
        timeout: float = 120.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self._dimension: int | None = None

    async def embed_text(self, text: str) -> list[float]:
        """Generate embedding for a single text string."""
        result = await self.embed_batch([text])
        return result[0]

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for a batch of texts in a single API call."""
        if not texts:
            return []

        url = f"{self.base_url}/api/embed"
        payload = {"model": self.model, "input": texts}

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            try:
                response = await client.post(url, json=payload)
                response.raise_for_status()
                data = response.json()

                embeddings = data.get("embeddings", [])
                if not embeddings:
                    raise ValueError("No embeddings returned from Ollama")

                # Cache dimension from first result
                if self._dimension is None and embeddings:
                    self._dimension = len(embeddings[0])
                    logger.info(f"Embedding dimension: {self._dimension}")

                return embeddings

            except httpx.ConnectError:
                logger.error(f"Cannot connect to Ollama at {self.base_url}")
                raise ConnectionError(
                    f"Cannot connect to Ollama at {self.base_url}. "
                    "Ensure Ollama is running: 'ollama serve'"
                )
            except httpx.HTTPStatusError as e:
                logger.error(f"Ollama embedding error: {e.response.status_code} — {e.response.text}")
                raise

    def get_dimension(self) -> int:
        """Return the embedding dimension (cached after first call)."""
        return self._dimension or self.DEFAULT_DIMENSION
