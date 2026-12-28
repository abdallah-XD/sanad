"""
Ollama LLM generation provider.

Implements the LLMProvider interface using Ollama's local /api/generate
endpoint. Supports configurable models, system prompts, and timeouts.
"""

import logging

import httpx

from app.core.interfaces import LLMProvider

logger = logging.getLogger(__name__)


class OllamaGenerator(LLMProvider):
    """Local LLM generation using Ollama."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "qwen2.5:1.5b-instruct",
        timeout: float = 180.0,
        temperature: float = 0.1,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.temperature = temperature

    async def generate(self, prompt: str, system_prompt: str = "") -> str:
        """Generate a response from the local Ollama model.

        Args:
            prompt: The user prompt (with context embedded).
            system_prompt: The system prompt enforcing grounded answering.

        Returns:
            The model's generated text response.
        """
        url = f"{self.base_url}/api/generate"
        payload = {
            "model": self.model,
            "prompt": prompt,
            "system": system_prompt,
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_predict": 1024,
            },
        }

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            try:
                response = await client.post(url, json=payload)
                response.raise_for_status()
                data = response.json()
                generated_text = data.get("response", "").strip()

                logger.info(
                    f"Generated response ({len(generated_text)} chars) "
                    f"using model {self.model}"
                )

                return generated_text

            except httpx.ConnectError:
                logger.error(f"Cannot connect to Ollama at {self.base_url}")
                raise ConnectionError(
                    f"Cannot connect to Ollama at {self.base_url}. "
                    "Ensure Ollama is running: 'ollama serve'"
                )
            except httpx.ReadTimeout:
                logger.error("Ollama generation timed out")
                raise TimeoutError(
                    f"Generation timed out after {self.timeout}s. "
                    "Try a shorter question or a faster model."
                )
            except httpx.HTTPStatusError as e:
                logger.error(f"Ollama error: {e.response.status_code} — {e.response.text}")
                raise

    async def is_available(self) -> bool:
        """Check if Ollama is reachable and the model is available."""
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                # Check Ollama is running
                response = await client.get(f"{self.base_url}/api/tags")
                if response.status_code != 200:
                    return False

                # Check if our model is pulled
                data = response.json()
                models = [m.get("name", "") for m in data.get("models", [])]
                # Ollama model names may include tag like ":latest"
                model_base = self.model.split(":")[0]
                available = any(model_base in m for m in models)

                if not available:
                    logger.warning(
                        f"Model '{self.model}' not found in Ollama. "
                        f"Available: {models}. Run: ollama pull {self.model}"
                    )

                return available

        except Exception as e:
            logger.warning(f"Ollama not reachable: {e}")
            return False
