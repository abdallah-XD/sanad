"""
API LLM Generation Provider.

Supports OpenRouter API (sk-or-v1-*), Groq API (gsk_*), Google Gemini REST API, and OpenAI-compatible REST APIs.
Includes robust retry and fallback logic to handle network timeouts gracefully.
Handles NVIDIA Nemotron reasoning models (reasoning_content in response).
"""

import logging
import httpx
from app.core.interfaces import LLMProvider

logger = logging.getLogger(__name__)

# Ordered fallback chain for OpenRouter when primary model fails
# (verified live against https://openrouter.ai/api/v1/models — 2026-09-15)
# NOTE: dead/unavailable models (minimax-m3:free, minimax-m2.7:free, glm-5.2:free,
# gemma-4:free — 404/429 at verification time) were removed; all entries below
# returned HTTP 200 in a live probe. Order: answer quality first, then speed.
OPENROUTER_FALLBACK_MODELS = [
    "nvidia/nemotron-3-super-120b-a12b:free",
    "nvidia/nemotron-3.5-lightning:free",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
    "inclusionai/ling-3.0-flash-vl:free",
    "inclusionai/ling-3.0-flash-fin:free",
    "nex-agi/nex-n2.5-pro:free",
    "dots-studio/dots-3-note-preview:free",
    "poolside/laguna-s-2.1:free",
]


class APILLMGenerator(LLMProvider):
    """Generates text via remote REST API using secured API key.

    Supports reasoning models (NVIDIA Nemotron) that return reasoning_content
    in addition to the standard content field.
    """

    def __init__(
        self,
        api_key: str,
        api_base_url: str = "https://openrouter.ai/api/v1",
        model: str = "nvidia/nemotron-3-super-120b-a12b:free",
        timeout: float = 90.0,
        temperature: float = 0.1,
    ):
        self.api_key = api_key
        self.base_url = api_base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.temperature = temperature

        # Auto-adjust endpoint if key is OpenRouter (sk-or-v1-*)
        if self.api_key.startswith("sk-or-v1-"):
            self.base_url = "https://openrouter.ai/api/v1"
            if not self.model:
                self.model = "nvidia/nemotron-3-super-120b-a12b:free"

        # Auto-adjust endpoint and model if key is Groq (gsk_*)
        elif self.api_key.startswith("gsk_"):
            self.base_url = "https://api.groq.com/openai/v1"
            if "gemini" in self.model.lower() or "google/" in self.model or "nvidia/" in self.model or not self.model:
                self.model = "llama-3.3-70b-versatile"

    def _extract_content(self, data: dict) -> str:
        """Extract the final answer from LLM response.

        Handles both standard content and reasoning models that return
        reasoning_content (NVIDIA Nemotron, DeepSeek-R1, etc.).
        The reasoning_content is the internal chain-of-thought; we only
        return the final answer (content field).
        """
        choices = data.get("choices", [])
        if not choices:
            return str(data)

        message = choices[0].get("message", {})

        # Standard content field (always the final answer)
        content = message.get("content", "")
        if content and content.strip():
            return content.strip()

        # Some reasoning models return only reasoning_content when content is empty
        # In that case fall back to reasoning_content as the answer
        reasoning = message.get("reasoning_content", "")
        if reasoning and reasoning.strip():
            logger.debug("No content field found; using reasoning_content as answer.")
            return reasoning.strip()

        return str(data)

    # --- Answer-health gate -----------------------------------------------
    # Free-tier models intermittently return degraded output: leaked English
    # chain-of-thought, endless repetition loops, or empty strings. Such output
    # must never reach the user — we detect it and fall back to another model.

    _COT_STARTERS = (
        "we need", "let me", "i'll", "i will", "first,", "okay",
        "alright", "hmm", "the user", "my task", "looking at",
        "as per the rules", "according to the context,",
        "here's a thinking process", "thinking process",
    )

    @classmethod
    def _is_healthy_answer(cls, text: str | None) -> bool:
        """Return False for empty, non-Arabic, CoT-leaking, or degenerate answers."""
        if not text:
            return False
        stripped = text.strip()
        if len(stripped) < 40 or len(stripped) > 12000:
            return False
        head = stripped[:300]
        # The assistant must always answer in Arabic — reject pure-English heads
        if not any("\u0600" <= c <= "\u06FF" for c in head):
            return False
        # Reject CJK (Chinese/Japanese/Korean) script leaks — some free-tier
        # models (e.g. ling-flash) intermittently answer bilingually, which the
        # Arabic-only system prompt forbids.
        if any("\u4e00" <= c <= "\u9fff" for c in stripped):
            return False
        words = stripped.split()
        # Reject leaked English chain-of-thought: any run of ≥ 10 consecutive
        # pure-Latin words anywhere in the answer (reasoning models like
        # Nemotron sometimes spill their internal monologue after a valid
        # Arabic opening). Short acronyms/terms (COST PLUS, UNIT RATE) never
        # reach this threshold.
        latin_run = 0
        for w in words:
            if w.isascii() and w.isalpha():
                latin_run += 1
                if latin_run >= 10:
                    return False
            else:
                latin_run = 0
        # Reject leaked chain-of-thought openings (English meta-commentary)
        low_head = head.lstrip("*# \n").lower()
        if low_head.startswith(cls._COT_STARTERS):
            return False
        # Reject pathological repetition (same 6-gram ≥ 5 times)
        if len(words) >= 60:
            from collections import Counter
            grams = Counter(tuple(words[i:i + 6]) for i in range(len(words) - 6))
            if grams and max(grams.values()) >= 5:
                return False
        return True

    async def generate(self, prompt: str, system_prompt: str = "") -> str:
        """Generate text using API endpoint with fallback retries."""
        if not self.api_key:
            return "Error: API Key is missing in backend/.env file."

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        # Add OpenRouter headers
        if "openrouter" in self.base_url or self.api_key.startswith("sk-or-v1-"):
            headers["HTTP-Referer"] = "http://localhost:5173"
            headers["X-Title"] = "Arabic Document Assistant"

        openai_url = (
            f"{self.base_url}/chat/completions"
            if not self.base_url.endswith("/chat/completions")
            else self.base_url
        )

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": 3000,
            "reasoning": {"enabled": True},
        }

        transport = httpx.AsyncHTTPTransport(retries=2)
        async with httpx.AsyncClient(timeout=self.timeout, transport=transport) as client:
            try:
                logger.info(f"Calling LLM API model: {self.model} ...")
                response = await client.post(openai_url, json=payload, headers=headers)

                if response.status_code == 200:
                    data = response.json()
                    result = self._extract_content(data)
                    # Health gate: free-tier models intermittently return leaked
                    # reasoning or repetition garbage — treat as failure and fall back.
                    if self._is_healthy_answer(result):
                        return result
                    logger.warning("Primary model returned unhealthy output; trying fallback models...")

                # Fallback check for Google Gemini API key format (AQ...)
                if self.api_key.startswith("AQ") or "googleapis.com" in self.base_url:
                    gemini_model = self.model.replace("models/", "")
                    gemini_url = f"https://generativelanguage.googleapis.com/v1beta/models/{gemini_model}:generateContent?key={self.api_key}"
                    gemini_payload = {
                        "contents": [{"parts": [{"text": f"{system_prompt}\n\n{prompt}"}]}]
                    }
                    resp_g = await client.post(gemini_url, json=gemini_payload)
                    if resp_g.status_code == 200:
                        data_g = resp_g.json()
                        candidates = data_g.get("candidates", [])
                        if candidates and candidates[0].get("content", {}).get("parts"):
                            return candidates[0]["content"]["parts"][0]["text"].strip()
                    elif resp_g.status_code == 429:
                        return "⚠️ API Error (HTTP 429): Google Gemini API Quota Exceeded."

                # Handle 404 (model not found), 429 (rate limit), 5xx (server errors),
                # and unhealthy output from the primary model.
                if response.status_code == 200 or response.status_code in (404, 429) or response.status_code >= 500:
                    logger.warning(
                        f"Primary model '{self.model}' returned HTTP {response.status_code}. "
                        f"Trying fallback models..."
                    )
                    if "openrouter" in self.base_url:
                        for fb_model in OPENROUTER_FALLBACK_MODELS:
                            if fb_model == self.model:
                                continue
                            logger.info(f"  → Trying fallback: {fb_model}")
                            payload["model"] = fb_model
                            try:
                                resp_fb = await client.post(openai_url, json=payload, headers=headers)
                                if resp_fb.status_code == 200:
                                    data_fb = resp_fb.json()
                                    result = self._extract_content(data_fb)
                                    if self._is_healthy_answer(result):
                                        logger.info(f"  ✓ Fallback succeeded: {fb_model}")
                                        return result
                                    logger.warning(f"  ✗ Fallback {fb_model} returned unhealthy output")
                                    continue
                            except Exception as fb_err:
                                logger.warning(f"  ✗ Fallback {fb_model} failed: {fb_err}")
                                continue

                    return (
                        f"⚠️ API Error (HTTP {response.status_code}): "
                        f"Primary model unavailable and all fallbacks exhausted."
                        if response.status_code != 200 else
                        "⚠️ API Error: all models returned degraded output. يرجى المحاولة مرة أخرى بعد قليل."
                    )

                logger.error(f"LLM API Error {response.status_code}: {response.text[:300]}")
                return f"⚠️ API Error (HTTP {response.status_code}): {response.text[:250]}"

            except httpx.TimeoutException:
                logger.warning(f"API request timed out for model {self.model}. Trying fast fallback...")
                if "openrouter" in self.base_url:
                    # Use a smaller/faster fallback on timeout (verified live 2026-09-15)
                    fast_fallback = "inclusionai/ling-3.0-flash-vl:free"
                    if fast_fallback != self.model:
                        payload["model"] = fast_fallback
                        try:
                            resp_fb = await client.post(openai_url, json=payload, headers=headers)
                            if resp_fb.status_code == 200:
                                data_fb = resp_fb.json()
                                return self._extract_content(data_fb)
                        except Exception:
                            pass
                return "⚠️ API Request Timed Out. يرجى المحاولة مرة أخرى."

            except Exception as e:
                logger.error(f"API Generation Error: {e}")
                return f"⚠️ API Connection Error: {str(e)}"

    async def generate_stream(self, prompt: str, system_prompt: str = ""):
        """Stream text generation token-by-token using httpx streaming.

        Yields:
            str: Each text chunk as it arrives from the API.

        Usage::
            async for chunk in llm.generate_stream(prompt, system_prompt):
                yield_to_client(chunk)
        """
        if not self.api_key:
            yield "Error: API Key is missing."
            return

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        if "openrouter" in self.base_url or self.api_key.startswith("sk-or-v1-"):
            headers["HTTP-Referer"] = "http://localhost:5173"
            headers["X-Title"] = "Arabic Document Assistant"

        openai_url = (
            f"{self.base_url}/chat/completions"
            if not self.base_url.endswith("/chat/completions")
            else self.base_url
        )

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        # Build ordered list of models to try: primary model first, then fallbacks
        models_to_try = [self.model]
        if "openrouter" in self.base_url or self.api_key.startswith("sk-or-v1-"):
            for fb in OPENROUTER_FALLBACK_MODELS:
                if fb not in models_to_try:
                    models_to_try.append(fb)

        last_error = ""
        for model_name in models_to_try:
            payload = {
                "model": model_name,
                "messages": messages,
                "temperature": self.temperature,
                "max_tokens": 3000,
                "stream": True,
            }

            try:
                async with httpx.AsyncClient(timeout=self.timeout) as client:
                    async with client.stream("POST", openai_url, json=payload, headers=headers) as response:
                        if response.status_code != 200:
                            error_bytes = await response.aread()
                            last_error = f"HTTP {response.status_code}: {error_bytes[:150].decode('utf-8', errors='ignore')}"
                            logger.warning(
                                f"Streaming model '{model_name}' returned {response.status_code}. "
                                f"Switching to next fallback model..."
                            )
                            continue

                        yielded_any = False
                        async for line in response.aiter_lines():
                            if not line or not line.startswith("data: "):
                                continue
                            data_str = line[6:].strip()
                            if data_str == "[DONE]":
                                break
                            try:
                                import json
                                data = json.loads(data_str)
                                delta = data.get("choices", [{}])[0].get("delta", {})
                                content = delta.get("content", "")
                                if content:
                                    yield content
                                    yielded_any = True
                            except (json.JSONDecodeError, IndexError, KeyError):
                                continue

                        if yielded_any:
                            return

            except (httpx.TimeoutException, httpx.RequestError) as e:
                logger.warning(f"Streaming error for model '{model_name}': {e}. Switching to next fallback model...")
                continue
            except Exception as e:
                logger.error(f"Streaming API error for model '{model_name}': {e}")
                continue

        # If all models exhausted
        logger.error(f"All streaming models exhausted. Last error: {last_error}")
        yield "عفواً، جميع نماذج الذكاء الاصطناعي المجانية تواجه ضغطاً مؤقتاً في الوقت الحالي. يرجى المحاولة بعد قليل."

    async def is_available(self) -> bool:
        """Check if API Key is configured."""
        return bool(self.api_key)
