"""
Text-to-speech provider using Microsoft Edge TTS (edge-tts).

Uses Microsoft's neural TTS engine via edge-tts package.
Provides high-quality Arabic speech with ar-SA-ZariyahNeural (female)
or ar-SA-HamedNeural (male) voices — no API key needed.

Output format: MP3 bytes (smaller than WAV, better quality).
"""

import asyncio
import io
import logging
import tempfile
from pathlib import Path

from app.core.interfaces import TextToSpeechProvider

logger = logging.getLogger(__name__)

# Available Arabic neural voices from Microsoft Edge TTS
ARABIC_VOICES = {
    "female": "ar-SA-ZariyahNeural",   # Saudi Arabic female — clear, professional
    "male":   "ar-SA-HamedNeural",     # Saudi Arabic male
    "female_eg": "ar-EG-SalmaNeural",  # Egyptian Arabic female (fallback)
    "male_eg":   "ar-EG-ShakirNeural", # Egyptian Arabic male (fallback)
}


class EdgeTTS(TextToSpeechProvider):
    """
    High-quality Arabic TTS using Microsoft Edge neural voices.

    Generates MP3 audio bytes. The API endpoint returns them as audio/mpeg.
    Fully async-native — no blocking event loop issues.
    """

    def __init__(
        self,
        voice: str = "ar-SA-ZariyahNeural",
        rate: str = "+0%",
        volume: str = "+0%",
        pitch: str = "+0Hz",
    ):
        self._voice = voice
        self._rate = rate
        self._volume = volume
        self._pitch = pitch

    def synthesize(self, text: str) -> bytes:
        """
        Convert text to MP3 audio bytes.

        Runs the async edge-tts call in a new event loop (called from thread pool).
        """
        try:
            # Run async synthesis in a fresh event loop (called from ThreadPoolExecutor)
            loop = asyncio.new_event_loop()
            try:
                return loop.run_until_complete(self._synthesize_async(text))
            finally:
                loop.close()
        except Exception as e:
            logger.error(f"Edge TTS synthesis failed: {e}")
            raise RuntimeError(f"TTS synthesis failed: {e}") from e

    async def _synthesize_async(self, text: str) -> bytes:
        """Async edge-tts synthesis — returns MP3 bytes."""
        import edge_tts

        communicate = edge_tts.Communicate(
            text=text,
            voice=self._voice,
            rate=self._rate,
            volume=self._volume,
            pitch=self._pitch,
        )

        audio_buf = io.BytesIO()
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio_buf.write(chunk["data"])

        audio_bytes = audio_buf.getvalue()
        if not audio_bytes:
            raise RuntimeError("edge-tts returned empty audio")

        logger.info(
            f"Edge TTS synthesized {len(text)} chars → {len(audio_bytes)} bytes MP3 "
            f"(voice={self._voice})"
        )
        return audio_bytes

    def is_available(self) -> bool:
        """Check if edge-tts package is importable."""
        try:
            import edge_tts  # noqa: F401
            return True
        except ImportError:
            return False
