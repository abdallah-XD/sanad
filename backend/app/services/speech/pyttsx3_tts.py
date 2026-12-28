"""
Text-to-speech provider using pyttsx3.

Uses the platform's native TTS engine (Windows SAPI5) for lightweight,
zero-download text-to-speech. This is optional and can be disabled.
"""

import io
import logging
import tempfile
from pathlib import Path

from app.core.interfaces import TextToSpeechProvider

logger = logging.getLogger(__name__)


class Pyttsx3TTS(TextToSpeechProvider):
    """Local text-to-speech using pyttsx3 (Windows SAPI5)."""

    def __init__(self, rate: int = 175, volume: float = 0.9):
        self._rate = rate
        self._volume = volume
        self._engine = None

    def _init_engine(self):
        """Initialize the TTS engine."""
        if self._engine is None:
            try:
                import pyttsx3
                self._engine = pyttsx3.init()
                self._engine.setProperty("rate", self._rate)
                self._engine.setProperty("volume", self._volume)
                
                # Attempt to find an Arabic voice for correct Arabic pronunciation
                voices = self._engine.getProperty('voices')
                for voice in voices:
                    name = getattr(voice, 'name', '').lower()
                    langs = str(getattr(voice, 'languages', '')).lower()
                    if 'arabic' in name or 'ar' in langs:
                        self._engine.setProperty('voice', voice.id)
                        logger.info(f"Selected Arabic TTS voice: {voice.name}")
                        break
                        
                logger.info("pyttsx3 TTS engine initialized")
            except Exception as e:
                logger.warning(f"Could not initialize pyttsx3: {e}")

    def synthesize(self, text: str) -> bytes:
        """Convert text to WAV audio bytes.

        Args:
            text: The text to speak.

        Returns:
            WAV audio bytes.
        """
        self._init_engine()
        if self._engine is None:
            raise RuntimeError("TTS engine not available")

        # pyttsx3 can save to file
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            self._engine.save_to_file(text, tmp_path)
            self._engine.runAndWait()

            with open(tmp_path, "rb") as f:
                audio_bytes = f.read()

            logger.info(f"Synthesized {len(text)} chars → {len(audio_bytes)} bytes WAV")
            return audio_bytes

        finally:
            try:
                Path(tmp_path).unlink(missing_ok=True)
            except Exception:
                pass

    def is_available(self) -> bool:
        """Check if the TTS engine can be initialized."""
        try:
            self._init_engine()
            return self._engine is not None
        except Exception:
            return False
