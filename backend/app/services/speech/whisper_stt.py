"""
Speech-to-text provider using faster-whisper.

Local transcription using CTranslate2-optimized Whisper models.
Model is lazy-loaded on first use to avoid startup cost.
"""

import io
import logging
import re
import tempfile
from pathlib import Path

from app.core.interfaces import SpeechToTextProvider

logger = logging.getLogger(__name__)

# Common Whisper hallucinations on silence / noise (Arabic + English)
_HALLUCINATION_PATTERNS = [
    "شكرا للمشاهدة", "شكراً للمشاهدة", "شكرا على المشاهدة",
    "لا تنسى الاشتراك", "لا تنسوا الاشتراك", "اشترك في القناة",
    "ترجمة", "التعليقات", "المشاهدة",
    "thank you for watching", "thanks for watching", "subscribe",
    "you", "bye", "thank you", "thanks",
]


class WhisperSTT(SpeechToTextProvider):
    """Local speech-to-text using faster-whisper."""

    def __init__(
        self,
        model_size: str = "base",
        device: str = "cpu",
        compute_type: str = "int8",
    ):
        self._model_size = model_size
        self._device = device
        self._compute_type = compute_type
        self._model = None

    def _load_model(self):
        """Lazy-load the Whisper model on first transcription request."""
        if self._model is None:
            logger.info(
                f"Loading faster-whisper model: {self._model_size} "
                f"(device={self._device}, compute={self._compute_type})"
            )
            from faster_whisper import WhisperModel

            self._model = WhisperModel(
                self._model_size,
                device=self._device,
                compute_type=self._compute_type,
            )
            logger.info("Faster-whisper model loaded successfully")

    def transcribe(self, audio_bytes: bytes, language: str = "ar") -> str:
        """Transcribe audio bytes to text.

        Args:
            audio_bytes: Raw audio data (WAV, WebM or OGG format).
            language: Optional language hint (e.g., 'en', 'ar').

        Returns:
            Transcribed text string.
        """
        self._load_model()

        # Detect format from magic bytes to use the correct file extension
        if audio_bytes[:4] == b'OggS':
            suffix = ".ogg"
        elif audio_bytes[:4] == b'\x1aE\xdf\xa3':  # WebM/MKV magic
            suffix = ".webm"
        elif audio_bytes[:4] == b'RIFF':
            suffix = ".wav"
        else:
            # Default to webm for browser recordings
            suffix = ".webm"

        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name

        try:
            transcribe_kwargs: dict = {
                "beam_size": 5,
                "language": language or "ar",  # Always hint Arabic
                "condition_on_previous_text": False,  # Prevents hallucinations like "you"
                "initial_prompt": (
                    "السلام عليكم. هذا تسجيل صوتي لسؤال باللغة العربية "
                    "عن لائحة المشتريات الداخلية."
                ),
                "word_timestamps": False,
                # VAD filter: removes silence that causes hallucinations
                "vad_filter": True,
                "vad_parameters": {
                    "threshold": 0.5,
                    "min_silence_duration_ms": 500,
                    "speech_pad_ms": 200,
                },
                # Quality thresholds: skip low-confidence / noisy segments
                "no_speech_threshold": 0.6,
                "log_prob_threshold": -1.0,
                "compression_ratio_threshold": 2.4,
                "temperature": 0.0,  # Deterministic decoding for accuracy
            }

            logger.info(f"Starting Whisper transcription for {len(audio_bytes)} bytes...")
            segments, info = self._model.transcribe(tmp_path, **transcribe_kwargs)

            # Collect segment texts, filtering out low-quality / hallucinated segments
            text_parts = []
            for segment in segments:
                seg_text = segment.text.strip()
                if not seg_text:
                    continue
                # Skip segments with very low confidence
                if segment.avg_logprob < -1.5:
                    logger.debug(f"Skipping low-confidence segment: '{seg_text}' (logprob={segment.avg_logprob:.2f})")
                    continue
                # Skip segments with high no-speech probability
                if segment.no_speech_prob > 0.8:
                    logger.debug(f"Skipping no-speech segment: '{seg_text}' (no_speech={segment.no_speech_prob:.2f})")
                    continue
                text_parts.append(seg_text)

            full_text = " ".join(text_parts).strip()

            # Post-process: remove known hallucination phrases
            full_text = self._clean_hallucinations(full_text)

            logger.info(
                f"Transcribed {len(audio_bytes)} bytes → '{full_text[:100]}...' "
                f"(language={info.language}, prob={info.language_probability:.2f})"
            )

            return full_text

        finally:
            # Clean up temp file
            try:
                Path(tmp_path).unlink(missing_ok=True)
            except Exception:
                pass

    def _clean_hallucinations(self, text: str) -> str:
        """Remove known Whisper hallucination phrases from transcribed text.

        Whisper often produces phantom phrases on silence or noise.
        This filters them out while preserving legitimate content.
        """
        if not text:
            return ""

        cleaned = text.strip()

        # If the entire text is just a hallucination, return empty
        cleaned_lower = cleaned.lower().strip(".,!? ")
        for pattern in _HALLUCINATION_PATTERNS:
            if cleaned_lower == pattern.lower():
                logger.info(f"Filtered hallucination-only text: '{text}'")
                return ""

        # Remove hallucination phrases embedded in text
        for pattern in _HALLUCINATION_PATTERNS:
            # Case-insensitive removal of the phrase
            cleaned = re.sub(re.escape(pattern), "", cleaned, flags=re.IGNORECASE)

        # Clean up extra whitespace
        cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()

        return cleaned

    def is_available(self) -> bool:
        """Check if the STT model can be loaded."""
        try:
            self._load_model()
            return self._model is not None
        except Exception as e:
            logger.warning(f"Whisper STT not available: {e}")
            return False
