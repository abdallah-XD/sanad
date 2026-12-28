"""
Speech API endpoints for STT and TTS.
"""

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor

from fastapi import APIRouter, Depends, HTTPException, Request, UploadFile, File
from fastapi.responses import Response

from app.core.exceptions import VoiceFeatureDisabledError
from app.config.settings import get_settings
from app.core.upload_limits import read_upload_with_limit
from app.core.rate_limit import rate_limit

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/speech", tags=["speech"], dependencies=[Depends(rate_limit(10, 60))])

# Dedicated thread pool for blocking TTS/STT operations
_thread_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="speech")


@router.post("/transcribe")
async def transcribe_audio(request: Request, file: UploadFile = File(...)):
    """Transcribe audio to text using local Whisper model."""
    container = request.app.state.container
    stt = container.get_stt_provider()

    if stt is None:
        raise HTTPException(status_code=400, detail="Voice input is disabled. Enable it in settings.")

    try:
        audio_bytes = await read_upload_with_limit(file, get_settings().max_audio_bytes)
        if not audio_bytes:
            raise HTTPException(status_code=400, detail="Empty audio file")

        # Run blocking whisper transcription in thread pool
        loop = asyncio.get_event_loop()
        transcript = await loop.run_in_executor(
            _thread_pool,
            lambda: stt.transcribe(audio_bytes, language="ar"),  # Force Arabic detection
        )
        return {"transcript": transcript}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Transcription failed: {e}")
        raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")


@router.post("/synthesize")
async def synthesize_speech(request: Request, body: dict):
    """Convert text to speech using Edge TTS (Arabic neural voice)."""
    container = request.app.state.container
    tts = container.get_tts_provider()

    if tts is None:
        raise HTTPException(status_code=400, detail="Voice output is disabled. Enable it in settings.")

    text = body.get("text", "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="No text provided")

    try:
        # Run synthesis in thread pool (EdgeTTS creates its own event loop inside)
        loop = asyncio.get_event_loop()
        audio_bytes = await loop.run_in_executor(_thread_pool, tts.synthesize, text)

        if not audio_bytes:
            raise RuntimeError("TTS returned empty audio")

        # EdgeTTS produces MP3, pyttsx3 produces WAV — detect by checking magic bytes
        if audio_bytes[:3] == b'ID3' or audio_bytes[:2] == b'\xff\xfb' or audio_bytes[:2] == b'\xff\xf3':
            media_type = "audio/mpeg"
            filename = "speech.mp3"
        else:
            media_type = "audio/wav"
            filename = "speech.wav"

        return Response(
            content=audio_bytes,
            media_type=media_type,
            headers={"Content-Disposition": f"attachment; filename={filename}"},
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"TTS synthesis failed: {e}")
        raise HTTPException(status_code=500, detail=f"Speech synthesis failed: {str(e)}")
