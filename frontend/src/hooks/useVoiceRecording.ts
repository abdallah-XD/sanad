/**
 * Voice recording hook using Web Speech API (primary) with Whisper fallback.
 *
 * Strategy:
 * 1. If browser supports SpeechRecognition (Chrome/Edge) → use it directly.
 *    - Instant results, no server round-trip, native Arabic support.
 *    - Language: ar-EG (Egyptian Arabic) which also understands MSA.
 * 2. Fallback: record audio and send to Whisper backend (Firefox / other browsers).
 */

import { useState, useRef, useCallback, useEffect } from 'react';
import { transcribeAudio } from '../services/api';

export type VoiceState = 'idle' | 'recording' | 'transcribing' | 'error';

interface UseVoiceRecordingOptions {
  /** Called immediately when transcript is ready */
  onTranscript: (text: string) => void;
}

// Check for Web Speech API support
const SpeechRecognitionAPI =
  (window as any).SpeechRecognition ||
  (window as any).webkitSpeechRecognition ||
  null;

export function useVoiceRecording({ onTranscript }: UseVoiceRecordingOptions) {
  const [voiceState, setVoiceState] = useState<VoiceState>('idle');
  const [errorMsg, setErrorMsg] = useState('');

  // Keep callback ref fresh to avoid stale closures
  const onTranscriptRef = useRef(onTranscript);
  onTranscriptRef.current = onTranscript;

  // ── Web Speech API path ─────────────────────────────────────────────────────
  const recognitionRef = useRef<any>(null);

  const startWebSpeech = useCallback(() => {
    setErrorMsg('');

    const recognition = new SpeechRecognitionAPI();
    recognitionRef.current = recognition;

    // Egyptian Arabic — understands Egyptian dialect AND Modern Standard Arabic
    recognition.lang = 'ar-EG';
    recognition.continuous = false;       // Single utterance
    recognition.interimResults = false;   // Final results only
    recognition.maxAlternatives = 1;

    recognition.onstart = () => {
      setVoiceState('recording');
    };

    recognition.onresult = (event: any) => {
      const transcript = event.results[0][0].transcript?.trim();
      if (transcript) {
        onTranscriptRef.current(transcript);
      }
      setVoiceState('idle');
    };

    recognition.onerror = (event: any) => {
      console.error('Speech recognition error:', event.error);
      const messages: Record<string, string> = {
        'not-allowed': 'يجب السماح بالوصول للميكروفون في المتصفح',
        'no-speech': 'لم يتم اكتشاف أي كلام، حاول مرة أخرى',
        'audio-capture': 'لم يتم العثور على ميكروفون',
        'network': 'خطأ في الشبكة — تأكد من الاتصال بالإنترنت',
        'service-not-allowed': 'خدمة التعرف على الكلام غير متاحة',
        'aborted': '',  // User cancelled — silently ignore
      };
      const msg = messages[event.error] ?? `خطأ في التعرف على الكلام: ${event.error}`;
      if (msg) {
        setErrorMsg(msg);
        setVoiceState('error');
      } else {
        setVoiceState('idle');
      }
    };

    recognition.onend = () => {
      // If still in recording state after end, silently go idle
      setVoiceState((prev) => (prev === 'recording' ? 'idle' : prev));
    };

    try {
      recognition.start();
    } catch (e) {
      setErrorMsg('تعذر بدء التسجيل');
      setVoiceState('error');
    }
  }, []);

  const stopWebSpeech = useCallback(() => {
    recognitionRef.current?.stop();
    recognitionRef.current = null;
  }, []);

  // ── Whisper fallback path (Firefox / non-Chromium) ─────────────────────────
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);

  const startWhisper = useCallback(async () => {
    setErrorMsg('');

    if (!navigator.mediaDevices?.getUserMedia) {
      setErrorMsg('المتصفح لا يدعم التسجيل الصوتي');
      setVoiceState('error');
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });

      const mimeType =
        MediaRecorder.isTypeSupported('audio/webm;codecs=opus') ? 'audio/webm;codecs=opus' :
        MediaRecorder.isTypeSupported('audio/webm') ? 'audio/webm' :
        MediaRecorder.isTypeSupported('audio/ogg;codecs=opus') ? 'audio/ogg;codecs=opus' :
        '';

      const recorder = new MediaRecorder(stream, mimeType ? { mimeType } : {});
      mediaRecorderRef.current = recorder;
      chunksRef.current = [];

      recorder.ondataavailable = (e) => {
        if (e.data.size > 0) chunksRef.current.push(e.data);
      };

      recorder.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop());

        if (chunksRef.current.length === 0) {
          setVoiceState('idle');
          return;
        }

        const type = mimeType || 'audio/webm';
        const blob = new Blob(chunksRef.current, { type });
        const ext = type.includes('ogg') ? 'ogg' : 'webm';

        setVoiceState('transcribing');
        try {
          const result = await transcribeAudio(blob, ext);
          const text = result.transcript?.trim();
          if (text) onTranscriptRef.current(text);
        } catch (err) {
          console.error('Whisper transcription failed:', err);
          setErrorMsg('فشل التعرف على الكلام. حاول مرة أخرى.');
          setVoiceState('error');
          return;
        }
        setVoiceState('idle');
      };

      recorder.start();
      setVoiceState('recording');
    } catch (err: any) {
      const msg =
        err?.name === 'NotAllowedError' ? 'يجب السماح بالوصول للميكروفون' :
        err?.name === 'NotFoundError' ? 'لم يتم العثور على ميكروفون' :
        'فشل بدء التسجيل';
      setErrorMsg(msg);
      setVoiceState('error');
    }
  }, []);

  const stopWhisper = useCallback(() => {
    if (mediaRecorderRef.current?.state === 'recording') {
      mediaRecorderRef.current.stop();
    }
  }, []);

  // ── Public API ──────────────────────────────────────────────────────────────
  const useWebSpeech = Boolean(SpeechRecognitionAPI);

  const startRecording = useCallback(() => {
    if (useWebSpeech) startWebSpeech();
    else startWhisper();
  }, [useWebSpeech, startWebSpeech, startWhisper]);

  const stopRecording = useCallback(() => {
    if (useWebSpeech) stopWebSpeech();
    else stopWhisper();
  }, [useWebSpeech, stopWebSpeech, stopWhisper]);

  // Cleanup on unmount
  useEffect(() => {
    return () => {
      recognitionRef.current?.abort();
      if (mediaRecorderRef.current?.state === 'recording') {
        mediaRecorderRef.current.stop();
      }
    };
  }, []);

  return {
    voiceState,
    errorMsg,
    startRecording,
    stopRecording,
    isWebSpeech: useWebSpeech, // expose so UI can show "powered by browser" hint
  };
}
