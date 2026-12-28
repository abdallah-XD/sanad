import { useState, useRef, useEffect, useCallback } from 'react';
import { Send, Mic, Square, Loader, AlertCircle } from 'lucide-react';
import { useVoiceRecording } from '../../hooks/useVoiceRecording';

interface ChatInputProps {
  onSend: (message: string) => void;
  disabled?: boolean;
}

export function ChatInput({ onSend, disabled }: ChatInputProps) {
  const [text, setText] = useState('');
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  // Callback-based voice recording — no transcript state race condition
  const handleTranscript = useCallback((transcribed: string) => {
    setText((prev) => (prev ? `${prev} ${transcribed}` : transcribed));
    // Focus textarea so user sees the text
    setTimeout(() => textareaRef.current?.focus(), 50);
  }, []);

  const { voiceState, errorMsg, startRecording, stopRecording, isWebSpeech } = useVoiceRecording({
    onTranscript: handleTranscript,
  });

  // Auto-resize textarea
  useEffect(() => {
    const ta = textareaRef.current;
    if (ta) {
      ta.style.height = 'auto';
      ta.style.height = `${Math.min(ta.scrollHeight, 150)}px`;
    }
  }, [text]);

  const handleSend = useCallback(() => {
    const trimmed = text.trim();
    if (trimmed && !disabled) {
      onSend(trimmed);
      setText('');
      if (textareaRef.current) {
        textareaRef.current.style.height = 'auto';
      }
    }
  }, [text, disabled, onSend]);

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  const handleVoiceClick = () => {
    if (voiceState === 'recording') {
      stopRecording();
    } else if (voiceState === 'idle' || voiceState === 'error') {
      startRecording();
    }
  };

  const isRecording = voiceState === 'recording';
  const isTranscribing = voiceState === 'transcribing';
  const isVoiceBusy = isRecording || isTranscribing;

  return (
    <div className="chat-input-area">
      {/* Voice error message */}
      {voiceState === 'error' && errorMsg && (
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: '0.5rem',
            padding: '0.5rem 0.75rem',
            background: 'var(--color-error-bg)',
            border: '1px solid rgba(248,113,113,0.25)',
            borderRadius: 'var(--radius-md)',
            marginBottom: '0.5rem',
            fontSize: 'var(--font-size-xs)',
            color: 'var(--color-error)',
          }}
        >
          <AlertCircle size={13} />
          {errorMsg}
        </div>
      )}

      {/* Recording indicator */}
      {isRecording && (
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: '0.5rem',
            padding: '0.4rem 0.75rem',
            background: 'rgba(248,113,113,0.1)',
            border: '1px solid rgba(248,113,113,0.25)',
            borderRadius: 'var(--radius-md)',
            marginBottom: '0.5rem',
            fontSize: 'var(--font-size-xs)',
            color: 'var(--color-error)',
          }}
        >
          <span style={{
            width: 8, height: 8,
            borderRadius: '50%',
            background: 'var(--color-error)',
            animation: 'pulse 1s ease-in-out infinite',
          }} />
          جارٍ التسجيل... اضغط المربع للإيقاف
        </div>
      )}

      {/* Transcribing indicator */}
      {isTranscribing && (
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: '0.5rem',
            padding: '0.4rem 0.75rem',
            background: 'var(--color-accent-bg)',
            border: '1px solid var(--color-accent-border)',
            borderRadius: 'var(--radius-md)',
            marginBottom: '0.5rem',
            fontSize: 'var(--font-size-xs)',
            color: 'var(--color-accent)',
          }}
        >
          <Loader size={12} style={{ animation: 'spin 1s linear infinite' }} />
          جارٍ التعرف على الكلام...
        </div>
      )}

      <div className="chat-input-wrapper">
        <textarea
          ref={textareaRef}
          value={text}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder={
            isRecording ? 'تحدث الآن...' :
            isTranscribing ? 'جارٍ التحويل...' :
            'اسأل عن المستند، بالفصحى أو العامية'
          }
          dir="auto"
          rows={1}
          disabled={disabled || isTranscribing}
          style={{ fontFamily: 'var(--font-family)' }}
        />

        {/* Voice button */}
        <button
          className={`btn btn-ghost btn-icon voice-btn ${voiceState}`}
          onClick={handleVoiceClick}
          disabled={disabled || isTranscribing}
          title={
            isRecording ? 'إيقاف التسجيل' :
            isTranscribing ? 'جارٍ التفريغ...' :
            'إدخال صوتي باللغة العربية'
          }
          style={{
            color: isRecording ? 'var(--color-error)' :
                   voiceState === 'error' ? 'var(--color-error)' :
                   'inherit',
            background: isRecording ? 'rgba(248,113,113,0.1)' : undefined,
          }}
        >
          {isRecording ? (
            <Square size={16} />
          ) : isTranscribing ? (
            <Loader size={16} style={{ animation: 'spin 1s linear infinite' }} />
          ) : (
            <Mic size={16} />
          )}
        </button>

        {/* Send button */}
        <button
          className="btn btn-primary btn-icon"
          onClick={handleSend}
          disabled={disabled || !text.trim() || isVoiceBusy}
          title="إرسال (Enter)"
        >
          <Send size={16} />
        </button>
      </div>

      <p className="chat-input-hint">
        اضغط <kbd style={{
          padding: '1px 5px',
          background: 'var(--color-bg-elevated)',
          borderRadius: '4px',
          border: '1px solid var(--color-glass-border)',
          fontSize: '0.7rem',
        }}>Enter</kbd> للإرسال &nbsp;·&nbsp;
        <kbd style={{
          padding: '1px 5px',
          background: 'var(--color-bg-elevated)',
          borderRadius: '4px',
          border: '1px solid var(--color-glass-border)',
          fontSize: '0.7rem',
        }}>Shift+Enter</kbd> لسطر جديد &nbsp;·&nbsp;
        🎤 للإدخال الصوتي بالعربية {isWebSpeech ? '(ar-EG · فوري)' : '(Whisper · قد يستغرق ثوانٍ)'}
      </p>
    </div>
  );
}
