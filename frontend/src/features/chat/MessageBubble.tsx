import { AlertTriangle, BookOpen, Volume2, User } from 'lucide-react';
import type { ChatMessage } from '../../types';
import { synthesizeSpeech } from '../../services/api';
import toast from 'react-hot-toast';
import { useState } from 'react';

interface MessageBubbleProps {
  message: ChatMessage;
  isStreaming?: boolean;
  onSelectCitations: () => void;
  showConfidence?: boolean;
}

export function MessageBubble({ message, isStreaming = false, onSelectCitations, showConfidence = true }: MessageBubbleProps) {
  const [playing, setPlaying] = useState(false);
  const isUser = message.role === 'user';
  const response = message.response;

  const confidenceClass = response?.confidence
    ? `confidence-${response.confidence}`
    : '';

  const confidenceLabel: Record<string, string> = {
    high: 'عالي',
    medium: 'متوسط',
    low: 'منخفض',
  };

  const handlePlayAudio = async () => {
    if (playing) return;
    setPlaying(true);
    try {
      const blob = await synthesizeSpeech(message.content);
      const url = URL.createObjectURL(blob);
      const audio = new Audio(url);
      audio.onended = () => { setPlaying(false); URL.revokeObjectURL(url); };
      audio.play();
    } catch {
      toast.error('فشل تشغيل الصوت');
      setPlaying(false);
    }
  };

  /** Parse **bold** syntax — always returns elements, never raw strings,
   *  so React's reconciler doesn't mix text nodes with element nodes,
   *  which is the root cause of the insertBefore DOM error during streaming. */
  const formatBold = (text: string) => {
    const parts = text.split(/(\*\*.*?\*\*)/g);
    return parts.map((part, i) => {
      if (part.startsWith('**') && part.endsWith('**')) {
        return <strong key={i} style={{ color: 'var(--color-text-primary)', fontWeight: 700 }}>{part.slice(2, -2)}</strong>;
      }
      // Wrap plain text in <span> — avoids mixing raw strings with elements
      // which is a known trigger for the insertBefore DOM reconciliation error.
      return <span key={i}>{part}</span>;
    });
  };

  /** Clean and format text content */
  const renderFormattedText = (rawText: string) => {
    if (!rawText) return null;

    // 1. Clean out raw Excerpt / Source inline clutter from body
    let cleaned = rawText
      .replace(/\[Excerpt\s*\d+[^\]]*\]/gi, '')
      .replace(/\[Source:\s*[^\]]+\]/gi, '')
      .replace(/^Sources:\s*$/gim, '')
      .trim();

    // 2. Split by lines and process markdown syntax cleanly
    const lines = cleaned.split('\n');

    // Arabic legal section headers that should be styled specially
    const legalSections = [
      '[الرد المباشر]',
      '1. المواد المستند إليها',
      '2. النص المستند إليه',
      '3. الشرح والتحليل',
      '4. ما لم يرد في اللائحة',
      'الشرح والتوضيح',
      'السياق والغرض',
      'الاستنتاج من المواد',
    ];

    return (
      <div dir="auto" style={{ display: 'flex', flexDirection: 'column', gap: '0.4rem', unicodeBidi: 'plaintext' as const }}>
        {lines.map((line, idx) => {
          const trimmed = line.trim();
          // Stable key: index + first 20 chars of content.
          // Prevents React from confusing element types when the same line index
          // switches between element shapes during streaming (the insertBefore bug).
          const stableKey = `${idx}-${trimmed.slice(0, 20)}`;

          if (!trimmed) return <div key={stableKey} style={{ height: '0.3rem' }} />;

          // Headers (### or ####)
          if (trimmed.startsWith('#')) {
            const textHeader = trimmed.replace(/^#+\s*/, '');
            return (
              <div
                key={stableKey}
                style={{
                  fontSize: '1.0625rem',
                  fontWeight: 600,
                  color: 'var(--color-accent-light)',
                  marginTop: '0.5rem',
                  marginBottom: '0.25rem',
                }}
              >
                {formatBold(textHeader)}
              </div>
            );
          }

          // Check if line is a legal section header (bold with [brackets] or numbered)
          const isLegalHeader = legalSections.some(s => trimmed.includes(s)) ||
            /^\*\*\[.+\]:\*\*/.test(trimmed) ||
            /^\*\*\d+\..+\*\*$/.test(trimmed);

          // Bullet points (Arabic • or - or *)
          if (trimmed.startsWith('• ') || trimmed.startsWith('- ') || trimmed.startsWith('* ')) {
            const itemText = trimmed.startsWith('• ') ? trimmed.substring(2) : trimmed.substring(2);
            return (
              <div
                key={stableKey}
                style={{
                  display: 'flex',
                  alignItems: 'flex-start',
                  gap: '0.5rem',
                  paddingInlineStart: '0.5rem',
                  lineHeight: '1.85',
                }}
              >
                <span style={{ color: 'var(--color-accent)', lineHeight: '1.7', flexShrink: 0 }}>•</span>
                <div style={{ flex: 1 }}>{formatBold(itemText)}</div>
              </div>
            );
          }

          // Numbered list items (1. / 2. / ١. etc.)
          const numberedMatch = trimmed.match(/^([١٢٣٤٥٦٧٨٩٠\d]+[.)]\s+)(.*)/);
          if (numberedMatch) {
            const num = numberedMatch[1];
            const text = numberedMatch[2];
            return (
              <div
                key={stableKey}
                style={{
                  display: 'flex',
                  alignItems: 'flex-start',
                  gap: '0.5rem',
                  paddingInlineStart: '0.25rem',
                  lineHeight: '1.85',
                }}
              >
                <span style={{ color: 'var(--color-accent)', fontWeight: 600, flexShrink: 0, minWidth: '1.5rem' }}>{num}</span>
                <div style={{ flex: 1 }}>{formatBold(text)}</div>
              </div>
            );
          }

          // Legal section headers styled distinctly
          if (isLegalHeader) {
            return (
              <div
                key={stableKey}
                style={{
                  fontWeight: 700,
                  color: 'var(--color-accent-light)',
                  marginTop: '0.6rem',
                  marginBottom: '0.1rem',
                  paddingBottom: '0.25rem',
                  borderBottom: '1px solid var(--color-glass-border)',
                  lineHeight: '1.6',
                }}
              >
                {formatBold(trimmed)}
              </div>
            );
          }

          // Regular paragraph
          return (
            <div key={stableKey} style={{ lineHeight: '1.9' }}>
              {formatBold(trimmed)}
            </div>
          );
        })}
      </div>
    );
  };

  return (
    <div className={`message ${isUser ? 'message-user' : 'message-assistant'}`}>
      
      <div className={`message-avatar ${isUser ? 'message-avatar-user' : 'message-avatar-assistant'}`}>
        {isUser ? <User size={20} /> : <img src="/logo.svg" alt="" />}
      </div>

      <div className="message-content">
        {response?.insufficient_information && (
          <div className="insufficient-warning" style={{ marginBottom: '0.75rem' }}>
            <AlertTriangle size={14} />
            المعلومات غير كافية في المستندات المرفوعة
          </div>
        )}

        {isUser ? (
          <div dir="auto" style={{ whiteSpace: 'pre-wrap' }}>{message.content}</div>
        ) : (
          <>
            {renderFormattedText(message.content)}
            {isStreaming && (
              <span
                style={{
                  display: 'inline-block',
                  width: '2px',
                  height: '1.1em',
                  background: 'var(--color-accent)',
                  marginInlineStart: '2px',
                  verticalAlign: 'text-bottom',
                  animation: 'blink-cursor 0.8s step-end infinite',
                }}
              />
            )}
          </>
        )}

        {response?.citations && response.citations.length > 0 && (
          <div style={{ marginTop: '0.75rem', display: 'flex', flexWrap: 'wrap', gap: '0.375rem' }}>
            {response.citations.map((c, i) => (
              <button
                key={i}
                className="citation-chip"
                onClick={onSelectCitations}
                title={`${c.document_name}، صفحة ${c.page_number}`}
              >
                <BookOpen size={10} />
                <bdi>{c.document_name.slice(0, 25)}{c.document_name.length > 25 ? '…' : ''}</bdi>، ص.<bdi>{c.page_number}</bdi>
              </button>
            ))}
          </div>
        )}

        <div className="message-meta">
          {!isUser && response && !isStreaming && (
            <>
              {showConfidence && response.confidence && (
                <span className={`confidence-badge ${confidenceClass}`}>
                  مستوى الثقة: {confidenceLabel[response.confidence] ?? response.confidence}
                </span>
              )}
              {response.citations && response.citations.length > 0 && (
                <button
                  className="btn btn-ghost btn-sm"
                  onClick={onSelectCitations}
                  style={{ padding: '2px 6px', fontSize: 'var(--font-size-xs)' }}
                >
                  📖 <bdi>{response.citations.length}</bdi> مصدر
                </button>
              )}
              <button
                className="btn btn-ghost btn-sm"
                onClick={handlePlayAudio}
                style={{ padding: '2px 6px' }}
                title="قراءة بصوت عالٍ"
                disabled={playing}
              >
                <Volume2 size={12} />
              </button>
            </>
          )}
          <span dir="ltr" style={{ unicodeBidi: 'isolate' as const }}>{new Date(message.timestamp).toLocaleTimeString('ar-EG')}</span>
        </div>
      </div>
    </div>
  );
}
