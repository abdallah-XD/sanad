import { useRef, useEffect, useState } from 'react';
import toast from 'react-hot-toast';
import { useChatStore } from '../../stores/chat-store';
import { submitQueryStream, getSettings } from '../../services/api';
import { MessageBubble } from './MessageBubble';
import { ChatInput } from './ChatInput';
import { EmptyState } from './EmptyState';

export function ChatPanel() {
  const messages = useChatStore((s) => s.messages);
  const isLoading = useChatStore((s) => s.isLoading);
  const streamingMessageId = useChatStore((s) => s.streamingMessageId);
  const addUserMessage = useChatStore((s) => s.addUserMessage);
  const addStreamingMessage = useChatStore((s) => s.addStreamingMessage);
  const appendToStreaming = useChatStore((s) => s.appendToStreaming);
  const finalizeStreaming = useChatStore((s) => s.finalizeStreaming);
  const addAssistantMessage = useChatStore((s) => s.addAssistantMessage);
  const setLoading = useChatStore((s) => s.setLoading);
  const selectMessage = useChatStore((s) => s.selectMessage);
  const getRecentHistory = useChatStore((s) => s.getRecentHistory);

  const messagesEndRef = useRef<HTMLDivElement>(null);

  // Respect the user's "إظهار شارة مستوى الثقة" setting (fetched once on mount).
  const [showConfidence, setShowConfidence] = useState(true);

  useEffect(() => {
    getSettings()
      .then((s) => setShowConfidence(s.show_confidence ?? true))
      .catch(() => setShowConfidence(true));
  }, []);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  const handleSend = async (question: string) => {
    if (!question.trim() || isLoading) return;

    // Capture history BEFORE adding the new user message
    const history = getRecentHistory(4);

    addUserMessage(question);
    setLoading(true);

    // Create a streaming placeholder bubble immediately
    addStreamingMessage();

    try {
      await submitQueryStream(
        question,
        history,
        // onToken: append each streamed word to the bubble
        (chunk) => {
          appendToStreaming(chunk);
        },
        // onDone: replace placeholder with the final structured response
        (response) => {
          finalizeStreaming(response);
          setLoading(false);
        },
        // onError
        (err) => {
          const errorText = err.message || 'حدث خطأ أثناء معالجة سؤالك.';
          toast.error(errorText);
          finalizeStreaming({
            answer: `⚠️ خطأ: ${errorText}`,
            citations: [],
            confidence: 'low',
            insufficient_information: true,
            used_chunks: [],
            warning: err.message,
            retrieval_debug: null,
            query_rewrite: null,
          });
          setLoading(false);
        },
      );
    } catch (err: any) {
      const errorText = err.message || 'حدث خطأ غير متوقع.';
      toast.error(errorText);
      addAssistantMessage(`⚠️ خطأ: ${errorText}`, {
        answer: '',
        citations: [],
        confidence: 'low',
        insufficient_information: true,
        used_chunks: [],
        warning: err.message,
        retrieval_debug: null,
        query_rewrite: null,
      });
      setLoading(false);
    }
  };

  // Handle suggestion click — send immediately in the SAME conversation,
  // without pre-filling the input box with the question again.
  const handleSuggestion = (question: string) => {
    handleSend(question);
  };

  return (
    <div className="chat-panel">
      <div className="chat-messages">
        {messages.length === 0 ? (
          <EmptyState onSelectSuggestion={handleSuggestion} />
        ) : (
          messages.map((msg) => (
            <MessageBubble
              key={msg.id}
              message={msg}
              isStreaming={msg.id === streamingMessageId}
              onSelectCitations={() => selectMessage(msg.id)}
              showConfidence={showConfidence}
            />
          ))
        )}
        <div ref={messagesEndRef} />
      </div>
      <ChatInput onSend={handleSend} disabled={isLoading} />
    </div>
  );
}
