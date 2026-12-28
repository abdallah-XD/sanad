/**
 * Zustand store for chat state management.
 */

import { create } from 'zustand';
import type { ChatMessage, QueryResponse } from '../types';

// Mirrors backend ConversationTurn schema
export interface ConversationTurn {
  role: 'user' | 'assistant';
  content: string;
}

interface ChatState {
  messages: ChatMessage[];
  isLoading: boolean;
  currentQuery: string;
  selectedMessageId: string | null;
  streamingMessageId: string | null;  // ID of the message currently being streamed

  setCurrentQuery: (query: string) => void;
  addUserMessage: (content: string) => string;
  addAssistantMessage: (content: string, response: QueryResponse) => void;
  addStreamingMessage: () => string;          // Creates a blank streaming placeholder, returns its id
  appendToStreaming: (chunk: string) => void;  // Appends a token to the streaming message
  finalizeStreaming: (response: QueryResponse) => void; // Replaces placeholder with final response
  setLoading: (loading: boolean) => void;
  selectMessage: (id: string | null) => void;
  clearChat: () => void;
  getRecentHistory: (maxTurns?: number) => ConversationTurn[];
}

let messageCounter = 0;
const makeId = () => `msg_${Date.now()}_${++messageCounter}`;

export const useChatStore = create<ChatState>((set, get) => ({
  messages: [],
  isLoading: false,
  currentQuery: '',
  selectedMessageId: null,
  streamingMessageId: null,

  setCurrentQuery: (query) => set({ currentQuery: query }),

  addUserMessage: (content) => {
    const id = makeId();
    set((state) => ({
      messages: [
        ...state.messages,
        {
          id,
          role: 'user',
          content,
          timestamp: new Date().toISOString(),
        },
      ],
      currentQuery: '',
    }));
    return id;
  },

  addAssistantMessage: (content, response) => {
    set((state) => ({
      messages: [
        ...state.messages,
        {
          id: makeId(),
          role: 'assistant',
          content,
          timestamp: new Date().toISOString(),
          response,
        },
      ],
    }));
  },

  // --- Streaming helpers ---

  addStreamingMessage: () => {
    const id = makeId();
    set((state) => ({
      messages: [
        ...state.messages,
        {
          id,
          role: 'assistant',
          content: '',
          timestamp: new Date().toISOString(),
          isStreaming: true,
        },
      ],
      streamingMessageId: id,
    }));
    return id;
  },

  appendToStreaming: (chunk) => {
    const { streamingMessageId } = get();
    if (!streamingMessageId) return;
    set((state) => ({
      messages: state.messages.map((m) =>
        m.id === streamingMessageId
          ? { ...m, content: m.content + chunk }
          : m
      ),
    }));
  },

  finalizeStreaming: (response) => {
    const { streamingMessageId } = get();
    if (!streamingMessageId) return;
    set((state) => ({
      messages: state.messages.map((m) =>
        m.id === streamingMessageId
          ? { ...m, content: response.answer, response, isStreaming: false }
          : m
      ),
      streamingMessageId: null,
    }));
  },

  // --- End streaming helpers ---

  setLoading: (loading) => set({ isLoading: loading }),

  selectMessage: (id) => set({ selectedMessageId: id }),

  clearChat: () => set({ messages: [], selectedMessageId: null, streamingMessageId: null }),

  /**
   * Returns the last `maxTurns` completed user/assistant message pairs
   * formatted as ConversationTurn[] for the backend.
   * Excludes the current in-progress streaming message.
   */
  getRecentHistory: (maxTurns = 2) => {
    const { messages } = get();
    // Only completed (non-streaming) user+assistant messages
    const completed = messages.filter(
      (m) => (m.role === 'user' || m.role === 'assistant') && !('isStreaming' in m && (m as any).isStreaming)
    );
    // Take the last maxTurns messages (default 2 = the previous question+answer
    // only — larger windows caused the model to re-answer older questions)
    const recent = completed.slice(-maxTurns);
    // Keep only turns that actually have content (never send empty bubbles)
    return recent
      .filter((m) => m.content.trim().length > 0)
      .map((m) => ({ role: m.role as 'user' | 'assistant', content: m.content }));
  },
}));
