/**
 * API client for the RAG Document Assistant backend.
 * Thin wrapper around fetch with error handling.
 */

import type { ConversationTurn } from '../stores/chat-store';



const API_BASE = import.meta.env.VITE_API_BASE || "http://localhost:8000";
const TOKEN_KEY = "rag_app_access_token";

export function getAccessToken(): string {
  return sessionStorage.getItem(TOKEN_KEY) || "";
  return (
    localStorage.getItem(TOKEN_KEY) ||
    sessionStorage.getItem(TOKEN_KEY) ||
    import.meta.env.VITE_APP_ACCESS_TOKEN ||
    ""
  );
}

export function setAccessToken(token: string): void {
  sessionStorage.setItem(TOKEN_KEY, token.trim());
  const clean = token.trim();
  localStorage.setItem(TOKEN_KEY, clean);
  sessionStorage.setItem(TOKEN_KEY, clean);
}

export function clearAccessToken(): void {
  localStorage.removeItem(TOKEN_KEY);
  sessionStorage.removeItem(TOKEN_KEY);
}

export function authHeaders(): Record<string, string> {
  const token = getAccessToken();
  return token ? { Authorization: `Bearer ${token}` } : {};
}

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const url = `${API_BASE}${path}`;
  const headers = new Headers(options?.headers);
  if (!(options?.body instanceof FormData) && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  const token = getAccessToken();
  if (token) headers.set("Authorization", `Bearer ${token}`);
  const res = await fetch(url, { ...options, headers });
  if (!res.ok) {
    const errBody = await res.json().catch(() => ({ detail: res.statusText }));
    if (res.status === 401) clearAccessToken();
    throw new Error(errBody.detail || `Request failed: ${res.status}`);
  }
  return res.json();
}

/* --- Documents --- */

import type { DocumentMetadata, QueryResponse, HealthStatus, AppSettings } from '../types';

export async function uploadDocument(file: File): Promise<{ document_id: string; filename: string; state: string; message: string }> {
  const form = new FormData();
  form.append('file', file);
  return request('/api/documents/upload', { method: 'POST', body: form });
}

export async function listDocuments(): Promise<{ documents: DocumentMetadata[]; total_count: number }> {
  return request('/api/documents');
}

export async function getDocument(id: string): Promise<{ document: DocumentMetadata }> {
  return request(`/api/documents/${id}`);
}

export async function deleteDocument(id: string): Promise<{ message: string }> {
  return request(`/api/documents/${id}`, { method: 'DELETE' });
}

export async function reindexDocument(id: string): Promise<{ message: string }> {
  return request(`/api/documents/${id}/reindex`, { method: 'POST' });
}

/* --- Query --- */

export async function submitQuery(
  question: string,
  includeDebug = false,
  conversationHistory: ConversationTurn[] = [],
): Promise<QueryResponse> {
  return request('/api/query', {
    method: 'POST',
    body: JSON.stringify({
      question,
      include_debug: includeDebug,
      conversation_history: conversationHistory,
    }),
  });
}

/**
 * Submit a query with SSE streaming.
 * Calls `onToken` for each streamed word/chunk,
 * `onDone` with the full QueryResponse metadata when stream ends,
 * and `onError` on failure.
 */
export async function submitQueryStream(
  question: string,
  conversationHistory: ConversationTurn[],
  onToken: (chunk: string) => void,
  onDone: (response: QueryResponse) => void,
  onError: (err: Error) => void,
): Promise<void> {
  const url = `${API_BASE}/api/query/stream`;
  try {
    const res = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...authHeaders() },
      body: JSON.stringify({
        question,
        conversation_history: conversationHistory,
        include_debug: false,
      }),
    });

    if (!res.ok) {
      const errBody = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(errBody.detail || `Request failed: ${res.status}`);
    }

    const reader = res.body?.getReader();
    if (!reader) throw new Error('No response body');

    const decoder = new TextDecoder();
    let buffer = '';

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      // SSE lines are separated by \n\n
      const parts = buffer.split('\n\n');
      buffer = parts.pop() ?? '';  // keep incomplete last part

      for (const part of parts) {
        const line = part.replace(/^data: /, '').trim();
        if (!line || line === '[DONE]') continue;
        try {
          const event = JSON.parse(line);
          if (event.type === 'token') {
            onToken(event.content);
          } else if (event.type === 'done') {
            onDone(event.response as QueryResponse);
          } else if (event.type === 'error') {
            onError(new Error(event.message));
          }
        } catch {
          // Ignore malformed SSE lines
        }
      }
    }
  } catch (err) {
    onError(err instanceof Error ? err : new Error(String(err)));
  }
}

/* --- Speech --- */

export async function transcribeAudio(audioBlob: Blob, ext = 'webm'): Promise<{ transcript: string }> {
  const form = new FormData();
  form.append('file', audioBlob, `recording.${ext}`);
  return request('/api/speech/transcribe', { method: 'POST', body: form });
}

export async function synthesizeSpeech(text: string): Promise<Blob> {
  const url = `${API_BASE}/api/speech/synthesize`;
  const res = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...authHeaders() },
    body: JSON.stringify({ text }),
  });
  if (!res.ok) throw new Error('Speech synthesis failed');
  // EdgeTTS returns MP3, detect content-type from response
  const contentType = res.headers.get('content-type') || 'audio/mpeg';
  const arrayBuffer = await res.arrayBuffer();
  return new Blob([arrayBuffer], { type: contentType });
}

/* --- Health --- */

export async function getHealth(): Promise<HealthStatus> {
  return request('/api/health');
}

/* --- Settings --- */

export async function getSettings(): Promise<AppSettings> {
  return request('/api/settings');
}

/** Apply runtime settings changes (persisted on the backend across restarts). */
export async function updateSettings(update: Partial<AppSettings>): Promise<{ status: string; applied: string[] }> {
  return request('/api/settings', { method: 'PATCH', body: JSON.stringify(update) });
}
