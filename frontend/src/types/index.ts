/* API types mirroring backend schemas */

export type ConfidenceLevel = 'high' | 'medium' | 'low';

export type DocumentState =
  | 'uploading'
  | 'parsing'
  | 'chunking'
  | 'embedding'
  | 'indexing'
  | 'indexed'
  | 'error'
  | 'deleting';

export interface DocumentMetadata {
  document_id: string;
  filename: string;
  original_filename: string;
  file_size_bytes: number;
  page_count: number;
  chunk_count: number;
  state: DocumentState;
  upload_time: string;
  index_time: string;
  extraction_quality: number;
  extraction_warning: string;
  workspace_id: string;
  file_path: string;
}

export interface Citation {
  document_name: string;
  page_number: number;
  section_heading: string;
  chunk_id: string;
  quoted_snippet: string;
}

export interface RetrievalDebug {
  dense_results_count: number;
  sparse_results_count: number;
  fused_results_count: number;
  reranked_results_count: number;
  top_rerank_score: number;
  retrieval_time_ms: number;
  generation_time_ms: number;
}

export interface UsedChunk {
  chunk_id: string;
  document_name: string;
  page_number: number;
  section_heading: string;
  relevance_score: number;
  text_preview: string;
}

export interface QueryResponse {
  answer: string;
  citations: Citation[];
  confidence: ConfidenceLevel;
  insufficient_information: boolean;
  used_chunks: UsedChunk[];
  warning: string | null;
  retrieval_debug: RetrievalDebug | null;
  query_rewrite: string | null;
}

export interface HealthStatus {
  status: 'healthy' | 'degraded';
  ollama: {
    reachable: boolean;
    url: string;
    models: string[];
    generation_model: string;
    generation_model_available: boolean;
    embedding_model: string;
    embedding_model_available: boolean;
  };
  vector_store: Record<string, unknown>;
  bm25: Record<string, unknown>;
  documents: { total_count: number };
  voice: { stt_enabled: boolean; tts_enabled: boolean };
  settings: { low_resource_mode: boolean; reranker_enabled: boolean };
}

export interface AppSettings {
  generation_model: string;
  embedding_model: string;
  enable_reranker: boolean;
  reranker_model: string;
  enable_voice_input: boolean;
  enable_voice_output: boolean;
  low_resource_mode: boolean;
  api_key_configured: boolean;
  answer_detail?: 'concise' | 'standard' | 'detailed';
  show_confidence?: boolean;
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant' | 'system';
  content: string;
  timestamp: string;
  response?: QueryResponse;
}
