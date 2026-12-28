"""
Query-related Pydantic schemas for the RAG pipeline request/response cycle.
"""

from pydantic import BaseModel, Field

from app.schemas.common import ConfidenceLevel


class ConversationTurn(BaseModel):
    """A single turn in the conversation history (user question + assistant answer)."""
    role: str = Field(..., description="'user' or 'assistant'")
    content: str = Field(..., description="Message content")


class Citation(BaseModel):
    """A single source citation linking an answer to a specific document location."""
    document_name: str
    page_number: int
    section_heading: str = ""
    chunk_id: str = ""
    quoted_snippet: str = Field(default="", description="Short excerpt from the source chunk")


class RetrievalDebug(BaseModel):
    """Optional debug information about the retrieval process."""
    dense_results_count: int = 0
    sparse_results_count: int = 0
    fused_results_count: int = 0
    reranked_results_count: int = 0
    top_rerank_score: float = 0.0
    retrieval_time_ms: float = 0.0
    generation_time_ms: float = 0.0
    # Extended fields — only populated when debug_rag=True
    top_chunk_scores: list[float] = Field(default_factory=list)
    extracted_article_filter: str | None = None
    avg_rerank_score: float = 0.0
    avg_ocr_confidence: float = 0.0
    confidence_exact_match: bool = False
    confidence_has_explicit_citations: bool = False
    confidence_citation_grounding_ratio: float = 0.0


class QueryRequest(BaseModel):
    """Incoming question request from the user."""
    question: str = Field(..., min_length=1, max_length=2000, description="The user's question")
    workspace_id: str = Field(default="default", description="Workspace scope for retrieval")
    include_debug: bool = Field(default=False, description="Include retrieval debug info")
    conversation_history: list[ConversationTurn] = Field(
        default_factory=list,
        description="Recent conversation turns for context (last 4 recommended). Optional.",
    )


class UsedChunk(BaseModel):
    """A chunk that was used as evidence for generating the answer."""
    chunk_id: str
    document_name: str
    page_number: int
    section_heading: str = ""
    relevance_score: float = 0.0
    text_preview: str = Field(default="", description="First ~200 chars of chunk text")


class QueryResponse(BaseModel):
    """Structured response from the RAG pipeline."""
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    confidence: ConfidenceLevel = ConfidenceLevel.LOW
    insufficient_information: bool = False
    used_chunks: list[UsedChunk] = Field(default_factory=list)
    warning: str | None = None
    retrieval_debug: RetrievalDebug | None = None
    query_rewrite: str | None = None
    debug_trace: dict | None = Field(
        default=None,
        description="Full audit trace — only populated when debug_rag=True in settings"
    )
