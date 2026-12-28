"""
Document-related Pydantic schemas for API request/response and internal data transfer.
"""

from datetime import datetime

from pydantic import BaseModel, Field

from app.schemas.common import DocumentState


class ChunkMetadata(BaseModel):
    """Rich metadata attached to every indexed chunk."""
    document_id: str
    document_name: str
    page_number: int
    page_range: str = Field(default="", description="e.g. '5-6' if chunk spans pages")
    section_heading: str = Field(default="")
    chunk_id: str
    parent_chunk_id: str = Field(default="")
    source_type: str = Field(default="pdf")
    ingestion_time: str = Field(default="")
    workspace_id: str = Field(default="default")
    chunk_index: int = Field(default=0, description="Order index within the document")
    text: str = Field(default="", description="The chunk text content")


class DocumentMetadata(BaseModel):
    """Persisted metadata for each uploaded document."""
    document_id: str
    filename: str
    original_filename: str
    file_size_bytes: int = 0
    page_count: int = 0
    chunk_count: int = 0
    state: DocumentState = DocumentState.UPLOADING
    upload_time: str = Field(default_factory=lambda: datetime.now().isoformat())
    index_time: str = Field(default="")
    extraction_quality: float = Field(default=1.0, description="0.0 to 1.0 quality score")
    extraction_warning: str = Field(default="")
    workspace_id: str = Field(default="default")
    file_path: str = Field(default="")


class DocumentUploadResponse(BaseModel):
    """Response after a successful document upload initiation."""
    document_id: str
    filename: str
    state: DocumentState
    message: str


class DocumentListResponse(BaseModel):
    """Response containing a list of all documents."""
    documents: list[DocumentMetadata]
    total_count: int


class DocumentDetailResponse(BaseModel):
    """Detailed information about a single document."""
    document: DocumentMetadata
    chunks_preview: list[ChunkMetadata] = Field(default_factory=list)
