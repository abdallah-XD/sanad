"""
Shared enums and base types used across the application schemas.
"""

from enum import Enum


class ConfidenceLevel(str, Enum):
    """Answer confidence classification based on retrieval and validation quality."""
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class DocumentState(str, Enum):
    """Lifecycle state of a document in the system."""
    UPLOADING = "uploading"
    PARSING = "parsing"
    CHUNKING = "chunking"
    EMBEDDING = "embedding"
    INDEXING = "indexing"
    INDEXED = "indexed"
    ERROR = "error"
    DELETING = "deleting"


class IndexingStatus(str, Enum):
    """Overall indexing pipeline status."""
    IDLE = "idle"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
