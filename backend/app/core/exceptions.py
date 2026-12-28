"""
Custom exception classes for the RAG Document Assistant.

Provides structured, domain-specific errors that propagate meaningful
messages to the API layer for user-friendly error responses.
"""


class RAGBaseError(Exception):
    """Base exception for all RAG application errors."""

    def __init__(self, message: str, detail: str | None = None):
        self.message = message
        self.detail = detail
        super().__init__(self.message)


class DocumentNotFoundError(RAGBaseError):
    """Raised when a requested document does not exist."""

    def __init__(self, document_id: str):
        super().__init__(
            message=f"Document not found: {document_id}",
            detail=f"No document with ID '{document_id}' exists in the index.",
        )
        self.document_id = document_id


class ExtractionError(RAGBaseError):
    """Raised when PDF text extraction fails or produces unusable output."""

    def __init__(self, filename: str, reason: str):
        super().__init__(
            message=f"Failed to extract text from '{filename}'",
            detail=reason,
        )
        self.filename = filename


class ModelUnavailableError(RAGBaseError):
    """Raised when a required model is not reachable or not loaded."""

    def __init__(self, model_name: str, service: str = "Ollama"):
        super().__init__(
            message=f"Model '{model_name}' is unavailable on {service}",
            detail=f"Ensure {service} is running and the model '{model_name}' has been pulled.",
        )
        self.model_name = model_name
        self.service = service


class InsufficientContextError(RAGBaseError):
    """Raised when retrieval yields no usable evidence for answering."""

    def __init__(self):
        super().__init__(
            message="Insufficient context to answer the question",
            detail="The uploaded documents do not contain enough information to answer this question.",
        )


class IngestionError(RAGBaseError):
    """Raised when the document ingestion pipeline encounters an error."""

    def __init__(self, filename: str, stage: str, reason: str):
        super().__init__(
            message=f"Ingestion failed for '{filename}' at stage: {stage}",
            detail=reason,
        )
        self.filename = filename
        self.stage = stage


class VoiceFeatureDisabledError(RAGBaseError):
    """Raised when a voice feature is requested but disabled in settings."""

    def __init__(self, feature: str):
        super().__init__(
            message=f"Voice feature '{feature}' is disabled",
            detail=f"Enable '{feature}' in settings to use this feature.",
        )
        self.feature = feature
