"""
Document metadata manager.

Handles CRUD for document metadata persisted as a local JSON file.
Provides document listing, deletion, and state management.
"""

import json
import logging
from pathlib import Path
from threading import Lock

from app.schemas.document import DocumentMetadata

logger = logging.getLogger(__name__)


class DocumentManager:
    """Manages document metadata persisted to local filesystem."""

    def __init__(self, metadata_file: str):
        self._file = Path(metadata_file).resolve()
        self._file.parent.mkdir(parents=True, exist_ok=True)
        self._lock = Lock()
        self._documents: dict[str, DocumentMetadata] = {}
        self._load()

    def _load(self) -> None:
        """Load document metadata from disk."""
        if not self._file.exists():
            self._documents = {}
            return

        try:
            with open(self._file, "r", encoding="utf-8") as f:
                data = json.load(f)
            self._documents = {
                doc_id: DocumentMetadata(**doc_data)
                for doc_id, doc_data in data.items()
            }
            logger.info(f"Loaded {len(self._documents)} documents from metadata file")
        except Exception as e:
            logger.error(f"Error loading document metadata: {e}")
            self._documents = {}

    def _save(self) -> None:
        """Persist document metadata to disk."""
        try:
            data = {
                doc_id: doc.model_dump()
                for doc_id, doc in self._documents.items()
            }
            with open(self._file, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"Error saving document metadata: {e}")

    def save_document(self, metadata: DocumentMetadata) -> None:
        """Save or update a document's metadata."""
        with self._lock:
            self._documents[metadata.document_id] = metadata
            self._save()

    def get_document(self, document_id: str) -> DocumentMetadata | None:
        """Get metadata for a single document."""
        return self._documents.get(document_id)

    def list_documents(self) -> list[DocumentMetadata]:
        """List all documents sorted by upload time (newest first)."""
        docs = list(self._documents.values())
        docs.sort(key=lambda d: d.upload_time, reverse=True)
        return docs

    def delete_document(self, document_id: str) -> bool:
        """Remove a document's metadata. Returns True if found and removed."""
        with self._lock:
            if document_id in self._documents:
                doc = self._documents[document_id]
                # Remove uploaded file
                try:
                    file_path = Path(doc.file_path)
                    if file_path.exists():
                        file_path.unlink()
                except Exception as e:
                    logger.warning(f"Could not delete file {doc.file_path}: {e}")

                del self._documents[document_id]
                self._save()
                logger.info(f"Deleted document metadata: {document_id}")
                return True
            return False

    def get_document_count(self) -> int:
        """Return total number of documents."""
        return len(self._documents)
