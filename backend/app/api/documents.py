"""
Document management API endpoints.
"""

import logging
import tempfile
from pathlib import Path

from app.config.settings import get_settings
from app.core.upload_limits import save_upload_with_limit
from app.core.rate_limit import rate_limit

from fastapi import APIRouter, Depends, UploadFile, File, HTTPException, Request

from app.schemas.document import (
    DocumentUploadResponse,
    DocumentListResponse,
    DocumentDetailResponse,
    DocumentMetadata,
)
from app.schemas.common import DocumentState
from app.core.exceptions import IngestionError, ExtractionError, DocumentNotFoundError

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/documents", tags=["documents"], dependencies=[Depends(rate_limit(5, 60))])


def _get_container(request: Request):
    return request.app.state.container


@router.post("/upload", response_model=DocumentUploadResponse)
async def upload_document(request: Request, file: UploadFile = File(...)):
    """Upload and index a document (PDF, DOCX)."""
    container = _get_container(request)

    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")

    settings = get_settings()
    uploaded_name = Path(file.filename).name
    primary_name = Path(settings.primary_source_filename).name
    if settings.primary_source_only and uploaded_name != primary_name:
        raise HTTPException(
            status_code=409,
            detail=f"Only the configured primary DOCX source may be indexed: {primary_name}",
        )
    if settings.primary_source_only:
        existing_primary = next(
            (
                document
                for document in container.get_document_manager().list_documents()
                if Path(document.original_filename).name == primary_name
                and str(document.state).lower() == "indexed"
            ),
            None,
        )
        if existing_primary:
            raise HTTPException(
                status_code=409,
                detail="The primary knowledge source is already indexed; use re-index instead of uploading a duplicate",
            )

    ext = Path(uploaded_name).suffix.lower()
    supported_exts = {".pdf", ".docx"}  # legacy .doc is NOT supported by python-docx
    if ext not in supported_exts:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: '{ext}'. Supported formats: PDF (.pdf) and Word (.docx). "
            "Legacy .doc files must be converted to .docx first.",
        )

    # Save uploaded file to temp location
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        tmp_path = tmp.name
    file_size = await save_upload_with_limit(file, Path(tmp_path), settings.max_upload_bytes)

    try:
        ingestion = container.get_ingestion_service()
        metadata = await ingestion.ingest_file(
            file_path=tmp_path,
            original_filename=Path(file.filename).name,
            file_size=file_size,
        )

        return DocumentUploadResponse(
            document_id=metadata.document_id,
            filename=metadata.original_filename,
            state=metadata.state,
            message=f"Successfully indexed '{metadata.original_filename}' "
                    f"({metadata.page_count} pages, {metadata.chunk_count} chunks)"
                    + (f". Warning: {metadata.extraction_warning}" if metadata.extraction_warning else ""),
        )

    except (IngestionError, ExtractionError) as e:
        raise HTTPException(status_code=422, detail=e.message)
    except ConnectionError as e:
        raise HTTPException(status_code=503, detail=str(e))
    finally:
        try:
            Path(tmp_path).unlink(missing_ok=True)
        except Exception:
            pass


@router.get("", response_model=DocumentListResponse)
async def list_documents(request: Request):
    """List all uploaded documents."""
    container = _get_container(request)
    doc_manager = container.get_document_manager()
    documents = doc_manager.list_documents()
    return DocumentListResponse(documents=documents, total_count=len(documents))


@router.get("/{document_id}", response_model=DocumentDetailResponse)
async def get_document(request: Request, document_id: str):
    """Get details for a specific document."""
    container = _get_container(request)
    doc_manager = container.get_document_manager()
    doc = doc_manager.get_document(document_id)
    if not doc:
        raise HTTPException(status_code=404, detail=f"Document '{document_id}' not found")
    return DocumentDetailResponse(document=doc)


@router.delete("/{document_id}")
async def delete_document(request: Request, document_id: str):
    """Delete a document and all its indexed data."""
    container = _get_container(request)
    doc_manager = container.get_document_manager()

    doc = doc_manager.get_document(document_id)
    if not doc:
        raise HTTPException(status_code=404, detail=f"Document '{document_id}' not found")

    settings = get_settings()
    if settings.primary_source_only and Path(doc.original_filename).name == Path(settings.primary_source_filename).name:
        raise HTTPException(status_code=409, detail="The primary knowledge source is protected and cannot be deleted")

    # Remove from vector store
    vector_store = container.get_vector_store()
    vector_store.delete_document(document_id)

    # Remove from BM25
    bm25 = container.get_bm25_retriever()
    bm25.remove_document(document_id)

    # Remove metadata and file
    doc_manager.delete_document(document_id)

    return {"message": f"Document '{doc.original_filename}' deleted successfully"}


@router.post("/{document_id}/reindex")
async def reindex_document(request: Request, document_id: str):
    """Re-index an existing document."""
    container = _get_container(request)
    doc_manager = container.get_document_manager()

    doc = doc_manager.get_document(document_id)
    if not doc:
        raise HTTPException(status_code=404, detail=f"Document '{document_id}' not found")

    settings = get_settings()
    if settings.primary_source_only and Path(doc.original_filename).name != Path(settings.primary_source_filename).name:
        raise HTTPException(status_code=409, detail="Only the primary knowledge source may be re-indexed")

    # Locate source file on disk
    source_path = Path(doc.file_path).resolve()
    if not source_path.exists():
        # Fallback for canonical primary document
        primary_path = Path(settings.primary_source_path).resolve()
        if (
            doc.original_filename == settings.primary_source_filename
            and primary_path.exists()
        ):
            source_path = primary_path
        else:
            raise HTTPException(status_code=404, detail="Original file not found on disk")

    # Re-ingest FIRST before touching existing indexes or files
    try:
        ingestion = container.get_ingestion_service()
        metadata = await ingestion.ingest_file(
            file_path=str(source_path),
            original_filename=doc.original_filename,
            file_size=source_path.stat().st_size if source_path.exists() else doc.file_size_bytes,
        )

        # Cleanup old document data if a new document_id was generated
        if metadata.document_id != document_id:
            vector_store = container.get_vector_store()
            vector_store.delete_document(document_id)
            bm25 = container.get_bm25_retriever()
            bm25.remove_document(document_id)

            # Only delete the old file if it is distinct from the source file,
            # distinct from the new file, and distinct from the canonical primary document
            old_file_path = Path(doc.file_path).resolve()
            new_file_path = Path(metadata.file_path).resolve()
            primary_canonical = Path(settings.primary_source_path).resolve()
            should_delete_old_file = (
                old_file_path != source_path
                and old_file_path != new_file_path
                and old_file_path != primary_canonical
            )
            doc_manager.delete_document(document_id, delete_file=should_delete_old_file)

        return {"message": f"Re-indexed '{doc.original_filename}' successfully", "document_id": metadata.document_id}

    except (IngestionError, ExtractionError) as e:
        detail_msg = e.detail if e.detail else e.message
        logger.error(f"Ingestion error re-indexing '{doc.original_filename}': {detail_msg}")
        raise HTTPException(status_code=422, detail=detail_msg)
    except Exception as e:
        logger.error(f"Unexpected error re-indexing '{doc.original_filename}': {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

