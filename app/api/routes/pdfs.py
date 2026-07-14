import hashlib
import logging
import uuid

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from app.db.document_store import (
    delete_document,
    get_document_by_hash,
    get_document_by_id,
    list_documents,
    mark_document_failed,
    queue_document,
)
from app.db.extraction_store import delete_extraction, get_extraction, upsert_extraction
from app.db.vector_store import delete_chunks_by_document, get_chunk_records_by_document
from app.schemas.extraction import (
    FinancialExtractionData,
    FinancialExtractionResponse,
    FinancialExtractionSnapshot,
)
from app.schemas.pdf import DocumentListResponse, DocumentSummary, UploadResponse
from app.services.auth_service import AuthContext, require_normal_user
from app.services.extraction_service import extract_financial_data_from_chunks
from app.services.observability import log_event
from app.services.upload_storage import delete_uploaded_pdf, store_uploaded_pdf
from app.worker.celery_app import PDF_INDEXING_QUEUE
from app.worker.tasks import index_pdf_document

router = APIRouter()
logger = logging.getLogger(__name__)


@router.get("", response_model=DocumentListResponse)
def list_pdfs(auth: AuthContext = Depends(require_normal_user)):
    documents = list_documents(auth.user.user_id)
    log_event(
        logger,
        "pdf.listed",
        user_id=auth.user.user_id,
        document_count=len(documents),
    )
    return DocumentListResponse(
        documents=[_document_summary(document) for document in documents]
    )


@router.delete("/{document_id}")
def delete_pdf(document_id: str, auth: AuthContext = Depends(require_normal_user)):
    owner_user_id = auth.user.user_id
    document = get_document_by_id(document_id, owner_user_id)
    if document is None:
        log_event(
            logger,
            "pdf.delete_missing",
            logging.WARNING,
            user_id=owner_user_id,
            document_id=document_id,
        )
        raise HTTPException(status_code=404, detail="PDF not found.")

    delete_chunks_by_document(document_id, owner_user_id)
    delete_extraction(document_id, owner_user_id)
    delete_uploaded_pdf(owner_user_id, document_id)
    delete_document(document_id, owner_user_id)
    log_event(
        logger,
        "pdf.deleted",
        user_id=owner_user_id,
        document_id=document_id,
        filename=document["filename"],
    )
    return {"message": "PDF deleted.", "document_id": document_id}


@router.get("/{document_id}/extraction", response_model=FinancialExtractionResponse)
def get_pdf_extraction(document_id: str, auth: AuthContext = Depends(require_normal_user)):
    owner_user_id = auth.user.user_id
    document = get_document_by_id(document_id, owner_user_id)
    if document is None:
        raise HTTPException(status_code=404, detail="PDF not found.")

    extraction = get_extraction(document_id, owner_user_id)
    if extraction is None:
        raise HTTPException(status_code=404, detail="No extraction exists for this PDF.")

    return FinancialExtractionResponse(extraction=_extraction_snapshot(extraction))


@router.post("/{document_id}/extraction", response_model=FinancialExtractionResponse)
def extract_pdf_financials(document_id: str, auth: AuthContext = Depends(require_normal_user)):
    owner_user_id = auth.user.user_id
    document = get_document_by_id(document_id, owner_user_id)
    if document is None:
        raise HTTPException(status_code=404, detail="PDF not found.")
    if document["status"] != "indexed":
        upsert_extraction(
            document_id=document_id,
            owner_user_id=owner_user_id,
            status="failed",
            data=None,
            error_message="PDF must be indexed before extraction.",
        )
        raise HTTPException(
            status_code=409,
            detail="PDF must be indexed before extraction.",
        )

    chunks = get_chunk_records_by_document(document_id, owner_user_id)
    if not chunks:
        upsert_extraction(
            document_id=document_id,
            owner_user_id=owner_user_id,
            status="failed",
            data=None,
            error_message="No indexed text chunks found for this PDF.",
        )
        raise HTTPException(
            status_code=422,
            detail="No indexed text chunks found for this PDF.",
        )

    try:
        extraction_data, status = extract_financial_data_from_chunks(
            chunks,
            use_llm_assist=True,
        )
        stored = upsert_extraction(
            document_id=document_id,
            owner_user_id=owner_user_id,
            status=status,
            data=extraction_data.model_dump(mode="json"),
            error_message=None,
        )
    except Exception as exc:
        stored = upsert_extraction(
            document_id=document_id,
            owner_user_id=owner_user_id,
            status="failed",
            data=None,
            error_message=str(exc),
        )

    return FinancialExtractionResponse(extraction=_extraction_snapshot(stored))


@router.post("/upload", response_model=UploadResponse)
async def upload_pdf(
    file: UploadFile = File(...),
    auth: AuthContext = Depends(require_normal_user),
):
    filename = file.filename or ""
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")

    file_bytes = await file.read()
    if len(file_bytes) == 0:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")

    owner_user_id = auth.user.user_id
    content_hash = hashlib.sha256(file_bytes).hexdigest()
    existing = get_document_by_hash(owner_user_id, content_hash)
    if existing and existing["status"] == "indexed":
        log_event(
            logger,
            "pdf.upload_duplicate",
            user_id=owner_user_id,
            document_id=existing["document_id"],
            filename=filename,
        )
        return _upload_response(
            existing,
            duplicate=True,
            message="PDF already uploaded. Using existing indexed document.",
        )
    if existing and existing["status"] in {"queued", "processing"}:
        log_event(
            logger,
            "pdf.upload_duplicate_in_flight",
            user_id=owner_user_id,
            document_id=existing["document_id"],
            filename=filename,
            status=existing["status"],
        )
        return _upload_response(
            existing,
            duplicate=True,
            message=f"PDF is already {existing['status']}.",
        )

    document_id = (
        existing["document_id"]
        if existing
        else str(uuid.uuid5(uuid.NAMESPACE_URL, f"findoc:{owner_user_id}:{content_hash}"))
    )
    document = queue_document(
        document_id=document_id,
        owner_user_id=owner_user_id,
        filename=filename,
        content_hash=content_hash,
        total_pages=0,
    )

    try:
        store_uploaded_pdf(owner_user_id, document_id, file_bytes)
    except Exception as exc:
        error_message = "Uploaded PDF could not be stored for background indexing."
        mark_document_failed(document_id, owner_user_id, error_message)
        log_event(
            logger,
            "pdf.upload_storage_failed",
            logging.ERROR,
            user_id=owner_user_id,
            document_id=document_id,
            filename=filename,
            reason=type(exc).__name__,
        )
        raise HTTPException(
            status_code=503,
            detail=error_message,
        ) from exc

    try:
        index_pdf_document.apply_async(
            args=(document_id, owner_user_id),
            queue=PDF_INDEXING_QUEUE,
        )
    except Exception as exc:
        error_message = "Background PDF indexing could not be queued."
        delete_uploaded_pdf(owner_user_id, document_id)
        mark_document_failed(document_id, owner_user_id, error_message)
        log_event(
            logger,
            "pdf.upload_enqueue_failed",
            logging.ERROR,
            user_id=owner_user_id,
            document_id=document_id,
            filename=filename,
            reason=type(exc).__name__,
        )
        raise HTTPException(
            status_code=503,
            detail=error_message,
        ) from exc

    log_event(
        logger,
        "pdf.indexing_queued",
        user_id=owner_user_id,
        document_id=document_id,
        filename=filename,
        queue_name=PDF_INDEXING_QUEUE,
    )
    return _upload_response(
        document,
        duplicate=False,
        message="PDF uploaded. Background indexing is queued.",
    )


def _upload_response(document: dict, duplicate: bool, message: str) -> UploadResponse:
    return UploadResponse(
        message=message,
        document_id=document["document_id"],
        filename=document["filename"],
        content_hash=document["content_hash"],
        total_pages=document["total_pages"],
        chunks_stored=document["chunks_stored"],
        status=document["status"],
        duplicate=duplicate,
        session_id=str(uuid.uuid4()),
    )


def _document_summary(document: dict) -> DocumentSummary:
    return DocumentSummary(
        document_id=document["document_id"],
        filename=document["filename"],
        content_hash=document["content_hash"],
        total_pages=document["total_pages"],
        chunks_stored=document["chunks_stored"],
        status=document["status"],
        error_message=document["error_message"],
        created_at=document["created_at"].isoformat(),
        updated_at=document["updated_at"].isoformat(),
    )


def _extraction_snapshot(extraction: dict) -> FinancialExtractionSnapshot:
    data = (
        FinancialExtractionData.model_validate(extraction["data"])
        if extraction["data"] is not None
        else None
    )
    return FinancialExtractionSnapshot(
        document_id=extraction["document_id"],
        status=extraction["status"],
        data=data,
        error_message=extraction["error_message"],
        created_at=extraction["created_at"].isoformat(),
        updated_at=extraction["updated_at"].isoformat(),
    )
