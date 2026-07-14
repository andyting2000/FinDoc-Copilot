import logging

from app.db.document_store import mark_document_processing
from app.services.observability import log_event
from app.services.pdf_indexing_service import index_stored_pdf
from app.worker.celery_app import (
    PDF_INDEXING_QUEUE,
    PDF_INDEXING_TASK,
    celery_app,
)


logger = logging.getLogger(__name__)


@celery_app.task(name=PDF_INDEXING_TASK, queue=PDF_INDEXING_QUEUE)
def index_pdf_document(document_id: str, owner_user_id: str) -> dict:
    document = mark_document_processing(document_id, owner_user_id)
    if document is None:
        return {"document_id": document_id, "status": "skipped"}

    log_event(
        logger,
        "pdf.indexing_started",
        user_id=owner_user_id,
        document_id=document_id,
        filename=document["filename"],
        queue_name=PDF_INDEXING_QUEUE,
    )
    return index_stored_pdf(document_id, owner_user_id)
