import logging

from celery import Celery

from app.core.config import (
    CORRECTIVE_RETRIEVAL_STATUS,
    FINANCIAL_CHUNKING_IMPLEMENTATION,
    RAG_PIPELINE_IMPLEMENTATION,
    settings,
)
from app.services.observability import log_event


logger = logging.getLogger(__name__)
PDF_INDEXING_QUEUE = "pdf_indexing"
PDF_INDEXING_TASK = "app.worker.tasks.index_pdf_document"

celery_app = Celery(
    "findoc_copilot",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
    include=["app.worker.tasks"],
)
celery_app.conf.update(
    accept_content=["json"],
    result_serializer="json",
    task_serializer="json",
    task_routes={
        PDF_INDEXING_TASK: {"queue": PDF_INDEXING_QUEUE},
    },
)
log_event(
    logger,
    "worker.config_loaded",
    financial_chunking=FINANCIAL_CHUNKING_IMPLEMENTATION,
    rag_pipeline=RAG_PIPELINE_IMPLEMENTATION,
    corrective_retrieval=CORRECTIVE_RETRIEVAL_STATUS,
    embedding_model=settings.embedding_model_id,
    embedding_dimension=settings.embedding_dimension,
    celery_broker_url_source=settings.celery_broker_url_source,
)
