import sys
from pathlib import Path
import logging
from urllib.parse import urlsplit, urlunsplit


PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import (  # noqa: E402
    CORRECTIVE_RETRIEVAL_STATUS,
    FINANCIAL_CHUNKING_IMPLEMENTATION,
    RAG_PIPELINE_IMPLEMENTATION,
    settings,
)
from app.services.observability import log_event  # noqa: E402
from app.worker.celery_app import PDF_INDEXING_QUEUE, celery_app  # noqa: E402

logger = logging.getLogger(__name__)


def main() -> None:
    print("Starting FinDoc Copilot Celery worker")
    print(f"Celery app: {celery_app.main}")
    print("Pool mode: solo")
    print(f"Consumed queues: {PDF_INDEXING_QUEUE}")
    print(
        "Broker: "
        f"{_safe_url(settings.celery_broker_url)} "
        f"(source: {settings.celery_broker_url_source})"
    )
    print(f"Financial chunking: {FINANCIAL_CHUNKING_IMPLEMENTATION}")
    print(f"RAG pipeline: {RAG_PIPELINE_IMPLEMENTATION}")
    print(f"Corrective retrieval: {CORRECTIVE_RETRIEVAL_STATUS}")
    print(f"Embedding model: {settings.embedding_model_id}")
    print(f"Embedding dimension: {settings.embedding_dimension}")
    log_event(
        logger,
        "worker.starting",
        celery_app=celery_app.main,
        broker=_safe_url(settings.celery_broker_url),
        financial_chunking=FINANCIAL_CHUNKING_IMPLEMENTATION,
        rag_pipeline=RAG_PIPELINE_IMPLEMENTATION,
        corrective_retrieval=CORRECTIVE_RETRIEVAL_STATUS,
        embedding_model=settings.embedding_model_id,
        embedding_dimension=settings.embedding_dimension,
        celery_broker_url_source=settings.celery_broker_url_source,
        pool_mode="solo",
        consumed_queues=[PDF_INDEXING_QUEUE],
    )
    celery_app.worker_main(
        ["worker", "--pool=solo", "--queues", PDF_INDEXING_QUEUE, "-l", "info"]
    )


def _safe_url(url: str) -> str:
    parsed = urlsplit(url)
    host = parsed.hostname or ""
    if parsed.port:
        host = f"{host}:{parsed.port}"
    return urlunsplit((parsed.scheme, host, parsed.path, "", ""))


if __name__ == "__main__":
    main()
