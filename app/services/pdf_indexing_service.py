import logging

from app.db.document_store import (
    get_document_by_id,
    mark_document_failed,
    mark_document_indexed,
)
from app.db.vector_store import delete_chunks_by_document, store_chunks
from app.core.config import FINANCIAL_CHUNKING_IMPLEMENTATION
from app.services.embedding_service import embed_batch
from app.services.financial_chunking import build_financial_chunks_v2
from app.services.observability import log_event
from app.services.pdf_parser import ParsedPdf, parse_pdf_for_indexing
from app.services.upload_storage import delete_uploaded_pdf, load_uploaded_pdf
from app.worker.celery_app import PDF_INDEXING_QUEUE


logger = logging.getLogger(__name__)


def index_stored_pdf(document_id: str, owner_user_id: str) -> dict:
    document = _get_processing_document(document_id, owner_user_id)
    if document is None:
        delete_uploaded_pdf(owner_user_id, document_id)
        return {"document_id": document_id, "status": "skipped"}

    filename = document["filename"]
    try:
        file_bytes = load_uploaded_pdf(owner_user_id, document_id)
        parsed_pdf = parse_pdf_for_indexing(file_bytes)
        if not parsed_pdf.text.strip():
            raise ValueError(
                "No text could be extracted. The PDF may be scanned image-only."
            )

        chunks = build_chunks_for_indexing(parsed_pdf)
        log_event(
            logger,
            "pdf.chunking_completed",
            user_id=owner_user_id,
            document_id=document_id,
            filename=filename,
            financial_chunking=FINANCIAL_CHUNKING_IMPLEMENTATION,
            chunks_generated=len(chunks),
            parser=parsed_pdf.parser,
        )
        if not chunks:
            raise ValueError("No indexable text chunks were extracted from the PDF.")
        chunk_contents = [chunk["content"] for chunk in chunks]
        embeddings = embed_chunk_contents_with_progress(chunk_contents)
        if len(embeddings) != len(chunks):
            raise RuntimeError("Embedding count did not match chunk count.")

        if _get_processing_document(document_id, owner_user_id) is None:
            return {"document_id": document_id, "status": "skipped"}

        chunk_records = [
            {**chunk, "embedding": embedding}
            for chunk, embedding in zip(chunks, embeddings)
        ]
        delete_chunks_by_document(document_id, owner_user_id)
        if _get_processing_document(document_id, owner_user_id) is None:
            return {"document_id": document_id, "status": "skipped"}

        store_chunks(
            chunk_records,
            filename,
            document_id=document_id,
            owner_user_id=owner_user_id,
        )
        document = mark_document_indexed(
            document_id=document_id,
            owner_user_id=owner_user_id,
            total_pages=parsed_pdf.total_pages,
            chunks_stored=len(chunk_records),
        )
        if document is None:
            delete_chunks_by_document(document_id, owner_user_id)
            return {"document_id": document_id, "status": "skipped"}

        log_event(
            logger,
            "pdf.indexing_completed",
            user_id=owner_user_id,
            document_id=document_id,
            filename=filename,
            total_pages=document["total_pages"],
            chunks_stored=document["chunks_stored"],
            queue_name=PDF_INDEXING_QUEUE,
            parser=parsed_pdf.parser,
            financial_chunking=FINANCIAL_CHUNKING_IMPLEMENTATION,
            accelerator=parsed_pdf.accelerator,
            fallback_reason=parsed_pdf.fallback_reason,
        )
        return {
            "document_id": document_id,
            "status": "indexed",
            "total_pages": document["total_pages"],
            "chunks_stored": document["chunks_stored"],
        }
    except Exception as exc:
        delete_chunks_by_document(document_id, owner_user_id)
        if get_document_by_id(document_id, owner_user_id) is not None:
            mark_document_failed(document_id, owner_user_id, str(exc))
        log_event(
            logger,
            "pdf.indexing_failed",
            logging.ERROR,
            user_id=owner_user_id,
            document_id=document_id,
            filename=filename,
            financial_chunking=FINANCIAL_CHUNKING_IMPLEMENTATION,
            queue_name=PDF_INDEXING_QUEUE,
            failure_category=type(exc).__name__,
        )
        raise
    finally:
        delete_uploaded_pdf(owner_user_id, document_id)


def build_chunks_for_indexing(
    parsed_pdf: ParsedPdf,
) -> list[dict]:
    return build_financial_chunks_v2(parsed_pdf.chunks)


def embed_chunk_contents_with_progress(chunk_contents: list[str]) -> list[list[float]]:
    total = len(chunk_contents)
    embeddings: list[list[float]] = []
    if total == 0:
        return embeddings

    for index, content in enumerate(chunk_contents, start=1):
        print(
            f"\rEmbedding chunk {index}/{total} remotely via HF API...",
            end="",
            flush=True,
        )
        batch = embed_batch([content])
        if len(batch) != 1:
            print()
            raise RuntimeError("Embedding count did not match chunk count.")
        embeddings.extend(batch)
    print()
    return embeddings


def _get_processing_document(document_id: str, owner_user_id: str) -> dict | None:
    document = get_document_by_id(document_id, owner_user_id)
    if document is None or document["status"] != "processing":
        return None
    return document
