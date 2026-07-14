import asyncio
import datetime
import hashlib
from io import BytesIO
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from fastapi import UploadFile
import uuid

from app.api.routes import pdfs as pdf_routes
from app.core.config import settings
from app.db.document_store import delete_document, get_document_by_hash, get_document_by_id
from app.db.extraction_store import delete_extraction
from app.db.vector_store import delete_chunks_by_document
from app.main import app
from app.services.auth_service import register_user
from app.services.azure_di_parser import AzureDiConfigurationError, AzureDiParserError
from app.services import pdf_indexing_service
from app.services.pdf_parser import ParsedPdf
from app.worker import tasks as worker_tasks


def test_upload_route_stores_pdf_and_enqueues_background_indexing(monkeypatch):
    owner_user_id = "azure-upload-user"
    queue_calls = []
    stored = []
    queued = []

    def fake_queue_document(**kwargs):
        queue_calls.append(kwargs)
        return make_document_row(
            document_id=kwargs["document_id"],
            owner_user_id=kwargs["owner_user_id"],
            filename=kwargs["filename"],
            content_hash=kwargs["content_hash"],
            total_pages=kwargs["total_pages"],
            status="queued",
        )

    monkeypatch.setattr(pdf_routes, "get_document_by_hash", lambda *_args: None)
    monkeypatch.setattr(pdf_routes, "queue_document", fake_queue_document)
    monkeypatch.setattr(
        pdf_routes,
        "store_uploaded_pdf",
        lambda requested_owner, requested_document, file_bytes: stored.append(
            (requested_owner, requested_document, file_bytes)
        ),
    )
    monkeypatch.setattr(
        pdf_routes.index_pdf_document,
        "apply_async",
        lambda *, args, queue: queued.append((args, queue)),
    )

    response = asyncio.run(
        pdf_routes.upload_pdf(
            file=UploadFile(filename="statement.pdf", file=BytesIO(b"%PDF azure")),
            auth=SimpleNamespace(user=SimpleNamespace(user_id=owner_user_id)),
        )
    )

    assert response.document_id
    assert [call["total_pages"] for call in queue_calls] == [0]
    assert response.status == "queued"
    assert response.total_pages == 0
    assert response.chunks_stored == 0
    assert stored == [(owner_user_id, response.document_id, b"%PDF azure")]
    assert queued == [((response.document_id, owner_user_id), "pdf_indexing")]


@pytest.mark.parametrize(
    "parser_error",
    [
        AzureDiConfigurationError(
            "Azure Document Intelligence configuration is missing: AZURE_DI_ENDPOINT. "
            "Set the required values in .env."
        ),
        AzureDiParserError(
            "Azure Document Intelligence analysis failed: service unavailable"
        ),
    ],
)
def test_worker_marks_document_failed_for_azure_di_errors(monkeypatch, parser_error):
    owner_user_id = "azure-failed-user"
    document_id = str(uuid.uuid4())
    failed = []
    deleted = []

    monkeypatch.setattr(
        pdf_indexing_service,
        "get_document_by_id",
        lambda *_args: make_document_row(
            document_id=document_id,
            owner_user_id=owner_user_id,
            filename="statement.pdf",
            content_hash="hash",
            total_pages=0,
        ),
    )
    monkeypatch.setattr(pdf_indexing_service, "load_uploaded_pdf", lambda *_args: b"%PDF")
    monkeypatch.setattr(
        pdf_indexing_service,
        "parse_pdf_for_indexing",
        lambda _file_bytes: (_ for _ in ()).throw(parser_error),
    )
    monkeypatch.setattr(
        pdf_indexing_service,
        "mark_document_failed",
        lambda document_id, requested_owner_user_id, error_message: failed.append(
            (document_id, requested_owner_user_id, error_message)
        ),
    )
    monkeypatch.setattr(
        pdf_indexing_service,
        "delete_chunks_by_document",
        lambda requested_document_id, requested_owner_user_id: deleted.append(
            (requested_document_id, requested_owner_user_id)
        ),
    )
    monkeypatch.setattr(pdf_indexing_service, "delete_uploaded_pdf", lambda *_args: None)

    with pytest.raises(type(parser_error)):
        pdf_indexing_service.index_stored_pdf(document_id, owner_user_id)

    assert deleted == [(document_id, owner_user_id)]
    assert failed[0][1:] == (owner_user_id, str(parser_error))


def test_worker_indexes_azure_di_chunks_with_owner_scope(monkeypatch):
    owner_user_id = "azure-worker-user"
    document_id = str(uuid.uuid4())
    document = make_document_row(
        document_id=document_id,
        owner_user_id=owner_user_id,
        filename="statement.pdf",
        content_hash="hash",
        total_pages=0,
    )
    deleted = []
    stored = []
    removed_uploads = []

    monkeypatch.setattr(pdf_indexing_service, "get_document_by_id", lambda *_args: document)
    monkeypatch.setattr(pdf_indexing_service, "load_uploaded_pdf", lambda *_args: b"%PDF")
    monkeypatch.setattr(
        pdf_indexing_service,
        "parse_pdf_for_indexing",
        lambda _file_bytes: ParsedPdf(
            text="# Income Statement\n\n| Metric | 2025 |\n| --- | ---: |\n| Revenue | 100 |",
            total_pages=2,
            chunks=[
                {
                    "chunk_index": 0,
                    "content": "| Metric | 2025 |\n| --- | ---: |\n| Revenue | 100 |",
                    "page_number": 2,
                    "char_start": 20,
                    "char_end": 75,
                    "source_type": "table",
                    "table_index": 0,
                    "section_heading": "Income Statement",
                }
            ],
            parser="azure_di",
        ),
    )
    monkeypatch.setattr(
        pdf_indexing_service,
        "embed_chunk_contents_with_progress",
        lambda contents: [[0.01] * settings.EMBEDDING_DIMENSION for _ in contents],
    )
    monkeypatch.setattr(
        pdf_indexing_service,
        "delete_chunks_by_document",
        lambda requested_document_id, requested_owner: deleted.append(
            (requested_document_id, requested_owner)
        ),
    )
    monkeypatch.setattr(
        pdf_indexing_service,
        "store_chunks",
        lambda chunks, filename, document_id, owner_user_id: stored.append(
            (chunks, filename, document_id, owner_user_id)
        ),
    )

    def fake_mark_indexed(document_id, owner_user_id, total_pages, chunks_stored):
        return {
            **document,
            "document_id": document_id,
            "owner_user_id": owner_user_id,
            "total_pages": total_pages,
            "chunks_stored": chunks_stored,
            "status": "indexed",
        }

    monkeypatch.setattr(pdf_indexing_service, "mark_document_indexed", fake_mark_indexed)
    monkeypatch.setattr(
        pdf_indexing_service,
        "delete_uploaded_pdf",
        lambda requested_owner, requested_document: removed_uploads.append(
            (requested_owner, requested_document)
        ),
    )

    result = pdf_indexing_service.index_stored_pdf(document_id, owner_user_id)

    assert result == {
        "document_id": document_id,
        "status": "indexed",
        "total_pages": 2,
        "chunks_stored": 1,
    }
    assert deleted == [(document_id, owner_user_id)]
    chunks, filename, stored_document_id, stored_owner_user_id = stored[0]
    assert filename == "statement.pdf"
    assert stored_document_id == document_id
    assert stored_owner_user_id == owner_user_id
    assert chunks[0]["source_type"] == "table"
    assert chunks[0]["table_index"] == 0
    assert len(chunks[0]["embedding"]) == settings.EMBEDDING_DIMENSION
    assert removed_uploads == [(owner_user_id, document_id)]


def test_live_indexing_service_uses_financial_chunking_v2_directly():
    chunks = pdf_indexing_service.build_chunks_for_indexing(
        parsed_pdf_for_chunking_mode()
    )

    assert len(chunks) == 1
    assert "Section: Statement of Financial Position" in chunks[0]["content"]
    assert "Statement of Financial Position" not in chunks[0]["content"].splitlines()[-1]


def test_v2_chunking_failure_does_not_fall_back_to_legacy(monkeypatch):
    def fail_chunking(_chunks):
        raise RuntimeError("v2 failed")

    monkeypatch.setattr(pdf_indexing_service, "build_financial_chunks_v2", fail_chunking)

    with pytest.raises(RuntimeError, match="v2 failed"):
        pdf_indexing_service.build_chunks_for_indexing(parsed_pdf_for_chunking_mode())


def test_worker_indexes_with_v2_and_logs_chunking_diagnostics(monkeypatch):
    owner_user_id = "v2-worker-user"
    document_id = str(uuid.uuid4())
    document = make_document_row(
        document_id=document_id,
        owner_user_id=owner_user_id,
        filename="Shield-Plus.pdf",
        content_hash="hash",
        total_pages=0,
    )
    stored = []
    events = []

    monkeypatch.setattr(pdf_indexing_service, "get_document_by_id", lambda *_args: document)
    monkeypatch.setattr(pdf_indexing_service, "load_uploaded_pdf", lambda *_args: b"%PDF")
    monkeypatch.setattr(
        pdf_indexing_service,
        "parse_pdf_for_indexing",
        lambda _file_bytes: parsed_pdf_for_chunking_mode(),
    )
    monkeypatch.setattr(
        pdf_indexing_service,
        "embed_chunk_contents_with_progress",
        lambda contents: [[0.01] * settings.EMBEDDING_DIMENSION for _ in contents],
    )
    monkeypatch.setattr(pdf_indexing_service, "delete_chunks_by_document", lambda *_args: None)
    monkeypatch.setattr(
        pdf_indexing_service,
        "store_chunks",
        lambda chunks, filename, document_id, owner_user_id: stored.append(
            (chunks, filename, document_id, owner_user_id)
        ),
    )
    monkeypatch.setattr(
        pdf_indexing_service,
        "mark_document_indexed",
        lambda **kwargs: {
            **document,
            "total_pages": kwargs["total_pages"],
            "chunks_stored": kwargs["chunks_stored"],
            "status": "indexed",
        },
    )
    monkeypatch.setattr(pdf_indexing_service, "delete_uploaded_pdf", lambda *_args: None)
    monkeypatch.setattr(
        pdf_indexing_service,
        "log_event",
        lambda _logger, event, *args, **fields: events.append((event, fields)),
    )

    result = pdf_indexing_service.index_stored_pdf(document_id, owner_user_id)

    assert result["status"] == "indexed"
    assert result["chunks_stored"] == 1
    chunks, filename, stored_document_id, stored_owner_user_id = stored[0]
    assert filename == "Shield-Plus.pdf"
    assert stored_document_id == document_id
    assert stored_owner_user_id == owner_user_id
    assert chunks[0]["source_type"] == "paragraph"
    assert len(chunks[0]["embedding"]) == settings.EMBEDDING_DIMENSION
    chunk_event = next(fields for event, fields in events if event == "pdf.chunking_completed")
    assert chunk_event == {
        "user_id": owner_user_id,
        "document_id": document_id,
        "filename": "Shield-Plus.pdf",
        "financial_chunking": "financial_chunking_v2",
        "chunks_generated": 1,
        "parser": "azure_di",
    }
    indexing_event = next(fields for event, fields in events if event == "pdf.indexing_completed")
    assert indexing_event["financial_chunking"] == "financial_chunking_v2"
    assert indexing_event["chunks_stored"] == 1


def test_celery_task_boundary_reaches_live_v2_entry_point(monkeypatch):
    owner_user_id = "v2-celery-user"
    document_id = str(uuid.uuid4())
    document = make_document_row(
        document_id=document_id,
        owner_user_id=owner_user_id,
        filename="task.pdf",
        content_hash="hash",
        total_pages=0,
    )
    v2_calls = []

    monkeypatch.setattr(worker_tasks, "mark_document_processing", lambda *_args: document)
    monkeypatch.setattr(pdf_indexing_service, "get_document_by_id", lambda *_args: document)
    monkeypatch.setattr(pdf_indexing_service, "load_uploaded_pdf", lambda *_args: b"%PDF")
    monkeypatch.setattr(
        pdf_indexing_service,
        "parse_pdf_for_indexing",
        lambda _file_bytes: parsed_pdf_for_chunking_mode(),
    )
    original_build_chunks = pdf_indexing_service.build_chunks_for_indexing

    def spy_build_chunks(parsed_pdf):
        chunks = original_build_chunks(parsed_pdf)
        v2_calls.append(len(chunks))
        return chunks

    monkeypatch.setattr(pdf_indexing_service, "build_chunks_for_indexing", spy_build_chunks)
    monkeypatch.setattr(
        pdf_indexing_service,
        "embed_chunk_contents_with_progress",
        lambda contents: [[0.01] * settings.EMBEDDING_DIMENSION for _ in contents],
    )
    monkeypatch.setattr(pdf_indexing_service, "delete_chunks_by_document", lambda *_args: None)
    monkeypatch.setattr(pdf_indexing_service, "store_chunks", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        pdf_indexing_service,
        "mark_document_indexed",
        lambda **kwargs: {
            **document,
            "total_pages": kwargs["total_pages"],
            "chunks_stored": kwargs["chunks_stored"],
            "status": "indexed",
        },
    )
    monkeypatch.setattr(pdf_indexing_service, "delete_uploaded_pdf", lambda *_args: None)

    result = worker_tasks.index_pdf_document.run(document_id, owner_user_id)

    assert result["status"] == "indexed"
    assert v2_calls == [1]


def test_frontend_upload_path_can_reach_v2_through_celery_task(monkeypatch):
    content = f"%PDF upload v2 {uuid.uuid4().hex}".encode("utf-8")
    embed_calls = []

    monkeypatch.setattr(
        "app.services.pdf_indexing_service.parse_pdf_for_indexing",
        lambda _file_bytes: parsed_pdf_for_chunking_mode(),
    )

    def fake_embed(chunks):
        embed_calls.append(list(chunks))
        return [[0.01] * settings.EMBEDDING_DIMENSION for _chunk in chunks]

    monkeypatch.setattr("app.services.pdf_indexing_service.embed_batch", fake_embed)
    monkeypatch.setattr(
        "app.api.routes.pdfs.index_pdf_document.apply_async",
        lambda *, args, queue: worker_tasks.index_pdf_document.run(*args),
    )

    with TestClient(app) as client:
        headers, user = login_headers_for(client, monkeypatch, "upload-v2-user", "password")
        response = client.post(
            "/api/pdfs/upload",
            headers=headers,
            files={"file": ("v2.pdf", content, "application/pdf")},
        )

    body = response.json()
    try:
        assert response.status_code == 200
        assert len(embed_calls) == 1
        assert len(embed_calls[0]) == 1
        assert "Section: Statement of Financial Position" in embed_calls[0][0]
        document = get_document_by_id(body["document_id"], user["user_id"])
        assert document is not None
        assert document["status"] == "indexed"
        assert document["chunks_stored"] == 1
    finally:
        cleanup_document(body.get("document_id"), user["user_id"])


def test_authenticated_upload_success_and_metadata(monkeypatch):
    content = f"%PDF upload success {uuid.uuid4().hex}".encode("utf-8")
    embed_calls = patch_pdf_pipeline(monkeypatch)

    with TestClient(app) as client:
        headers, user = login_headers(client, monkeypatch)
        response = client.post(
            "/api/pdfs/upload",
            headers=headers,
            files={"file": ("statement.pdf", content, "application/pdf")},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["document_id"]
    assert body["filename"] == "statement.pdf"
    assert body["status"] == "queued"
    assert body["duplicate"] is False
    assert body["chunks_stored"] == 0
    assert len(embed_calls) == 1

    document = get_document_by_id(body["document_id"], user["user_id"])
    try:
        assert document is not None
        assert document["content_hash"] == body["content_hash"]
        assert document["chunks_stored"] == 1
        assert document["status"] == "indexed"
    finally:
        cleanup_document(body["document_id"], user["user_id"])


def test_unauthenticated_upload_rejected(monkeypatch):
    patch_pdf_pipeline(monkeypatch)

    with TestClient(app) as client:
        response = client.post(
            "/api/pdfs/upload",
            files={"file": ("statement.pdf", b"%PDF unauth", "application/pdf")},
        )

    assert response.status_code == 401


def test_duplicate_upload_reuses_existing_document(monkeypatch):
    content = f"%PDF duplicate {uuid.uuid4().hex}".encode("utf-8")
    embed_calls = patch_pdf_pipeline(monkeypatch)

    with TestClient(app) as client:
        headers, user = login_headers(client, monkeypatch)
        first = client.post(
            "/api/pdfs/upload",
            headers=headers,
            files={"file": ("first.pdf", content, "application/pdf")},
        )
        second = client.post(
            "/api/pdfs/upload",
            headers=headers,
            files={"file": ("second-name.pdf", content, "application/pdf")},
        )

    first_body = first.json()
    second_body = second.json()
    try:
        assert first.status_code == 200
        assert second.status_code == 200
        assert first_body["duplicate"] is False
        assert second_body["duplicate"] is True
        assert second_body["document_id"] == first_body["document_id"]
        assert second_body["content_hash"] == first_body["content_hash"]
        assert len(embed_calls) == 1
    finally:
        cleanup_document(first_body.get("document_id"), user["user_id"])


def test_invalid_file_rejected(monkeypatch):
    patch_pdf_pipeline(monkeypatch)

    with TestClient(app) as client:
        headers, _user = login_headers(client, monkeypatch)
        response = client.post(
            "/api/pdfs/upload",
            headers=headers,
            files={"file": ("notes.txt", b"not a pdf", "text/plain")},
        )

    assert response.status_code == 400
    assert response.json()["detail"] == "Only PDF files are accepted."


def test_enqueue_failure_records_failed_document(monkeypatch):
    content = f"%PDF enqueue failure {uuid.uuid4().hex}".encode("utf-8")
    content_hash = hashlib.sha256(content).hexdigest()
    monkeypatch.setattr(
        "app.api.routes.pdfs.index_pdf_document.apply_async",
        lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("redis unavailable")),
    )

    with TestClient(app) as client:
        headers, user = login_headers(client, monkeypatch)
        response = client.post(
            "/api/pdfs/upload",
            headers=headers,
            files={"file": ("broken.pdf", content, "application/pdf")},
        )

    document = get_document_by_hash(user["user_id"], content_hash)
    try:
        assert response.status_code == 503
        assert response.json()["detail"] == "Background PDF indexing could not be queued."
        assert document is not None
        assert document["status"] == "failed"
        assert document["error_message"] == "Background PDF indexing could not be queued."
    finally:
        if document:
            cleanup_document(document["document_id"], user["user_id"])


def test_worker_indexes_sanitized_chunk_content(monkeypatch):
    document_id = str(uuid.uuid4())
    owner_user_id = "nul-worker-user"
    document = make_document_row(
        document_id=document_id,
        owner_user_id=owner_user_id,
        filename="nul.pdf",
        content_hash="hash",
        total_pages=0,
    )
    embed_calls = []

    def fake_extract(_file_bytes):
        text = "Revenue\x00 was $10 million."
        return ParsedPdf(
            text="Revenue was $10 million.",
            total_pages=1,
            chunks=[
                {
                    "chunk_index": 0,
                    "content": "Revenue was $10 million.",
                    "page_number": 1,
                    "char_start": 0,
                    "char_end": len(text),
                }
            ],
            parser="azure_di",
        )

    def fake_embed(chunks):
        embed_calls.append(list(chunks))
        return [[0.01] * settings.EMBEDDING_DIMENSION for _chunk in chunks]

    monkeypatch.setattr(pdf_indexing_service, "get_document_by_id", lambda *_args: document)
    monkeypatch.setattr(pdf_indexing_service, "load_uploaded_pdf", lambda *_args: b"%PDF")
    monkeypatch.setattr(pdf_indexing_service, "parse_pdf_for_indexing", fake_extract)
    monkeypatch.setattr(pdf_indexing_service, "embed_batch", fake_embed)
    monkeypatch.setattr(pdf_indexing_service, "delete_chunks_by_document", lambda *_args: None)
    monkeypatch.setattr(pdf_indexing_service, "store_chunks", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        pdf_indexing_service,
        "mark_document_indexed",
        lambda **kwargs: {
            **document,
            "total_pages": kwargs["total_pages"],
            "chunks_stored": kwargs["chunks_stored"],
            "status": "indexed",
        },
    )
    monkeypatch.setattr(pdf_indexing_service, "delete_uploaded_pdf", lambda *_args: None)

    result = pdf_indexing_service.index_stored_pdf(document_id, owner_user_id)

    assert result["status"] == "indexed"
    assert embed_calls == [["Revenue was $10 million."]]


def test_embedding_progress_prints_per_chunk(monkeypatch, capsys):
    calls = []

    def fake_embed(chunks):
        calls.append(list(chunks))
        return [[float(len(calls))] * settings.EMBEDDING_DIMENSION]

    monkeypatch.setattr(pdf_indexing_service, "embed_batch", fake_embed)

    embeddings = pdf_indexing_service.embed_chunk_contents_with_progress(
        ["first", "second", "third"]
    )

    output = capsys.readouterr().out

    assert calls == [["first"], ["second"], ["third"]]
    assert len(embeddings) == 3
    assert "Embedding chunk 1/3 remotely via HF API" in output
    assert "Embedding chunk 3/3 remotely via HF API" in output


@pytest.mark.parametrize("status", ["queued", "processing"])
def test_duplicate_in_flight_upload_does_not_enqueue_again(monkeypatch, status):
    existing = make_document_row(
        document_id=str(uuid.uuid4()),
        owner_user_id="duplicate-processing-user",
        filename="first.pdf",
        content_hash="hash",
        total_pages=0,
        status=status,
    )
    queued = []
    monkeypatch.setattr(pdf_routes, "get_document_by_hash", lambda *_args: existing)
    monkeypatch.setattr(
        pdf_routes.index_pdf_document,
        "apply_async",
        lambda *args: queued.append(args),
    )

    response = asyncio.run(
        pdf_routes.upload_pdf(
            file=UploadFile(filename="second.pdf", file=BytesIO(b"%PDF duplicate")),
            auth=SimpleNamespace(user=SimpleNamespace(user_id=existing["owner_user_id"])),
        )
    )

    assert response.document_id == existing["document_id"]
    assert response.status == status
    assert response.duplicate is True
    assert queued == []


def test_same_user_can_queue_three_independent_uploads(monkeypatch):
    owner_user_id = "concurrent-user"
    documents = []
    stored = []
    queued = []

    def fake_queue_document(**kwargs):
        document = make_document_row(**kwargs, status="queued")
        documents.append(document)
        return document

    monkeypatch.setattr(pdf_routes, "get_document_by_hash", lambda *_args: None)
    monkeypatch.setattr(pdf_routes, "queue_document", fake_queue_document)
    monkeypatch.setattr(
        pdf_routes,
        "store_uploaded_pdf",
        lambda owner, document_id, _content: stored.append((owner, document_id)),
    )
    monkeypatch.setattr(
        pdf_routes.index_pdf_document,
        "apply_async",
        lambda *, args, queue: queued.append((args, queue)),
    )

    responses = [
        asyncio.run(
            pdf_routes.upload_pdf(
                file=UploadFile(
                    filename=f"statement-{index}.pdf",
                    file=BytesIO(f"%PDF statement {index}".encode()),
                ),
                auth=SimpleNamespace(user=SimpleNamespace(user_id=owner_user_id)),
            )
        )
        for index in range(3)
    ]

    assert [response.status for response in responses] == ["queued", "queued", "queued"]
    assert len({response.document_id for response in responses}) == 3
    assert len(documents) == 3
    assert len(stored) == 3
    assert queued == [
        ((response.document_id, owner_user_id), "pdf_indexing")
        for response in responses
    ]


def test_worker_does_not_store_vectors_after_processing_document_is_deleted(monkeypatch):
    owner_user_id = "deleted-worker-user"
    document_id = str(uuid.uuid4())
    document = make_document_row(
        document_id=document_id,
        owner_user_id=owner_user_id,
        filename="deleted.pdf",
        content_hash="hash",
        total_pages=0,
    )
    lookups = iter([document, None])
    stored = []
    marked = []

    monkeypatch.setattr(
        pdf_indexing_service,
        "get_document_by_id",
        lambda *_args: next(lookups),
    )
    monkeypatch.setattr(pdf_indexing_service, "load_uploaded_pdf", lambda *_args: b"%PDF")
    monkeypatch.setattr(
        pdf_indexing_service,
        "parse_pdf_for_indexing",
        lambda _bytes: ParsedPdf(
            text="Revenue was $10 million.",
            total_pages=1,
            chunks=[{"chunk_index": 0, "content": "Revenue was $10 million."}],
            parser="azure_di",
        ),
    )
    monkeypatch.setattr(
        pdf_indexing_service,
        "embed_chunk_contents_with_progress",
        lambda _contents: [[0.01] * settings.EMBEDDING_DIMENSION],
    )
    monkeypatch.setattr(
        pdf_indexing_service,
        "store_chunks",
        lambda *_args, **_kwargs: stored.append(True),
    )
    monkeypatch.setattr(
        pdf_indexing_service,
        "mark_document_indexed",
        lambda **_kwargs: marked.append(True),
    )
    monkeypatch.setattr(pdf_indexing_service, "delete_uploaded_pdf", lambda *_args: None)

    result = pdf_indexing_service.index_stored_pdf(document_id, owner_user_id)

    assert result == {"document_id": document_id, "status": "skipped"}
    assert stored == []
    assert marked == []


def test_pdf_list_is_scoped_to_authenticated_user(monkeypatch):
    requested_user_ids = []

    def fake_list_documents(owner_user_id):
        requested_user_ids.append(owner_user_id)
        return [
            {
                "document_id": f"11111111-1111-1111-1111-{owner_user_id[:12]}",
                "filename": f"{owner_user_id}.pdf",
                "content_hash": "hash",
                "total_pages": 1,
                "chunks_stored": 1,
                "status": "indexed",
                "error_message": None,
                "created_at": datetime.datetime(2026, 4, 17, tzinfo=datetime.UTC),
                "updated_at": datetime.datetime(2026, 4, 17, tzinfo=datetime.UTC),
            }
        ]

    monkeypatch.setattr("app.api.routes.pdfs.list_documents", fake_list_documents)

    with TestClient(app) as client:
        first_headers, first_user = login_headers_for(
            client, monkeypatch, "pdf-list-a", "password-a"
        )
        second_headers, second_user = login_headers_for(
            client, monkeypatch, "pdf-list-b", "password-b"
        )
        first_list = client.get("/api/pdfs", headers=first_headers)
        second_list = client.get("/api/pdfs", headers=second_headers)

    assert first_list.status_code == 200
    assert second_list.status_code == 200
    assert requested_user_ids == [first_user["user_id"], second_user["user_id"]]
    assert first_list.json()["documents"][0]["filename"] == f"{first_user['user_id']}.pdf"
    assert second_list.json()["documents"][0]["filename"] == f"{second_user['user_id']}.pdf"


def test_delete_pdf_removes_user_scoped_document_and_vectors(monkeypatch):
    document_id = str(uuid.uuid4())
    deleted_chunks = []
    deleted_documents = []
    deleted_extractions = []
    deleted_uploads = []

    def fake_get_document_by_id(requested_document_id, owner_user_id):
        if requested_document_id == document_id:
            return {
                "document_id": document_id,
                "owner_user_id": owner_user_id,
                "filename": "delete-me.pdf",
            }
        return None

    monkeypatch.setattr("app.api.routes.pdfs.get_document_by_id", fake_get_document_by_id)
    monkeypatch.setattr(
        "app.api.routes.pdfs.delete_chunks_by_document",
        lambda requested_document_id, owner_user_id: deleted_chunks.append(
            (requested_document_id, owner_user_id)
        ),
    )
    monkeypatch.setattr(
        "app.api.routes.pdfs.delete_document",
        lambda requested_document_id, owner_user_id: deleted_documents.append(
            (requested_document_id, owner_user_id)
        ),
    )
    monkeypatch.setattr(
        "app.api.routes.pdfs.delete_extraction",
        lambda requested_document_id, owner_user_id: deleted_extractions.append(
            (requested_document_id, owner_user_id)
        ),
    )
    monkeypatch.setattr(
        "app.api.routes.pdfs.delete_uploaded_pdf",
        lambda owner_user_id, requested_document_id: deleted_uploads.append(
            (owner_user_id, requested_document_id)
        ),
    )

    with TestClient(app) as client:
        headers, user = login_headers_for(client, monkeypatch, "delete-pdf-user", "password")
        response = client.delete(f"/api/pdfs/{document_id}", headers=headers)

    assert response.status_code == 200
    assert response.json()["document_id"] == document_id
    assert deleted_chunks == [(document_id, user["user_id"])]
    assert deleted_extractions == [(document_id, user["user_id"])]
    assert deleted_documents == [(document_id, user["user_id"])]
    assert deleted_uploads == [(user["user_id"], document_id)]


def test_delete_pdf_returns_404_for_missing_user_document(monkeypatch):
    monkeypatch.setattr(
        "app.api.routes.pdfs.get_document_by_id",
        lambda _document_id, _owner_user_id: None,
    )

    with TestClient(app) as client:
        headers, _user = login_headers_for(client, monkeypatch, "missing-pdf-user", "password")
        response = client.delete(f"/api/pdfs/{uuid.uuid4()}", headers=headers)

    assert response.status_code == 404
    assert response.json()["detail"] == "PDF not found."


def test_pdf_list_reload_reflects_delete(monkeypatch):
    first_document_id = str(uuid.uuid4())
    second_document_id = str(uuid.uuid4())
    documents_by_owner = {}

    def make_document(document_id, owner_user_id, filename):
        return {
            "document_id": document_id,
            "owner_user_id": owner_user_id,
            "filename": filename,
            "content_hash": document_id,
            "total_pages": 1,
            "chunks_stored": 1,
            "status": "indexed",
            "error_message": None,
            "created_at": datetime.datetime(2026, 4, 17, tzinfo=datetime.UTC),
            "updated_at": datetime.datetime(2026, 4, 17, tzinfo=datetime.UTC),
        }

    def fake_list_documents(owner_user_id):
        if owner_user_id not in documents_by_owner:
            documents_by_owner[owner_user_id] = [
                make_document(first_document_id, owner_user_id, "first.pdf"),
                make_document(second_document_id, owner_user_id, "second.pdf"),
            ]
        return list(documents_by_owner[owner_user_id])

    def fake_get_document_by_id(document_id, owner_user_id):
        return next(
            (
                document
                for document in fake_list_documents(owner_user_id)
                if document["document_id"] == document_id
            ),
            None,
        )

    def fake_delete_document(document_id, owner_user_id):
        documents_by_owner[owner_user_id] = [
            document
            for document in fake_list_documents(owner_user_id)
            if document["document_id"] != document_id
        ]

    deleted_chunks = []
    deleted_extractions = []
    monkeypatch.setattr("app.api.routes.pdfs.list_documents", fake_list_documents)
    monkeypatch.setattr("app.api.routes.pdfs.get_document_by_id", fake_get_document_by_id)
    monkeypatch.setattr("app.api.routes.pdfs.delete_document", fake_delete_document)
    monkeypatch.setattr(
        "app.api.routes.pdfs.delete_chunks_by_document",
        lambda document_id, owner_user_id: deleted_chunks.append((document_id, owner_user_id)),
    )
    monkeypatch.setattr(
        "app.api.routes.pdfs.delete_extraction",
        lambda document_id, owner_user_id: deleted_extractions.append((document_id, owner_user_id)),
    )

    with TestClient(app) as client:
        headers, user = login_headers_for(client, monkeypatch, "reload-pdf-user", "password")
        initial_list = client.get("/api/pdfs", headers=headers)
        delete_response = client.delete(f"/api/pdfs/{first_document_id}", headers=headers)
        reloaded_list = client.get("/api/pdfs", headers=headers)

    assert initial_list.status_code == 200
    assert {
        document["document_id"]
        for document in initial_list.json()["documents"]
    } == {first_document_id, second_document_id}
    assert delete_response.status_code == 200
    assert deleted_chunks == [(first_document_id, user["user_id"])]
    assert deleted_extractions == [(first_document_id, user["user_id"])]
    assert {
        document["document_id"]
        for document in reloaded_list.json()["documents"]
    } == {second_document_id}


def login_headers(client: TestClient, monkeypatch):
    return login_headers_for(client, monkeypatch, "upload-user", "upload-password")


def login_headers_for(client: TestClient, monkeypatch, username: str, password: str):
    email = email_for(username)
    try:
        register_user(email, password)
    except Exception:
        pass

    response = client.post(
        "/api/auth/login",
        json={"email": email, "password": password},
    )
    body = response.json()
    return {"Authorization": f"Bearer {body['access_token']}"}, body["user"]


def email_for(name: str) -> str:
    if "@" in name:
        return name
    return f"{name}@example.com"


def parsed_pdf_for_chunking_mode() -> ParsedPdf:
    return ParsedPdf(
        text="Statement of Financial Position\nCurrent assets include cash.\nCash was RM 10.",
        total_pages=1,
        chunks=[
            {
                "chunk_index": 0,
                "content": "Statement of Financial Position",
                "source_type": "heading",
                "section_heading": "Statement of Financial Position",
                "page_number": 1,
            },
            {
                "chunk_index": 1,
                "content": "Current assets include cash.",
                "source_type": "paragraph",
                "section_heading": "Statement of Financial Position",
                "page_number": 1,
            },
            {
                "chunk_index": 2,
                "content": "Cash was RM 10.",
                "source_type": "paragraph",
                "section_heading": "Statement of Financial Position",
                "page_number": 1,
            },
        ],
        parser="azure_di",
    )


def patch_pdf_pipeline(monkeypatch):
    embed_calls = []

    def fake_extract(_file_bytes):
        return ParsedPdf(
            text="Revenue was $10 million.",
            total_pages=1,
            chunks=[
                {
                    "chunk_index": 0,
                    "content": "Revenue was $10 million.",
                    "page_number": 1,
                    "char_start": 0,
                    "char_end": 24,
                }
            ],
            parser="azure_di",
        )

    def fake_embed(chunks):
        embed_calls.append(list(chunks))
        return [[0.01] * settings.EMBEDDING_DIMENSION for _chunk in chunks]

    monkeypatch.setattr("app.services.pdf_indexing_service.parse_pdf_for_indexing", fake_extract)
    monkeypatch.setattr("app.services.pdf_indexing_service.embed_batch", fake_embed)
    monkeypatch.setattr(
        "app.api.routes.pdfs.index_pdf_document.apply_async",
        lambda *, args, queue: worker_tasks.index_pdf_document.run(*args),
    )
    return embed_calls


def cleanup_document(document_id: str | None, user_id: str):
    if not document_id:
        return
    delete_chunks_by_document(document_id, user_id)
    delete_extraction(document_id, user_id)
    pdf_routes.delete_uploaded_pdf(user_id, document_id)
    delete_document(document_id, user_id)


def make_document_row(
    document_id: str,
    owner_user_id: str,
    filename: str,
    content_hash: str,
    total_pages: int,
    status: str = "processing",
):
    return {
        "document_id": document_id,
        "owner_user_id": owner_user_id,
        "filename": filename,
        "content_hash": content_hash,
        "total_pages": total_pages,
        "chunks_stored": 0,
        "status": status,
        "error_message": None,
    }
