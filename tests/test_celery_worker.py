from pathlib import Path

import run_celery_worker
from app.core.config import Settings, settings
from app.services.upload_storage import (
    delete_uploaded_pdf,
    delete_uploaded_pdfs_by_owner,
    get_uploaded_pdf_path,
    load_uploaded_pdf,
    store_uploaded_pdf,
)
from app.worker import tasks as worker_tasks
from app.worker.celery_app import (
    PDF_INDEXING_QUEUE,
    PDF_INDEXING_TASK,
    celery_app,
)


def test_celery_settings_fall_back_to_redis_url_and_local_default():
    redis_settings = Settings(
        HF_TOKEN="token",
        POSTGRES_URL="postgresql://postgres:password@localhost:5432/findoc_db",
        REDIS_URL="redis://localhost:6379/4",
        _env_file=None,
    )
    default_settings = Settings(
        HF_TOKEN="token",
        POSTGRES_URL="postgresql://postgres:password@localhost:5432/findoc_db",
        REDIS_URL="",
        _env_file=None,
    )

    assert redis_settings.celery_broker_url == "redis://localhost:6379/4"
    assert redis_settings.celery_result_backend == "redis://localhost:6379/4"
    assert redis_settings.celery_broker_url_source == "REDIS_URL"
    assert default_settings.celery_broker_url == "redis://localhost:6379/0"
    assert default_settings.celery_result_backend == "redis://localhost:6379/0"


def test_root_worker_runner_uses_solo_pool_and_redacts_broker_credentials(
    monkeypatch,
    capsys,
):
    worker_calls = []
    events = []
    monkeypatch.setattr(
        run_celery_worker.celery_app,
        "worker_main",
        lambda args: worker_calls.append(args),
    )
    monkeypatch.setattr(
        run_celery_worker.settings,
        "CELERY_BROKER_URL",
        "redis://worker-user:worker-password@localhost:6379/0",
    )
    monkeypatch.setattr(
        run_celery_worker,
        "log_event",
        lambda _logger, event, *args, **fields: events.append((event, fields)),
    )

    run_celery_worker.main()

    output = capsys.readouterr().out
    assert "Celery app: findoc_copilot" in output
    assert "Pool mode: solo" in output
    assert "Consumed queues: pdf_indexing" in output
    assert "Financial chunking: financial_chunking_v2" in output
    assert "RAG pipeline: corrective_v84" in output
    assert "Corrective retrieval: enabled" in output
    assert "Embedding model: Qwen/Qwen3-Embedding-8B" in output
    assert "Embedding dimension: 4096" in output
    assert "redis://localhost:6379/0" in output
    assert "source: CELERY_BROKER_URL" in output
    assert "worker-user" not in output
    assert "worker-password" not in output
    assert events == [
        (
            "worker.starting",
            {
                "celery_app": "findoc_copilot",
                "broker": "redis://localhost:6379/0",
                "financial_chunking": "financial_chunking_v2",
                "rag_pipeline": "corrective_v84",
                "corrective_retrieval": "enabled",
                "embedding_model": "Qwen/Qwen3-Embedding-8B",
                "embedding_dimension": 4096,
                "celery_broker_url_source": "CELERY_BROKER_URL",
                "pool_mode": "solo",
                "consumed_queues": ["pdf_indexing"],
            },
        )
    ]
    assert worker_calls == [
        ["worker", "--pool=solo", "--queues", "pdf_indexing", "-l", "info"]
    ]


def test_pdf_indexing_task_routes_to_dedicated_queue():
    assert celery_app.conf.task_routes[PDF_INDEXING_TASK] == {
        "queue": PDF_INDEXING_QUEUE,
    }


def test_pdf_indexing_task_transitions_to_processing_and_logs_start(monkeypatch):
    document_id = "11111111-1111-1111-1111-111111111111"
    owner_user_id = "owner-user"
    events = []
    monkeypatch.setattr(
        worker_tasks,
        "mark_document_processing",
        lambda requested_document, requested_owner: {
            "document_id": requested_document,
            "owner_user_id": requested_owner,
            "filename": "statement.pdf",
            "status": "processing",
        },
    )
    monkeypatch.setattr(
        worker_tasks,
        "index_stored_pdf",
        lambda requested_document, requested_owner: {
            "document_id": requested_document,
            "owner_user_id": requested_owner,
            "status": "indexed",
        },
    )
    monkeypatch.setattr(
        worker_tasks,
        "log_event",
        lambda _logger, event, *args, **fields: events.append((event, fields)),
    )

    result = worker_tasks.index_pdf_document.run(document_id, owner_user_id)

    assert result["status"] == "indexed"
    assert events == [
        (
            "pdf.indexing_started",
            {
                "user_id": owner_user_id,
                "document_id": document_id,
                "filename": "statement.pdf",
                "queue_name": "pdf_indexing",
            },
        )
    ]


def test_failed_pdf_task_does_not_prevent_later_task_execution(monkeypatch):
    owner_user_id = "owner-user"
    processed = []
    monkeypatch.setattr(
        worker_tasks,
        "mark_document_processing",
        lambda document_id, requested_owner: {
            "document_id": document_id,
            "owner_user_id": requested_owner,
            "filename": f"{document_id}.pdf",
            "status": "processing",
        },
    )

    def fake_index(document_id, _owner_user_id):
        processed.append(document_id)
        if document_id == "document-b":
            raise RuntimeError("controlled failure")
        return {"document_id": document_id, "status": "indexed"}

    monkeypatch.setattr(worker_tasks, "index_stored_pdf", fake_index)
    monkeypatch.setattr(worker_tasks, "log_event", lambda *_args, **_kwargs: None)

    assert worker_tasks.index_pdf_document.run("document-a", owner_user_id)["status"] == "indexed"
    try:
        worker_tasks.index_pdf_document.run("document-b", owner_user_id)
    except RuntimeError:
        pass
    assert worker_tasks.index_pdf_document.run("document-c", owner_user_id)["status"] == "indexed"
    assert processed == ["document-a", "document-b", "document-c"]


def test_upload_storage_persists_loads_and_deletes_pdf(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "PDF_UPLOAD_STORAGE_PATH", str(tmp_path))
    owner_user_id = "owner-user"
    document_id = "11111111-1111-1111-1111-111111111111"

    path = store_uploaded_pdf(owner_user_id, document_id, b"%PDF stored")

    assert path == Path(tmp_path) / owner_user_id / f"{document_id}.pdf"
    assert load_uploaded_pdf(owner_user_id, document_id) == b"%PDF stored"

    delete_uploaded_pdf(owner_user_id, document_id)

    assert not path.exists()
    assert not path.parent.exists()


def test_upload_storage_deletes_all_owner_files(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "PDF_UPLOAD_STORAGE_PATH", str(tmp_path))
    owner_user_id = "owner-user"
    first_document_id = "11111111-1111-1111-1111-111111111111"
    second_document_id = "22222222-2222-2222-2222-222222222222"
    store_uploaded_pdf(owner_user_id, first_document_id, b"%PDF first")
    store_uploaded_pdf(owner_user_id, second_document_id, b"%PDF second")

    delete_uploaded_pdfs_by_owner(owner_user_id)

    assert not get_uploaded_pdf_path(owner_user_id, first_document_id).exists()
    assert not get_uploaded_pdf_path(owner_user_id, second_document_id).exists()
