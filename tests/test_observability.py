import json
import logging

from fastapi.testclient import TestClient

from app.core.config import settings
from app.core.logging_config import CONSOLE_HANDLER_NAME, configure_application_logging
from app.evaluation.retrieval_answer_eval import run_evaluation
from app.main import app
from app.services.auth_service import register_user
from app.services.observability import log_event
from scripts.local_smoke import run_smoke


def test_log_event_emits_structured_json(caplog):
    logger = logging.getLogger("tests.observability")

    with caplog.at_level(logging.INFO, logger="tests.observability"):
        log_event(logger, "example.event", user_id="user-1", status="ok")

    payload = json.loads(caplog.records[-1].message)
    assert payload == {
        "event": "example.event",
        "status": "ok",
        "user_id": "user-1",
    }


def test_application_logging_configures_info_console_output(caplog):
    configure_application_logging("INFO")
    root_logger = logging.getLogger()
    assert root_logger.level <= logging.INFO
    assert any(handler.name == CONSOLE_HANDLER_NAME for handler in root_logger.handlers)

    logger = logging.getLogger("app.api.routes.chat")
    with caplog.at_level(logging.INFO, logger="app.api.routes.chat"):
        log_event(
            logger,
            "chat.financial_analysis_generation_started",
            financial_intent="single_doc_analysis",
            paired_metrics_found=2,
            generation_called=True,
            fallback_reason=None,
        )

    payload = json.loads(caplog.records[-1].message)
    assert payload["event"] == "chat.financial_analysis_generation_started"
    assert payload["generation_called"] is True
    assert "content" not in payload
    assert "embedding" not in payload


def test_runtime_configuration_is_logged_at_fastapi_startup(caplog):
    with caplog.at_level(logging.INFO, logger="app.main"):
        with TestClient(app):
            pass

    events = [json.loads(record.message) for record in caplog.records]
    runtime_event = next(event for event in events if event["event"] == "app.runtime_configuration")
    assert set(runtime_event) == {
        "event",
        "rag_pipeline",
        "financial_chunking",
        "corrective_retrieval",
        "embedding_model",
        "embedding_dimension",
        "log_level",
    }
    assert runtime_event["rag_pipeline"] == "corrective_v84"
    assert runtime_event["financial_chunking"] == "financial_chunking_v2"
    assert runtime_event["corrective_retrieval"] == "enabled"
    assert runtime_event["embedding_model"] == "Qwen/Qwen3-Embedding-8B"
    assert runtime_event["embedding_dimension"] == 4096


def test_auth_login_failure_is_observable(monkeypatch, caplog):
    _ = monkeypatch

    with caplog.at_level(logging.WARNING, logger="app.api.routes.auth"):
        with TestClient(app) as client:
            response = client.post(
                "/api/auth/login",
                json={"email": "obs-user@example.com", "password": "wrong"},
            )

    assert response.status_code == 401
    events = [json.loads(record.message) for record in caplog.records]
    assert any(event["event"] == "auth.login_failed" for event in events)


def test_calculator_failure_is_observable(monkeypatch, caplog):
    _ = monkeypatch
    email = "calc-obs-user@example.com"
    try:
        register_user(email, "calc-obs-password")
    except Exception:
        pass

    with caplog.at_level(logging.WARNING, logger="app.api.routes.calculator"):
        with TestClient(app) as client:
            login = client.post(
                "/api/auth/login",
                json={"email": email, "password": "calc-obs-password"},
            )
            token = login.json()["access_token"]
            response = client.post(
                "/api/calculator/calculate",
                headers={"Authorization": f"Bearer {token}"},
                json={"operation": "divide", "operands": ["1", "0"]},
            )

    assert response.status_code == 400
    events = [json.loads(record.message) for record in caplog.records]
    assert any(
        event["event"] == "calculator.failed"
        and event["operation"] == "divide"
        and "zero" in event["reason"]
        for event in events
    )


def test_retrieval_answer_evaluation_fixture_passes():
    report = run_evaluation()

    assert report["case_count"] == 3
    assert report["failed"] == 0
    assert {result["id"] for result in report["results"]} == {
        "strong_total_assets",
        "broad_summary",
        "weak_unrelated",
    }


def test_local_smoke_path_runs(monkeypatch):
    monkeypatch.setattr(settings, "AUTH_ADMIN_EMAIL", "admin@app.my")
    monkeypatch.setattr(settings, "AUTH_ADMIN_PASSWORD", "p@ssw0rd")
    monkeypatch.setattr(settings, "AUTH_ADMIN_PASSWORD_HASH", "")

    report = run_smoke()

    assert report["passed"] is True
    assert {"health", "auth_login", "auth_me", "calculator_decimal_add"} <= {
        check["name"] for check in report["checks"]
    }
