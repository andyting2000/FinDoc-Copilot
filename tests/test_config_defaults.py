import os
import re
import subprocess
import sys
from pathlib import Path

from app.core.config import (
    CORRECTIVE_RETRIEVAL_STATUS,
    FINANCIAL_CHUNKING_IMPLEMENTATION,
    RAG_PIPELINE_IMPLEMENTATION,
    Settings,
)


def test_settings_load_with_simplified_env():
    settings = Settings(
        HF_TOKEN="token",
        POSTGRES_URL="postgresql://postgres:password@localhost:5432/findoc_db",
        REDIS_URL="redis://localhost:6379",
        AUTH_ADMIN_EMAIL="admin@app.my",
        AUTH_ADMIN_PASSWORD_HASH="pbkdf2_sha256$1$2$3",
        AUTH_SESSION_TTL_SECONDS=3600,
        E2E_TEST_MODE=True,
        _env_file=None,
    )

    assert settings.hf_token == "token"
    assert settings.embedding_model_id == "Qwen/Qwen3-Embedding-8B"
    assert settings.embedding_dimension == 4096
    assert settings.EMBEDDING_BATCH_SIZE == 8
    assert settings.EMBEDDING_TIMEOUT_SECONDS == 60
    assert settings.EMBEDDING_TRUNCATE is True
    assert not hasattr(settings, "FINANCIAL_CHUNKING_MODE")
    assert not hasattr(settings, "RAG_PIPELINE_MODE")
    assert not hasattr(settings, "CORRECTIVE_RETRIEVAL_ENABLED")
    assert settings.LLM_PROVIDER == "auto"
    assert settings.LLM_MODEL == "Qwen/Qwen3-235B-A22B-Instruct-2507"
    assert settings.MEMORY_MAX_ITEMS == 20
    assert settings.MEMORY_RECALL_LIMIT == 3
    assert settings.DOCUMENT_PARSER == "azure_di"
    assert settings.AZURE_DI_MODEL == "prebuilt-layout"
    assert settings.AZURE_DI_API_VERSION == "2024-11-30"
    assert settings.AZURE_DI_OUTPUT_FORMAT == "markdown"
    assert settings.celery_broker_url == "redis://localhost:6379"
    assert settings.celery_result_backend == "redis://localhost:6379"
    assert settings.celery_broker_url_source == "REDIS_URL"


def test_settings_loads_hf_token_alias():
    settings = Settings(
        HF_TOKEN="alias-token",
        POSTGRES_URL="postgresql://postgres:password@localhost:5432/findoc_db",
        _env_file=None,
    )

    assert settings.hf_token == "alias-token"


def test_settings_env_file_is_project_root_env():
    env_file = Path(Settings.model_config["env_file"])

    assert env_file.is_absolute()
    assert env_file.name == ".env"
    assert env_file.parent == Path(__file__).resolve().parents[1]


def test_removed_architecture_selectors_cannot_change_fixed_runtime(monkeypatch):
    monkeypatch.setenv("FINANCIAL_CHUNKING_MODE", "legacy")
    monkeypatch.setenv("CORRECTIVE_RETRIEVAL_ENABLED", "false")

    for stale_pipeline in ("simple_hybrid", "stable_v31"):
        monkeypatch.setenv("RAG_PIPELINE_MODE", stale_pipeline)
        settings = Settings(
            HF_TOKEN="token",
            POSTGRES_URL="postgresql://postgres:password@localhost:5432/findoc_db",
            _env_file=None,
        )
        assert not hasattr(settings, "FINANCIAL_CHUNKING_MODE")
        assert not hasattr(settings, "RAG_PIPELINE_MODE")
        assert not hasattr(settings, "CORRECTIVE_RETRIEVAL_ENABLED")
    assert FINANCIAL_CHUNKING_IMPLEMENTATION == "financial_chunking_v2"
    assert RAG_PIPELINE_IMPLEMENTATION == "corrective_v84"
    assert CORRECTIVE_RETRIEVAL_STATUS == "enabled"


def test_env_example_exposes_only_user_facing_variables():
    content = Path(".env.example").read_text(encoding="utf-8")
    documented = re.findall(r"^([A-Z0-9_]+)=", content, flags=re.MULTILINE)

    assert documented == [
        "HF_TOKEN",
        "EMBEDDING_PROVIDER",
        "EMBEDDING_MODEL_ID",
        "EMBEDDING_API_BASE",
        "EMBEDDING_DIM",
        "LOG_LEVEL",
        "LLM_PROVIDER",
        "LLM_MODEL",
        "E2E_TEST_MODE",
        "POSTGRES_URL",
        "REDIS_URL",
        "CELERY_BROKER_URL",
        "CELERY_RESULT_BACKEND",
        "AUTH_ADMIN_EMAIL",
        "AUTH_ADMIN_PASSWORD",
        "AUTH_ADMIN_PASSWORD_HASH",
        "AUTH_SESSION_TTL_SECONDS",
        "DOCUMENT_PARSER",
        "AZURE_DI_ENDPOINT",
        "AZURE_DI_KEY",
        "AZURE_DI_MODEL",
        "AZURE_DI_API_VERSION",
        "AZURE_DI_OUTPUT_FORMAT",
    ]


def test_setup_docs_do_not_document_legacy_hf_api_token():
    legacy_token_name = "HF_" + "API_TOKEN"
    for path in [Path("README.md"), Path(".env.example")]:
        assert legacy_token_name not in path.read_text(encoding="utf-8")


def test_private_env_file_is_ignored():
    ignored = {
        line.strip()
        for line in Path(".gitignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }

    assert ".env" in ignored


def test_app_startup_does_not_crash_when_hf_token_is_set():
    env = os.environ.copy()
    env["HF_TOKEN"] = "startup-token"
    env["POSTGRES_URL"] = "postgresql://postgres:password@localhost:5432/findoc_db"
    env["FINANCIAL_CHUNKING_MODE"] = "legacy"
    env["RAG_PIPELINE_MODE"] = "simple_hybrid"
    env["CORRECTIVE_RETRIEVAL_ENABLED"] = "false"

    result = subprocess.run(
        [sys.executable, "-c", "from app.main import app; print(app.title)"],
        capture_output=True,
        env=env,
        text=True,
        timeout=30,
    )

    assert result.returncode == 0, result.stderr
    assert "FinDoc Copilot API" in result.stdout
