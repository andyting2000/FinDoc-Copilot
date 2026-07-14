from typing import Literal
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / ".env"
FINANCIAL_CHUNKING_IMPLEMENTATION = "financial_chunking_v2"
RAG_PIPELINE_IMPLEMENTATION = "corrective_v84"
CORRECTIVE_RETRIEVAL_STATUS = "enabled"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(ENV_FILE),
        env_file_encoding="utf-8-sig",
    )

    hf_token: str | None = Field(default=None, validation_alias="HF_TOKEN")
    EMBEDDING_PROVIDER: str = "hf_inference"
    EMBEDDING_MODEL_ID: str = "Qwen/Qwen3-Embedding-8B"
    EMBEDDING_MODEL: str = ""
    EMBEDDING_API_BASE: str = "https://api-inference.huggingface.co"
    EMBEDDING_DIM: int = 4096
    EMBEDDING_DIMENSION: int = 4096
    EMBEDDING_BATCH_SIZE: int = 8
    EMBEDDING_TIMEOUT_SECONDS: int = 60
    EMBEDDING_TRUNCATE: bool = True
    LOG_LEVEL: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    LLM_PROVIDER: str = "auto"
    LLM_MODEL: str = "Qwen/Qwen3-235B-A22B-Instruct-2507"
    E2E_TEST_MODE: bool = False
    POSTGRES_URL: str
    REDIS_URL: str = "redis://localhost:6379"
    CELERY_BROKER_URL: str = ""
    CELERY_RESULT_BACKEND: str = ""
    PDF_UPLOAD_STORAGE_PATH: str = "storage/uploads"
    AUTH_ADMIN_EMAIL: str = "admin@app.my"
    AUTH_ADMIN_PASSWORD: str = "p@ssw0rd"
    AUTH_ADMIN_PASSWORD_HASH: str = ""
    AUTH_USERNAME: str = ""
    AUTH_PASSWORD: str = ""
    AUTH_PASSWORD_HASH: str = ""
    AUTH_SESSION_TTL_SECONDS: int = 60 * 60 * 24
    MEMORY_MAX_ITEMS: int = 20
    MEMORY_RECALL_LIMIT: int = 3
    DOCUMENT_PARSER: str = "azure_di"
    AZURE_DI_ENDPOINT: str = ""
    AZURE_DI_KEY: str = ""
    AZURE_DI_MODEL: str = "prebuilt-layout"
    AZURE_DI_API_VERSION: str = "2024-11-30"
    AZURE_DI_OUTPUT_FORMAT: str = "markdown"

    @property
    def embedding_model_id(self) -> str:
        return self.EMBEDDING_MODEL_ID or self.EMBEDDING_MODEL

    @property
    def embedding_dimension(self) -> int:
        return self.EMBEDDING_DIM or self.EMBEDDING_DIMENSION

    @property
    def celery_broker_url(self) -> str:
        return self.CELERY_BROKER_URL or self.REDIS_URL or "redis://localhost:6379/0"

    @property
    def celery_result_backend(self) -> str:
        return self.CELERY_RESULT_BACKEND or self.REDIS_URL or "redis://localhost:6379/0"

    @property
    def celery_broker_url_source(self) -> str:
        if self.CELERY_BROKER_URL:
            return "CELERY_BROKER_URL"
        if self.REDIS_URL:
            return "REDIS_URL"
        return "default redis://localhost:6379/0"


settings = Settings()
from app.core.hf_auth import ensure_hf_token_env, log_hf_auth_status_once

ensure_hf_token_env()
log_hf_auth_status_once()
