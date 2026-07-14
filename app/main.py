from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import admin, auth, calculator, chat, pdfs, search
from app.core.config import (
    CORRECTIVE_RETRIEVAL_STATUS,
    FINANCIAL_CHUNKING_IMPLEMENTATION,
    RAG_PIPELINE_IMPLEMENTATION,
    settings,
)
from app.core.logging_config import configure_application_logging
from app.db.connection import close_pool
from app.db.document_store import create_documents_table
from app.db.extraction_store import create_extractions_table
from app.db.user_store import create_users_table
from app.db.vector_store import create_table
from app.services.observability import log_event


configure_application_logging(settings.LOG_LEVEL)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.database_ready = False
    app.state.database_error = None
    log_event(
        logger,
        "app.runtime_configuration",
        rag_pipeline=RAG_PIPELINE_IMPLEMENTATION,
        financial_chunking=FINANCIAL_CHUNKING_IMPLEMENTATION,
        corrective_retrieval=CORRECTIVE_RETRIEVAL_STATUS,
        embedding_model=settings.embedding_model_id,
        embedding_dimension=settings.embedding_dimension,
        log_level=settings.LOG_LEVEL,
    )

    try:
        create_users_table()
        create_documents_table()
        create_extractions_table()
        create_table()
        app.state.database_ready = True
        print("Database table ready.")
    except Exception as exc:
        app.state.database_error = str(exc)
        print(f"WARN: Database is unavailable; DB-backed routes may fail: {exc}")

    yield

    close_pool()
    print("App shutting down.")


app = FastAPI(
    title="FinDoc Copilot API",
    description="AI-powered financial PDF question answering",
    version="0.1.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:5174"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "message": "FinDoc Copilot is running",
        "database": {
            "ready": getattr(app.state, "database_ready", False),
            "error": getattr(app.state, "database_error", None),
        },
    }


app.include_router(pdfs.router, prefix="/api/pdfs", tags=["PDF"])
app.include_router(search.router, prefix="/api", tags=["Search"])
app.include_router(chat.router, prefix="/api/chat", tags=["Chat"])
app.include_router(auth.router, prefix="/api/auth", tags=["Auth"])
app.include_router(admin.router, prefix="/api/admin", tags=["Admin"])
app.include_router(calculator.router, prefix="/api/calculator", tags=["Calculator"])
