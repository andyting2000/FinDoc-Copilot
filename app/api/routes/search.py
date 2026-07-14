# DEBUG ONLY — exposes raw vector search results.
# Remove or protect with auth before any public deployment.

import logging

from fastapi import APIRouter, Depends, HTTPException
from app.schemas.chat import SearchRequest, SearchResponse
from app.services.embedding_service import embed_text
from app.db.vector_store import search_hybrid_chunk_records
from app.services.auth_service import AuthContext, require_normal_user
from app.services.observability import log_event

router = APIRouter()
logger = logging.getLogger(__name__)


@router.post("/search", response_model=SearchResponse)
def vector_search(
    request: SearchRequest,
    auth: AuthContext = Depends(require_normal_user),
):
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    query_embedding = embed_text(request.query)

    if query_embedding is None:
        log_event(
            logger,
            "search.embedding_failed",
            logging.ERROR,
            user_id=auth.user.user_id,
            filename=request.filename,
            document_id=request.document_id,
        )
        raise HTTPException(
            status_code=502,
            detail="Embedding service failed. Check your HF_TOKEN."
        )

    results = search_hybrid_chunk_records(
        query=request.query,
        query_embedding=query_embedding,
        filename=request.filename,
        top_k=request.top_k,
        owner_user_id=auth.user.user_id,
        document_id=request.document_id or None,
    )

    if not results:
        log_event(
            logger,
            "search.no_results",
            user_id=auth.user.user_id,
            filename=request.filename,
            document_id=request.document_id,
            top_k=request.top_k,
        )
        return {
            "query": request.query,
            "filename": request.filename,
            "top_k": request.top_k,
            "retrieval": "hybrid_rrf_bm25_vector",
            "results": [],
            "message": "No matching chunks found. Check the filename is correct."
        }

    log_event(
        logger,
        "search.succeeded",
        user_id=auth.user.user_id,
        filename=request.filename,
        document_id=request.document_id,
        top_k=request.top_k,
        result_count=len(results),
    )
    return {
        "query": request.query,
        "filename": request.filename,
        "top_k": request.top_k,
        "retrieval": "hybrid_rrf_bm25_vector",
        "results": [_search_result(result) for result in results],
    }


def _search_result(result: dict) -> dict:
    return {
        "content": result["content"],
        "source": {
            "document_id": result["document_id"],
            "filename": result["filename"],
            "chunk_index": result["chunk_index"],
            "page_number": result["page_number"],
            "char_start": result["char_start"],
            "char_end": result["char_end"],
        },
        "scores": {
            "hybrid_score": result.get("hybrid_score", 0),
            "vector_score": result.get("vector_score"),
            "keyword_score": result.get("keyword_score"),
            "vector_rank": result.get("vector_rank"),
            "keyword_rank": result.get("keyword_rank"),
        },
    }
