from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.config import (  # noqa: E402
    FINANCIAL_CHUNKING_IMPLEMENTATION,
    settings,
)
from app.db.document_store import list_documents  # noqa: E402
from app.db.vector_store import (  # noqa: E402
    count_chunks_by_document,
    replace_chunks_for_document_atomic,
)
from app.evaluation.pdf_extraction_snapshots import (  # noqa: E402
    AZURE_DI_PARSE_SNAPSHOT_JSON,
    load_parse_snapshot,
    parsed_pdf_from_parse_snapshot,
)
from app.schemas.auth import validate_email_like  # noqa: E402
from app.services.embedding_service import embed_batch  # noqa: E402
from app.services.financial_chunking import build_financial_chunks_v2  # noqa: E402

from scripts.audit_financial_chunks import (  # noqa: E402
    AuditDocument,
    summarize_document,
)


EXPECTED_EVALUATION_FILENAMES = {
    "BEZLIFE MARKETING SDN BHD.pdf",
    "FINE BATIK SDN BHD.pdf",
    "AGENSI PEKERJAAN INFO HOUSE.pdf",
    "AGENSI PEKERJAAN JCONNECTOR.pdf",
    "RAHSIA HERBAL SDN BHD.pdf",
    "Shield-Plus.pdf",
}


class ReindexBlocked(RuntimeError):
    pass


@dataclass(frozen=True)
class ParseCacheTarget:
    company_folder: str
    filename: str
    path: Path
    total_pages: int
    chunks: list[dict[str, Any]]


@dataclass(frozen=True)
class ResolvedTarget:
    parse_cache: ParseCacheTarget
    document: dict[str, Any]


EmbeddingRunner = Callable[[list[str]], list[list[float]]]
ReplacementRunner = Callable[..., int]


def resolve_owner_user_id(owner_email: str) -> str:
    normalized_email = validate_email_like(owner_email)
    from app.db.user_store import list_users

    matches = [
        user
        for user in list_users()
        if str(user.get("username") or "").strip().lower() == normalized_email
    ]
    if not matches:
        raise ReindexBlocked(f"Owner email not found: {normalized_email}")
    if len(matches) > 1:
        raise ReindexBlocked(f"Owner email resolves ambiguously: {normalized_email}")
    owner_user_id = str(matches[0].get("user_id") or "").strip()
    if not owner_user_id:
        raise ReindexBlocked(f"Owner email has no user_id: {normalized_email}")
    return owner_user_id


def load_parse_cache_targets(
    parse_cache_root: Path,
    *,
    document_name: str | None = None,
) -> list[ParseCacheTarget]:
    if not parse_cache_root.exists():
        raise ReindexBlocked(f"Parse cache root does not exist: {parse_cache_root}")
    targets = []
    for path in sorted(parse_cache_root.glob(f"*/{AZURE_DI_PARSE_SNAPSHOT_JSON}")):
        snapshot = load_parse_snapshot(path)
        filename = str(snapshot.get("source_pdf_filename") or "").strip()
        if not filename:
            raise ReindexBlocked(f"Parse cache has no source_pdf_filename: {path}")
        if document_name and filename != document_name:
            continue
        parsed_pdf = parsed_pdf_from_parse_snapshot(snapshot)
        targets.append(
            ParseCacheTarget(
                company_folder=str(snapshot.get("company_folder") or path.parent.name),
                filename=filename,
                path=path,
                total_pages=parsed_pdf.total_pages,
                chunks=parsed_pdf.chunks,
            )
        )
    if not targets:
        suffix = f" for document {document_name!r}" if document_name else ""
        raise ReindexBlocked(f"No parse caches found under {parse_cache_root}{suffix}.")
    unexpected = [
        target.filename
        for target in targets
        if target.filename not in EXPECTED_EVALUATION_FILENAMES
    ]
    if unexpected:
        raise ReindexBlocked(
            "Parse cache root contains unexpected evaluation filenames: "
            + ", ".join(sorted(unexpected))
        )
    return targets


def resolve_targets(
    *,
    owner_user_id: str,
    parse_cache_targets: list[ParseCacheTarget],
) -> list[ResolvedTarget]:
    documents = list_documents(owner_user_id)
    resolved = []
    for target in parse_cache_targets:
        matches = [
            document
            for document in documents
            if str(document.get("filename") or "") == target.filename
        ]
        if not matches:
            raise ReindexBlocked(
                f"No owner-scoped indexed document found for parse cache: {target.filename}"
            )
        if len(matches) > 1:
            raise ReindexBlocked(
                f"Duplicate document matches for owner and filename: {target.filename}"
            )
        document = matches[0]
        if document.get("status") != "indexed":
            raise ReindexBlocked(
                f"Document is not indexed: {target.filename} status={document.get('status')}"
            )
        resolved.append(ResolvedTarget(parse_cache=target, document=document))
    return resolved


def dry_run_target(target: ResolvedTarget, owner_user_id: str) -> dict[str, Any]:
    proposed_chunks = build_financial_chunks_v2(target.parse_cache.chunks)
    audit_document = AuditDocument(
        company_folder=target.parse_cache.company_folder,
        document_id=target.document["document_id"],
        filename=target.parse_cache.filename,
        page_count=target.parse_cache.total_pages,
        chunks=proposed_chunks,
        source="chunking_v2_dry_run",
    )
    proposed_summary, _records = summarize_document(audit_document)
    old_chunk_count = count_chunks_by_document(
        target.document["document_id"],
        owner_user_id,
    )
    return {
        "company_folder": target.parse_cache.company_folder,
        "filename": target.parse_cache.filename,
        "document_id": target.document["document_id"],
        "old_chunk_count": old_chunk_count,
        "proposed_chunk_count": len(proposed_chunks),
        "tiny_chunk_rate": proposed_summary["lt_100_chars_rate"],
        "duplicate_count": proposed_summary["duplicate_count"],
        "source_type_distribution": proposed_summary["source_type_distribution"],
        "table_chunk_count": proposed_summary["table_chunk_count"],
        "estimated_embedding_request_count": len(proposed_chunks),
    }


def reindex_target(
    target: ResolvedTarget,
    owner_user_id: str,
    *,
    embedder: EmbeddingRunner = None,
    replacer: ReplacementRunner = replace_chunks_for_document_atomic,
) -> dict[str, Any]:
    embedder = embedder or embed_chunk_contents_with_progress
    proposed_chunks = build_financial_chunks_v2(target.parse_cache.chunks)
    validate_chunks(proposed_chunks)
    start_time = time.perf_counter()
    embeddings = embedder([chunk["content"] for chunk in proposed_chunks])
    elapsed_seconds = time.perf_counter() - start_time
    validate_embeddings(embeddings, len(proposed_chunks))
    chunk_records = [
        {**chunk, "embedding": embedding}
        for chunk, embedding in zip(proposed_chunks, embeddings)
    ]
    old_chunk_count = count_chunks_by_document(
        target.document["document_id"],
        owner_user_id,
    )
    replaced_count = replacer(
        chunks=chunk_records,
        filename=target.parse_cache.filename,
        document_id=target.document["document_id"],
        owner_user_id=owner_user_id,
        total_pages=target.parse_cache.total_pages,
    )
    return {
        "company_folder": target.parse_cache.company_folder,
        "filename": target.parse_cache.filename,
        "document_id": target.document["document_id"],
        "old_chunk_count": old_chunk_count,
        "new_chunk_count": replaced_count,
        "embedding_request_count": len(proposed_chunks),
        "embedding_elapsed_seconds": elapsed_seconds,
        "embedding_model": settings.embedding_model_id,
        "embedding_dimension": int(settings.embedding_dimension),
    }


def validate_chunks(chunks: list[dict[str, Any]]) -> None:
    if not chunks:
        raise ReindexBlocked("chunking_v2 produced no chunks.")
    seen = set()
    for index, chunk in enumerate(chunks):
        if chunk.get("chunk_index") != index:
            raise ReindexBlocked("chunking_v2 chunk order is not stable.")
        content = str(chunk.get("content") or "").strip()
        if not content:
            raise ReindexBlocked(f"chunking_v2 produced an empty chunk at index {index}.")
        key = " ".join(content.split()).casefold()
        if key in seen:
            raise ReindexBlocked(f"chunking_v2 produced duplicate chunk text at index {index}.")
        seen.add(key)


def validate_embeddings(embeddings: list[list[float]], expected_count: int) -> None:
    if len(embeddings) != expected_count:
        raise ReindexBlocked(
            f"Embedding count mismatch: expected {expected_count}, got {len(embeddings)}."
        )
    expected_dimension = int(settings.embedding_dimension)
    for index, embedding in enumerate(embeddings):
        if not embedding:
            raise ReindexBlocked(f"Missing embedding at index {index}.")
        if len(embedding) != expected_dimension:
            raise ReindexBlocked(
                f"Embedding dimension mismatch at index {index}: "
                f"expected {expected_dimension}, got {len(embedding)}."
            )
        if not any(float(value) != 0.0 for value in embedding):
            raise ReindexBlocked(f"Empty all-zero embedding at index {index}.")


def embed_chunk_contents_with_progress(chunk_contents: list[str]) -> list[list[float]]:
    total = len(chunk_contents)
    embeddings: list[list[float]] = []
    for index, content in enumerate(chunk_contents, start=1):
        print(
            f"\rEmbedding v2 chunk {index}/{total} remotely via HF API...",
            end="",
            flush=True,
        )
        batch = embed_batch([content])
        if len(batch) != 1:
            print()
            raise RuntimeError("Embedding count did not match chunk count.")
        embeddings.extend(batch)
    if total:
        print()
    return embeddings


def run_reindex(
    *,
    owner_email: str,
    parse_cache_root: Path,
    document_name: str | None = None,
    dry_run: bool = False,
    output_dir: Path = Path("reports/chunk_audit/reindex_v2"),
    embedder: EmbeddingRunner = None,
    replacer: ReplacementRunner = replace_chunks_for_document_atomic,
) -> dict[str, Any]:
    owner_user_id = resolve_owner_user_id(owner_email)
    parse_targets = load_parse_cache_targets(
        parse_cache_root,
        document_name=document_name,
    )
    resolved = resolve_targets(
        owner_user_id=owner_user_id,
        parse_cache_targets=parse_targets,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    started_at = time.perf_counter()
    if dry_run:
        documents = [dry_run_target(target, owner_user_id) for target in resolved]
        status = "dry_run_completed"
    else:
        documents = [
            reindex_target(
                target,
                owner_user_id,
                embedder=embedder,
                replacer=replacer,
            )
            for target in resolved
        ]
        status = "completed"
    elapsed_seconds = time.perf_counter() - started_at
    payload = {
        "status": status,
        "owner_email": validate_email_like(owner_email),
        "owner_user_id": owner_user_id,
        "financial_chunking": FINANCIAL_CHUNKING_IMPLEMENTATION,
        "dry_run": dry_run,
        "document_count": len(documents),
        "elapsed_seconds": elapsed_seconds,
        "documents": documents,
        "total_old_chunks": sum(int(doc.get("old_chunk_count") or 0) for doc in documents),
        "total_new_chunks": sum(
            int(doc.get("new_chunk_count", doc.get("proposed_chunk_count")) or 0)
            for doc in documents
        ),
        "total_embedding_request_count": sum(
            int(doc.get("embedding_request_count", doc.get("estimated_embedding_request_count")) or 0)
            for doc in documents
        ),
    }
    report_stem = "dry_run_summary" if dry_run else "reindex_summary"
    (output_dir / f"{report_stem}.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output_dir / f"{report_stem}.md").write_text(
        render_markdown(payload),
        encoding="utf-8",
    )
    return payload


def render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# Financial chunking_v2 reindex",
        "",
        f"- Status: `{payload['status']}`",
        f"- Owner: `{payload['owner_email']}`",
        f"- Dry run: `{payload['dry_run']}`",
        f"- Documents: {payload['document_count']}",
        f"- Old chunks: {payload['total_old_chunks']}",
        f"- New chunks: {payload['total_new_chunks']}",
        f"- Embedding requests: {payload['total_embedding_request_count']}",
        f"- Elapsed seconds: {payload['elapsed_seconds']:.2f}",
        "",
        "| Document | Old chunks | New/proposed chunks | Embedding requests |",
        "| --- | ---: | ---: | ---: |",
    ]
    for doc in payload["documents"]:
        lines.append(
            "| {filename} | {old} | {new} | {requests} |".format(
                filename=doc["filename"],
                old=doc.get("old_chunk_count", 0),
                new=doc.get("new_chunk_count", doc.get("proposed_chunk_count", 0)),
                requests=doc.get("embedding_request_count", doc.get("estimated_embedding_request_count", 0)),
            )
        )
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reindex only the dedicated financial evaluation corpus with chunking_v2."
    )
    parser.add_argument("--owner-email", required=True)
    parser.add_argument("--parse-cache-root", required=True)
    parser.add_argument("--document-name")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output-dir", default="reports/chunk_audit/reindex_v2")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        payload = run_reindex(
            owner_email=args.owner_email,
            parse_cache_root=Path(args.parse_cache_root),
            document_name=args.document_name,
            dry_run=args.dry_run,
            output_dir=Path(args.output_dir),
        )
    except ReindexBlocked as exc:
        print(f"chunking_v2 reindex blocked: {exc}")
        return 2
    print(
        "chunking_v2 {status}: documents={documents} old_chunks={old} "
        "new_chunks={new} embedding_requests={requests}".format(
            status=payload["status"],
            documents=payload["document_count"],
            old=payload["total_old_chunks"],
            new=payload["total_new_chunks"],
            requests=payload["total_embedding_request_count"],
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
