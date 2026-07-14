import json

import pytest

from app.core.config import settings
from scripts import reindex_financial_chunks_v2 as reindex


def _parse_cache(root, folder="sample-co", filename="Shield-Plus.pdf"):
    company_dir = root / folder
    company_dir.mkdir(parents=True)
    path = company_dir / "azure_di_parse_snapshot.json"
    path.write_text(
        json.dumps(
            {
                "company_folder": folder,
                "source_pdf_filename": filename,
                "page_count": 1,
                "chunks": [
                    {
                        "chunk_index": 0,
                        "content": (
                            "<table>"
                            "<tr><th>Metric</th><th>2024</th><th>2023</th></tr>"
                            "<tr><td>Revenue</td><td>1,000</td><td>900</td></tr>"
                            "</table>"
                        ),
                        "source_type": "table",
                        "section_heading": "Statement of Comprehensive Income",
                        "table_index": 0,
                        "page_number": 1,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return path


def _patch_owner(monkeypatch, user_id="owner-1"):
    monkeypatch.setattr(
        "app.db.user_store.list_users",
        lambda: [{"user_id": user_id, "username": "rag-eval@test.my"}],
    )


def _patch_documents(monkeypatch, filename="Shield-Plus.pdf", user_id="owner-1"):
    monkeypatch.setattr(
        reindex,
        "list_documents",
        lambda owner_user_id: [
            {
                "document_id": "doc-1",
                "owner_user_id": owner_user_id,
                "filename": filename,
                "status": "indexed",
                "chunks_stored": 10,
            }
        ],
    )
    monkeypatch.setattr(reindex, "count_chunks_by_document", lambda doc_id, owner: 10)


def test_dry_run_reports_counts_without_embedding_or_mutation(tmp_path, monkeypatch):
    _parse_cache(tmp_path / "xbrl")
    _patch_owner(monkeypatch)
    _patch_documents(monkeypatch)

    def fail_embed(_texts):
        raise AssertionError("dry run must not call embeddings")

    def fail_replace(**_kwargs):
        raise AssertionError("dry run must not mutate db")

    payload = reindex.run_reindex(
        owner_email="rag-eval@test.my",
        parse_cache_root=tmp_path / "xbrl",
        dry_run=True,
        output_dir=tmp_path / "out",
        embedder=fail_embed,
        replacer=fail_replace,
    )

    assert payload["status"] == "dry_run_completed"
    assert payload["owner_user_id"] == "owner-1"
    assert payload["financial_chunking"] == "financial_chunking_v2"
    assert payload["total_old_chunks"] == 10
    assert payload["total_new_chunks"] == 1
    assert payload["total_embedding_request_count"] == 1
    assert (tmp_path / "out" / "dry_run_summary.json").exists()


def test_duplicate_document_resolution_is_rejected(tmp_path, monkeypatch):
    _parse_cache(tmp_path / "xbrl")
    _patch_owner(monkeypatch)
    monkeypatch.setattr(
        reindex,
        "list_documents",
        lambda _owner_user_id: [
            {"document_id": "doc-1", "filename": "Shield-Plus.pdf", "status": "indexed"},
            {"document_id": "doc-2", "filename": "Shield-Plus.pdf", "status": "indexed"},
        ],
    )

    with pytest.raises(reindex.ReindexBlocked, match="Duplicate document matches"):
        reindex.run_reindex(
            owner_email="rag-eval@test.my",
            parse_cache_root=tmp_path / "xbrl",
            dry_run=True,
            output_dir=tmp_path / "out",
        )


def test_missing_parse_cache_blocks_safely(tmp_path, monkeypatch):
    _patch_owner(monkeypatch)

    with pytest.raises(reindex.ReindexBlocked, match="No parse caches found"):
        reindex.run_reindex(
            owner_email="rag-eval@test.my",
            parse_cache_root=tmp_path,
            dry_run=True,
            output_dir=tmp_path / "out",
        )


def test_embedding_count_mismatch_blocks_replacement(tmp_path, monkeypatch):
    _parse_cache(tmp_path / "xbrl")
    _patch_owner(monkeypatch)
    _patch_documents(monkeypatch)
    replaced = []

    with pytest.raises(reindex.ReindexBlocked, match="Embedding count mismatch"):
        reindex.run_reindex(
            owner_email="rag-eval@test.my",
            parse_cache_root=tmp_path / "xbrl",
            dry_run=False,
            output_dir=tmp_path / "out",
            embedder=lambda _texts: [],
            replacer=lambda **kwargs: replaced.append(kwargs),
        )

    assert replaced == []


def test_embedding_dimension_mismatch_blocks_replacement(tmp_path, monkeypatch):
    _parse_cache(tmp_path / "xbrl")
    _patch_owner(monkeypatch)
    _patch_documents(monkeypatch)

    with pytest.raises(reindex.ReindexBlocked, match="Embedding dimension mismatch"):
        reindex.run_reindex(
            owner_email="rag-eval@test.my",
            parse_cache_root=tmp_path / "xbrl",
            dry_run=False,
            output_dir=tmp_path / "out",
            embedder=lambda _texts: [[0.1, 0.2]],
        )


def test_embedding_failure_preserves_existing_index(tmp_path, monkeypatch):
    _parse_cache(tmp_path / "xbrl")
    _patch_owner(monkeypatch)
    _patch_documents(monkeypatch)
    replaced = []

    def fail_embed(_texts):
        raise RuntimeError("hf failed")

    with pytest.raises(RuntimeError, match="hf failed"):
        reindex.run_reindex(
            owner_email="rag-eval@test.my",
            parse_cache_root=tmp_path / "xbrl",
            dry_run=False,
            output_dir=tmp_path / "out",
            embedder=fail_embed,
            replacer=lambda **kwargs: replaced.append(kwargs),
        )

    assert replaced == []


def test_successful_replacement_is_owner_scoped_and_unrequested_docs_untouched(
    tmp_path,
    monkeypatch,
):
    _parse_cache(tmp_path / "xbrl", folder="sample-a", filename="sample-a.pdf")
    _parse_cache(tmp_path / "xbrl", folder="sample-b", filename="sample-b.pdf")
    _patch_owner(monkeypatch)
    monkeypatch.setattr(
        reindex,
        "EXPECTED_EVALUATION_FILENAMES",
        {"sample-a.pdf", "sample-b.pdf"},
    )
    monkeypatch.setattr(
        reindex,
        "list_documents",
        lambda owner_user_id: [
            {"document_id": "doc-a", "filename": "sample-a.pdf", "status": "indexed"},
            {"document_id": "doc-b", "filename": "sample-b.pdf", "status": "indexed"},
            {"document_id": "other-owner-doc", "filename": "sample-a.pdf", "status": "indexed"},
        ],
    )
    monkeypatch.setattr(reindex, "count_chunks_by_document", lambda doc_id, owner: 10)
    replacements = []

    def fake_replace(**kwargs):
        replacements.append(kwargs)
        return len(kwargs["chunks"])

    payload = reindex.run_reindex(
        owner_email="rag-eval@test.my",
        parse_cache_root=tmp_path / "xbrl",
        document_name="sample-b.pdf",
        dry_run=False,
        output_dir=tmp_path / "out",
        embedder=lambda texts: [[0.1] * settings.EMBEDDING_DIMENSION for _ in texts],
        replacer=fake_replace,
    )

    assert payload["status"] == "completed"
    assert len(replacements) == 1
    assert replacements[0]["document_id"] == "doc-b"
    assert replacements[0]["owner_user_id"] == "owner-1"
    assert replacements[0]["filename"] == "sample-b.pdf"


def test_unexpected_parse_cache_filename_is_rejected(tmp_path):
    _parse_cache(tmp_path / "xbrl", filename="unexpected.pdf")

    with pytest.raises(reindex.ReindexBlocked, match="unexpected evaluation filenames"):
        reindex.load_parse_cache_targets(tmp_path / "xbrl")
