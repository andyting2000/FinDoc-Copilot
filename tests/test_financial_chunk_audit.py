import json
from pathlib import Path

from scripts import audit_financial_chunks as audit


def test_chunk_distribution_flags_detect_tiny_numeric_year_heading_and_duplicate():
    chunks = [
        {"chunk_index": 0, "content": "123", "source_type": "paragraph"},
        {"chunk_index": 1, "content": "2024", "source_type": "paragraph"},
        {"chunk_index": 2, "content": "# STATEMENT OF FINANCIAL POSITION", "source_type": "heading"},
        {"chunk_index": 3, "content": "Revenue | 1,000 | 900", "source_type": "table"},
        {"chunk_index": 4, "content": "Revenue | 1,000 | 900", "source_type": "table"},
    ]
    document = audit.AuditDocument(
        company_folder="sample",
        document_id="doc-1",
        filename="sample.pdf",
        page_count=1,
        chunks=chunks,
        source="unit",
    )

    summary, records = audit.summarize_document(document)

    assert summary["lt_25_chars_count"] == 4
    assert summary["numeric_only_count"] == 2
    assert summary["year_only_count"] == 1
    assert summary["heading_only_count"] == 1
    assert summary["duplicate_count"] == 2
    assert records[3]["metric_value_cooccurs"] is True


def test_metric_value_year_and_current_comparative_cooccurrence():
    chunks = [
        {
            "chunk_index": 0,
            "content": "Section: Statement\nYears: 2024 | 2023\nMetric: Revenue\nValues: 1,000 | 900",
            "source_type": "table",
            "section_heading": "Statement",
            "table_index": 1,
        }
    ]
    document = audit.AuditDocument(
        company_folder="sample",
        document_id="doc-1",
        filename="sample.pdf",
        page_count=1,
        chunks=chunks,
        source="unit",
    )

    summary, _records = audit.summarize_document(document)

    assert summary["metric_value_cooccurrence_rate"] == 1
    assert summary["metric_year_cooccurrence_rate"] == 1
    assert summary["current_comparative_cooccurrence_rate"] == 1
    assert summary["table_title_context_rate"] == 1


def test_representative_metric_detection_finds_metric_value_and_year_same_chunk():
    document = audit.AuditDocument(
        company_folder="sample",
        document_id="doc-1",
        filename="sample.pdf",
        page_count=1,
        chunks=[
            {
                "chunk_index": 7,
                "content": "Section: Statement\nYears: 2024 | 2023\nMetric: Total assets\nValues: 1,234 | 1,111",
                "source_type": "table",
                "section_heading": "Statement",
                "table_index": 2,
            }
        ],
        source="unit",
    )
    metrics = [
        {
            "source": "gold",
            "company_folder": "sample",
            "id": "case-1",
            "expected_metric": "total_assets",
            "expected_aliases": ["total assets"],
            "expected_current_value": "1234",
            "expected_comparative_value": "1111",
            "current_year": "2024",
            "comparative_year": "2023",
        }
    ]

    result = audit.representative_metric_records([document], metrics)[0]

    assert result["metric_appears_anywhere"] is True
    assert result["value_appears_anywhere"] is True
    assert result["metric_and_expected_value_same_chunk"] is True
    assert result["metric_and_year_same_chunk"] is True
    assert result["metric_current_comparative_values_same_chunk"] is True
    assert result["table_or_section_metadata_present"] is True


def test_parse_cache_offline_replay_and_v2_do_not_overwrite_current_chunks(tmp_path, monkeypatch):
    xbrl_dir = tmp_path / "xbrl"
    company_dir = xbrl_dir / "sample-co"
    company_dir.mkdir(parents=True)
    parse_cache = {
        "company_folder": "sample-co",
        "source_pdf_filename": "sample.pdf",
        "page_count": 1,
        "chunks": [
            {
                "chunk_index": 0,
                "content": "<table><tr><th>Metric</th><th>2024</th><th>2023</th></tr><tr><td>Revenue</td><td>1,000</td><td>900</td></tr></table>",
                "source_type": "table",
                "section_heading": "Statement of Comprehensive Income",
                "table_index": 0,
                "page_number": 1,
            }
        ],
    }
    (company_dir / audit.PARSE_CACHE_NAME).write_text(json.dumps(parse_cache), encoding="utf-8")
    goldset = tmp_path / "goldset.json"
    goldset.write_text("[]", encoding="utf-8")
    monkeypatch.setattr(audit, "load_current_index_documents", lambda owner_email=None: ([], "db skipped in test"))

    summary = audit.run_audit(
        xbrl_dir=xbrl_dir,
        goldset_path=goldset,
        output_dir=tmp_path / "out",
    )

    assert summary["document_source"] == "parse_cache"
    assert (tmp_path / "out" / "summary.json").exists()
    assert (tmp_path / "out" / "chunks.jsonl").exists()
    v2_path = tmp_path / "out" / "chunking_v2" / "sample-co" / "chunks.json"
    assert v2_path.exists()
    v2_chunks = json.loads(v2_path.read_text(encoding="utf-8"))
    assert "Section: Statement of Comprehensive Income" in v2_chunks[0]["content"]
    assert "Metric: Revenue" in v2_chunks[0]["content"]
    assert parse_cache["chunks"][0]["content"].startswith("<table>")


def test_embedding_performance_audit_reports_sequential_one_call_per_chunk():
    finding = audit.embedding_performance_audit()

    assert finding["one_remote_call_per_chunk"] is True
    assert finding["sequential"] is True
    assert finding["batching_supported_by_current_client"] is False


def test_run_audit_does_not_call_external_parsers_or_embeddings(tmp_path, monkeypatch):
    xbrl_dir = tmp_path / "xbrl"
    company_dir = xbrl_dir / "sample-co"
    company_dir.mkdir(parents=True)
    (company_dir / audit.PARSE_CACHE_NAME).write_text(
        json.dumps(
            {
                "company_folder": "sample-co",
                "source_pdf_filename": "sample.pdf",
                "page_count": 1,
                "chunks": [{"chunk_index": 0, "content": "Revenue | 1 | 2", "source_type": "table"}],
            }
        ),
        encoding="utf-8",
    )
    goldset = tmp_path / "goldset.json"
    goldset.write_text("[]", encoding="utf-8")

    def fail_if_db_or_external(owner_email=None):
        return [], "db skipped in test"

    monkeypatch.setattr(audit, "load_current_index_documents", fail_if_db_or_external)
    summary = audit.run_audit(
        xbrl_dir=xbrl_dir,
        goldset_path=goldset,
        output_dir=tmp_path / "out",
    )

    assert summary["status"] == "completed"
