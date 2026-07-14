from decimal import Decimal

from app.evaluation.pdf_extraction_snapshots import (
    AZURE_DI_PARSE_SNAPSHOT_JSON,
    PDF_EXTRACTION_JSON,
    PDF_EXTRACTION_MARKDOWN,
    build_parse_snapshot,
    generate_dataset_snapshots,
    load_parse_snapshot,
    parsed_pdf_from_parse_snapshot,
    write_parse_snapshot,
)
from app.schemas.extraction import FinancialExtractionData, FinancialMetric
from app.services.pdf_parser import ParsedPdf


def test_pdf_extraction_snapshot_json_generation_from_mocked_pipeline(tmp_path):
    dataset = tmp_path / "dataset"
    company = dataset / "company"
    company.mkdir(parents=True)
    (company / "annual.pdf").write_bytes(b"%PDF")
    (company / "facts.xml").write_text("<xbrli:xbrl xmlns:xbrli='http://www.xbrl.org/2003/instance'/>")

    def fake_parser(file_bytes: bytes) -> ParsedPdf:
        assert file_bytes == b"%PDF"
        return ParsedPdf(
            text="Example Sdn Bhd\nRevenue 100",
            total_pages=1,
            chunks=[
                {
                    "chunk_index": 2,
                    "content": "Revenue 100",
                    "page_number": 3,
                    "source_type": "table",
                    "table_index": 4,
                    "section_heading": "Statement of Profit or Loss",
                }
            ],
            parser="azure_di",
        )

    def fake_extractor(chunks):
        assert chunks[0]["chunk_index"] == 2
        return (
            FinancialExtractionData(
                company_name="Example Sdn Bhd",
                reporting_period="2024",
                document_type="annual_report",
                metrics=[
                    FinancialMetric(
                        name="revenue",
                        value=Decimal("100"),
                        comparative_value=Decimal("90"),
                        current_year="2024",
                        comparative_year="2023",
                        row_label="Revenue",
                        source_text="Revenue | 100 | 90",
                        source_page=3,
                        source_chunk=2,
                        source_table_index=4,
                        section_heading="Statement of Profit or Loss",
                        source_type="deterministic_table",
                    )
                ],
            ),
            "partial",
        )

    results = generate_dataset_snapshots(
        dataset,
        tmp_path / "reports",
        parser=fake_parser,
        extractor=fake_extractor,
    )

    snapshot_path = tmp_path / "reports" / "company" / PDF_EXTRACTION_JSON
    snapshot = snapshot_path.read_text(encoding="utf-8")
    assert results[0].status == "partial"
    assert results[0].metric_count == 1
    assert '"parser": "azure_di"' in snapshot
    assert '"metric_name": "revenue"' in snapshot
    assert '"extracted_value": "100"' in snapshot
    assert '"table_index": 4' in snapshot


def test_pdf_extraction_snapshot_markdown_summary_generation(tmp_path):
    dataset = tmp_path / "dataset"
    company = dataset / "company"
    company.mkdir(parents=True)
    (company / "annual.pdf").write_bytes(b"%PDF")
    (company / "facts.xml").write_text("<xbrli:xbrl xmlns:xbrli='http://www.xbrl.org/2003/instance'/>")

    results = generate_dataset_snapshots(
        dataset,
        tmp_path / "reports",
        parser=lambda _bytes: ParsedPdf(
            text="",
            total_pages=1,
            chunks=[{"chunk_index": 0, "content": "Total assets 10"}],
            parser="azure_di",
        ),
        extractor=lambda _chunks: (
            FinancialExtractionData(
                metrics=[
                    FinancialMetric(
                        name="total assets",
                        value="10",
                        source_text="Total assets 10",
                        source_page=1,
                        source_chunk=0,
                    )
                ]
            ),
            "partial",
        ),
    )

    markdown = (tmp_path / "reports" / "company" / PDF_EXTRACTION_MARKDOWN).read_text(
        encoding="utf-8"
    )
    assert results[0].status == "partial"
    assert "# PDF Extraction - company" in markdown
    assert "| total assets | 10 |" in markdown
    assert "page 1, chunk 0" in markdown


def test_pdf_extraction_snapshot_invalid_folder_reports_without_crashing(tmp_path):
    invalid = tmp_path / "invalid"
    invalid.mkdir()
    (invalid / "annual.pdf").write_bytes(b"%PDF")
    (invalid / "duplicate.pdf").write_bytes(b"%PDF")

    results = generate_dataset_snapshots(tmp_path, tmp_path / "reports")

    assert results[0].status == "invalid_dataset_folder"
    assert "Expected exactly one PDF" in results[0].message


def test_parse_snapshot_serialization_and_deserialization_round_trip(tmp_path):
    dataset = tmp_path / "dataset"
    company = dataset / "company"
    company.mkdir(parents=True)
    pdf_path = company / "annual.pdf"
    pdf_path.write_bytes(b"%PDF")
    (company / "facts.xml").write_text("<xbrli:xbrl xmlns:xbrli='http://www.xbrl.org/2003/instance'/>")
    parsed_pdf = ParsedPdf(
        text="Example\n| Metric | 2024 |\n| --- | ---: |\n| Revenue | 100 |",
        total_pages=1,
        chunks=[
            {
                "chunk_index": 0,
                "content": "| Metric | 2024 |\n| --- | ---: |\n| Revenue | 100 |",
                "page_number": 1,
                "char_start": 8,
                "char_end": 60,
                "source_type": "table",
                "table_index": 2,
                "section_heading": "Statement of Profit or Loss",
                "line_spans": [{"line_index": 1, "start": 0, "end": 15, "text": "| Metric | 2024 |"}],
            }
        ],
        parser="azure_di",
    )
    folder = generate_dataset_snapshots.__globals__["scan_dataset"](dataset)[0]
    snapshot = build_parse_snapshot(
        folder=folder,
        parsed_pdf=parsed_pdf,
        source_pdf_sha256="abc123",
    )
    path = tmp_path / AZURE_DI_PARSE_SNAPSHOT_JSON

    write_parse_snapshot(path, snapshot)
    loaded = load_parse_snapshot(path)
    replayed = parsed_pdf_from_parse_snapshot(loaded)

    assert loaded["company_folder"] == "company"
    assert loaded["source_pdf_filename"] == "annual.pdf"
    assert loaded["source_pdf_sha256"] == "abc123"
    assert "created_at" in loaded
    assert "key" not in str(loaded).lower()
    assert "token" not in str(loaded).lower()
    assert replayed.parser == "azure_di"
    assert replayed.total_pages == 1
    assert replayed.chunks[0]["table_index"] == 2
    assert replayed.chunks[0]["line_spans"][0]["line_index"] == 1


def test_snapshot_generation_from_parse_cache_does_not_call_parser(tmp_path):
    dataset = tmp_path / "dataset"
    company = dataset / "company"
    company.mkdir(parents=True)
    (company / "annual.pdf").write_bytes(b"%PDF")
    (company / "facts.xml").write_text("<xbrli:xbrl xmlns:xbrli='http://www.xbrl.org/2003/instance'/>")
    cache_dir = tmp_path / "reports" / "company"
    cache_dir.mkdir(parents=True)
    write_parse_snapshot(
        cache_dir / AZURE_DI_PARSE_SNAPSHOT_JSON,
        {
            "schema_version": 1,
            "company_folder": "company",
            "source_pdf_filename": "annual.pdf",
            "parser_name": "azure_di",
            "page_count": 1,
            "pages": [{"page_number": 1}],
            "chunks": [
                {
                    "chunk_index": 5,
                    "content": "Revenue 100",
                    "page_number": 1,
                    "source_type": "paragraph",
                    "line_spans": [{"line_index": 0, "start": 0, "end": 11, "text": "Revenue 100"}],
                }
            ],
        },
    )

    def forbidden_parser(_bytes):
        raise AssertionError("parser should not be called when parse cache exists")

    results = generate_dataset_snapshots(
        dataset,
        tmp_path / "reports",
        use_parse_cache=True,
        offline=True,
        parser=forbidden_parser,
    )

    snapshot = (tmp_path / "reports" / "company" / PDF_EXTRACTION_JSON).read_text(
        encoding="utf-8"
    )
    assert results[0].status == "partial"
    assert results[0].metric_count == 1
    assert results[0].output_parse_cache.endswith(AZURE_DI_PARSE_SNAPSHOT_JSON)
    assert '"metric_name": "revenue"' in snapshot
    assert '"source_chunk": 5' in snapshot


def test_offline_parse_cache_missing_fails_without_calling_parser(tmp_path):
    dataset = tmp_path / "dataset"
    company = dataset / "company"
    company.mkdir(parents=True)
    (company / "annual.pdf").write_bytes(b"%PDF")
    (company / "facts.xml").write_text("<xbrli:xbrl xmlns:xbrli='http://www.xbrl.org/2003/instance'/>")
    calls = []

    def forbidden_parser(_bytes):
        calls.append("called")
        raise AssertionError("parser should not be called in offline mode")

    results = generate_dataset_snapshots(
        dataset,
        tmp_path / "reports",
        use_parse_cache=True,
        offline=True,
        parser=forbidden_parser,
    )

    assert calls == []
    assert results[0].status == "failed"
    assert "Offline mode cannot call Azure Document Intelligence" in results[0].message


def test_save_parse_cache_writes_expected_file(tmp_path):
    dataset = tmp_path / "dataset"
    company = dataset / "company"
    company.mkdir(parents=True)
    (company / "annual.pdf").write_bytes(b"%PDF")
    (company / "facts.xml").write_text("<xbrli:xbrl xmlns:xbrli='http://www.xbrl.org/2003/instance'/>")

    results = generate_dataset_snapshots(
        dataset,
        tmp_path / "reports",
        save_parse_cache=True,
        parser=lambda _bytes: ParsedPdf(
            text="Revenue 100",
            total_pages=1,
            chunks=[
                {
                    "chunk_index": 0,
                    "content": "Revenue 100",
                    "page_number": 1,
                    "source_type": "paragraph",
                }
            ],
            parser="azure_di",
        ),
    )

    cache_path = tmp_path / "reports" / "company" / AZURE_DI_PARSE_SNAPSHOT_JSON
    cache = load_parse_snapshot(cache_path)
    assert results[0].status == "partial"
    assert results[0].output_parse_cache == str(cache_path)
    assert cache["source_pdf_filename"] == "annual.pdf"
    assert cache["source_pdf_sha256"]
    assert cache["chunks"][0]["content"] == "Revenue 100"
