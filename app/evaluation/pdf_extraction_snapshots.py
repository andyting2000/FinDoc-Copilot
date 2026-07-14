from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Callable, Literal

from pydantic import BaseModel, Field

from app.evaluation.xbrl_ground_truth import DatasetFolder, scan_dataset
from app.schemas.extraction import FinancialExtractionData
from app.services.extraction_service import extract_financial_data_from_chunks
from app.services.pdf_parser import ParsedPdf, parse_pdf_for_indexing


PDF_EXTRACTION_JSON = "pdf_extraction.json"
PDF_EXTRACTION_MARKDOWN = "pdf_extraction.md"
AZURE_DI_PARSE_SNAPSHOT_JSON = "azure_di_parse_snapshot.json"
PARSE_SNAPSHOT_SCHEMA_VERSION = 1

SnapshotRunStatus = Literal[
    "succeeded",
    "partial",
    "failed",
    "invalid_dataset_folder",
    "skipped_existing",
]
PdfParser = Callable[[bytes], ParsedPdf]
ExtractionRunner = Callable[[list[dict]], tuple[FinancialExtractionData, str]]


class SnapshotRunResult(BaseModel):
    company_folder: str
    status: SnapshotRunStatus
    pdf_file: str | None = None
    output_json: str | None = None
    output_markdown: str | None = None
    output_parse_cache: str | None = None
    metric_count: int = 0
    message: str | None = None


def generate_dataset_snapshots(
    dataset_dir: str | Path,
    output_dir: str | Path,
    *,
    company_folder: str | None = None,
    force: bool = False,
    skip_existing: bool = False,
    write_json: bool = True,
    write_markdown: bool = True,
    save_parse_cache: bool = False,
    use_parse_cache: bool = False,
    offline: bool = False,
    parser: PdfParser = parse_pdf_for_indexing,
    extractor: ExtractionRunner = extract_financial_data_from_chunks,
) -> list[SnapshotRunResult]:
    folders = scan_dataset(dataset_dir, company_folder=company_folder)
    results: list[SnapshotRunResult] = []
    for folder in folders:
        results.append(
            generate_snapshot_for_folder(
                folder,
                output_dir,
                force=force,
                skip_existing=skip_existing,
                write_json=write_json,
                write_markdown=write_markdown,
                save_parse_cache=save_parse_cache,
                use_parse_cache=use_parse_cache,
                offline=offline,
                parser=parser,
                extractor=extractor,
            )
        )
    return results


def generate_snapshot_for_folder(
    folder: DatasetFolder,
    output_dir: str | Path,
    *,
    force: bool = False,
    skip_existing: bool = False,
    write_json: bool = True,
    write_markdown: bool = True,
    save_parse_cache: bool = False,
    use_parse_cache: bool = False,
    offline: bool = False,
    parser: PdfParser = parse_pdf_for_indexing,
    extractor: ExtractionRunner = extract_financial_data_from_chunks,
) -> SnapshotRunResult:
    company_dir = Path(output_dir) / folder.company_folder
    json_path = company_dir / PDF_EXTRACTION_JSON
    markdown_path = company_dir / PDF_EXTRACTION_MARKDOWN
    parse_cache_path = company_dir / AZURE_DI_PARSE_SNAPSHOT_JSON

    if folder.status != "valid" or not folder.pdf_path:
        return SnapshotRunResult(
            company_folder=folder.company_folder,
            status="invalid_dataset_folder",
            pdf_file=Path(folder.pdf_path).name if folder.pdf_path else None,
            message=folder.message or "Invalid dataset folder.",
        )

    if json_path.exists() and skip_existing and not force:
        existing = _read_existing_snapshot(json_path)
        return SnapshotRunResult(
            company_folder=folder.company_folder,
            status="skipped_existing",
            pdf_file=Path(folder.pdf_path).name,
            output_json=str(json_path),
            output_markdown=str(markdown_path) if markdown_path.exists() else None,
            output_parse_cache=str(parse_cache_path) if parse_cache_path.exists() else None,
            metric_count=len(existing.get("metrics") or []),
            message="Existing snapshot was left unchanged.",
        )

    company_dir.mkdir(parents=True, exist_ok=True)
    try:
        pdf_bytes = Path(folder.pdf_path).read_bytes()
        parsed_pdf = _parsed_pdf_for_folder(
            folder,
            parse_cache_path,
            pdf_bytes=pdf_bytes,
            use_parse_cache=use_parse_cache,
            offline=offline,
            parser=parser,
        )
        if save_parse_cache and not use_parse_cache:
            write_parse_snapshot(
                parse_cache_path,
                build_parse_snapshot(
                    folder=folder,
                    parsed_pdf=parsed_pdf,
                    source_pdf_sha256=_sha256(pdf_bytes),
                ),
            )
        data, extraction_status = extractor(parsed_pdf.chunks)
        snapshot = build_pdf_extraction_snapshot(
            folder=folder,
            parsed_pdf=parsed_pdf,
            data=data,
            extraction_status=extraction_status,
        )
    except Exception as exc:
        snapshot = {
            "company_folder": folder.company_folder,
            "pdf_file": Path(folder.pdf_path).name,
            "status": "failed",
            "error_message": str(exc),
            "data": None,
            "metrics": [],
            "notes": ["PDF extraction snapshot generation failed."],
        }

    if write_json:
        json_path.write_text(
            json.dumps(snapshot, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    if write_markdown:
        markdown_path.write_text(pdf_extraction_markdown(snapshot), encoding="utf-8")

    return SnapshotRunResult(
        company_folder=folder.company_folder,
        status=snapshot.get("status", "failed"),
        pdf_file=Path(folder.pdf_path).name,
        output_json=str(json_path) if write_json else None,
        output_markdown=str(markdown_path) if write_markdown else None,
        output_parse_cache=str(parse_cache_path) if parse_cache_path.exists() else None,
        metric_count=len(snapshot.get("metrics") or []),
        message=snapshot.get("error_message"),
    )


def _parsed_pdf_for_folder(
    folder: DatasetFolder,
    parse_cache_path: Path,
    *,
    pdf_bytes: bytes,
    use_parse_cache: bool,
    offline: bool,
    parser: PdfParser,
) -> ParsedPdf:
    if use_parse_cache and parse_cache_path.exists():
        return parsed_pdf_from_parse_snapshot(load_parse_snapshot(parse_cache_path))
    if use_parse_cache and offline:
        raise FileNotFoundError(
            f"Parse cache is missing for {folder.company_folder}: {parse_cache_path}. "
            "Offline mode cannot call Azure Document Intelligence."
        )
    return parser(pdf_bytes)


def build_pdf_extraction_snapshot(
    *,
    folder: DatasetFolder,
    parsed_pdf: ParsedPdf,
    data: FinancialExtractionData,
    extraction_status: str,
) -> dict:
    data_json = data.model_dump(mode="json")
    metrics = [
        _normalized_metric_record(folder.company_folder, data_json, metric)
        for metric in data_json.get("metrics", [])
    ]
    return {
        "company_folder": folder.company_folder,
        "pdf_file": Path(folder.pdf_path).name if folder.pdf_path else None,
        "status": extraction_status,
        "parser": parsed_pdf.parser,
        "accelerator": parsed_pdf.accelerator,
        "fallback_reason": parsed_pdf.fallback_reason,
        "total_pages": parsed_pdf.total_pages,
        "chunk_count": len(parsed_pdf.chunks),
        "data": data_json,
        "metrics": metrics,
        "notes": [],
    }


def build_parse_snapshot(
    *,
    folder: DatasetFolder,
    parsed_pdf: ParsedPdf,
    source_pdf_sha256: str | None = None,
) -> dict:
    return {
        "schema_version": PARSE_SNAPSHOT_SCHEMA_VERSION,
        "company_folder": folder.company_folder,
        "source_pdf_filename": Path(folder.pdf_path).name if folder.pdf_path else None,
        "source_pdf_sha256": source_pdf_sha256,
        "parser_name": parsed_pdf.parser,
        "parser_version": None,
        "parser_config": {
            "output_format": "markdown" if parsed_pdf.parser == "azure_di" else None,
        },
        "accelerator": parsed_pdf.accelerator,
        "fallback_reason": parsed_pdf.fallback_reason,
        "created_at": datetime.now(UTC).isoformat(),
        "page_count": parsed_pdf.total_pages,
        "pages": _pages_from_chunks(parsed_pdf.chunks, parsed_pdf.total_pages),
        "chunks": _json_safe_chunks(parsed_pdf.chunks),
    }


def write_parse_snapshot(path: str | Path, snapshot: dict) -> None:
    Path(path).write_text(
        json.dumps(snapshot, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def load_parse_snapshot(path: str | Path) -> dict:
    try:
        snapshot = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Parse cache could not be read: {path}") from exc
    if not isinstance(snapshot, dict):
        raise ValueError(f"Parse cache is not a JSON object: {path}")
    if not isinstance(snapshot.get("chunks"), list):
        raise ValueError(f"Parse cache does not contain chunks: {path}")
    return snapshot


def parsed_pdf_from_parse_snapshot(snapshot: dict) -> ParsedPdf:
    chunks = []
    for index, raw_chunk in enumerate(snapshot.get("chunks") or []):
        if not isinstance(raw_chunk, dict):
            continue
        chunk = dict(raw_chunk)
        chunk.setdefault("chunk_index", index)
        chunk.setdefault("content", "")
        chunks.append(chunk)
    return ParsedPdf(
        text="\n\n".join(str(chunk.get("content") or "") for chunk in chunks),
        total_pages=int(snapshot.get("page_count") or 0),
        chunks=chunks,
        parser=str(snapshot.get("parser_name") or "azure_di_parse_cache"),
        accelerator=snapshot.get("accelerator"),
        fallback_reason=snapshot.get("fallback_reason"),
    )


def pdf_extraction_markdown(snapshot: dict) -> str:
    lines = [
        f"# PDF Extraction - {snapshot.get('company_folder', 'unknown')}",
        "",
        f"- Status: `{snapshot.get('status', 'unknown')}`",
        f"- PDF: `{snapshot.get('pdf_file') or 'missing'}`",
        f"- Parser: `{snapshot.get('parser') or 'unknown'}`",
        f"- Pages: {snapshot.get('total_pages') or 0}",
        f"- Chunks: {snapshot.get('chunk_count') or 0}",
    ]
    if snapshot.get("error_message"):
        lines.append(f"- Error: {snapshot['error_message']}")
    lines.extend(
        [
            "",
            "| Metric | Value | Comparative | Source | Section | Row label | Type |",
            "| --- | ---: | ---: | --- | --- | --- | --- |",
        ]
    )
    for metric in snapshot.get("metrics") or []:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(metric.get("metric_name") or ""),
                    str(metric.get("extracted_value") or ""),
                    str(metric.get("extracted_comparative_value") or ""),
                    _source_summary(metric),
                    str(metric.get("section_heading") or ""),
                    str(metric.get("row_label") or ""),
                    str(metric.get("source_type") or ""),
                ]
            )
            + " |"
        )
    return "\n".join(lines) + "\n"


def _normalized_metric_record(
    company_folder: str,
    extraction_data: dict,
    metric: dict,
) -> dict:
    return {
        "company_folder": company_folder,
        "metric_name": metric.get("name"),
        "extracted_value": metric.get("value"),
        "extracted_comparative_value": metric.get("comparative_value"),
        "current_year": metric.get("current_year"),
        "comparative_year": metric.get("comparative_year"),
        "currency": metric.get("currency") or extraction_data.get("currency"),
        "unit_scale": metric.get("unit") or extraction_data.get("unit_scale"),
        "source_page": metric.get("source_page"),
        "source_chunk": metric.get("source_chunk"),
        "table_index": metric.get("source_table_index"),
        "section_heading": metric.get("section_heading"),
        "row_label": metric.get("row_label"),
        "source_text": metric.get("source_text"),
        "source_type": metric.get("source_type"),
        "confidence": None,
        "notes": [],
    }


def _source_summary(metric: dict) -> str:
    parts = []
    if metric.get("source_page") is not None:
        parts.append(f"page {metric['source_page']}")
    if metric.get("source_chunk") is not None:
        parts.append(f"chunk {metric['source_chunk']}")
    if metric.get("table_index") is not None:
        parts.append(f"table {metric['table_index']}")
    return ", ".join(parts)


def _read_existing_snapshot(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _pages_from_chunks(chunks: list[dict], total_pages: int) -> list[dict]:
    pages = []
    page_numbers = {
        int(chunk["page_number"])
        for chunk in chunks
        if chunk.get("page_number") is not None
    }
    for page_number in sorted(page_numbers):
        pages.append({"page_number": page_number})
    if not pages and total_pages:
        pages = [{"page_number": page_number} for page_number in range(1, total_pages + 1)]
    return pages


def _json_safe_chunks(chunks: list[dict]) -> list[dict]:
    safe_chunks = []
    for index, chunk in enumerate(chunks):
        safe = dict(chunk)
        safe.setdefault("chunk_index", index)
        safe.setdefault("content", "")
        safe_chunks.append(safe)
    return safe_chunks


def _sha256(file_bytes: bytes) -> str:
    return hashlib.sha256(file_bytes).hexdigest()
