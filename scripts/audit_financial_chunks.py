from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.services.financial_chunking import build_financial_chunks_v2  # noqa: E402

PARSE_CACHE_NAME = "azure_di_parse_snapshot.json"
PDF_EXTRACTION_NAME = "pdf_extraction.json"
EVALUATION_NAME = "evaluation.json"
DEFAULT_METRICS = (
    "revenue",
    "turnover",
    "sales",
    "gross profit",
    "profit before tax",
    "profit before taxation",
    "loss before tax",
    "loss before taxation",
    "total assets",
    "cash",
    "bank balances",
    "cash and bank balances",
    "other payables",
    "other payable",
    "accruals",
    "amount due to director",
    "amount due to directors",
    "accumulated losses",
    "retained earnings",
    "total liabilities",
    "total equity",
)

TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
NUMBER_RE = re.compile(r"\(?-?\d[\d,]*(?:\.\d+)?\)?")
YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
HTML_ROW_RE = re.compile(r"<tr\b[^>]*>(.*?)</tr>", re.IGNORECASE | re.DOTALL)
HTML_CELL_RE = re.compile(r"<t[dh]\b[^>]*>(.*?)</t[dh]>", re.IGNORECASE | re.DOTALL)
TAG_RE = re.compile(r"<[^>]+>")
PUNCT_ONLY_RE = re.compile(r"^[\W_]+$")
NOTE_REF_RE = re.compile(r"^(?:note\s*)?\d+(?:\.\d+)?$", re.IGNORECASE)


@dataclass(frozen=True)
class AuditDocument:
    company_folder: str
    document_id: str | None
    filename: str
    page_count: int
    chunks: list[dict[str, Any]]
    source: str


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def normalize_for_duplicate(text: str) -> str:
    return normalize_text(text).casefold()


def text_tokens(text: str) -> list[str]:
    return TOKEN_RE.findall(str(text or "").casefold())


def strip_number_text(text: str) -> str:
    return re.sub(r"[^0-9A-Za-z]", "", str(text or "")).casefold()


def number_variants(value: Any) -> set[str]:
    raw = str(value or "").strip()
    if not raw:
        return set()
    negative = raw.startswith("-")
    digits = re.sub(r"[^0-9.]", "", raw)
    if not digits:
        return set()
    whole, dot, fractional = digits.partition(".")
    whole = whole.lstrip("0") or "0"
    base = whole + (dot + fractional.rstrip("0") if fractional.rstrip("0") else "")
    comma = f"{int(whole):,}" + (dot + fractional.rstrip("0") if fractional.rstrip("0") else "")
    variants = {base, comma}
    if negative or "(" in raw:
        variants.update({f"-{base}", f"-{comma}", f"({base})", f"({comma})"})
    return variants


def contains_value(text: str, value: Any) -> bool:
    searchable = str(text or "")
    compact = strip_number_text(searchable)
    for variant in number_variants(value):
        if variant and variant in searchable:
            return True
        if strip_number_text(variant) and strip_number_text(variant) in compact:
            return True
    return False


def has_metric_label(text: str, labels: list[str] | tuple[str, ...] = DEFAULT_METRICS) -> bool:
    lowered = str(text or "").casefold()
    return any(label.casefold() in lowered for label in labels if label)


def is_numeric_only(text: str) -> bool:
    stripped = normalize_text(text)
    return bool(stripped) and bool(NUMBER_RE.fullmatch(stripped))


def is_year_only(text: str) -> bool:
    stripped = normalize_text(text)
    return bool(YEAR_RE.fullmatch(stripped))


def is_heading_only(chunk: dict[str, Any]) -> bool:
    text = normalize_text(chunk.get("content"))
    if not text:
        return False
    if str(chunk.get("source_type") or "").casefold() == "heading":
        return True
    if NUMBER_RE.search(text):
        return False
    tokens = text_tokens(text)
    if not tokens or len(tokens) > 12 or len(text) > 140:
        return False
    letters = [char for char in text if char.isalpha()]
    return bool(letters) and sum(1 for char in letters if char.isupper()) / len(letters) > 0.75


def is_note_reference_only(text: str) -> bool:
    return bool(NOTE_REF_RE.fullmatch(normalize_text(text)))


def chunk_flags(chunk: dict[str, Any], duplicate_counts: Counter[str]) -> dict[str, bool]:
    text = str(chunk.get("content") or "")
    stripped = text.strip()
    normalized = normalize_for_duplicate(text)
    return {
        "empty": text == "",
        "whitespace_only": text != "" and stripped == "",
        "lt_25_chars": len(stripped) < 25,
        "lt_50_chars": len(stripped) < 50,
        "lt_100_chars": len(stripped) < 100,
        "lt_200_chars": len(stripped) < 200,
        "numeric_only": is_numeric_only(stripped),
        "year_only": is_year_only(stripped),
        "heading_only": is_heading_only(chunk),
        "note_reference_only": is_note_reference_only(stripped),
        "punctuation_only": bool(stripped) and bool(PUNCT_ONLY_RE.fullmatch(stripped)),
        "duplicate": bool(normalized) and duplicate_counts[normalized] > 1,
    }


def table_rows_from_html(text: str) -> list[list[str]]:
    rows = []
    for row_match in HTML_ROW_RE.finditer(str(text or "")):
        cells = [
            normalize_text(TAG_RE.sub("", html.unescape(cell_match.group(1))))
            for cell_match in HTML_CELL_RE.finditer(row_match.group(1))
        ]
        cells = [cell for cell in cells if cell]
        if cells:
            rows.append(cells)
    return rows


def plain_table_text(text: str) -> str:
    rows = table_rows_from_html(text)
    if rows:
        return "\n".join(" | ".join(row) for row in rows)
    return normalize_text(TAG_RE.sub(" ", html.unescape(str(text or ""))))


def chunk_analysis_record(document: AuditDocument, chunk: dict[str, Any], flags: dict[str, bool]) -> dict[str, Any]:
    text = str(chunk.get("content") or "")
    source_type = str(chunk.get("source_type") or "unknown")
    table_text = plain_table_text(text) if source_type == "table" else text
    has_metric = has_metric_label(table_text)
    has_number = bool(NUMBER_RE.search(table_text))
    years = sorted(set(YEAR_RE.findall(table_text)))
    section_heading = chunk.get("section_heading")
    return {
        "source": document.source,
        "company_folder": document.company_folder,
        "document_id": document.document_id,
        "filename": document.filename,
        "chunk_index": chunk.get("chunk_index"),
        "page_number": chunk.get("page_number"),
        "char_count": len(text.strip()),
        "source_type": source_type,
        "table_index": chunk.get("table_index"),
        "has_section_heading": bool(section_heading),
        "has_table_index": chunk.get("table_index") is not None,
        "has_page_number": chunk.get("page_number") is not None,
        "has_metric_label": has_metric,
        "has_numeric_value": has_number,
        "has_year": bool(years),
        "has_current_and_comparative_year": len(years) >= 2,
        "metric_value_cooccurs": has_metric and has_number,
        "metric_year_cooccurs": has_metric and bool(years),
        "table_title_context": source_type == "table" and (bool(section_heading) or _table_has_title(table_text)),
        "section_context": bool(section_heading),
        **flags,
    }


def summarize_document(document: AuditDocument) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    duplicate_counts = Counter(
        normalize_for_duplicate(chunk.get("content"))
        for chunk in document.chunks
        if normalize_for_duplicate(chunk.get("content"))
    )
    chunk_records = []
    lengths = []
    source_types = Counter()
    for chunk in document.chunks:
        text = str(chunk.get("content") or "")
        lengths.append(len(text.strip()))
        source_types[str(chunk.get("source_type") or "unknown")] += 1
        flags = chunk_flags(chunk, duplicate_counts)
        chunk_records.append(chunk_analysis_record(document, chunk, flags))

    total = len(chunk_records)
    table_count = source_types.get("table", 0)
    narrative_count = total - table_count
    summary = {
        "source": document.source,
        "company_folder": document.company_folder,
        "document_id": document.document_id,
        "filename": document.filename,
        "page_count": document.page_count,
        "chunk_count": total,
        "chunks_per_page": _rate(total, document.page_count),
        "min_chunk_chars": min(lengths) if lengths else 0,
        "p25_chunk_chars": _percentile(lengths, 25),
        "median_chunk_chars": median(lengths) if lengths else 0,
        "p75_chunk_chars": _percentile(lengths, 75),
        "max_chunk_chars": max(lengths) if lengths else 0,
        "approx_token_median": median([len(text_tokens(c.get("content"))) for c in document.chunks]) if document.chunks else 0,
        "source_type_distribution": dict(sorted(source_types.items())),
        "table_chunk_count": table_count,
        "narrative_chunk_count": narrative_count,
        "chunks_with_section_heading": sum(1 for r in chunk_records if r["has_section_heading"]),
        "chunks_with_table_index": sum(1 for r in chunk_records if r["has_table_index"]),
        "chunks_with_page_number": sum(1 for r in chunk_records if r["has_page_number"]),
    }
    for name in (
        "empty",
        "whitespace_only",
        "lt_25_chars",
        "lt_50_chars",
        "lt_100_chars",
        "lt_200_chars",
        "numeric_only",
        "year_only",
        "heading_only",
        "note_reference_only",
        "punctuation_only",
        "duplicate",
    ):
        count = sum(1 for record in chunk_records if record[name])
        summary[f"{name}_count"] = count
        summary[f"{name}_rate"] = _rate(count, total)

    financial_records = [record for record in chunk_records if record["has_metric_label"] or record["has_numeric_value"]]
    metric_records = [record for record in chunk_records if record["has_metric_label"]]
    numeric_records = [record for record in chunk_records if record["has_numeric_value"]]
    table_records = [record for record in chunk_records if record["source_type"] == "table"]
    summary.update(
        {
            "metric_value_cooccurrence_rate": _rate(
                sum(1 for record in metric_records if record["metric_value_cooccurs"]),
                len(metric_records),
            ),
            "metric_year_cooccurrence_rate": _rate(
                sum(1 for record in metric_records if record["metric_year_cooccurs"]),
                len(metric_records),
            ),
            "current_comparative_cooccurrence_rate": _rate(
                sum(1 for record in metric_records if record["has_current_and_comparative_year"]),
                len(metric_records),
            ),
            "table_title_context_rate": _rate(
                sum(1 for record in table_records if record["table_title_context"]),
                len(table_records),
            ),
            "section_context_rate": _rate(
                sum(1 for record in financial_records if record["section_context"]),
                len(financial_records),
            ),
            "orphan_numeric_rate": _rate(
                sum(1 for record in numeric_records if not record["has_metric_label"]),
                len(numeric_records),
            ),
            "orphan_header_rate": _rate(
                sum(1 for record in chunk_records if record["heading_only"]),
                total,
            ),
        }
    )
    return summary, chunk_records


def representative_metric_records(
    documents: list[AuditDocument],
    known_metrics: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    by_company = {document.company_folder: document for document in documents}
    results = []
    for metric in known_metrics:
        company = metric.get("company_folder")
        document = by_company.get(company)
        if document is None:
            continue
        aliases = _metric_aliases(metric)
        expected_values = [
            value
            for value in (
                metric.get("expected_current_value"),
                metric.get("expected_comparative_value"),
                metric.get("extracted_value"),
                metric.get("extracted_comparative_value"),
                metric.get("xbrl_value"),
                metric.get("xbrl_comparative_value"),
            )
            if value not in (None, "")
        ]
        for value in metric.get("expected_values") or []:
            if value not in expected_values:
                expected_values.append(value)
        years = [str(year) for year in (metric.get("current_year"), metric.get("comparative_year")) if year]
        metric_chunks = []
        value_chunks = []
        coherent_chunks = []
        metric_year_chunks = []
        metric_current_comparative_chunks = []
        metadata_chunks = []
        for chunk in document.chunks:
            text = str(chunk.get("content") or "")
            table_text = plain_table_text(text)
            combined = f"{chunk.get('section_heading') or ''}\n{table_text}"
            metric_present = any(alias.casefold() in combined.casefold() for alias in aliases)
            value_present = any(contains_value(combined, value) for value in expected_values)
            year_present = any(year in combined for year in years)
            current_value = metric.get("expected_current_value") or metric.get("extracted_value") or metric.get("xbrl_value")
            comparative_value = (
                metric.get("expected_comparative_value")
                or metric.get("extracted_comparative_value")
                or metric.get("xbrl_comparative_value")
            )
            both_values = bool(current_value and comparative_value and contains_value(combined, current_value) and contains_value(combined, comparative_value))
            if metric_present:
                metric_chunks.append(chunk.get("chunk_index"))
            if value_present:
                value_chunks.append(chunk.get("chunk_index"))
            if metric_present and value_present:
                coherent_chunks.append(chunk.get("chunk_index"))
            if metric_present and year_present:
                metric_year_chunks.append(chunk.get("chunk_index"))
            if metric_present and both_values:
                metric_current_comparative_chunks.append(chunk.get("chunk_index"))
            if metric_present and (chunk.get("section_heading") or chunk.get("table_index") is not None):
                metadata_chunks.append(chunk.get("chunk_index"))
        results.append(
            {
                "source": metric.get("source") or "known_metric",
                "company_folder": company,
                "case_id": metric.get("id"),
                "metric_name": metric.get("expected_metric") or metric.get("metric_name"),
                "aliases": aliases,
                "expected_values": expected_values,
                "metric_appears_anywhere": bool(metric_chunks),
                "value_appears_anywhere": bool(value_chunks),
                "metric_and_expected_value_same_chunk": bool(coherent_chunks),
                "metric_and_year_same_chunk": bool(metric_year_chunks),
                "metric_current_comparative_values_same_chunk": bool(metric_current_comparative_chunks),
                "table_or_section_metadata_present": bool(metadata_chunks),
                "metric_chunk_indices": metric_chunks[:10],
                "value_chunk_indices": value_chunks[:10],
                "coherent_chunk_indices": coherent_chunks[:10],
            }
        )
    return results


def build_chunking_v2(document: AuditDocument) -> AuditDocument:
    return AuditDocument(
        company_folder=document.company_folder,
        document_id=document.document_id,
        filename=document.filename,
        page_count=document.page_count,
        chunks=build_financial_chunks_v2(document.chunks),
        source="chunking_v2",
    )


def _contextual_table_chunks(chunk: dict[str, Any], rows_per_chunk: int = 4) -> list[str]:
    text = str(chunk.get("content") or "")
    rows = table_rows_from_html(text)
    if not rows:
        plain = plain_table_text(text)
        return [plain] if plain else []
    section = normalize_text(chunk.get("section_heading"))
    years = sorted(set(YEAR_RE.findall(plain_table_text(text))))
    header_rows = [" | ".join(row) for row in rows if any(YEAR_RE.search(cell) for cell in row)]
    data_rows = [row for row in rows if any(NUMBER_RE.search(cell) for cell in row) and any(re.search(r"[A-Za-z]", cell) for cell in row)]
    if not data_rows:
        data_rows = rows
    outputs = []
    for start in range(0, len(data_rows), rows_per_chunk):
        group = data_rows[start:start + rows_per_chunk]
        lines = []
        if section:
            lines.append(f"Section: {section}")
        if years:
            lines.append("Years: " + " | ".join(years))
        for header in header_rows[:2]:
            lines.append(f"Header: {header}")
        for row in group:
            label = row[0]
            values = " | ".join(row[1:]) if len(row) > 1 else ""
            lines.append(f"Metric: {label}")
            if values:
                lines.append(f"Values: {values}")
        outputs.append("\n".join(lines))
    return outputs


def load_parse_cache_documents(xbrl_dir: Path) -> list[AuditDocument]:
    documents = []
    for path in sorted(xbrl_dir.glob(f"*/{PARSE_CACHE_NAME}")):
        snapshot = json.loads(path.read_text(encoding="utf-8"))
        chunks = list(snapshot.get("chunks") or [])
        documents.append(
            AuditDocument(
                company_folder=str(snapshot.get("company_folder") or path.parent.name),
                document_id=None,
                filename=str(snapshot.get("source_pdf_filename") or path.parent.name),
                page_count=int(snapshot.get("page_count") or 0),
                chunks=chunks,
                source="parse_cache",
            )
        )
    return documents


def load_current_index_documents(owner_email: str | None = None) -> tuple[list[AuditDocument], str | None]:
    try:
        from app.db.connection import get_conn, release_conn
    except Exception as exc:
        return [], f"Could not import database connection: {exc}"

    owner_user_id = _user_id_for_email(owner_email) if owner_email else None
    conn = None
    try:
        conn = get_conn()
        cur = conn.cursor()
        params: list[Any] = []
        owner_filter = ""
        if owner_user_id:
            owner_filter = "AND d.owner_user_id = %s"
            params.append(owner_user_id)
        cur.execute(
            f"""
            SELECT
                d.document_id::text,
                d.owner_user_id,
                d.original_filename,
                d.total_pages,
                e.chunk_index,
                e.content,
                e.page_number,
                e.char_start,
                e.char_end,
                e.source_type,
                e.table_index,
                e.section_heading,
                e.line_start_index,
                e.line_end_index,
                e.line_spans
            FROM documents d
            JOIN embeddings e
              ON e.document_id = d.document_id
             AND e.owner_user_id = d.owner_user_id
            WHERE d.status = 'indexed'
              {owner_filter}
            ORDER BY d.original_filename, e.chunk_index
            """,
            params,
        )
        grouped: dict[str, dict[str, Any]] = {}
        for row in cur.fetchall():
            doc_id = row[0]
            entry = grouped.setdefault(
                doc_id,
                {
                    "document_id": doc_id,
                    "owner_user_id": row[1],
                    "filename": row[2],
                    "page_count": row[3],
                    "chunks": [],
                },
            )
            entry["chunks"].append(
                {
                    "chunk_index": row[4],
                    "content": row[5],
                    "page_number": row[6],
                    "char_start": row[7],
                    "char_end": row[8],
                    "source_type": row[9],
                    "table_index": row[10],
                    "section_heading": row[11],
                    "line_start_index": row[12],
                    "line_end_index": row[13],
                    "line_spans": row[14],
                }
            )
        return [
            AuditDocument(
                company_folder=_company_folder_for_filename(value["filename"]),
                document_id=value["document_id"],
                filename=value["filename"],
                page_count=int(value["page_count"] or 0),
                chunks=value["chunks"],
                source="current_index",
            )
            for value in grouped.values()
        ], None
    except Exception as exc:
        return [], f"Could not read current indexed chunks: {exc}"
    finally:
        if conn is not None:
            release_conn(conn)


def load_known_metrics(goldset_path: Path, xbrl_dir: Path) -> list[dict[str, Any]]:
    metrics: list[dict[str, Any]] = []
    if goldset_path.exists():
        for case in json.loads(goldset_path.read_text(encoding="utf-8")):
            if case.get("unsupported_expected"):
                continue
            metrics.append({**case, "source": "rag_goldset"})

    for path in sorted(xbrl_dir.glob(f"*/{PDF_EXTRACTION_NAME}")):
        snapshot = json.loads(path.read_text(encoding="utf-8"))
        for metric in snapshot.get("metrics") or []:
            metrics.append({**metric, "source": "pdf_extraction"})

    for path in sorted(xbrl_dir.glob(f"*/{EVALUATION_NAME}")):
        evaluation = json.loads(path.read_text(encoding="utf-8"))
        for result in evaluation.get("metric_results") or []:
            if result.get("status") not in {"matched", "mismatch"}:
                continue
            metrics.append(
                {
                    **result,
                    "source": f"xbrl_{result.get('status')}",
                    "metric_name": result.get("metric_name"),
                    "company_folder": result.get("company_folder") or evaluation.get("company_folder"),
                    "extracted_value": result.get("extracted_value"),
                    "extracted_comparative_value": result.get("extracted_comparative_value"),
                    "row_label": result.get("pdf_row_label"),
                    "source_text": result.get("pdf_source_text"),
                    "current_year": _year_from_date(result.get("xbrl_period_end")),
                }
            )
    return metrics


def run_audit(
    *,
    xbrl_dir: Path,
    goldset_path: Path,
    output_dir: Path,
    owner_email: str | None = None,
) -> dict[str, Any]:
    parse_documents = load_parse_cache_documents(xbrl_dir)
    current_documents, db_error = load_current_index_documents(owner_email=owner_email)
    documents = current_documents or parse_documents
    known_metrics = load_known_metrics(goldset_path, xbrl_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    document_summaries = []
    chunk_records = []
    for document in documents:
        summary, records = summarize_document(document)
        document_summaries.append(summary)
        chunk_records.extend(records)

    representative_metrics = representative_metric_records(documents, known_metrics)
    chunking_v2_documents = [build_chunking_v2(document) for document in parse_documents]
    v2_summaries = []
    for document in chunking_v2_documents:
        company_dir = output_dir / "chunking_v2" / document.company_folder
        company_dir.mkdir(parents=True, exist_ok=True)
        (company_dir / "chunks.json").write_text(
            json.dumps(document.chunks, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        summary, _records = summarize_document(document)
        v2_summaries.append(summary)

    summary = {
        "status": "completed",
        "document_source": "current_index" if current_documents else "parse_cache",
        "db_error": db_error,
        "document_count": len(documents),
        "documents": document_summaries,
        "aggregate": aggregate_document_summaries(document_summaries),
        "representative_metric_count": len(representative_metrics),
        "representative_metrics": representative_metrics,
        "chunking_v2": {
            "document_count": len(chunking_v2_documents),
            "documents": v2_summaries,
            "aggregate": aggregate_document_summaries(v2_summaries),
        },
        "root_cause_classification": classify_root_cause(aggregate_document_summaries(document_summaries)),
        "chunking_v2_design": chunking_v2_design(),
        "embedding_performance_audit": embedding_performance_audit(),
    }
    write_jsonl(output_dir / "chunks.jsonl", chunk_records)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output_dir / "summary.md").write_text(summary_markdown(summary), encoding="utf-8")
    return summary


def aggregate_document_summaries(summaries: list[dict[str, Any]]) -> dict[str, Any]:
    total_chunks = sum(int(summary.get("chunk_count") or 0) for summary in summaries)
    total_pages = sum(int(summary.get("page_count") or 0) for summary in summaries)
    aggregate = {
        "document_count": len(summaries),
        "total_chunks": total_chunks,
        "total_pages": total_pages,
        "chunks_per_page": _rate(total_chunks, total_pages),
    }
    for key in (
        "lt_25_chars_count",
        "lt_50_chars_count",
        "lt_100_chars_count",
        "lt_200_chars_count",
        "numeric_only_count",
        "year_only_count",
        "heading_only_count",
        "note_reference_only_count",
        "duplicate_count",
    ):
        aggregate[key] = sum(int(summary.get(key) or 0) for summary in summaries)
        aggregate[key.replace("_count", "_rate")] = _rate(aggregate[key], total_chunks)
    for key in (
        "metric_value_cooccurrence_rate",
        "metric_year_cooccurrence_rate",
        "current_comparative_cooccurrence_rate",
        "table_title_context_rate",
        "section_context_rate",
        "orphan_numeric_rate",
        "orphan_header_rate",
    ):
        aggregate[key] = _weighted_average(summaries, key, "chunk_count")
    aggregate["median_chunk_chars"] = median([summary["median_chunk_chars"] for summary in summaries]) if summaries else 0
    return aggregate


def classify_root_cause(aggregate: dict[str, Any]) -> dict[str, Any]:
    causes = []
    evidence = []
    if aggregate.get("chunks_per_page", 0) >= 10 or aggregate.get("lt_100_chars_rate", 0) >= 0.25:
        causes.append("over_fragmented")
        evidence.append("High chunks-per-page or high sub-100-character chunk rate.")
    if aggregate.get("section_context_rate", 1) < 0.75:
        causes.append("under_contextualized")
        evidence.append("Many financial/numeric chunks lack section heading context.")
    if aggregate.get("table_title_context_rate", 1) < 0.75:
        causes.append("table_context_lost")
        evidence.append("Many table chunks lack title/section context in or near chunk text.")
    if not causes:
        causes.append("chunk coverage acceptable")
        evidence.append("Distribution and deterministic coherence rates do not show a dominant chunking failure.")
    classification = "mixed causes" if len(causes) > 1 else causes[0]
    return {"classification": classification, "causes": causes, "evidence": evidence}


def embedding_performance_audit() -> dict[str, Any]:
    return {
        "current_indexing_function": "app.services.pdf_indexing_service.embed_chunk_contents_with_progress",
        "one_remote_call_per_chunk": True,
        "sequential": True,
        "evidence": "The function loops over chunk_contents and calls embed_batch([content]) once per chunk.",
        "client_batch_size_configured": True,
        "client_batches_inputs": False,
        "batching_supported_by_current_client": False,
        "support_notes": (
            "HFInferenceEmbeddingClient accepts a batch_size setting but still calls "
            "feature_extraction once for each text. A real batch optimization needs a "
            "provider/client API check before behavior changes."
        ),
        "bounded_optimization_design": [
            "Add configurable embedding batch size only after confirming provider batch input support.",
            "Preserve chunk order exactly from input to stored embedding.",
            "Retry per batch with explicit failure of the whole index if any batch is incomplete.",
            "Validate every embedding dimension before deleting old chunks.",
            "Reject mixed embedding model or dimension within one indexing run.",
            "Do not silently store partial indexes.",
        ],
    }


def chunking_v2_design() -> list[str]:
    return [
        "Narrative chunks should carry the active section heading and use moderate semantic grouping.",
        "Heading-only chunks should not be indexed as standalone evidence unless they provide unique content.",
        "Financial table chunks should repeat section heading, table title when available, and year headers.",
        "Rows should keep row label and current/comparative values together.",
        "Large tables should be emitted as bounded row groups with repeated context.",
        "Important row-level evidence can use contextual row text: Section, Years, Metric, and Values.",
        "Missing metadata must remain missing rather than fabricated.",
    ]


def summary_markdown(summary: dict[str, Any]) -> str:
    aggregate = summary["aggregate"]
    v2 = summary["chunking_v2"]["aggregate"]
    root = summary["root_cause_classification"]
    lines = [
        "# Financial Chunk Audit",
        "",
        f"- Status: `{summary['status']}`",
        f"- Document source: `{summary['document_source']}`",
        f"- Documents audited: {summary['document_count']}",
        f"- Total chunks: {aggregate['total_chunks']}",
        f"- Total pages: {aggregate['total_pages']}",
        f"- Chunks per page: {aggregate['chunks_per_page']:.2f}",
        f"- Median chunk chars: {aggregate['median_chunk_chars']}",
        f"- <100 char chunk rate: {aggregate['lt_100_chars_rate']:.3f}",
        f"- <200 char chunk rate: {aggregate['lt_200_chars_rate']:.3f}",
        f"- Heading-only chunk rate: {aggregate['heading_only_rate']:.3f}",
        f"- Metric/value co-occurrence rate: {aggregate['metric_value_cooccurrence_rate']:.3f}",
        f"- Metric/year co-occurrence rate: {aggregate['metric_year_cooccurrence_rate']:.3f}",
        f"- Current/comparative co-occurrence rate: {aggregate['current_comparative_cooccurrence_rate']:.3f}",
        f"- Table title context rate: {aggregate['table_title_context_rate']:.3f}",
        f"- Section context rate: {aggregate['section_context_rate']:.3f}",
        f"- Orphan numeric rate: {aggregate['orphan_numeric_rate']:.3f}",
        f"- Root cause classification: `{root['classification']}`",
        "",
        "## Current vs chunking_v2",
        "",
        "| Metric | Current | chunking_v2 |",
        "| --- | ---: | ---: |",
        f"| Total chunks | {aggregate['total_chunks']} | {v2['total_chunks']} |",
        f"| Chunks/page | {aggregate['chunks_per_page']:.2f} | {v2['chunks_per_page']:.2f} |",
        f"| <100 char rate | {aggregate['lt_100_chars_rate']:.3f} | {v2['lt_100_chars_rate']:.3f} |",
        f"| Metric/value co-occurrence | {aggregate['metric_value_cooccurrence_rate']:.3f} | {v2['metric_value_cooccurrence_rate']:.3f} |",
        f"| Metric/year co-occurrence | {aggregate['metric_year_cooccurrence_rate']:.3f} | {v2['metric_year_cooccurrence_rate']:.3f} |",
        f"| Table title context | {aggregate['table_title_context_rate']:.3f} | {v2['table_title_context_rate']:.3f} |",
        f"| Orphan numeric | {aggregate['orphan_numeric_rate']:.3f} | {v2['orphan_numeric_rate']:.3f} |",
        "",
        "## Embedding Performance",
        "",
        f"- One remote call per chunk: `{summary['embedding_performance_audit']['one_remote_call_per_chunk']}`",
        f"- Sequential: `{summary['embedding_performance_audit']['sequential']}`",
        f"- Current client batch support confirmed: `{summary['embedding_performance_audit']['batching_supported_by_current_client']}`",
    ]
    if summary.get("db_error"):
        lines.extend(["", f"- Current index read warning: {summary['db_error']}"])
    return "\n".join(lines) + "\n"


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def _metric_aliases(metric: dict[str, Any]) -> list[str]:
    aliases = []
    for value in metric.get("expected_aliases") or []:
        if value:
            aliases.append(str(value))
    for key in ("expected_metric", "metric_name", "row_label", "pdf_row_label"):
        if metric.get(key):
            aliases.append(str(metric[key]).replace("_", " "))
    source_text = metric.get("source_text") or metric.get("pdf_source_text")
    if source_text:
        first_cell = str(source_text).split("|", 1)[0].strip()
        if first_cell:
            aliases.append(first_cell)
    deduped = []
    seen = set()
    for alias in aliases:
        normalized = alias.casefold()
        if normalized not in seen:
            seen.add(normalized)
            deduped.append(alias)
    return deduped or [str(metric.get("metric_name") or "")]


def _company_folder_for_filename(filename: str) -> str:
    stem = Path(filename).stem.casefold()
    mapping = {
        "bezlife": "bezlife-marketing-2024",
        "fine batik": "fine-batik-2024",
        "info house": "info-house-2024",
        "jconnector": "jconnector-2024",
        "rahsia": "Rahsia-Herbal-2024",
        "shield-plus": "Shield-Plus-2024",
        "shield plus": "Shield-Plus-2024",
    }
    for needle, folder in mapping.items():
        if needle in stem:
            return folder
    return stem.replace(" ", "-")


def _user_id_for_email(email: str | None) -> str | None:
    if not email:
        return None
    return hashlib.sha256(email.strip().lower().encode("utf-8")).hexdigest()[:16]


def _year_from_date(value: Any) -> str | None:
    text = str(value or "")
    match = YEAR_RE.search(text)
    return match.group(0) if match else None


def _table_has_title(table_text: str) -> bool:
    lowered = table_text.casefold()
    return any(word in lowered for word in ("statement", "note", "schedule", "financial position", "comprehensive income"))


def _rate(numerator: float, denominator: float) -> float:
    return float(numerator) / float(denominator) if denominator else 0.0


def _percentile(values: list[int], percentile: int) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    index = round((len(ordered) - 1) * (percentile / 100))
    return ordered[index]


def _weighted_average(summaries: list[dict[str, Any]], key: str, weight_key: str) -> float:
    numerator = sum(float(summary.get(key) or 0) * float(summary.get(weight_key) or 0) for summary in summaries)
    denominator = sum(float(summary.get(weight_key) or 0) for summary in summaries)
    return _rate(numerator, denominator)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit financial chunk quality without external calls.")
    parser.add_argument("--xbrl-dir", default="reports/xbrl_evaluation")
    parser.add_argument("--goldset", default="tests/fixtures/rag_eval_goldset.json")
    parser.add_argument("--output-dir", default="reports/chunk_audit")
    parser.add_argument("--owner-email", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_audit(
        xbrl_dir=Path(args.xbrl_dir),
        goldset_path=Path(args.goldset),
        output_dir=Path(args.output_dir),
        owner_email=args.owner_email,
    )
    aggregate = summary["aggregate"]
    print(f"Wrote chunk audit under {args.output_dir}")
    print(f"documents={summary['document_count']} chunks={aggregate['total_chunks']} pages={aggregate['total_pages']}")
    print(f"root_cause={summary['root_cause_classification']['classification']}")


if __name__ == "__main__":
    main()
