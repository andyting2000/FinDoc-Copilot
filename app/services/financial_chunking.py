from __future__ import annotations

import html
import re
from typing import Any

HTML_ROW_RE = re.compile(r"<tr\b[^>]*>(.*?)</tr>", re.IGNORECASE | re.DOTALL)
HTML_CELL_RE = re.compile(r"<t[dh]\b[^>]*>(.*?)</t[dh]>", re.IGNORECASE | re.DOTALL)
TAG_RE = re.compile(r"<[^>]+>")
YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
NUMBER_RE = re.compile(r"\(?-?\d[\d,]*(?:\.\d+)?\)?")
TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
NARRATIVE_TARGET_CHARS = 1200
TABLE_ROWS_PER_CHUNK = 4


def build_financial_chunks_v2(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    narrative_buffer: list[dict[str, Any]] = []
    seen_content: set[str] = set()

    def flush_narrative() -> None:
        nonlocal narrative_buffer
        if not narrative_buffer:
            return
        content = "\n\n".join(part["content"] for part in narrative_buffer).strip()
        metadata = _merge_metadata(narrative_buffer, source_type="paragraph")
        _append_deduped(output, content, metadata, seen_content)
        narrative_buffer = []

    for raw_chunk in chunks:
        chunk = dict(raw_chunk)
        source_type = str(chunk.get("source_type") or "paragraph")
        section_heading = _normalize_text(chunk.get("section_heading"))
        text = _normalize_text(chunk.get("content"))

        if source_type == "table":
            flush_narrative()
            for table_text in _contextual_table_chunks(chunk):
                metadata = _metadata_from_chunk(chunk, source_type="table")
                _append_deduped(output, table_text, metadata, seen_content)
            continue

        if not text:
            continue
        if _is_heading_only(chunk):
            flush_narrative()
            continue

        content = _contextual_narrative_text(text, section_heading)
        if not content:
            continue

        proposed = {
            "content": content,
            **_metadata_from_chunk(chunk, source_type="paragraph"),
        }
        if _should_flush_narrative(narrative_buffer, proposed):
            flush_narrative()
        narrative_buffer.append(proposed)

    flush_narrative()
    return _renumber_chunks(output)


def table_rows_from_html(text: str) -> list[list[str]]:
    rows = []
    for row_match in HTML_ROW_RE.finditer(str(text or "")):
        cells = [
            _normalize_text(TAG_RE.sub("", html.unescape(cell_match.group(1))))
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
    return _normalize_text(TAG_RE.sub(" ", html.unescape(str(text or ""))))


def _contextual_table_chunks(chunk: dict[str, Any]) -> list[str]:
    raw_text = str(chunk.get("content") or "")
    rows = table_rows_from_html(raw_text)
    if not rows:
        plain = plain_table_text(raw_text)
        section = _normalize_text(chunk.get("section_heading"))
        lines = []
        if section and section.casefold() not in plain.casefold():
            lines.append(f"Section: {section}")
        if plain:
            lines.append(plain)
        return ["\n".join(lines)] if lines else []

    section = _normalize_text(chunk.get("section_heading"))
    table_title = _table_title_from_rows(rows)
    plain = plain_table_text(raw_text)
    years = sorted(set(YEAR_RE.findall(plain)))
    header_rows = [
        " | ".join(row)
        for row in rows
        if any(YEAR_RE.search(cell) for cell in row)
    ]
    data_rows = [
        row
        for row in rows
        if any(NUMBER_RE.search(cell) for cell in row)
        and any(re.search(r"[A-Za-z]", cell) for cell in row)
    ]
    if not data_rows:
        data_rows = rows

    outputs = []
    for start in range(0, len(data_rows), TABLE_ROWS_PER_CHUNK):
        lines: list[str] = []
        if section:
            lines.append(f"Section: {section}")
        if table_title:
            lines.append(f"Table: {table_title}")
        if years:
            lines.append("Years: " + " | ".join(years))
        for header in header_rows[:2]:
            lines.append(f"Header: {header}")
        for row in data_rows[start:start + TABLE_ROWS_PER_CHUNK]:
            label = row[0]
            values = " | ".join(row[1:]) if len(row) > 1 else ""
            lines.append(f"Metric: {label}")
            if values:
                lines.append(f"Values: {values}")
        outputs.append("\n".join(lines))
    return outputs


def _contextual_narrative_text(text: str, section_heading: str) -> str:
    if not section_heading or section_heading.casefold() in text.casefold():
        return text
    return f"Section: {section_heading}\n{text}"


def _should_flush_narrative(
    current: list[dict[str, Any]],
    proposed: dict[str, Any],
) -> bool:
    if not current:
        return False
    current_section = current[-1].get("section_heading")
    proposed_section = proposed.get("section_heading")
    if current_section != proposed_section:
        return True
    current_page = current[-1].get("page_number")
    proposed_page = proposed.get("page_number")
    if current_page != proposed_page:
        return True
    current_chars = sum(len(part["content"]) for part in current)
    return current_chars + len(proposed["content"]) > NARRATIVE_TARGET_CHARS


def _append_deduped(
    chunks: list[dict[str, Any]],
    content: str,
    metadata: dict[str, Any],
    seen_content: set[str],
) -> None:
    normalized = _normalize_content(content)
    if not normalized:
        return
    dedupe_key = _normalize_text(normalized).casefold()
    if dedupe_key in seen_content:
        return
    seen_content.add(dedupe_key)
    chunks.append({"content": normalized, **metadata})


def _renumber_chunks(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized = []
    for index, raw_chunk in enumerate(chunks):
        chunk = dict(raw_chunk)
        chunk["chunk_index"] = index
        chunk.setdefault("content", "")
        normalized.append(chunk)
    return normalized


def _metadata_from_chunk(
    chunk: dict[str, Any],
    *,
    source_type: str,
) -> dict[str, Any]:
    return {
        "page_number": chunk.get("page_number"),
        "char_start": chunk.get("char_start"),
        "char_end": chunk.get("char_end"),
        "source_type": source_type,
        "table_index": chunk.get("table_index") if source_type == "table" else None,
        "section_heading": chunk.get("section_heading"),
        "line_start_index": chunk.get("line_start_index"),
        "line_end_index": chunk.get("line_end_index"),
        "line_spans": _line_spans_with_source(chunk),
    }


def _merge_metadata(
    parts: list[dict[str, Any]],
    *,
    source_type: str,
) -> dict[str, Any]:
    page_numbers = {part.get("page_number") for part in parts}
    page_numbers.discard(None)
    section_headings = [part.get("section_heading") for part in parts if part.get("section_heading")]
    char_starts = [part.get("char_start") for part in parts if part.get("char_start") is not None]
    char_ends = [part.get("char_end") for part in parts if part.get("char_end") is not None]
    line_start_indices = [
        part.get("line_start_index")
        for part in parts
        if part.get("line_start_index") is not None
    ]
    line_end_indices = [
        part.get("line_end_index")
        for part in parts
        if part.get("line_end_index") is not None
    ]
    line_spans = []
    for part in parts:
        for span in part.get("line_spans") or []:
            line_spans.append(span)
    return {
        "page_number": next(iter(page_numbers)) if len(page_numbers) == 1 else None,
        "char_start": min(char_starts) if char_starts else None,
        "char_end": max(char_ends) if char_ends else None,
        "source_type": source_type,
        "table_index": None,
        "section_heading": section_headings[0] if section_headings else None,
        "line_start_index": min(line_start_indices) if line_start_indices else None,
        "line_end_index": max(line_end_indices) if line_end_indices else None,
        "line_spans": line_spans or None,
    }


def _line_spans_with_source(chunk: dict[str, Any]) -> list[dict[str, Any]] | None:
    spans = chunk.get("line_spans")
    if not spans:
        return None
    enriched = []
    for span in spans:
        if isinstance(span, dict):
            enriched.append({**span, "source_chunk_index": chunk.get("chunk_index")})
    return enriched or None


def _table_title_from_rows(rows: list[list[str]]) -> str | None:
    for row in rows[:3]:
        row_text = _normalize_text(" ".join(row))
        if not row_text or YEAR_RE.search(row_text) or NUMBER_RE.search(row_text):
            continue
        if len(row_text) <= 140:
            return row_text
    return None


def _is_heading_only(chunk: dict[str, Any]) -> bool:
    text = _normalize_text(chunk.get("content"))
    if not text:
        return False
    if str(chunk.get("source_type") or "").casefold() == "heading":
        return True
    if NUMBER_RE.search(text):
        return False
    tokens = TOKEN_RE.findall(text)
    if not tokens or len(tokens) > 12 or len(text) > 140:
        return False
    letters = [char for char in text if char.isalpha()]
    return bool(letters) and sum(1 for char in letters if char.isupper()) / len(letters) > 0.75


def _normalize_text(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _normalize_content(text: Any) -> str:
    lines = [_normalize_text(line) for line in str(text or "").splitlines()]
    return "\n".join(line for line in lines if line)
