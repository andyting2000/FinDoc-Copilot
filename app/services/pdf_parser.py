import re
from dataclasses import dataclass
from typing import Any, List

PAGE_MARKER_RE = re.compile(r"--- Page (\d+) ---")
FINANCIAL_CONTEXT_LINE_RE = re.compile(
    r"\b(total|assets?|liabilit(?:y|ies)|revenue|sales|income|profit|loss|equity|cash)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ParsedPdf:
    text: str
    total_pages: int
    chunks: list[dict[str, Any]]
    parser: str
    accelerator: str | None = None
    fallback_reason: str | None = None


def strip_nul_characters(text: str) -> str:
    return text.replace("\x00", "")


def parse_pdf_for_indexing(file_bytes: bytes) -> ParsedPdf:
    from app.services.azure_di_parser import parse_pdf_with_azure_di

    return parse_pdf_with_azure_di(file_bytes)


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
    return [
        chunk["content"]
        for chunk in chunk_text_with_metadata(text, chunk_size=chunk_size, overlap=overlap)
    ]


def chunk_text_with_metadata(
    text: str,
    chunk_size: int = 1000,
    overlap: int = 200,
) -> list[dict[str, Any]]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be greater than or equal to zero and less than chunk_size.")

    text = strip_nul_characters(text)
    chunks = []
    page_markers = [
        (match.start(), int(match.group(1)))
        for match in PAGE_MARKER_RE.finditer(text)
    ]
    line_spans = _non_empty_line_spans(text)
    if not line_spans:
        return []

    current_units: list[dict[str, int]] = []
    for unit in _line_units(line_spans):
        if unit["end"] - unit["start"] > chunk_size:
            if current_units:
                _append_chunk(chunks, text, current_units[0]["start"], current_units[-1]["end"], page_markers)
                current_units = _line_overlap_units(current_units, chunk_size, overlap)
            if current_units and unit["end"] - current_units[0]["start"] <= chunk_size:
                current_units.append(unit)
            else:
                current_units = []
                _split_long_span(chunks, text, unit["start"], unit["end"], chunk_size, page_markers)
            continue

        if not current_units:
            current_units = [unit]
            continue

        if unit["end"] - current_units[0]["start"] <= chunk_size:
            current_units.append(unit)
            continue

        _append_chunk(chunks, text, current_units[0]["start"], current_units[-1]["end"], page_markers)
        current_units = _line_overlap_units(current_units, chunk_size, overlap)
        if current_units and unit["end"] - current_units[0]["start"] <= chunk_size:
            current_units.append(unit)
        else:
            current_units = [unit]

    if current_units:
        _append_chunk(chunks, text, current_units[0]["start"], current_units[-1]["end"], page_markers)

    return chunks


def _non_empty_line_spans(text: str) -> list[dict[str, int | str]]:
    spans = []
    offset = 0
    for line_index, line in enumerate(text.splitlines(keepends=True)):
        start = offset
        end = offset + len(line)
        offset = end
        if not line.strip():
            continue
        spans.append({"line_index": line_index, "start": start, "end": end, "text": line})
    return spans


def _line_units(line_spans: list[dict[str, int | str]]) -> list[dict[str, int]]:
    units = []
    index = 0
    while index < len(line_spans):
        group_end = index
        if index + 1 < len(line_spans) and _is_financial_context_line(str(line_spans[index + 1]["text"])):
            group_end = index + 1
            while (
                group_end + 1 < len(line_spans)
                and _is_financial_context_line(str(line_spans[group_end]["text"]))
                and _is_financial_context_line(str(line_spans[group_end + 1]["text"]))
                and group_end - index + 1 < 4
            ):
                group_end += 1
            if (
                group_end + 1 < len(line_spans)
                and not _is_financial_context_line(str(line_spans[group_end + 1]["text"]))
                and group_end - index + 1 < 4
            ):
                group_end += 1
        elif _is_financial_context_line(str(line_spans[index]["text"])):
            group_end = min(index + 1, len(line_spans) - 1)

        units.append(
            {
                "start": int(line_spans[index]["start"]),
                "end": int(line_spans[group_end]["end"]),
                "line_count": group_end - index + 1,
            }
        )
        index = group_end + 1
    return units


def _is_financial_context_line(line: str) -> bool:
    return bool(FINANCIAL_CONTEXT_LINE_RE.search(line))


def _line_overlap_units(
    units: list[dict[str, int]],
    chunk_size: int,
    overlap: int,
) -> list[dict[str, int]]:
    max_lines = _line_overlap_count(chunk_size, overlap)
    if max_lines <= 0:
        return []

    selected: list[dict[str, int]] = []
    line_count = 0
    for unit in reversed(units):
        next_count = line_count + unit["line_count"]
        if next_count > max_lines:
            break
        candidate = [unit, *selected]
        if candidate[-1]["end"] - candidate[0]["start"] > chunk_size:
            break
        selected = candidate
        line_count = next_count
    return selected


def _line_overlap_count(chunk_size: int, overlap: int) -> int:
    if overlap <= 0:
        return 0
    return 1 if overlap < max(1, chunk_size // 4) else 2


def _append_chunk(
    chunks: list[dict[str, Any]],
    text: str,
    start: int,
    end: int,
    page_markers: list[tuple[int, int]],
) -> None:
    raw_chunk = text[start:end]
    leading_whitespace = len(raw_chunk) - len(raw_chunk.lstrip())
    trailing_position = len(raw_chunk.rstrip())
    char_start = start + leading_whitespace
    char_end = start + trailing_position
    chunk = text[char_start:char_end]
    if not chunk:
        return
    chunks.append(
        {
            "chunk_index": len(chunks),
            "content": chunk,
            "page_number": _page_number_for_offset(page_markers, char_start),
            "char_start": char_start,
            "char_end": char_end,
            **_line_metadata_for_chunk(text, char_start, char_end),
        }
    )


def _split_long_span(
    chunks: list[dict[str, Any]],
    text: str,
    start: int,
    end: int,
    chunk_size: int,
    page_markers: list[tuple[int, int]],
) -> None:
    line_spans = _line_spans_for_range(text, start, end)
    if len(line_spans) > 1:
        current_start: int | None = None
        current_end: int | None = None
        for line_start, line_end in line_spans:
            if line_end - line_start > chunk_size:
                if current_start is not None and current_end is not None:
                    _append_chunk(chunks, text, current_start, current_end, page_markers)
                current_start = None
                current_end = None
                _split_long_line(chunks, text, line_start, line_end, chunk_size, page_markers)
                continue

            if current_start is None:
                current_start = line_start
                current_end = line_end
                continue
            if line_end - current_start <= chunk_size:
                current_end = line_end
                continue

            _append_chunk(chunks, text, current_start, current_end, page_markers)
            current_start = line_start
            current_end = line_end

        if current_start is not None and current_end is not None:
            _append_chunk(chunks, text, current_start, current_end, page_markers)
        return

    _split_long_line(chunks, text, start, end, chunk_size, page_markers)


def _line_spans_for_range(text: str, start: int, end: int) -> list[tuple[int, int]]:
    spans = []
    cursor = start
    for line in text[start:end].splitlines(keepends=True):
        line_start = cursor
        line_end = cursor + len(line)
        cursor = line_end
        if line.strip():
            spans.append((line_start, line_end))
    return spans


def _line_metadata_for_chunk(text: str, char_start: int, char_end: int) -> dict[str, Any]:
    line_spans = []
    offset = 0
    for line_index, line in enumerate(text.splitlines(keepends=True)):
        line_start = offset
        line_end = offset + len(line)
        offset = line_end
        if line_end <= char_start:
            continue
        if line_start >= char_end:
            break
        overlap_start = max(line_start, char_start)
        overlap_end = min(line_end, char_end)
        line_text = text[overlap_start:overlap_end].strip()
        if not line_text:
            continue
        line_spans.append(
            {
                "line_index": line_index,
                "start": overlap_start - char_start,
                "end": overlap_end - char_start,
                "text": line_text,
            }
        )

    return {
        "line_count": len(line_spans),
        "line_start_index": line_spans[0]["line_index"] if line_spans else None,
        "line_end_index": line_spans[-1]["line_index"] if line_spans else None,
        "line_spans": line_spans,
    }


def _split_long_line(
    chunks: list[dict[str, Any]],
    text: str,
    start: int,
    end: int,
    chunk_size: int,
    page_markers: list[tuple[int, int]],
) -> None:
    cursor = start
    while cursor < end:
        split_end = min(cursor + chunk_size, end)
        if split_end < end:
            last_space = text.rfind(" ", cursor, split_end)
            if last_space > cursor:
                split_end = last_space
        if split_end <= cursor:
            split_end = min(cursor + chunk_size, end)
        _append_chunk(chunks, text, cursor, split_end, page_markers)
        cursor = split_end
        while cursor < end and text[cursor].isspace():
            cursor += 1


def _page_number_for_offset(page_markers: list[tuple[int, int]], offset: int) -> int:
    page_number = 1
    for marker_offset, marker_page in page_markers:
        if marker_offset > offset:
            break
        page_number = marker_page
    return page_number
