import re
from dataclasses import dataclass
from io import BytesIO
from typing import Any

from azure.ai.documentintelligence import DocumentIntelligenceClient
from azure.core.credentials import AzureKeyCredential

from app.core.config import settings


MAX_CHUNK_CHARS = 1000
HTML_TABLE_RE = re.compile(r"<table\b[^>]*>.*?</table>", re.IGNORECASE | re.DOTALL)
MARKDOWN_BLOCK_RE = re.compile(r"\S.*?(?=\r?\n[ \t]*\r?\n|\Z)", re.DOTALL)
MARKDOWN_HEADING_RE = re.compile(r"^#{1,6}\s+(.+?)\s*$")
MARKDOWN_TABLE_SEPARATOR_RE = re.compile(
    r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$"
)


class AzureDiConfigurationError(RuntimeError):
    pass


class AzureDiParserError(RuntimeError):
    pass


@dataclass(frozen=True)
class AzureDiConfig:
    endpoint: str
    key: str
    model: str
    api_version: str
    output_format: str


def parse_pdf_with_azure_di(file_bytes: bytes):
    config = _load_config()
    client = _create_client(config)
    try:
        poller = client.begin_analyze_document(
            config.model,
            body=BytesIO(file_bytes),
            output_content_format=config.output_format,
        )
        result = poller.result()
    except Exception as exc:
        raise AzureDiParserError(
            f"Azure Document Intelligence analysis failed: {exc}"
        ) from exc
    finally:
        client.close()

    content = _strip_nul_characters(str(getattr(result, "content", "") or ""))
    chunks = chunks_from_azure_result(result, content=content)

    from app.services.pdf_parser import ParsedPdf

    return ParsedPdf(
        text=content,
        total_pages=len(getattr(result, "pages", []) or []),
        chunks=chunks,
        parser="azure_di",
    )


def chunks_from_azure_result(
    result: Any,
    *,
    content: str | None = None,
    max_chunk_chars: int = MAX_CHUNK_CHARS,
) -> list[dict[str, Any]]:
    if max_chunk_chars <= 0:
        raise ValueError("max_chunk_chars must be greater than zero.")

    markdown = _strip_nul_characters(
        str(getattr(result, "content", "") or "") if content is None else content
    )
    if not markdown.strip():
        return []

    page_spans = _page_spans(result)
    table_spans = _table_spans(result)
    chunks: list[dict[str, Any]] = []
    section_heading: str | None = None
    next_table_index = 0

    for block in _markdown_blocks(markdown):
        source_type = _source_type(block["content"])
        heading = _heading_text(block["content"])
        if heading:
            section_heading = heading

        table_index = None
        if source_type == "table":
            table_index = _table_index_for_range(
                table_spans,
                block["char_start"],
                block["char_end"],
            )
            if table_index is None:
                table_index = next_table_index
            next_table_index = max(next_table_index, table_index + 1)

        for split_block in _split_block(block, source_type, max_chunk_chars):
            chunks.append(
                {
                    "chunk_index": len(chunks),
                    "content": split_block["content"],
                    "page_number": _page_number_for_offset(
                        page_spans,
                        split_block["char_start"],
                    ),
                    "char_start": split_block["char_start"],
                    "char_end": split_block["char_end"],
                    "source_type": source_type,
                    "table_index": table_index,
                    "section_heading": section_heading,
                    **_line_metadata(
                        markdown,
                        split_block["char_start"],
                        split_block["char_end"],
                    ),
                }
            )

    return chunks


def _load_config() -> AzureDiConfig:
    parser = settings.DOCUMENT_PARSER.strip().lower()
    if parser != "azure_di":
        raise AzureDiConfigurationError(
            "DOCUMENT_PARSER must be set to azure_di. Legacy local parser fallback is disabled."
        )

    values = {
        "AZURE_DI_ENDPOINT": settings.AZURE_DI_ENDPOINT.strip(),
        "AZURE_DI_KEY": settings.AZURE_DI_KEY.strip(),
        "AZURE_DI_MODEL": settings.AZURE_DI_MODEL.strip(),
        "AZURE_DI_API_VERSION": settings.AZURE_DI_API_VERSION.strip(),
        "AZURE_DI_OUTPUT_FORMAT": settings.AZURE_DI_OUTPUT_FORMAT.strip().lower(),
    }
    missing = [name for name, value in values.items() if not value]
    if missing:
        raise AzureDiConfigurationError(
            "Azure Document Intelligence configuration is missing: "
            + ", ".join(missing)
            + ". Set the required values in .env."
        )
    if values["AZURE_DI_OUTPUT_FORMAT"] != "markdown":
        raise AzureDiConfigurationError(
            "AZURE_DI_OUTPUT_FORMAT must be set to markdown for layout-aware PDF parsing."
        )

    return AzureDiConfig(
        endpoint=values["AZURE_DI_ENDPOINT"],
        key=values["AZURE_DI_KEY"],
        model=values["AZURE_DI_MODEL"],
        api_version=values["AZURE_DI_API_VERSION"],
        output_format=values["AZURE_DI_OUTPUT_FORMAT"],
    )


def _create_client(config: AzureDiConfig) -> DocumentIntelligenceClient:
    return DocumentIntelligenceClient(
        endpoint=config.endpoint,
        credential=AzureKeyCredential(config.key),
        api_version=config.api_version,
    )


def _markdown_blocks(markdown: str) -> list[dict[str, Any]]:
    blocks = []
    cursor = 0
    for table_match in HTML_TABLE_RE.finditer(markdown):
        blocks.extend(_plain_markdown_blocks(markdown, cursor, table_match.start()))
        blocks.append(_trimmed_block(markdown, table_match.start(), table_match.end()))
        cursor = table_match.end()
    blocks.extend(_plain_markdown_blocks(markdown, cursor, len(markdown)))
    return [block for block in blocks if block["content"]]


def _plain_markdown_blocks(markdown: str, start: int, end: int) -> list[dict[str, Any]]:
    return [
        _trimmed_block(markdown, start + match.start(), start + match.end())
        for match in MARKDOWN_BLOCK_RE.finditer(markdown[start:end])
    ]


def _trimmed_block(markdown: str, start: int, end: int) -> dict[str, Any]:
    raw = markdown[start:end]
    leading = len(raw) - len(raw.lstrip())
    trailing = len(raw.rstrip())
    char_start = start + leading
    char_end = start + trailing
    return {
        "content": markdown[char_start:char_end],
        "char_start": char_start,
        "char_end": char_end,
    }


def _split_block(
    block: dict[str, Any],
    source_type: str,
    max_chunk_chars: int,
) -> list[dict[str, Any]]:
    if source_type == "table" or len(block["content"]) <= max_chunk_chars:
        return [block]

    chunks = []
    text = block["content"]
    base_offset = block["char_start"]
    cursor = 0
    while cursor < len(text):
        split_end = min(cursor + max_chunk_chars, len(text))
        if split_end < len(text):
            split_at = text.rfind(" ", cursor, split_end)
            if split_at > cursor:
                split_end = split_at
        raw = text[cursor:split_end]
        leading = len(raw) - len(raw.lstrip())
        trailing = len(raw.rstrip())
        if trailing > leading:
            chunks.append(
                {
                    "content": raw[leading:trailing],
                    "char_start": base_offset + cursor + leading,
                    "char_end": base_offset + cursor + trailing,
                }
            )
        cursor = split_end
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
    return chunks


def _source_type(content: str) -> str:
    if HTML_TABLE_RE.fullmatch(content) or _is_pipe_table(content):
        return "table"
    if _heading_text(content):
        return "heading"
    return "paragraph"


def _heading_text(content: str) -> str | None:
    first_line = content.splitlines()[0].strip()
    match = MARKDOWN_HEADING_RE.match(first_line)
    return match.group(1).strip() if match else None


def _is_pipe_table(content: str) -> bool:
    lines = [line for line in content.splitlines() if line.strip()]
    return len(lines) >= 2 and any(
        MARKDOWN_TABLE_SEPARATOR_RE.match(line) for line in lines[1:2]
    )


def _page_spans(result: Any) -> list[tuple[int, int, int]]:
    spans = []
    for fallback_page_number, page in enumerate(getattr(result, "pages", []) or [], start=1):
        page_number = int(getattr(page, "page_number", fallback_page_number))
        for span in getattr(page, "spans", []) or []:
            start = int(getattr(span, "offset", 0))
            spans.append((start, start + int(getattr(span, "length", 0)), page_number))
    return sorted(spans)


def _table_spans(result: Any) -> list[tuple[int, int, int]]:
    spans = []
    for table_index, table in enumerate(getattr(result, "tables", []) or []):
        for span in getattr(table, "spans", []) or []:
            start = int(getattr(span, "offset", 0))
            spans.append((start, start + int(getattr(span, "length", 0)), table_index))
    return sorted(spans)


def _page_number_for_offset(
    page_spans: list[tuple[int, int, int]],
    offset: int,
) -> int | None:
    preceding_page = None
    for start, end, page_number in page_spans:
        if start <= offset < end:
            return page_number
        if start > offset:
            break
        preceding_page = page_number
    return preceding_page


def _table_index_for_range(
    table_spans: list[tuple[int, int, int]],
    char_start: int,
    char_end: int,
) -> int | None:
    for start, end, table_index in table_spans:
        if start < char_end and char_start < end:
            return table_index
    return None


def _line_metadata(markdown: str, char_start: int, char_end: int) -> dict[str, Any]:
    line_spans = []
    offset = 0
    for line_index, line in enumerate(markdown.splitlines(keepends=True)):
        line_start = offset
        line_end = offset + len(line)
        offset = line_end
        if line_end <= char_start:
            continue
        if line_start >= char_end:
            break
        overlap_start = max(line_start, char_start)
        overlap_end = min(line_end, char_end)
        text = markdown[overlap_start:overlap_end].strip()
        if text:
            line_spans.append(
                {
                    "line_index": line_index,
                    "start": overlap_start - char_start,
                    "end": overlap_end - char_start,
                    "text": text,
                }
            )
    return {
        "line_count": len(line_spans),
        "line_start_index": line_spans[0]["line_index"] if line_spans else None,
        "line_end_index": line_spans[-1]["line_index"] if line_spans else None,
        "line_spans": line_spans,
    }


def _strip_nul_characters(text: str) -> str:
    return text.replace("\x00", "")
