from types import SimpleNamespace

import pytest

from app.core.config import settings
from app.services import azure_di_parser


def test_azure_di_parser_requests_markdown_and_builds_layout_chunks(monkeypatch):
    markdown = """# Income Statement

Revenue increased during the year.

<table>
<tr><th>Metric</th><th>2025</th></tr>
<tr><td>Revenue</td><td>100</td></tr>
</table>

Net income was 20.
"""
    table_start = markdown.index("<table>")
    result = SimpleNamespace(
        content=markdown,
        pages=[
            SimpleNamespace(
                page_number=1,
                spans=[SimpleNamespace(offset=0, length=len(markdown))],
            )
        ],
        tables=[
            SimpleNamespace(
                spans=[
                    SimpleNamespace(
                        offset=table_start,
                        length=markdown.index("</table>") + len("</table>") - table_start,
                    )
                ]
            )
        ],
    )
    client = FakeClient(result)
    patch_azure_config(monkeypatch)
    monkeypatch.setattr(azure_di_parser, "_create_client", lambda _config: client)

    parsed = azure_di_parser.parse_pdf_with_azure_di(b"%PDF mocked")

    assert parsed.parser == "azure_di"
    assert parsed.total_pages == 1
    assert client.model == "prebuilt-layout"
    assert client.output_content_format == "markdown"
    assert client.closed is True
    assert [chunk["chunk_index"] for chunk in parsed.chunks] == list(
        range(len(parsed.chunks))
    )
    assert {chunk["page_number"] for chunk in parsed.chunks} == {1}
    assert parsed.chunks[0]["source_type"] == "heading"
    assert parsed.chunks[0]["section_heading"] == "Income Statement"
    table_chunk = next(chunk for chunk in parsed.chunks if chunk["source_type"] == "table")
    assert table_chunk["content"] == markdown[
        table_chunk["char_start"]:table_chunk["char_end"]
    ]
    assert "<table>" in table_chunk["content"]
    assert "<td>Revenue</td><td>100</td>" in table_chunk["content"]
    assert table_chunk["table_index"] == 0
    assert table_chunk["section_heading"] == "Income Statement"


def test_azure_di_chunks_preserve_pipe_markdown_table_and_strip_nul():
    markdown = """# Balance Sheet

| Metric | 2025 |
| --- | ---: |
| Total assets | 42,000 |

Net income\x00 was 20.
"""
    result = SimpleNamespace(
        content=markdown,
        pages=[
            SimpleNamespace(
                page_number=3,
                spans=[SimpleNamespace(offset=0, length=len(markdown))],
            )
        ],
        tables=[],
    )

    chunks = azure_di_parser.chunks_from_azure_result(result)

    table_chunk = next(chunk for chunk in chunks if chunk["source_type"] == "table")
    assert table_chunk["content"] == (
        "| Metric | 2025 |\n| --- | ---: |\n| Total assets | 42,000 |"
    )
    assert table_chunk["table_index"] == 0
    assert table_chunk["page_number"] == 3
    assert all("\x00" not in chunk["content"] for chunk in chunks)


def test_azure_di_chunk_generation_is_deterministic():
    markdown = "# Heading\n\n" + " ".join(f"word-{index}" for index in range(80))
    result = SimpleNamespace(content=markdown, pages=[], tables=[])

    first = azure_di_parser.chunks_from_azure_result(result, max_chunk_chars=120)
    second = azure_di_parser.chunks_from_azure_result(result, max_chunk_chars=120)

    assert first == second
    assert [chunk["chunk_index"] for chunk in first] == list(range(len(first)))
    assert all(chunk["char_start"] < chunk["char_end"] for chunk in first)
    assert all("\x00" not in chunk["content"] for chunk in first)


def test_azure_di_parser_rejects_missing_configuration(monkeypatch):
    patch_azure_config(monkeypatch)
    monkeypatch.setattr(settings, "AZURE_DI_ENDPOINT", "")

    with pytest.raises(
        azure_di_parser.AzureDiConfigurationError,
        match=r"AZURE_DI_ENDPOINT.*Set the required values in \.env",
    ):
        azure_di_parser.parse_pdf_with_azure_di(b"%PDF")


def test_azure_di_parser_wraps_service_failure(monkeypatch):
    patch_azure_config(monkeypatch)
    client = FakeClient(error=RuntimeError("service unavailable"))
    monkeypatch.setattr(azure_di_parser, "_create_client", lambda _config: client)

    with pytest.raises(
        azure_di_parser.AzureDiParserError,
        match="Azure Document Intelligence analysis failed: service unavailable",
    ):
        azure_di_parser.parse_pdf_with_azure_di(b"%PDF")

    assert client.closed is True


class FakeClient:
    def __init__(self, result=None, error=None):
        self._result = result
        self.error = error
        self.closed = False
        self.model = None
        self.output_content_format = None

    def begin_analyze_document(self, model, *, body, output_content_format):
        assert body.read() == b"%PDF mocked" or body.getvalue() == b"%PDF"
        self.model = model
        self.output_content_format = output_content_format
        return self

    def close(self):
        self.closed = True

    def result(self):
        if self.error:
            raise self.error
        return self._result


def patch_azure_config(monkeypatch):
    monkeypatch.setattr(settings, "DOCUMENT_PARSER", "azure_di")
    monkeypatch.setattr(settings, "AZURE_DI_ENDPOINT", "https://example.cognitiveservices.azure.com")
    monkeypatch.setattr(settings, "AZURE_DI_KEY", "test-key")
    monkeypatch.setattr(settings, "AZURE_DI_MODEL", "prebuilt-layout")
    monkeypatch.setattr(settings, "AZURE_DI_API_VERSION", "2024-11-30")
    monkeypatch.setattr(settings, "AZURE_DI_OUTPUT_FORMAT", "markdown")
