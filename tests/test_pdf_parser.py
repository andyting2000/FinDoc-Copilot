import pytest

import app.services.pdf_parser as pdf_parser
from app.services.pdf_parser import ParsedPdf


def test_parse_pdf_for_indexing_uses_azure_di_extraction(monkeypatch):
    def fake_extract(_file_bytes):
        return ParsedPdf(
            text="\n--- Page 1 ---\nRevenue was 100.",
            total_pages=1,
            chunks=[
                {
                    "chunk_index": 0,
                    "content": "Revenue was 100.",
                    "page_number": 1,
                    "char_start": 17,
                    "char_end": 33,
                }
            ],
            parser="azure_di",
        )

    monkeypatch.setattr(
        "app.services.azure_di_parser.parse_pdf_with_azure_di",
        fake_extract,
    )

    parsed = pdf_parser.parse_pdf_for_indexing(b"%PDF")

    assert parsed.parser == "azure_di"
    assert parsed.accelerator is None
    assert parsed.fallback_reason is None
    assert parsed.total_pages == 1
    assert parsed.chunks == [
        {
            "chunk_index": 0,
            "content": "Revenue was 100.",
            "page_number": 1,
            "char_start": 17,
            "char_end": 33,
        }
    ]


def test_plain_text_chunker_preserves_page_and_char_metadata():
    text = "\n--- Page 1 ---\n" + "alpha " * 20 + "\n--- Page 2 ---\n" + "beta " * 20
    embedding_token_key = "embedding_" + "token_count"

    chunks = pdf_parser.chunk_text_with_metadata(text, chunk_size=60, overlap=10)

    assert len(chunks) > 1
    assert chunks[0]["page_number"] == 1
    assert chunks[-1]["page_number"] == 2
    assert all("content" in chunk for chunk in chunks)
    assert all("char_start" in chunk and "char_end" in chunk for chunk in chunks)
    assert all("line_spans" in chunk for chunk in chunks)
    assert all(chunk["line_count"] == len(chunk["line_spans"]) for chunk in chunks)
    assert all(embedding_token_key not in chunk for chunk in chunks)


def test_plain_text_chunker_splits_long_text_without_tokenizer_metadata():
    text = "\n--- Page 3 ---\n" + " ".join(f"disclosure-{index}" for index in range(80))
    parent_key = "parent_" + "chunk_index"
    subchunk_key = "sub" + "chunk_index"

    chunks = pdf_parser.chunk_text_with_metadata(text, chunk_size=120, overlap=20)

    assert len(chunks) > 1
    assert {chunk["page_number"] for chunk in chunks} == {3}
    assert [chunk["chunk_index"] for chunk in chunks] == list(range(len(chunks)))
    assert all(len(chunk["content"]) <= 120 for chunk in chunks)
    assert all(parent_key not in chunk for chunk in chunks)
    assert all(subchunk_key not in chunk for chunk in chunks)


def test_line_aware_chunker_keeps_financial_label_value_line_intact():
    revenue_line = "Revenue from contracts with customers        1,000"
    text = "\n".join(
        [
            "\n--- Page 1 ---",
            revenue_line,
            "Cost of sales                               (400)",
            "Gross profit                                 600",
        ]
    )

    chunks = pdf_parser.chunk_text_with_metadata(text, chunk_size=len(revenue_line) + 5, overlap=10)

    assert any(revenue_line in chunk["content"] for chunk in chunks)
    assert not any("Revenue from contracts" in chunk["content"] and "1,000" not in chunk["content"] for chunk in chunks)


def test_financial_context_line_keeps_neighboring_rows_when_possible():
    previous_line = "Current assets                              650"
    total_line = "Total assets                              1,000"
    next_line = "Total liabilities                           400"
    text = "\n".join(
        [
            "\n--- Page 2 ---",
            "Statement of financial position",
            previous_line,
            total_line,
            next_line,
            "Total equity                                600",
        ]
    )

    chunks = pdf_parser.chunk_text_with_metadata(text, chunk_size=220, overlap=20)
    total_chunk = next(chunk for chunk in chunks if total_line in chunk["content"])

    assert previous_line in total_chunk["content"]
    assert next_line in total_chunk["content"]
    assert total_chunk["page_number"] == 2
    assert total_chunk["content"] == text[total_chunk["char_start"]:total_chunk["char_end"]]
    assert total_chunk["char_start"] <= text.index(previous_line)
    assert total_chunk["char_end"] >= text.index(next_line) + len(next_line)
    line_texts = [line["text"] for line in total_chunk["line_spans"]]
    assert "Statement of financial position" in line_texts
    assert previous_line in line_texts
    assert total_line in line_texts
    assert next_line in line_texts
    assert total_chunk["line_start_index"] == total_chunk["line_spans"][0]["line_index"]
    assert total_chunk["line_end_index"] == total_chunk["line_spans"][-1]["line_index"]


def test_chunk_text_uses_same_plain_text_chunks():
    text = "alpha beta gamma delta"

    assert pdf_parser.chunk_text(text, chunk_size=12, overlap=2) == [
        chunk["content"]
        for chunk in pdf_parser.chunk_text_with_metadata(text, chunk_size=12, overlap=2)
    ]


def test_chunk_text_rejects_invalid_sizes():
    with pytest.raises(ValueError, match="chunk_size"):
        pdf_parser.chunk_text_with_metadata("text", chunk_size=0)

    with pytest.raises(ValueError, match="overlap"):
        pdf_parser.chunk_text_with_metadata("text", chunk_size=10, overlap=10)
