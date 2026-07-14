import json
from pathlib import Path

import pytest

from app.services import financial_chunking
from app.services.financial_chunking import build_financial_chunks_v2


def test_financial_chunking_v2_is_the_only_chunking_entry_point():
    assert not hasattr(financial_chunking, "chunk_records_for_mode")
    assert not hasattr(financial_chunking, "normalize_chunking_mode")
    assert not hasattr(financial_chunking, "chunker_impl_for_mode")


def test_v2_groups_narrative_and_attaches_heading_without_standalone_heading():
    chunks = [
        {
            "chunk_index": 0,
            "content": "# STATEMENT OF FINANCIAL POSITION",
            "source_type": "heading",
            "section_heading": "STATEMENT OF FINANCIAL POSITION",
            "page_number": 1,
        },
        {
            "chunk_index": 1,
            "content": "The company held current assets at year end.",
            "source_type": "paragraph",
            "section_heading": "STATEMENT OF FINANCIAL POSITION",
            "page_number": 1,
        },
        {
            "chunk_index": 2,
            "content": "Cash balances increased.",
            "source_type": "paragraph",
            "section_heading": "STATEMENT OF FINANCIAL POSITION",
            "page_number": 1,
        },
    ]

    v2 = build_financial_chunks_v2(chunks)

    assert len(v2) == 1
    assert "# STATEMENT" not in v2[0]["content"]
    assert "Section: STATEMENT OF FINANCIAL POSITION" in v2[0]["content"]
    assert "current assets" in v2[0]["content"]
    assert "Cash balances increased" in v2[0]["content"]


def test_v2_removes_exact_duplicate_chunk_text_deterministically():
    chunks = [
        {
            "chunk_index": 0,
            "content": "<table><tr><td>Revenue</td><td>1,000</td></tr></table>",
            "source_type": "table",
            "page_number": 1,
        },
        {
            "chunk_index": 1,
            "content": "<table><tr><td>Revenue</td><td>1,000</td></tr></table>",
            "source_type": "table",
            "page_number": 1,
        },
    ]

    v2 = build_financial_chunks_v2(chunks)

    assert len(v2) == 1
    assert v2[0]["chunk_index"] == 0


def test_v2_preserves_table_years_row_labels_values_and_context():
    chunks = [
        {
            "chunk_index": 3,
            "content": (
                "<table>"
                "<tr><th>Metric</th><th>2024</th><th>2023</th></tr>"
                "<tr><td>Total assets</td><td>450,000</td><td>420,000</td></tr>"
                "<tr><td>Total liabilities</td><td>100,000</td><td>95,000</td></tr>"
                "</table>"
            ),
            "source_type": "table",
            "section_heading": "Statement of Financial Position",
            "table_index": 2,
            "page_number": 7,
            "char_start": 100,
            "char_end": 400,
            "line_start_index": 10,
            "line_end_index": 20,
            "line_spans": [{"line_index": 12, "text": "Total assets"}],
        }
    ]

    v2 = build_financial_chunks_v2(chunks)

    assert len(v2) == 1
    content = v2[0]["content"]
    assert "Section: Statement of Financial Position" in content
    assert "Years: 2023 | 2024" in content
    assert "Header: Metric | 2024 | 2023" in content
    assert "Metric: Total assets" in content
    assert "Values: 450,000 | 420,000" in content
    assert v2[0]["source_type"] == "table"
    assert v2[0]["table_index"] == 2
    assert v2[0]["page_number"] == 7
    assert v2[0]["char_start"] == 100
    assert v2[0]["char_end"] == 400
    assert v2[0]["line_spans"][0]["source_chunk_index"] == 3


def test_v2_does_not_fabricate_missing_section_or_year_metadata():
    chunks = [
        {
            "chunk_index": 0,
            "content": "<table><tr><td>Revenue</td><td>1,000</td></tr></table>",
            "source_type": "table",
            "section_heading": None,
            "page_number": 1,
        }
    ]

    v2 = build_financial_chunks_v2(chunks)

    assert "Section:" not in v2[0]["content"]
    assert "Years:" not in v2[0]["content"]
    assert "Metric: Revenue" in v2[0]["content"]
    assert "Values: 1,000" in v2[0]["content"]


def test_shield_plus_parse_cache_v2_count_matches_accepted_fixture():
    parse_cache = Path(
        "reports/xbrl_evaluation/Shield-Plus-2024/azure_di_parse_snapshot.json"
    )
    if not parse_cache.exists():
        pytest.skip("Shield-Plus parse cache is not present in this workspace.")
    payload = json.loads(parse_cache.read_text(encoding="utf-8"))
    chunks = payload["chunks"]

    v2 = build_financial_chunks_v2(chunks)

    assert len(v2) == 69
