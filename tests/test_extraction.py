import datetime
import json
import logging
from decimal import Decimal
import uuid

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.core.config import settings
from app.main import app
from app.schemas.extraction import FinancialMetric, LlmAssistedExtractionPayload
from app.services.auth_service import register_user, user_id_for_email
from app.services import llm_service
import app.services.extraction_service as extraction_service
from app.services.extraction_service import extract_financial_data_from_chunks


@pytest.fixture(autouse=True)
def disable_llm_assist_by_default(monkeypatch):
    monkeypatch.setattr(
        "app.services.extraction_service.extract_financial_assistance_json",
        lambda *_args, **_kwargs: "{}",
    )


def test_financial_metric_rejects_binary_float_values():
    with pytest.raises(ValidationError):
        FinancialMetric(
            name="revenue",
            value=1.23,
            currency="usd",
            source_text="Revenue $1.23",
        )


def test_financial_metric_serializes_decimal_as_string():
    metric = FinancialMetric(
        name="revenue",
        value=Decimal("10.50"),
        currency="usd",
        source_text="Revenue $10.50",
    )

    assert metric.model_dump(mode="json")["value"] == "10.50"
    assert metric.model_dump(mode="json")["currency"] == "USD"


def test_company_name_extraction_skips_known_page_header_comment():
    data, _status = extract_financial_data_from_chunks(
        [
            {
                "chunk_index": 0,
                "content": "\n".join(
                    [
                        '<!-- PageHeader="Company No : 199201022159 (253663 - X)" -->',
                        "Example Holdings Berhad",
                        "Revenue 100",
                    ]
                ),
            }
        ]
    )

    assert data.company_name == "Example Holdings Berhad"


def test_llm_assistance_schema_groups_fields_and_forbids_extra_keys():
    payload = LlmAssistedExtractionPayload.model_validate(
        {
            "document_meta": {
                "company_name": {
                    "value": "Example Corp",
                    "status": "found",
                    "evidence_excerpt": "Company: Example Corp",
                    "source_page": 1,
                    "source_chunk": 0,
                },
                "reporting_period": {"value": None, "status": "missing"},
            },
            "metrics": [
                {
                    "name": "revenue",
                    "value": "100",
                    "status": "found",
                    "evidence_excerpt": "Revenue 100",
                    "source_page": 2,
                    "source_chunk": 3,
                }
            ],
            "warnings": ["unit scale missing"],
            "issues": [
                {
                    "code": "missing",
                    "field": "unit_scale",
                    "message": "Unit scale is not stated.",
                }
            ],
            "provenance": {"source_chunks": [0, 3], "notes": ["table evidence"]},
        }
    )

    assert payload.document_meta.company_name.value == "Example Corp"
    assert payload.document_meta.reporting_period.status == "missing"
    assert payload.document_meta.document_type.status == "missing"
    assert payload.metrics[0].evidence_excerpt == "Revenue 100"
    assert payload.provenance.source_chunks == [0, 3]

    with pytest.raises(ValidationError):
        LlmAssistedExtractionPayload.model_validate({"unexpected": "field"})


def test_llm_assistance_schema_repair_drops_one_invalid_metric_and_extra_key():
    parsed, repair_actions = extraction_service._parse_llm_assistance_payload(
        {
            "document_meta": {
                "company_name": {
                    "value": "Example Corp",
                    "status": "found",
                    "evidence_excerpt": "Company: Example Corp",
                }
            },
            "metrics": [
                {
                    "name": "revenue",
                    "value": 1.23,
                    "status": "found",
                    "evidence_excerpt": "Revenue 1.23",
                },
                {
                    "name": "net income",
                    "value": "5",
                    "status": "found",
                    "evidence_excerpt": "Net income 5",
                    "extra": "remove me",
                },
            ],
            "warnings": [],
            "issues": [],
            "provenance": {},
        }
    )

    assert parsed is not None
    assert [metric.name for metric in parsed.metrics] == ["net income"]
    assert "dropped_invalid_metric:0" in repair_actions
    assert "dropped_extra:metrics.1.extra" in repair_actions


def test_llm_assistance_schema_parses_backward_compatible_flat_output():
    parsed, repair_actions = extraction_service._parse_llm_assistance_payload(
        {
            "company_name": "Example Corp",
            "reporting_period": None,
            "document_type": "annual_report",
            "metrics": [
                {
                    "name": "gross profit",
                    "value": "8",
                    "source_text": "Gross profit 8",
                }
            ],
        }
    )

    assert parsed is not None
    assert repair_actions == []
    assert parsed.document_meta.company_name.value == "Example Corp"
    assert parsed.document_meta.reporting_period.status == "missing"
    assert parsed.document_meta.document_type.value == "annual_report"
    assert parsed.metrics[0].evidence_excerpt == "Gross profit 8"


def test_llm_assisted_conflicting_meta_is_marked_unresolved(monkeypatch):
    monkeypatch.setattr(
        "app.services.extraction_service.extract_financial_assistance_json",
        lambda *_args, **_kwargs: """
        {
          "document_meta": {
            "reporting_period": {
              "value": "2025",
              "status": "conflicting",
              "evidence_excerpt": "Year ended 2025 and quarter ended 2025",
              "issues": ["multiple periods present"]
            }
          },
          "metrics": [],
          "issues": [
            {
              "code": "conflict",
              "field": "reporting_period",
              "message": "Multiple reporting periods are present."
            }
          ],
          "provenance": {"source_chunks": [0]}
        }
        """,
    )

    data, status = extract_financial_data_from_chunks(
        [
            {
                "chunk_index": 0,
                "page_number": 1,
                "char_start": 0,
                "char_end": 160,
                "content": "Example Corp\nAnnual Report\nYear ended 2025 and quarter ended 2025\nRevenue 100",
            }
        ],
        use_llm_assist=True,
    )

    assert status == "partial"
    assert data.reporting_period is None
    assert data.company_name == "Example Corp"


def test_pdf_extraction_success_result_shape(monkeypatch):
    document_id = str(uuid.uuid4())
    stored_rows = []

    monkeypatch.setattr(
        "app.api.routes.pdfs.get_document_by_id",
        lambda requested_id, owner_user_id: {
            "document_id": requested_id,
            "owner_user_id": owner_user_id,
            "status": "indexed",
        } if requested_id == document_id else None,
    )
    monkeypatch.setattr(
        "app.api.routes.pdfs.get_chunk_records_by_document",
        lambda _document_id, _owner_user_id: [
            {
                "chunk_index": 0,
                "page_number": 2,
                "char_start": 100,
                "char_end": 260,
                "content": """
                Company: Example Corp
                Annual Report
                For the year ended December 31, 2025
                Revenue was $10.50 million.
                Net income was $2 million.
                """,
            }
        ],
    )
    monkeypatch.setattr(
        "app.api.routes.pdfs.upsert_extraction",
        lambda **kwargs: stored_rows.append(make_extraction_row(**kwargs)) or stored_rows[-1],
    )

    with TestClient(app) as client:
        headers = login_headers(client, monkeypatch, "extract-success-user", "password")
        response = client.post(f"/api/pdfs/{document_id}/extraction", headers=headers)

    assert response.status_code == 200
    extraction = response.json()["extraction"]
    assert extraction["document_id"] == document_id
    assert extraction["status"] == "succeeded"
    assert extraction["error_message"] is None
    assert extraction["data"]["company_name"] == "Example Corp"
    assert extraction["data"]["reporting_period"] == "December 31, 2025"
    assert extraction["data"]["document_type"] == "annual_report"
    assert extraction["data"]["currency"] == "USD"
    assert extraction["data"]["metrics"][0]["name"] == "revenue"
    assert extraction["data"]["metrics"][0]["value"] == "10.50"
    assert extraction["data"]["metrics"][0]["source_page"] == 2
    assert extraction["data"]["metrics"][0]["source_chunk"] == 0
    assert stored_rows[0]["owner_user_id"] == user_id_for_email(email_for("extract-success-user"))


def test_metric_extraction_includes_line_level_provenance():
    chunk = {
        "chunk_index": 4,
        "page_number": 7,
        "char_start": 1000,
        "char_end": 1120,
        "content": "Current assets 600\nTotal assets 1,000\nTotal liabilities 400",
        "line_spans": [
            {
                "line_index": 40,
                "start": 0,
                "end": 18,
                "text": "Current assets 600",
            },
            {
                "line_index": 41,
                "start": 19,
                "end": 37,
                "text": "Total assets 1,000",
            },
            {
                "line_index": 42,
                "start": 38,
                "end": 59,
                "text": "Total liabilities 400",
            },
        ],
    }

    data, _status = extract_financial_data_from_chunks([chunk])
    metrics = {metric.name: metric for metric in data.metrics}

    assert metrics["total assets"].source_line_index == 41
    assert metrics["total assets"].source_line_text == "Total assets 1,000"
    assert metrics["total assets"].source_page == 7
    assert metrics["total assets"].source_chunk == 4


def test_metric_extraction_recomputes_line_provenance_for_db_chunks():
    chunk = {
        "chunk_index": 0,
        "page_number": 2,
        "char_start": 0,
        "char_end": 80,
        "content": "Revenue 100\nNet income 20",
    }

    data, _status = extract_financial_data_from_chunks([chunk])
    metrics = {metric.name: metric for metric in data.metrics}

    assert metrics["revenue"].source_line_index is None
    assert metrics["revenue"].source_line_text == "Revenue 100"


def test_pdf_extraction_partial_result_is_explicit(monkeypatch):
    document_id = str(uuid.uuid4())
    monkeypatch.setattr(
        "app.api.routes.pdfs.get_document_by_id",
        lambda requested_id, owner_user_id: {
            "document_id": requested_id,
            "owner_user_id": owner_user_id,
            "status": "indexed",
        },
    )
    monkeypatch.setattr(
        "app.api.routes.pdfs.get_chunk_records_by_document",
        lambda _document_id, _owner_user_id: [
            {
                "chunk_index": 0,
                "page_number": None,
                "char_start": None,
                "char_end": None,
                "content": "Revenue was $10 million.",
            }
        ],
    )
    monkeypatch.setattr(
        "app.api.routes.pdfs.upsert_extraction",
        lambda **kwargs: make_extraction_row(**kwargs),
    )

    with TestClient(app) as client:
        headers = login_headers(client, monkeypatch, "extract-partial-user", "password")
        response = client.post(f"/api/pdfs/{document_id}/extraction", headers=headers)

    assert response.status_code == 200
    extraction = response.json()["extraction"]
    assert extraction["status"] == "partial"
    assert extraction["data"]["metrics"][0]["value"] == "10"
    assert extraction["data"]["company_name"] is None


def test_table_aware_extraction_captures_richer_metrics_and_metadata():
    data, status = extract_financial_data_from_chunks(
        [
            {
                "chunk_index": 3,
                "page_number": 8,
                "char_start": 1200,
                "char_end": 1800,
                "content": """
                Company: Example Holdings
                Annual Report
                For the year ended December 31, 2025
                Consolidated Statements of Operations
                USD in millions
                Revenue                         100,000      95,000
                Operating income                 25,000      22,000
                Net income                       (1,250)      8,000
                Cash and cash equivalents         5,500       4,800
                Total assets                    200,000     180,000
                Total liabilities               120,000     110,000
                Total shareholders' equity       80,000      70,000
                Diluted earnings per share         3.45        3.10
                """,
            }
        ]
    )

    metrics = {metric.name: metric for metric in data.metrics}

    assert status == "succeeded"
    assert data.company_name == "Example Holdings"
    assert data.reporting_period == "December 31, 2025"
    assert data.currency == "USD"
    assert data.unit_scale == "million"
    assert metrics["revenue"].value == Decimal("100000")
    assert metrics["net income"].value == Decimal("-1250")
    assert metrics["total assets"].value == Decimal("200000")
    assert metrics["total liabilities"].value == Decimal("120000")
    assert metrics["cash and cash equivalents"].value == Decimal("5500")
    assert metrics["equity"].value == Decimal("80000")
    assert metrics["operating income"].value == Decimal("25000")
    assert metrics["earnings per share"].value == Decimal("3.45")
    assert metrics["total assets"].unit == "million"
    assert metrics["total assets"].source_page == 8
    assert metrics["total assets"].source_chunk == 3
    assert metrics["total assets"].source_char_start == 1200


def test_markdown_table_extracts_current_and_prior_year_values_with_provenance():
    data, _status = extract_financial_data_from_chunks(
        [
            {
                "chunk_index": 7,
                "page_number": 4,
                "char_start": 500,
                "char_end": 900,
                "source_type": "table",
                "table_index": 2,
                "section_heading": "Statement of Profit or Loss",
                "content": """
                | Metric | 2024 | 2023 |
                | --- | ---: | ---: |
                | Revenue | 125,000 | 120,000 |
                | Gross profit | 40,000 | 38,000 |
                | Profit before tax | 20,000 | 18,000 |
                | Profit after tax | 16,000 | 14,000 |
                """,
            }
        ]
    )

    metrics = {metric.name: metric for metric in data.metrics}
    revenue = metrics["revenue"]

    assert revenue.value == Decimal("125000")
    assert revenue.comparative_value == Decimal("120000")
    assert revenue.current_year == "2024"
    assert revenue.comparative_year == "2023"
    assert revenue.row_label == "Revenue"
    assert revenue.currency is None
    assert revenue.unit is None
    assert revenue.source_page == 4
    assert revenue.source_chunk == 7
    assert revenue.source_table_index == 2
    assert revenue.section_heading == "Statement of Profit or Loss"
    assert revenue.source_type == "deterministic_table"
    assert metrics["gross profit"].value == Decimal("40000")
    assert metrics["profit before tax"].value == Decimal("20000")
    assert metrics["net income"].value == Decimal("16000")
    assert revenue.model_dump(mode="json")["comparative_value"] == "120000"


def test_html_other_payables_table_extracts_explicit_rows_and_inherits_heading():
    data, _status = extract_financial_data_from_chunks(
        [
            {
                "chunk_index": 173,
                "page_number": 15,
                "content": "## 7. OTHER PAYABLE",
            },
            {
                "chunk_index": 174,
                "page_number": 15,
                "source_type": "table",
                "table_index": 10,
                "content": """
                <table>
                  <tr><th></th><th>2024</th><th>2023</th></tr>
                  <tr><th></th><th>RM</th><th>RM</th></tr>
                  <tr><td>Accruals</td><td>1,300</td><td>1,600</td></tr>
                  <tr><td>Sundry payables</td><td>-</td><td>644</td></tr>
                  <tr><td>Other payables</td><td>1,300</td><td>2,244</td></tr>
                </table>
                """,
            },
        ]
    )

    metrics = {metric.name: metric for metric in data.metrics}

    assert metrics["accruals"].value == Decimal("1300")
    assert metrics["accruals"].comparative_value == Decimal("1600")
    assert metrics["other payables"].value == Decimal("1300")
    assert metrics["other payables"].comparative_value == Decimal("2244")
    assert "sundry payables" not in metrics
    assert metrics["accruals"].currency is None
    assert metrics["accruals"].source_page == 15
    assert metrics["accruals"].source_chunk == 174
    assert metrics["accruals"].source_table_index == 10
    assert metrics["accruals"].section_heading == "7. OTHER PAYABLE"
    assert metrics["accruals"].source_type == "deterministic_table"


def test_financial_position_table_extracts_common_sme_metrics():
    data, _status = extract_financial_data_from_chunks(
        [
            {
                "chunk_index": 21,
                "page_number": 9,
                "source_type": "table",
                "table_index": 5,
                "section_heading": "Statement of Financial Position",
                "content": """
                | Metric | 2024 | 2023 |
                | --- | ---: | ---: |
                | Total assets | 900,000 | 850,000 |
                | Total liabilities | 350,000 | 320,000 |
                | Total equity | 550,000 | 530,000 |
                | Cash and bank balances | 50,000 | 45,000 |
                | Trade receivables | 75,000 | 70,000 |
                | Trade payables | 40,000 | 38,000 |
                | Borrowings | 100,000 | 110,000 |
                | Amount due to director | 5,000 | 4,000 |
                | Share capital | 200,000 | 200,000 |
                | Retained earnings | 350,000 | 330,000 |
                """,
            }
        ]
    )

    metrics = {metric.name: metric for metric in data.metrics}

    assert metrics["total assets"].value == Decimal("900000")
    assert metrics["total liabilities"].value == Decimal("350000")
    assert metrics["equity"].value == Decimal("550000")
    assert metrics["cash and bank balances"].value == Decimal("50000")
    assert metrics["trade receivables"].value == Decimal("75000")
    assert metrics["trade payables"].value == Decimal("40000")
    assert metrics["borrowings"].value == Decimal("100000")
    assert metrics["amount due to director"].value == Decimal("5000")
    assert metrics["share capital"].value == Decimal("200000")
    assert metrics["retained earnings"].value == Decimal("350000")


def test_noisy_year_headers_extract_statement_metrics_and_bracketed_values():
    data, _status = extract_financial_data_from_chunks(
        [
            {
                "chunk_index": 13,
                "page_number": 4,
                "source_type": "table",
                "table_index": 3,
                "section_heading": "Statement of Comprehensive Income",
                "content": """
                <table>
                  <tr><th></th><th>NOTES</th><th>2024 RM</th><th>2023 RM</th></tr>
                  <tr><td>Turnover</td><td>10</td><td>6,715</td><td>56,984</td></tr>
                  <tr><td>Less : Cost of sales</td><td></td><td>(3,950)</td><td>(31,632)</td></tr>
                  <tr><td>Loss before taxation</td><td>11</td><td>(23,562)</td><td>(77,641)</td></tr>
                </table>
                """,
            }
        ]
    )

    metrics = {metric.name: metric for metric in data.metrics}

    assert metrics["revenue"].value == Decimal("6715")
    assert metrics["revenue"].comparative_value == Decimal("56984")
    assert metrics["cost of sales"].value == Decimal("-3950")
    assert metrics["cost of sales"].comparative_value == Decimal("-31632")
    assert metrics["profit before tax"].value == Decimal("-23562")
    assert metrics["profit before tax"].current_year == "2024"


def test_statement_position_aliases_extract_balances_from_noisy_sme_rows():
    data, _status = extract_financial_data_from_chunks(
        [
            {
                "chunk_index": 20,
                "page_number": 13,
                "source_type": "table",
                "table_index": 4,
                "section_heading": "Statement of Financial Position",
                "content": """
                <table>
                  <tr><th></th><th>NOTES</th><th>2024 RM</th><th>2023 RM</th></tr>
                  <tr><td>Bank balances</td><td></td><td>16,153</td><td>28,022</td></tr>
                  <tr><td>Amount due from directors</td><td>7</td><td>12,000</td><td>-</td></tr>
                  <tr><td>Amount due to directors</td><td>8</td><td>630,649</td><td>745,587</td></tr>
                  <tr><td>Other payables and accruals</td><td>9</td><td>109,307</td><td>100,076</td></tr>
                  <tr><td>Share capital</td><td>6</td><td>100,000</td><td>100,000</td></tr>
                  <tr><td>Accumulated losses</td><td></td><td>(392,608)</td><td>(367,321)</td></tr>
                </table>
                """,
            }
        ]
    )

    metrics = {metric.name: metric for metric in data.metrics}

    assert metrics["cash and bank balances"].value == Decimal("16153")
    assert metrics["amount due from director"].value == Decimal("12000")
    assert metrics["amount due to director"].value == Decimal("630649")
    assert metrics["other payables"].value == Decimal("109307")
    assert metrics["share capital"].value == Decimal("100000")
    assert metrics["retained earnings"].value == Decimal("-392608")


def test_heading_and_cash_flow_movement_labels_do_not_override_statement_balances():
    data, _status = extract_financial_data_from_chunks(
        [
            {
                "chunk_index": 1,
                "page_number": 1,
                "content": "Statement of Changes in Equity 13\nProceeds from issue of share capital 100",
            },
            {
                "chunk_index": 8,
                "page_number": 8,
                "source_type": "table",
                "table_index": 2,
                "section_heading": "Statement of Cash Flows",
                "content": """
                | Metric | 2024 | 2023 |
                | --- | ---: | ---: |
                | Net decrease in cash and cash equivalents | (1,352) | (2,000) |
                | Increase in amount due to director | 50 | 40 |
                """,
            },
            {
                "chunk_index": 4,
                "page_number": 4,
                "source_type": "table",
                "table_index": 1,
                "section_heading": "Statement of Financial Position",
                "content": """
                | Metric | 2024 | 2023 |
                | --- | ---: | ---: |
                | Total equity | 550,000 | 530,000 |
                | Cash and bank balances | 50,000 | 45,000 |
                | Amount due to director | 5,000 | 4,000 |
                | Share capital | 200,000 | 200,000 |
                """,
            },
        ]
    )

    metrics = {metric.name: metric for metric in data.metrics}

    assert metrics["equity"].value == Decimal("550000")
    assert metrics["cash and bank balances"].value == Decimal("50000")
    assert metrics["amount due to director"].value == Decimal("5000")
    assert metrics["share capital"].value == Decimal("200000")
    assert all(metric.value != Decimal("13") for metric in data.metrics)


def test_table_rows_with_unclear_year_columns_or_numeric_only_labels_are_ignored():
    data, _status = extract_financial_data_from_chunks(
        [
            {
                "chunk_index": 1,
                "page_number": 2,
                "source_type": "table",
                "content": """
                | Metric | Current | Previous |
                | --- | ---: | ---: |
                | Revenue | 100 | 90 |
                | 200 | 150 | 140 |
                """,
            }
        ]
    )

    assert data.metrics == []


def test_plain_line_note_reference_number_is_not_extracted_as_metric_value():
    data, _status = extract_financial_data_from_chunks(
        [
            {
                "chunk_index": 181,
                "page_number": 15,
                "content": "The outstanding amount due to director is shown in Note 8.",
            }
        ]
    )

    assert data.metrics == []


def test_statement_table_is_prioritized_over_note_table_for_duplicate_metric():
    data, _status = extract_financial_data_from_chunks(
        [
            {
                "chunk_index": 30,
                "page_number": 12,
                "source_type": "table",
                "table_index": 8,
                "section_heading": "Notes to the Financial Statements",
                "content": """
                | Metric | 2024 | 2023 |
                | --- | ---: | ---: |
                | Revenue | 99 | 88 |
                """,
            },
            {
                "chunk_index": 4,
                "page_number": 3,
                "source_type": "table",
                "table_index": 1,
                "section_heading": "Statement of Profit or Loss",
                "content": """
                | Metric | 2024 | 2023 |
                | --- | ---: | ---: |
                | Revenue | 125 | 120 |
                """,
            },
        ]
    )

    revenue = next(metric for metric in data.metrics if metric.name == "revenue")

    assert revenue.value == Decimal("125")
    assert revenue.source_chunk == 4
    assert revenue.section_heading == "Statement of Profit or Loss"


def test_myr_marker_no_longer_sets_currency_after_feature_39_rollback():
    data, status = extract_financial_data_from_chunks(
        [
            {
                "chunk_index": 0,
                "page_number": 1,
                "char_start": 0,
                "char_end": 200,
                "content": """
                Company: Example Berhad
                Annual Report
                For the year ended December 31, 2025
                Amounts are presented in MYR.
                Total assets 42,000
                """,
            }
        ]
    )

    assert status == "partial"
    assert data.currency is None
    assert data.unit_scale is None
    assert data.metrics[0].name == "total assets"
    assert data.metrics[0].value == Decimal("42000")
    assert data.metrics[0].currency is None
    assert data.metrics[0].unit is None


def test_rm_marker_no_longer_sets_currency_after_feature_39_rollback():
    data, status = extract_financial_data_from_chunks(
        [
            {
                "chunk_index": 0,
                "page_number": 1,
                "char_start": 0,
                "char_end": 200,
                "content": """
                Company: Example Berhad
                Annual Report
                For the year ended December 31, 2025
                Amounts are presented in RM.
                Total assets 42,000
                """,
            }
        ]
    )

    assert status == "partial"
    assert data.currency is None
    assert data.unit_scale is None
    assert data.metrics[0].name == "total assets"
    assert data.metrics[0].value == Decimal("42000")
    assert data.metrics[0].currency is None


def test_thousand_marker_no_longer_sets_unit_scale_after_feature_39_rollback():
    data, _status = extract_financial_data_from_chunks(
        [
            {
                "chunk_index": 0,
                "page_number": 1,
                "char_start": 0,
                "char_end": 200,
                "content": """
                Company: Example Berhad
                Annual Report
                For the year ended December 31, 2025
                '000
                Total assets 42,000
                """,
            }
        ]
    )

    assert data.unit_scale is None
    assert data.metrics[0].name == "total assets"
    assert data.metrics[0].value == Decimal("42000")
    assert data.metrics[0].unit is None


def test_pre_existing_amounts_in_millions_unit_scale_still_works():
    data, _status = extract_financial_data_from_chunks(
        [
            {
                "chunk_index": 0,
                "page_number": 1,
                "char_start": 0,
                "char_end": 200,
                "content": """
                Company: Example Berhad
                Annual Report
                For the year ended December 31, 2025
                Amounts are presented in millions.
                Total assets 42,000
                """,
            }
        ]
    )

    assert data.unit_scale == "million"
    assert data.metrics[0].unit == "million"


def test_combined_myr_unit_patterns_no_longer_set_metadata_after_rollback():
    rm_data, _rm_status = extract_financial_data_from_chunks(
        [
            {
                "chunk_index": 0,
                "page_number": 1,
                "char_start": 0,
                "char_end": 200,
                "content": """
                Company: Example Berhad
                Annual Report
                For the year ended December 31, 2025
                Statements of financial position
                RM'000
                Total assets 42,000
                """,
            }
        ]
    )
    myr_data, _myr_status = extract_financial_data_from_chunks(
        [
            {
                "chunk_index": 0,
                "page_number": 1,
                "char_start": 0,
                "char_end": 200,
                "content": """
                Company: Example Berhad
                Annual Report
                For the year ended December 31, 2025
                Statements of financial position
                MYR million
                Total assets 42,000
                """,
            }
        ]
    )

    assert rm_data.currency is None
    assert rm_data.unit_scale is None
    assert rm_data.metrics[0].name == "total assets"
    assert rm_data.metrics[0].value == Decimal("42000")
    assert myr_data.currency is None
    assert myr_data.unit_scale is None
    assert myr_data.metrics[0].name == "total assets"
    assert myr_data.metrics[0].value == Decimal("42000")


def test_ambiguous_rm_and_000_text_does_not_guess_currency_or_unit_scale():
    data, status = extract_financial_data_from_chunks(
        [
            {
                "chunk_index": 0,
                "page_number": 1,
                "char_start": 0,
                "char_end": 100,
                "content": """
                Internal memo
                Project room code is RM.
                Reference number 000 appears in the footer.
                """,
            }
        ]
    )

    assert status == "partial"
    assert data.currency is None
    assert data.unit_scale is None
    assert data.metrics == []


def test_ringgit_malaysia_unit_text_does_not_set_metadata_but_keeps_metric_value():
    data, _status = extract_financial_data_from_chunks(
        [
            {
                "chunk_index": 0,
                "page_number": 1,
                "char_start": 0,
                "char_end": 200,
                "content": """
                Company: Example Berhad
                Annual Report
                For the year ended December 31, 2025
                Ringgit Malaysia in billions
                Total liabilities 12,500
                """,
            }
        ]
    )

    assert data.currency is None
    assert data.unit_scale is None
    assert data.metrics[0].name == "total liabilities"
    assert data.metrics[0].value == Decimal("12500")
    assert data.metrics[0].currency is None
    assert data.metrics[0].unit is None


def test_rollback_does_not_rescale_or_alter_direct_assets_and_liabilities():
    data, _status = extract_financial_data_from_chunks(
        [
            {
                "chunk_index": 0,
                "page_number": 1,
                "char_start": 0,
                "char_end": 220,
                "content": """
                Company: Example Berhad
                Annual Report
                For the year ended December 31, 2025
                RM'000
                Total assets 42,000
                Total liabilities 12,500
                """,
            }
        ]
    )

    metrics = {metric.name: metric for metric in data.metrics}
    assert data.currency is None
    assert data.unit_scale is None
    assert metrics["total assets"].value == Decimal("42000")
    assert metrics["total liabilities"].value == Decimal("12500")
    assert metrics["total assets"].model_dump(mode="json")["value"] == "42000"
    assert metrics["total liabilities"].model_dump(mode="json")["value"] == "12500"


def test_weak_table_evidence_does_not_fabricate_metric_values():
    data, status = extract_financial_data_from_chunks(
        [
            {
                "chunk_index": 0,
                "page_number": 1,
                "char_start": 0,
                "char_end": 200,
                "content": """
                Revenue increased 10% compared with the prior year.
                Total assets are discussed in the notes.
                Net income improved substantially.
                """,
            }
        ]
    )

    assert status == "partial"
    assert data.metrics == []


def test_deterministic_extraction_default_does_not_call_llm(monkeypatch):
    monkeypatch.setattr(
        "app.services.extraction_service.extract_financial_assistance_json",
        lambda *_args, **_kwargs: pytest.fail("LLM assist should not run by default"),
    )

    data, status = extract_financial_data_from_chunks(
        [
            {
                "chunk_index": 0,
                "page_number": 1,
                "char_start": 0,
                "char_end": 120,
                "content": "Revenue was $10 million.",
            }
        ]
    )

    assert status == "partial"
    assert data.metrics[0].name == "revenue"
    assert data.metrics[0].value == Decimal("10")


def test_llm_assisted_fill_of_missing_scalar_field_rejects_metadata_and_accepts_supported_missing_metric(monkeypatch):
    monkeypatch.setattr(
        "app.services.extraction_service.extract_financial_assistance_json",
        lambda *_args, **_kwargs: """
        {
          "reporting_period": "2025",
          "currency": "MYR",
          "unit_scale": "thousand",
          "metrics": [
            {
              "name": "cash and cash equivalents",
              "value": "5,500",
              "currency": "MYR",
              "unit": "thousand",
              "source_text": "Cash and bank balances 5,500"
            }
          ]
        }
        """,
    )

    data, status = extract_financial_data_from_chunks(
        [
            {
                "chunk_index": 2,
                "page_number": 5,
                "char_start": 400,
                "char_end": 900,
                "content": """
                Example Berhad
                Annual Report
                Period: 2025
                Amounts are shown in RM'000 and Malaysian Ringgit.
                Total assets 42,000
                Cash and bank balances 5,500
                """,
            }
        ],
        use_llm_assist=True,
    )

    metrics = {metric.name: metric for metric in data.metrics}
    assert status == "partial"
    assert data.company_name == "Example Berhad"
    assert data.reporting_period == "2025"
    assert data.document_type == "annual_report"
    assert data.currency is None
    assert data.unit_scale is None
    assert metrics["total assets"].value == Decimal("42000")
    assert metrics["total assets"].currency is None
    assert metrics["total assets"].unit is None
    assert metrics["cash and cash equivalents"].value == Decimal("5500")
    assert metrics["cash and cash equivalents"].currency is None
    assert metrics["cash and cash equivalents"].unit is None
    assert metrics["cash and cash equivalents"].source_text.startswith(
        "LLM-assisted extraction:"
    )


def test_invalid_llm_json_fails_safely(monkeypatch):
    monkeypatch.setattr(
        "app.services.extraction_service.extract_financial_assistance_json",
        lambda *_args, **_kwargs: "not json",
    )

    data, status = extract_financial_data_from_chunks(
        [
            {
                "chunk_index": 0,
                "page_number": 1,
                "char_start": 0,
                "char_end": 120,
                "content": "Revenue was $10 million.",
            }
        ],
        use_llm_assist=True,
    )

    assert status == "partial"
    assert data.company_name is None
    assert data.metrics[0].name == "revenue"


def test_conflicting_llm_metric_prefers_deterministic_output(monkeypatch):
    monkeypatch.setattr(
        "app.services.extraction_service.extract_financial_assistance_json",
        lambda *_args, **_kwargs: """
        {
          "metrics": [
            {
              "name": "total assets",
              "value": "99",
              "currency": "USD",
              "source_text": "Total assets were $42 million."
            }
          ]
        }
        """,
    )

    data, _status = extract_financial_data_from_chunks(
        [
            {
                "chunk_index": 0,
                "page_number": 1,
                "char_start": 0,
                "char_end": 120,
                "content": "Example Corp\nAnnual Report\nTotal assets were $42 million.",
            }
        ],
        use_llm_assist=True,
    )

    metrics = {metric.name: metric for metric in data.metrics}
    assert metrics["total assets"].value == Decimal("42")
    assert not metrics["total assets"].source_text.startswith("LLM-assisted")


def test_llm_cannot_restore_rolled_back_currency_or_unit_scale(monkeypatch):
    monkeypatch.setattr(
        "app.services.extraction_service.extract_financial_assistance_json",
        lambda *_args, **_kwargs: """
        {
          "reporting_period": "2025",
          "currency": "USD",
          "unit_scale": "billion"
        }
        """,
    )

    data, status = extract_financial_data_from_chunks(
        [
            {
                "chunk_index": 0,
                "page_number": 1,
                "char_start": 0,
                "char_end": 160,
                "content": """
                Example Berhad
                Annual Report
                Period: 2025
                RM'000
                Total assets 42,000
                """,
            }
        ],
        use_llm_assist=True,
    )

    assert status == "partial"
    assert data.reporting_period == "2025"
    assert data.currency is None
    assert data.unit_scale is None
    assert data.metrics[0].currency is None
    assert data.metrics[0].unit is None


def test_llm_assisted_extraction_repeatability_and_stable_request(monkeypatch):
    calls = []

    def fake_assist(context_chunks, missing_fields, missing_metrics):
        calls.append((context_chunks, missing_fields, missing_metrics))
        return '{"reporting_period": "2025", "currency": "USD", "unit_scale": "million"}'

    monkeypatch.setattr(
        "app.services.extraction_service.extract_financial_assistance_json",
        fake_assist,
    )
    chunks = [
        {
            "chunk_index": 2,
            "page_number": 3,
            "char_start": 300,
            "char_end": 500,
            "content": "Total assets 42,000",
        },
        {
            "chunk_index": 1,
            "page_number": 2,
            "char_start": 100,
            "char_end": 250,
            "content": """
            Example Berhad
            Annual Report
            Period: 2025
            RM'000
            """,
        },
    ]

    results = [
        extract_financial_data_from_chunks(chunks, use_llm_assist=True)[0].model_dump(mode="json")
        for _ in range(3)
    ]

    assert results[0] == results[1] == results[2]
    assert all(call[1] == ["reporting_period"] for call in calls)
    assert all(call[2] == [
            "cost of sales",
            "revenue",
            "net income",
            "profit before tax",
            "total liabilities",
            "cash and cash equivalents",
            "cash and bank balances",
            "equity",
            "operating income",
            "earnings per share",
            "gross profit",
            "trade receivables",
            "trade payables",
            "other payables",
            "accruals",
            "sundry payables",
            "borrowings",
            "amount due to director",
            "amount due from director",
            "share capital",
            "retained earnings",
        ] for call in calls)
    assert all(call[0][0].strip().startswith("Example Berhad") for call in calls)
    assert results[0]["reporting_period"] == "2025"
    assert results[0]["currency"] is None
    assert results[0]["unit_scale"] is None


def test_llm_assist_logs_returned_accepted_and_rejected_fields(monkeypatch, caplog):
    monkeypatch.setattr(
        "app.services.extraction_service.extract_financial_assistance_json",
        lambda *_args, **_kwargs: """
        {
          "reporting_period": "2025",
          "currency": "USD",
          "metrics": [
            {
              "name": "cash and cash equivalents",
              "value": "5,500",
              "source_text": "Cash and bank balances 5,500"
            }
          ]
        }
        """,
    )
    caplog.set_level(logging.INFO, logger="app.services.extraction_service")

    extract_financial_data_from_chunks(
        [
            {
                "chunk_index": 0,
                "page_number": 1,
                "char_start": 0,
                "char_end": 200,
                "content": """
                Example Berhad
                Annual Report
                Period: 2025
                RM'000
                Total assets 42,000
                """,
            }
        ],
        use_llm_assist=True,
    )

    events = [json.loads(record.message) for record in caplog.records]
    result_event = next(
        event for event in events if event["event"] == "extraction.llm_assist.result"
    )

    assert result_event["unresolved_fields"] == ["reporting_period"]
    assert "cash and cash equivalents" in result_event["unresolved_metrics"]
    assert result_event["returned_fields"] == ["currency", "metrics", "reporting_period"]
    assert result_event["accepted_fields"] == ["reporting_period"]
    assert result_event["accepted_metrics"] == []
    assert result_event["rejected_fields"] == ["currency"]
    assert result_event["rejected_metric_count"] == 1


def test_llm_metric_rejects_float_json_value(monkeypatch):
    monkeypatch.setattr(
        "app.services.extraction_service.extract_financial_assistance_json",
        lambda *_args, **_kwargs: """
        {
          "metrics": [
            {
              "name": "cash and cash equivalents",
              "value": 5.5,
              "source_text": "Cash and bank balances 5.5"
            }
          ]
        }
        """,
    )

    data, status = extract_financial_data_from_chunks(
        [
            {
                "chunk_index": 0,
                "page_number": 1,
                "char_start": 0,
                "char_end": 120,
                "content": "Example Corp\nAnnual Report\nCash and bank balances 5.5",
            }
        ],
        use_llm_assist=True,
    )

    assert status == "partial"
    assert "cash and cash equivalents" not in {metric.name for metric in data.metrics}


def test_llm_duplicate_metric_json_is_ignored_while_deterministic_decimal_metrics_remain_safe(monkeypatch):
    monkeypatch.setattr(
        "app.services.extraction_service.extract_financial_assistance_json",
        lambda *_args, **_kwargs: """
        {
          "reporting_period": "2025",
          "metrics": [
            {
              "name": "cash and cash equivalents",
              "value": "9,999.99",
              "source_text": "Cash and bank balances 9,999.99"
            }
          ]
        }
        """,
    )

    data, _status = extract_financial_data_from_chunks(
        [
            {
                "chunk_index": 0,
                "page_number": 1,
                "char_start": 0,
                "char_end": 120,
                "content": "Example Corp\nAnnual Report\nPeriod: 2025\nCash and cash equivalents 1,234.50",
            }
        ],
        use_llm_assist=True,
    )

    metric = {metric.name: metric for metric in data.metrics}["cash and cash equivalents"]
    assert metric.value == Decimal("1234.50")
    assert metric.model_dump(mode="json")["value"] == "1234.50"


def test_pdf_extraction_persists_llm_assisted_partial_status_without_rolled_back_metadata(monkeypatch):
    document_id = str(uuid.uuid4())
    stored_rows = []

    monkeypatch.setattr(
        "app.api.routes.pdfs.get_document_by_id",
        lambda requested_id, owner_user_id: {
            "document_id": requested_id,
            "owner_user_id": owner_user_id,
            "status": "indexed",
        },
    )
    monkeypatch.setattr(
        "app.api.routes.pdfs.get_chunk_records_by_document",
        lambda _document_id, _owner_user_id: [
            {
                "chunk_index": 2,
                "page_number": 5,
                "char_start": 400,
                "char_end": 900,
                "content": """
                Example Berhad
                Annual Report
                Period: 2025
                Amounts are shown in RM'000 and Malaysian Ringgit.
                Total assets 42,000
                Cash and bank balances 5,500
                """,
            }
        ],
    )
    monkeypatch.setattr(
        "app.services.extraction_service.extract_financial_assistance_json",
        lambda *_args, **_kwargs: """
        {
          "reporting_period": "2025",
          "currency": "MYR",
          "unit_scale": "thousand",
          "metrics": [
            {
              "name": "cash and cash equivalents",
              "value": "5,500",
              "currency": "MYR",
              "unit": "thousand",
              "source_text": "Cash and bank balances 5,500"
            }
          ]
        }
        """,
    )
    monkeypatch.setattr(
        "app.api.routes.pdfs.upsert_extraction",
        lambda **kwargs: stored_rows.append(make_extraction_row(**kwargs)) or stored_rows[-1],
    )

    with TestClient(app) as client:
        headers = login_headers(client, monkeypatch, "extract-llm-user", "password")
        response = client.post(f"/api/pdfs/{document_id}/extraction", headers=headers)

    assert response.status_code == 200
    extraction = response.json()["extraction"]
    assert extraction["status"] == "partial"
    assert stored_rows[0]["status"] == "partial"
    assert stored_rows[0]["data"]["currency"] is None
    assert stored_rows[0]["data"]["unit_scale"] is None
    assert stored_rows[0]["data"]["metrics"][0]["name"] == "total assets"
    assert stored_rows[0]["data"]["metrics"][1]["name"] == "cash and bank balances"
    assert stored_rows[0]["data"]["metrics"][1]["value"] == "5500"


def test_llm_metric_candidate_rejects_unsupported_source_text(monkeypatch):
    monkeypatch.setattr(
        "app.services.extraction_service.extract_financial_assistance_json",
        lambda *_args, **_kwargs: """
        {
          "candidate_metrics": [
            {
              "name": "gross profit",
              "value": "900",
              "source_text": "Gross profit 900"
            }
          ]
        }
        """,
    )

    data, status = extract_financial_data_from_chunks(
        [
            {
                "chunk_index": 0,
                "page_number": 1,
                "char_start": 0,
                "char_end": 160,
                "content": """
                Example Corp
                Annual Report
                Revenue was $10 million.
                Gross margin improved in the year.
                """,
            }
        ],
        use_llm_assist=True,
    )

    assert status == "partial"
    assert "gross profit" not in {metric.name for metric in data.metrics}


def test_llm_metric_candidate_does_not_override_statement_table_value(monkeypatch):
    monkeypatch.setattr(
        "app.services.extraction_service.extract_financial_assistance_json",
        lambda *_args, **_kwargs: """
        {
          "candidate_metrics": [
            {
              "name": "revenue",
              "value": "115",
              "source_text": "Narrative revenue increased to 115."
            }
          ]
        }
        """,
    )

    data, _status = extract_financial_data_from_chunks(
        [
            {
                "chunk_index": 0,
                "page_number": 4,
                "char_start": 300,
                "char_end": 520,
                "content": """
                Consolidated Income Statement
                Revenue 100
                Narrative revenue increased to 115.
                """,
            }
        ],
        use_llm_assist=True,
    )

    metric = {metric.name: metric for metric in data.metrics}["revenue"]
    assert metric.value == Decimal("100")
    assert metric.source_text == "Revenue 100"


def test_llm_assistance_prompt_is_staged_evidence_grounded_and_schema_aligned(monkeypatch):
    captured = {}

    class FakeMessage:
        content = "{}"

    class FakeChoice:
        message = FakeMessage()

    class FakeResponse:
        choices = [FakeChoice()]

    def fake_chat_completion(**kwargs):
        captured["messages"] = kwargs["messages"]
        captured["temperature"] = kwargs["temperature"]
        return FakeResponse()

    monkeypatch.setattr(llm_service.settings, "E2E_TEST_MODE", False)
    monkeypatch.setattr(llm_service, "_client", type("FakeClient", (), {"chat_completion": staticmethod(fake_chat_completion)})())

    result = llm_service.extract_financial_assistance_json(
        ["Company: Example Corp\nUSD in millions\nRevenue 100"],
        ["company_name", "reporting_period"],
        ["revenue", "net income"],
    )

    assert result == "{}"
    system_prompt = captured["messages"][0]["content"]
    user_prompt = captured["messages"][1]["content"]
    assert "Closed-world rule" in system_prompt
    assert "Stage A - Document metadata" in system_prompt
    assert "Stage B - Candidate metrics" in system_prompt
    assert "Stage C - Conservative conflict resolution" in system_prompt
    assert "Stage D - Final output only" in system_prompt
    assert "Return ONLY strict JSON" in system_prompt
    assert "chain-of-thought" in system_prompt
    assert "document_meta" in system_prompt
    assert "provenance" in system_prompt
    assert "Requested scalar fields in this exact order: ['company_name', 'reporting_period']" in user_prompt
    assert "Requested missing metric candidates in this exact order: ['revenue', 'net income']" in user_prompt
    assert "Fill document_meta first, then metrics, then conflicts/missingness in issues, then provenance." in user_prompt
    assert "Do not include top-level currency or unit_scale fields outside document_meta" in user_prompt
    assert captured["temperature"] == 0.0


def test_pdf_extraction_failure_is_persisted_for_unindexed_document(monkeypatch):
    document_id = str(uuid.uuid4())
    upsert_calls = []

    monkeypatch.setattr(
        "app.api.routes.pdfs.get_document_by_id",
        lambda requested_id, owner_user_id: {
            "document_id": requested_id,
            "owner_user_id": owner_user_id,
            "status": "failed",
        },
    )
    monkeypatch.setattr(
        "app.api.routes.pdfs.upsert_extraction",
        lambda **kwargs: upsert_calls.append(kwargs) or make_extraction_row(**kwargs),
    )

    with TestClient(app) as client:
        headers = login_headers(client, monkeypatch, "extract-failed-user", "password")
        response = client.post(f"/api/pdfs/{document_id}/extraction", headers=headers)

    assert response.status_code == 409
    assert response.json()["detail"] == "PDF must be indexed before extraction."
    assert upsert_calls[0]["status"] == "failed"
    assert upsert_calls[0]["error_message"] == "PDF must be indexed before extraction."


def test_get_pdf_extraction_is_scoped_to_authenticated_user(monkeypatch):
    document_id = str(uuid.uuid4())
    requested = []

    def fake_get_document_by_id(requested_id, owner_user_id):
        requested.append((requested_id, owner_user_id))
        return {
            "document_id": requested_id,
            "owner_user_id": owner_user_id,
            "status": "indexed",
        }

    monkeypatch.setattr("app.api.routes.pdfs.get_document_by_id", fake_get_document_by_id)
    monkeypatch.setattr(
        "app.api.routes.pdfs.get_extraction",
        lambda requested_id, owner_user_id: make_extraction_row(
            document_id=requested_id,
            owner_user_id=owner_user_id,
            status="partial",
            data={"company_name": "Example Corp", "metrics": []},
            error_message=None,
        ),
    )

    with TestClient(app) as client:
        headers = login_headers(client, monkeypatch, "extract-scope-user", "password")
        response = client.get(f"/api/pdfs/{document_id}/extraction", headers=headers)

    assert response.status_code == 200
    assert requested == [(document_id, user_id_for_email(email_for("extract-scope-user")))]
    assert response.json()["extraction"]["data"]["company_name"] == "Example Corp"


def make_extraction_row(
    document_id: str,
    owner_user_id: str,
    status: str,
    data: dict | None,
    error_message: str | None,
):
    timestamp = datetime.datetime(2026, 4, 18, tzinfo=datetime.UTC)
    return {
        "document_id": document_id,
        "owner_user_id": owner_user_id,
        "status": status,
        "data": data,
        "error_message": error_message,
        "created_at": timestamp,
        "updated_at": timestamp,
    }


def login_headers(client: TestClient, monkeypatch, username: str, password: str):
    _ = monkeypatch
    email = email_for(username)
    try:
        register_user(email, password)
    except Exception:
        pass

    login_response = client.post(
        "/api/auth/login",
        json={"email": email, "password": password},
    )
    token = login_response.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def email_for(username: str) -> str:
    if "@" in username:
        return username
    return f"{username}@example.com"
