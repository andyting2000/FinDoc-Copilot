from decimal import Decimal

import app.services.financial_analysis as financial_analysis
from app.services.financial_analysis import (
    DocumentFinancialAnalysis,
    FinancialAnalysisDiagnostics,
    MetricChange,
    build_financial_analysis,
    calculate_metric_change,
    format_analysis_markdown_tables,
)


def financial_table(revenue_2024: str, revenue_2023: str) -> str:
    return f"""
Example Holdings Berhad
| Metric | Note | 2024 | 2023 |
| --- | ---: | ---: | ---: |
| Revenue | 3 | {revenue_2024} | {revenue_2023} |
| Profit before tax | 4 | 30 | 20 |
| Total assets | 5 | 500 | 450 |
| Current liabilities | 6 | 80 | 60 |
| Total liabilities | 7 | 200 | 180 |
| Cash and bank balances | 8 | 40 | 25 |
| Total equity | 9 | 300 | 270 |
| Trade and other payables | 10 | 55 | 45 |
"""


def table_chunk(revenue_2024: str, revenue_2023: str, chunk_index: int = 0) -> dict:
    return {
        "chunk_index": chunk_index,
        "page_number": 4,
        "char_start": 100,
        "char_end": 700,
        "source_type": "table",
        "table_index": 2,
        "section_heading": "Statement of financial position",
        "content": financial_table(revenue_2024, revenue_2023),
    }


def test_decimal_change_calculation_and_zero_denominator_policy():
    change = calculate_metric_change(
        metric="revenue",
        current_value=Decimal("125.50"),
        comparative_value=Decimal("100"),
        source_text="Revenue 125.50 100",
    )
    zero_denominator = calculate_metric_change(
        metric="profit before tax",
        current_value=Decimal("10"),
        comparative_value=Decimal("0"),
        source_text="Profit before tax 10 0",
    )

    assert change.absolute_change == Decimal("25.50")
    assert change.percentage_change == Decimal("25.50")
    assert zero_denominator.absolute_change == Decimal("10")
    assert zero_denominator.percentage_change is None


def test_cross_zero_changes_omit_percentage_change():
    positive_to_negative = calculate_metric_change(
        metric="revenue",
        current_value=Decimal("-10"),
        comparative_value=Decimal("5"),
        source_text="Revenue -10 5",
    )
    negative_to_positive = calculate_metric_change(
        metric="revenue",
        current_value=Decimal("10"),
        comparative_value=Decimal("-5"),
        source_text="Revenue 10 -5",
    )

    assert positive_to_negative.absolute_change == Decimal("-15")
    assert positive_to_negative.percentage_change is None
    assert positive_to_negative.percentage_change_reason == "crossed_zero"
    assert negative_to_positive.percentage_change is None
    assert negative_to_positive.percentage_change_reason == "crossed_zero"


def test_single_document_analysis_uses_all_scoped_chunks_and_preserves_provenance(monkeypatch):
    calls = []

    def fake_chunks(document_id, owner_user_id):
        calls.append((document_id, owner_user_id))
        return [table_chunk("120", "100")]

    monkeypatch.setattr(financial_analysis, "get_chunk_records_by_document", fake_chunks)

    result = build_financial_analysis(
        "owner-1",
        [{"document_id": "doc-1", "filename": "company-one.pdf", "status": "indexed"}],
    )

    assert calls == [("doc-1", "owner-1")]
    assert result.coverage.indexed_document_count == 1
    assert result.coverage.documents_with_evidence == 1
    assert result.coverage.documents_with_paired_metrics == 1
    assert result.coverage.metric_pairs_per_document == {"doc-1": 8}
    assert result.coverage.complete is True
    assert len(result.documents[0].metric_changes) == 8
    revenue = next(item for item in result.documents[0].metric_changes if item.metric == "revenue")
    assert revenue.current_value == Decimal("120")
    assert revenue.comparative_value == Decimal("100")
    assert revenue.absolute_change == Decimal("20")
    assert revenue.source_page == 4
    assert revenue.source_chunk == 0
    assert revenue.source_table_index == 2
    assert "among the supported metrics" in result.context_chunks[0]


def test_multi_document_analysis_is_owner_scoped_and_does_not_supply_unsupported_winner(monkeypatch):
    chunks_by_document = {
        "doc-1": [table_chunk("120", "100")],
        "doc-2": [table_chunk("90", "80")],
        "doc-empty": [],
    }
    calls = []

    def fake_chunks(document_id, owner_user_id):
        calls.append((document_id, owner_user_id))
        return chunks_by_document[document_id]

    monkeypatch.setattr(financial_analysis, "get_chunk_records_by_document", fake_chunks)

    result = build_financial_analysis(
        "owner-2",
        [
            {"document_id": "doc-1", "filename": "one.pdf", "status": "indexed"},
            {"document_id": "doc-2", "filename": "two.pdf", "status": "indexed"},
            {"document_id": "doc-empty", "filename": "empty.pdf", "status": "indexed"},
        ],
    )

    assert calls == [
        ("doc-1", "owner-2"),
        ("doc-2", "owner-2"),
        ("doc-empty", "owner-2"),
    ]
    assert result.coverage.indexed_document_count == 3
    assert result.coverage.documents_with_evidence == 2
    assert result.coverage.documents_with_paired_metrics == 2
    assert result.coverage.metric_pairs_per_document["doc-empty"] == 0
    assert result.coverage.complete is False
    combined_context = "\n".join(result.context_chunks)
    assert "do not name an overall winning company" in combined_context
    assert "company winner=" not in combined_context
    assert "complete=false" in combined_context


def test_v2_records_use_explicit_header_order_and_reject_unrelated_rows(monkeypatch):
    chunks = [
        {
            "chunk_index": 8,
            "page_number": 13,
            "source_type": "table",
            "table_index": 4,
            "content": "\n".join(
                [
                    "Years: 2023 | 2024",
                    "Header: NOTES | 2024 RM | 2023 RM",
                    "Metric: Total non-current liabilities",
                    "Values: 1,287,128 | 1,350,819",
                    "Metric: Total current liabilities",
                    "Values: 179,464 | 168,508",
                    "Metric: Turnover",
                    "Values: 10 | 6,715 | 56,984",
                    "Metric: Other payables and accruals",
                    "Values: 9 | (1,234) | -1,000",
                    "Metric: Increase in other payables and accruals",
                    "Values: 100 | 80",
                ]
            ),
        }
    ]
    monkeypatch.setattr(financial_analysis, "get_chunk_records_by_document", lambda *_args: chunks)

    result = build_financial_analysis(
        "owner-v2",
        [{"document_id": "doc-v2", "filename": "fine-batik-like.pdf", "status": "indexed"}],
    )

    changes = {change.metric: change for change in result.documents[0].metric_changes}
    assert changes["current liabilities"].current_value == Decimal("179464")
    assert changes["current liabilities"].comparative_value == Decimal("168508")
    assert changes["revenue"].current_value == Decimal("6715")
    assert changes["revenue"].comparative_value == Decimal("56984")
    assert changes["trade and other payables"].current_value == Decimal("-1234")
    assert changes["trade and other payables"].comparative_value == Decimal("-1000")
    rejections = {
        candidate.rejection_reason
        for candidate in result.documents[0].diagnostics.candidates
    }
    assert "unrelated_metric_row" in rejections


def test_liability_basket_extracts_supported_rows_without_movement_substitution(
    monkeypatch,
):
    chunks = [
        {
            "chunk_index": 32,
            "page_number": 7,
            "source_type": "table",
            "table_index": 3,
            "section_heading": "Statement of Financial Position",
            "content": "\n".join(
                [
                    "Header: 2024 | 2023",
                    "Metric: Total non-current liabilities",
                    "Values: 40,000 | 45,000",
                    "Metric: Total current liabilities",
                    "Values: 48,000 | 42,000",
                    "Metric: Other payable",
                    "Values: 10,000 | 8,000",
                    "Metric: Amount due to director",
                    "Values: 20,000 | 18,000",
                    "Metric: Borrowings",
                    "Values: 15,000 | 19,000",
                    "Metric: Decrease in payable",
                    "Values: 2,000 | 1,000",
                ]
            ),
        }
    ]
    monkeypatch.setattr(financial_analysis, "get_chunk_records_by_document", lambda *_args: chunks)

    result = build_financial_analysis(
        "owner-liabilities",
        [{"document_id": "shield", "filename": "Shield-Plus.pdf", "status": "indexed"}],
        requested_metrics=(
            "current liabilities",
            "total liabilities",
            "trade and other payables",
            "non-current liabilities",
            "amount due to director",
            "borrowings",
        ),
    )

    changes = {change.metric: change for change in result.documents[0].metric_changes}
    assert set(changes) == {
        "current liabilities",
        "trade and other payables",
        "non-current liabilities",
        "amount due to director",
        "borrowings",
    }
    assert changes["current liabilities"].direction == "deterioration"
    assert changes["non-current liabilities"].direction == "improvement"
    assert "total liabilities" in result.documents[0].missing_basket_metrics
    assert all(change.row_label != "Decrease in payable" for change in changes.values())


def test_v2_recovers_one_unambiguous_comparative_money_column_and_partial_current_value(
    monkeypatch,
):
    chunks = [
        {
            "chunk_index": 60,
            "page_number": 13,
            "source_type": "table",
            "table_index": 4,
            "section_heading": "Statement of Financial Position as at 31 December 2024",
            "content": "\n".join(
                [
                    "Header: NOTES | 2024 RM | COMPARATIVE RM",
                    "Metric: TOTAL ASSETS",
                    "Values: 214,624 | 300",
                    "Metric: Total current liabilities",
                    "Values: 114,071 | 3,297",
                ]
            ),
        },
        {
            "chunk_index": 67,
            "page_number": 14,
            "source_type": "table",
            "table_index": 5,
            "section_heading": "Statement of Comprehensive Income for the year ended 31 December 2024",
            "content": "\n".join(
                [
                    "Header: NOTES | 2024 RM",
                    "Metric: Turnover",
                    "Values: 7 | 884,596",
                    "Metric: Profit / (Loss) before taxation",
                    "Values: 8 | 128,242 | (3,097)",
                ]
            ),
        },
    ]
    monkeypatch.setattr(financial_analysis, "get_chunk_records_by_document", lambda *_args: chunks)

    result = build_financial_analysis(
        "owner-bezlife",
        [{"document_id": "bezlife", "filename": "BEZLIFE.pdf", "status": "indexed"}],
        requested_metrics=(
            "revenue",
            "profit before tax",
            "total assets",
            "current liabilities",
        ),
    )

    document = result.documents[0]
    changes = {change.metric: change for change in document.metric_changes}
    partial = {value.metric: value for value in document.partial_metric_values}
    assert changes["profit before tax"].current_value == Decimal("128242")
    assert changes["profit before tax"].comparative_value == Decimal("-3097")
    assert changes["total assets"].comparative_value == Decimal("300")
    assert changes["current liabilities"].comparative_value == Decimal("3297")
    assert partial["revenue"].current_value == Decimal("884596")
    assert partial["revenue"].comparative_value is None
    assert document.missing_basket_metrics == []
    assert document.incomplete_metric_periods == {"revenue": ["2023"]}
    assert result.document_ids == ("bezlife",)
    assert result.coverage.complete is False

    tables = format_analysis_markdown_tables(result.documents, result.comparison_policy)
    assert "| revenue | 884,596 | not available |" in tables
    assert "Unavailable comparative values: revenue (2023)." in tables
    assert "I don't have enough evidence" not in tables


def test_v2_does_not_infer_comparative_year_from_ambiguous_extra_columns(monkeypatch):
    chunks = [
        {
            "chunk_index": 5,
            "page_number": 8,
            "source_type": "table",
            "section_heading": "Statement of Financial Position",
            "content": "\n".join(
                [
                    "Header: NOTES | 2024 RM | REGION A | REGION B",
                    "Metric: Total assets",
                    "Values: 4 | 100 | 90 | 80",
                ]
            ),
        }
    ]
    monkeypatch.setattr(financial_analysis, "get_chunk_records_by_document", lambda *_args: chunks)

    result = build_financial_analysis(
        "owner-ambiguous-layout",
        [{"document_id": "ambiguous", "filename": "ambiguous.pdf", "status": "indexed"}],
        requested_metrics=("total assets",),
    )

    assert result.documents[0].metric_changes == []
    assert result.documents[0].partial_metric_values == []
    assert result.document_ids == ()


def test_cash_flow_movement_and_opening_closing_rows_are_not_cash_balances(monkeypatch):
    chunks = [
        {
            "chunk_index": 41,
            "page_number": 19,
            "source_type": "table",
            "table_index": 3,
            "section_heading": "Statement of Cash Flows",
            "content": "\n".join(
                [
                    "Header: 2024 | 2023",
                    "Metric: CASH AND CASH EQUIVALENTS AT THE BEGINNING OF THE FINANCIAL YEAR",
                    "Values: -215 | 4,668",
                    "Metric: NET (DECREASE) / INCREASE IN CASH AND CASH EQUIVALENTS",
                    "Values: -1,352 | -4,883",
                    "Metric: CASH AND CASH EQUIVALENTS AT THE END OF THE FINANCIAL YEAR",
                    "Values: -1,567 | -215",
                ]
            ),
        }
    ]
    extraction = financial_analysis.extract_v2_financial_metrics(chunks)
    metrics = {metric.name: metric for metric in extraction.metrics}

    assert metrics[
        financial_analysis.NET_CHANGE_IN_CASH_AND_CASH_EQUIVALENTS
    ].value == Decimal("-1352")
    assert metrics[
        financial_analysis.NET_CHANGE_IN_CASH_AND_CASH_EQUIVALENTS
    ].comparative_value == Decimal("-4883")
    assert metrics[
        financial_analysis.CASH_AND_CASH_EQUIVALENTS_AT_BEGINNING_OF_YEAR
    ].value == Decimal("-215")
    assert metrics[
        financial_analysis.CASH_AND_CASH_EQUIVALENTS_AT_YEAR_END
    ].value == Decimal("-1567")
    assert all(metric.name != "cash and bank balances" for metric in extraction.metrics)

    monkeypatch.setattr(financial_analysis, "get_chunk_records_by_document", lambda *_args: chunks)
    result = build_financial_analysis(
        "owner-shield",
        [{"document_id": "shield", "filename": "shield-plus.pdf", "status": "indexed"}],
    )

    assert not any(
        change.metric == "cash and bank balances"
        for change in result.documents[0].metric_changes
    )
    assert "cash and bank balances" in result.documents[0].missing_basket_metrics


def test_statement_of_financial_position_cash_and_bank_balance_is_supported(monkeypatch):
    chunks = [
        {
            "chunk_index": 12,
            "page_number": 5,
            "source_type": "table",
            "table_index": 1,
            "section_heading": "Statement of Financial Position",
            "content": "\n".join(
                [
                    "Header: 2024 | 2023",
                    "Metric: Cash and bank balances",
                    "Values: 1,200 | 950",
                ]
            ),
        }
    ]
    monkeypatch.setattr(financial_analysis, "get_chunk_records_by_document", lambda *_args: chunks)

    result = build_financial_analysis(
        "owner-balance",
        [{"document_id": "balance", "filename": "balance.pdf", "status": "indexed"}],
    )

    change = next(
        item
        for item in result.documents[0].metric_changes
        if item.metric == "cash and bank balances"
    )
    assert change.current_value == Decimal("1200")
    assert change.comparative_value == Decimal("950")
    assert change.source_page == 5
    assert change.source_chunk == 12
    assert change.source_table_index == 1


def test_multi_document_analysis_excludes_cash_flow_movement_from_cash_balance_pairs(monkeypatch):
    shield_chunk = {
        "chunk_index": 41,
        "page_number": 19,
        "source_type": "table",
        "section_heading": "Statement of Cash Flows",
        "content": "\n".join(
            [
                "Header: 2024 | 2023",
                "Metric: NET (DECREASE) / INCREASE IN CASH AND CASH EQUIVALENTS",
                "Values: -1,352 | -4,883",
            ]
        ),
    }
    balance_chunk = {
        "chunk_index": 8,
        "page_number": 4,
        "source_type": "table",
        "section_heading": "Statement of Financial Position",
        "content": "\n".join(
            [
                "Header: 2024 | 2023",
                "Metric: Cash and bank balances",
                "Values: 1,200 | 950",
            ]
        ),
    }
    chunks_by_document = {"shield": [shield_chunk], "balance": [balance_chunk]}
    monkeypatch.setattr(
        financial_analysis,
        "get_chunk_records_by_document",
        lambda document_id, _owner_user_id: chunks_by_document[document_id],
    )

    result = build_financial_analysis(
        "owner-multi-cash",
        [
            {"document_id": "shield", "filename": "shield-plus.pdf", "status": "indexed"},
            {"document_id": "balance", "filename": "balance.pdf", "status": "indexed"},
        ],
    )

    assert result.coverage.metric_pairs_per_document == {"shield": 0, "balance": 1}
    assert result.documents[0].metric_changes == []
    assert [change.metric for change in result.documents[1].metric_changes] == [
        "cash and bank balances"
    ]


def test_v2_records_reject_missing_or_ambiguous_year_column_order(monkeypatch):
    chunks = [
        {
            "chunk_index": 4,
            "page_number": 7,
            "source_type": "table",
            "content": "\n".join(
                [
                    "Years: 2024 | 2023",
                    "Metric: Revenue",
                    "Values: 1,234 | 1,000",
                    "Header: Metric | Note | 2024 | 2023",
                    "Metric: Total assets",
                    "Values: 1,234 | 1,000",
                ]
            ),
        }
    ]
    monkeypatch.setattr(financial_analysis, "get_chunk_records_by_document", lambda *_args: chunks)

    result = build_financial_analysis(
        "owner-ambiguous",
        [{"document_id": "doc-ambiguous", "filename": "ambiguous.pdf", "status": "indexed"}],
    )

    assert result.documents[0].metric_changes == []
    reasons = [
        candidate.rejection_reason
        for candidate in result.documents[0].diagnostics.candidates
    ]
    assert "missing_explicit_year_header" in reasons
    assert "ambiguous_value_column_order" in reasons


def test_deterministic_tables_escape_pipes_and_disclose_incompatible_comparison_metadata():
    first_change = MetricChange(
        metric="revenue|turnover",
        current_year="2024",
        comparative_year="2023",
        current_value=Decimal("1200"),
        comparative_value=Decimal("1000"),
        absolute_change=Decimal("200"),
        percentage_change=Decimal("20"),
        currency="USD",
        unit="million",
        source_text="Revenue",
        source_page=1,
        source_chunk=2,
    )
    second_change = first_change.model_copy(
        update={
            "current_value": Decimal("900"),
            "comparative_value": Decimal("700"),
            "currency": "MYR",
            "unit": "thousand",
        }
    )
    diagnostics = FinancialAnalysisDiagnostics(
        chunks_inspected=1,
        metrics_attempted=1,
        metrics_with_evidence=1,
        paired_metrics_found=1,
    )
    tables = format_analysis_markdown_tables(
        [
            DocumentFinancialAnalysis(
                document_id="doc-1",
                filename="one.pdf",
                company_name="One | Co",
                metric_changes=[first_change],
                diagnostics=diagnostics,
            ),
            DocumentFinancialAnalysis(
                document_id="doc-2",
                filename="two.pdf",
                company_name="Two Co",
                metric_changes=[second_change],
                diagnostics=diagnostics,
            ),
        ]
    )

    assert tables.startswith("\n\n### One \\| Co\n\n| Metric |")
    assert tables.count("| Metric | 2024 | 2023 | Absolute change | Percentage change | Interpretation | Currency | Unit | Source |") == 2
    assert "revenue\\|turnover" in tables
    assert "Cross-company note: absolute changes are not ranked" in tables
    assert tables.endswith("asserted.\n\n")


def test_deterministic_tables_explain_cross_zero_percentage_omission():
    change = calculate_metric_change(
        metric="profit before tax",
        current_value=Decimal("10"),
        comparative_value=Decimal("-5"),
        source_text="Profit before tax",
    )
    diagnostics = FinancialAnalysisDiagnostics(
        chunks_inspected=1,
        metrics_attempted=1,
        metrics_with_evidence=1,
        paired_metrics_found=1,
    )
    tables = format_analysis_markdown_tables(
        [
            DocumentFinancialAnalysis(
                document_id="doc-cross-zero",
                filename="cross-zero.pdf",
                metric_changes=[change],
                diagnostics=diagnostics,
            )
        ]
    )

    assert "not calculated (crossed zero)" in tables
    assert "300.00%" not in tables


def test_cross_company_policy_blocks_absolute_ranking_for_missing_currency():
    documents = _comparison_documents(currency=None, unit="million")

    policy = _comparison_policy(documents)

    assert policy.absolute_cross_company_comparison_allowed is False
    assert policy.overall_winner_allowed is False
    assert policy.reason == "missing_currency"
    assert policy.percentage_cross_company_comparison_allowed is True


def test_cross_company_policy_blocks_absolute_ranking_for_missing_unit():
    policy = _comparison_policy(_comparison_documents(currency="MYR", unit=None))

    assert policy.absolute_cross_company_comparison_allowed is False
    assert policy.reason == "missing_unit"


def test_cross_company_policy_blocks_absolute_ranking_for_incompatible_metadata():
    incompatible_currency = _comparison_policy(
        _comparison_documents(currency=("MYR", "USD"), unit="million")
    )
    incompatible_unit = _comparison_policy(
        _comparison_documents(currency="MYR", unit=("million", "thousand"))
    )

    assert incompatible_currency.reason == "incompatible_currency"
    assert incompatible_currency.absolute_cross_company_comparison_allowed is False
    assert incompatible_unit.reason == "incompatible_unit"
    assert incompatible_unit.absolute_cross_company_comparison_allowed is False


def test_cross_company_policy_allows_supported_absolute_comparison_only_with_compatible_metadata():
    policy = _comparison_policy(_comparison_documents(currency="MYR", unit="million"))

    assert policy.absolute_cross_company_comparison_allowed is True
    assert policy.overall_winner_allowed is True
    assert policy.reason == "compatible_currency_unit_and_document_coverage"


def test_disallowed_cross_company_policy_excludes_absolute_winner_claims_from_context():
    documents = _comparison_documents(currency=None, unit="million")
    policy = _comparison_policy(documents)
    coverage = financial_analysis._coverage_for_formatting(documents)

    context = "\n".join(
        financial_analysis._format_analysis_context(documents, coverage, policy)
    )

    assert "ComparisonPolicy" not in context
    assert "absolute_cross_company_comparison_allowed" not in context
    assert "overall_winner_allowed" not in context
    assert "incomplete_document_coverage" not in context
    assert "not ranked across companies" in context
    assert "largest absolute financial change" not in context
    assert "largest absolute decline among all companies" not in context
    assert "Metric=revenue" in context


def test_page_header_comments_are_not_emitted_and_filename_has_priority():
    change = calculate_metric_change(
        metric="revenue",
        current_value=Decimal("120"),
        comparative_value=Decimal("100"),
        source_text="Revenue",
    )
    analysis = DocumentFinancialAnalysis(
        document_id="page-header",
        filename="clean-company.pdf",
        company_name='<!-- PageHeader="Company No : 199201022159 (253663 - X)" -->',
        metric_changes=[change],
        diagnostics=_diagnostics(),
    )

    tables = format_analysis_markdown_tables([analysis])
    context = "\n".join(
        financial_analysis._format_analysis_context(
            [analysis],
            financial_analysis._coverage_for_formatting([analysis]),
            _comparison_policy([analysis]),
        )
    )

    assert "PageHeader" not in tables
    assert "PageHeader" not in context
    assert "clean-company.pdf" in tables
    assert "clean-company.pdf" in context
    assert financial_analysis._analysis_display_name(
        analysis.model_copy(update={"filename": ""})
    ) == "Registration No. 199201022159 (253663-X)"


def test_registration_only_company_name_does_not_replace_known_document_name():
    analysis = DocumentFinancialAnalysis(
        document_id="shield",
        filename="Shield-Plus.pdf",
        company_name="Registration No. 199301006101 (260838-X)",
        diagnostics=_diagnostics(),
    )

    assert financial_analysis._analysis_display_name(analysis) == "Shield-Plus.pdf"


def test_single_document_tables_do_not_emit_cross_company_policy_text():
    change = calculate_metric_change(
        metric="current liabilities",
        current_value=Decimal("48000"),
        comparative_value=Decimal("42000"),
        source_text="Current liabilities",
    )
    analysis = DocumentFinancialAnalysis(
        document_id="shield",
        filename="Shield-Plus.pdf",
        metric_changes=[change],
        missing_basket_metrics=["total liabilities"],
        diagnostics=_diagnostics(),
    )

    tables = format_analysis_markdown_tables([analysis])
    context = "\n".join(
        financial_analysis._format_analysis_context(
            [analysis],
            financial_analysis._coverage_for_formatting([analysis]),
            _comparison_policy([analysis]),
        )
    )

    assert "Cross-company note" not in tables
    assert "Cross-company note" not in context
    assert "cross-company absolute ranking" not in context
    assert "Unavailable requested metrics: total liabilities." in tables


def test_company_display_sanitizer_preserves_normal_html_content():
    analysis = DocumentFinancialAnalysis(
        document_id="normal-html",
        filename="fallback.pdf",
        company_name="<strong>Real Company</strong>",
        diagnostics=_diagnostics(),
    )

    assert financial_analysis._analysis_display_name(analysis) == "<strong>Real Company</strong>"


def test_negative_profit_and_equity_interpretations_keep_decimal_values():
    loss_reduced = calculate_metric_change(
        metric="profit before tax",
        current_value=Decimal("-2686"),
        comparative_value=Decimal("-8163"),
        source_text="Profit before tax",
    )
    loss_increased = calculate_metric_change(
        metric="profit before tax",
        current_value=Decimal("-9000"),
        comparative_value=Decimal("-8000"),
        source_text="Profit before tax",
    )
    deficit_increased = calculate_metric_change(
        metric="equity",
        current_value=Decimal("-1056406"),
        comparative_value=Decimal("-918209"),
        source_text="Equity",
    )
    deficit_reduced = calculate_metric_change(
        metric="equity",
        current_value=Decimal("-800000"),
        comparative_value=Decimal("-918209"),
        source_text="Equity",
    )

    assert loss_reduced.percentage_change == Decimal("-67.10")
    assert loss_reduced.interpretation == "loss reduced"
    assert financial_analysis._percentage_display(loss_reduced) == "67.10%"
    assert loss_increased.interpretation == "loss increased"
    assert deficit_increased.interpretation == "deficit increased"
    assert deficit_reduced.interpretation == "deficit reduced"
    tables = format_analysis_markdown_tables(
        [
            DocumentFinancialAnalysis(
                document_id="losses",
                filename="losses.pdf",
                metric_changes=[loss_reduced],
                diagnostics=_diagnostics(),
            )
        ]
    )
    assert "67.10%" in tables
    assert "loss reduced" in tables


def test_positive_and_cross_zero_interpretations_remain_direction_aware():
    profit_increased = calculate_metric_change(
        metric="profit before tax",
        current_value=Decimal("30"),
        comparative_value=Decimal("20"),
        source_text="Profit before tax",
    )
    profit_decreased = calculate_metric_change(
        metric="profit before tax",
        current_value=Decimal("10"),
        comparative_value=Decimal("20"),
        source_text="Profit before tax",
    )
    crossed_zero = calculate_metric_change(
        metric="equity",
        current_value=Decimal("10"),
        comparative_value=Decimal("-5"),
        source_text="Equity",
    )

    assert profit_increased.interpretation == "profit increased"
    assert profit_decreased.interpretation == "profit decreased"
    assert crossed_zero.percentage_change is None
    assert crossed_zero.interpretation == "moved from deficit to positive equity"


def _comparison_documents(currency, unit):
    currencies = currency if isinstance(currency, tuple) else (currency, currency)
    units = unit if isinstance(unit, tuple) else (unit, unit)
    return [
        DocumentFinancialAnalysis(
            document_id="doc-1",
            filename="one.pdf",
            metric_changes=[
                calculate_metric_change(
                    metric="revenue",
                    current_value=Decimal("120"),
                    comparative_value=Decimal("100"),
                    currency=currencies[0],
                    unit=units[0],
                    source_text="Revenue",
                )
            ],
            diagnostics=_diagnostics(),
        ),
        DocumentFinancialAnalysis(
            document_id="doc-2",
            filename="two.pdf",
            metric_changes=[
                calculate_metric_change(
                    metric="revenue",
                    current_value=Decimal("90"),
                    comparative_value=Decimal("80"),
                    currency=currencies[1],
                    unit=units[1],
                    source_text="Revenue",
                )
            ],
            diagnostics=_diagnostics(),
        ),
    ]


def _comparison_policy(documents):
    return financial_analysis._build_cross_company_comparison_policy(
        documents,
        financial_analysis._coverage_for_formatting(documents),
    )


def _diagnostics():
    return FinancialAnalysisDiagnostics(
        chunks_inspected=1,
        metrics_attempted=1,
        metrics_with_evidence=1,
        paired_metrics_found=1,
    )
