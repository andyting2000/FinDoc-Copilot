import pytest

import app.services.financial_intent_router as router
from app.services.financial_intent_router import (
    DocumentScope,
    FinancialIntent,
    route_financial_intent,
)


SINGLE_ANALYSIS_PROMPT = (
    "Which financial figures changed the most between 2023 and 2024? "
    "Show the largest increases and decreases and explain what the document supports."
)
MULTI_ANALYSIS_PROMPT = (
    "Which uploaded company shows the largest financial changes between 2023 and 2024? "
    "Compare the main increases and decreases using only supported figures from the documents."
)


def indexed_document(document_id: str, filename: str = "report.pdf") -> dict:
    return {"document_id": document_id, "filename": filename, "status": "indexed"}


def test_routes_single_document_analysis_without_llm_or_existing_classifier(monkeypatch):
    monkeypatch.setattr(
        router,
        "detect_query_type",
        lambda _question: (_ for _ in ()).throw(AssertionError("classifier should not run")),
    )

    result = route_financial_intent(SINGLE_ANALYSIS_PROMPT, [indexed_document("doc-1")])

    assert result.intent == FinancialIntent.SINGLE_DOC_ANALYSIS
    assert result.scope == DocumentScope.SINGLE_DOCUMENT
    assert result.indexed_document_count == 1


def test_routes_multi_document_comparison_without_llm_or_existing_classifier(monkeypatch):
    monkeypatch.setattr(
        router,
        "detect_query_type",
        lambda _question: (_ for _ in ()).throw(AssertionError("classifier should not run")),
    )

    result = route_financial_intent(
        MULTI_ANALYSIS_PROMPT,
        [indexed_document("doc-1"), indexed_document("doc-2")],
    )

    assert result.intent == FinancialIntent.MULTI_DOC_COMPARISON
    assert result.scope == DocumentScope.MULTI_DOCUMENT
    assert result.indexed_document_count == 2


def test_explicit_document_keeps_analysis_scoped_to_one_document():
    result = route_financial_intent(
        SINGLE_ANALYSIS_PROMPT,
        [indexed_document("doc-1"), indexed_document("doc-2")],
        document_id="doc-2",
    )

    assert result.intent == FinancialIntent.SINGLE_DOC_ANALYSIS
    assert result.scope == DocumentScope.EXPLICIT_DOCUMENT


@pytest.mark.parametrize(
    ("question", "expected_intent"),
    [
        ("What was total revenue in 2024?", FinancialIntent.EXACT_METRIC),
        ("How did revenue change from 2023 to 2024?", FinancialIntent.COMPARATIVE_METRIC),
        ("Explain the trade receivables note.", FinancialIntent.NOTE_EXPLANATION),
        ("Summarize this report.", FinancialIntent.SUMMARY_SINGLE_DOC),
        ("Give a summary of all uploaded documents.", FinancialIntent.SUMMARY_ALL_DOCS),
    ],
)
def test_routes_existing_metric_and_supported_secondary_intents(question, expected_intent):
    result = route_financial_intent(
        question,
        [indexed_document("doc-1"), indexed_document("doc-2")],
        document_id="doc-1" if "this report" in question else "",
    )

    assert result.intent == expected_intent


def test_analysis_with_multiple_documents_and_no_explicit_multi_scope_is_ambiguous():
    result = route_financial_intent(
        SINGLE_ANALYSIS_PROMPT,
        [indexed_document("doc-1"), indexed_document("doc-2")],
    )

    assert result.intent == FinancialIntent.DOCUMENT_CLARIFICATION
    assert result.scope == DocumentScope.AMBIGUOUS


def test_canonical_broad_company_query_routes_to_sole_indexed_document():
    result = route_financial_intent(
        (
            "Compare the company's 2024 and 2023 financial performance using revenue, "
            "profit or loss before tax, total assets and major liabilities. Highlight the "
            "most important changes."
        ),
        [indexed_document("bezlife", "BEZLIFE MARKETING SDN BHD.pdf")],
    )

    assert result.intent == FinancialIntent.SINGLE_DOC_ANALYSIS
    assert result.scope == DocumentScope.SINGLE_DOCUMENT
    assert result.requested_metrics == (
        "revenue",
        "profit before tax",
        "total assets",
        "current liabilities",
        "total liabilities",
        "cash and bank balances",
        "equity",
        "trade and other payables",
        "non-current liabilities",
        "amount due to director",
        "borrowings",
    )


def test_other_year_pairs_do_not_enter_fixed_2024_2023_analysis_path():
    result = route_financial_intent(
        "Which financial figures changed the most between 2022 and 2023?",
        [indexed_document("doc-1")],
    )

    assert result.intent == FinancialIntent.COMPARATIVE_METRIC
    assert result.scope == DocumentScope.SINGLE_DOCUMENT


@pytest.mark.parametrize(
    ("question", "expected_intent", "expected_metrics"),
    [
        (
            "What was Shield Plus revenue in 2024?",
            FinancialIntent.EXACT_METRIC,
            ("revenue",),
        ),
        (
            "How did Shield-Plus profit before tax change from 2023 to 2024?",
            FinancialIntent.COMPARATIVE_METRIC,
            ("profit before tax",),
        ),
        (
            "Assess Shield-Plus liquidity and profitability between 2023 and 2024.",
            FinancialIntent.SINGLE_DOC_ANALYSIS,
            (
                "revenue",
                "profit before tax",
                "current liabilities",
                "cash and bank balances",
                "current assets",
            ),
        ),
        (
            "Summarize Shield-Plus total assets, equity and major liabilities.",
            FinancialIntent.SINGLE_DOC_ANALYSIS,
            (
                "total assets",
                "current liabilities",
                "total liabilities",
                "equity",
                "trade and other payables",
                "non-current liabilities",
                "amount due to director",
                "borrowings",
            ),
        ),
        (
            "What are Fine Batik's other payables made up of?",
            FinancialIntent.NOTE_EXPLANATION,
            ("trade and other payables",),
        ),
    ],
)
def test_routes_supported_single_document_product_queries(
    question,
    expected_intent,
    expected_metrics,
):
    result = route_financial_intent(
        question,
        [indexed_document("doc-1", "Shield-Plus.pdf")],
        entity_resolved=True,
    )

    assert result.intent == expected_intent
    assert result.scope == DocumentScope.SINGLE_DOCUMENT
    assert result.requested_metrics == expected_metrics


def test_main_liabilities_routes_to_deterministic_single_document_basket():
    result = route_financial_intent(
        (
            "What are the company's main liabilities in 2024, and how did the major "
            "liability items change compared with 2023?"
        ),
        [indexed_document("shield", "Shield-Plus.pdf")],
    )

    assert result.intent == FinancialIntent.SINGLE_DOC_ANALYSIS
    assert result.scope == DocumentScope.SINGLE_DOCUMENT
    assert result.requested_metrics == (
        "current liabilities",
        "total liabilities",
        "trade and other payables",
        "non-current liabilities",
        "amount due to director",
        "borrowings",
    )
    assert result.requested_years == ("2024", "2023")


@pytest.mark.parametrize(
    "phrase",
    (
        "main liabilities",
        "major liabilities",
        "liability items",
        "obligations",
        "debt position",
    ),
)
def test_liability_category_aliases_expand_beyond_total_liabilities(phrase):
    result = route_financial_intent(
        f"Assess the company's {phrase} between 2023 and 2024.",
        [indexed_document("doc-1")],
    )

    assert result.intent == FinancialIntent.SINGLE_DOC_ANALYSIS
    assert "current liabilities" in result.requested_metrics
    assert "trade and other payables" in result.requested_metrics
    assert "amount due to director" in result.requested_metrics


@pytest.mark.parametrize(
    "question",
    [
        MULTI_ANALYSIS_PROMPT,
        (
            "Compare the uploaded companies using revenue, profit or loss before tax, "
            "total assets and major liabilities. Clearly separate the results by "
            "company and reporting period."
        ),
        (
            "Compare the uploaded companies' financial strengths and risks using "
            "liquidity, profitability, asset position and major liabilities. "
            "Distinguish clearly between document facts and interpretation."
        ),
    ],
)
def test_routes_all_supported_multi_document_analysis_wordings(question):
    result = route_financial_intent(
        question,
        [indexed_document("doc-1"), indexed_document("doc-2")],
    )

    assert result.intent == FinancialIntent.MULTI_DOC_COMPARISON
    assert result.scope == DocumentScope.MULTI_DOCUMENT


def test_routes_unsupported_metric_after_supported_routes_are_excluded():
    result = route_financial_intent(
        "What was EBITDA in 2024?",
        [indexed_document("doc-1")],
    )

    assert result.intent == FinancialIntent.UNSUPPORTED_METRIC
    assert result.metric == "EBITDA"
    assert result.requested_years == ("2024",)


def test_routes_resolved_entity_and_year_without_metric_to_clarification():
    result = route_financial_intent(
        "What was BEZLIFE in 2024?",
        [indexed_document("bezlife", "BEZLIFE MARKETING SDN BHD.pdf")],
        entity_resolved=True,
    )

    assert result.intent == FinancialIntent.METRIC_CLARIFICATION
    assert result.scope == DocumentScope.SINGLE_DOCUMENT
    assert result.requested_years == ("2024",)
