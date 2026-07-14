from app.services.llm_service import build_prompt_messages
from app.services.document_evidence_status import (
    DocumentEvidenceStatus,
    DocumentEvidenceStatusType,
)


def test_document_prompt_supports_partial_evidence_without_hard_refusal_instruction():
    messages = build_prompt_messages(
        ["Adjusted operating profit was $5 million."],
        "What was EBITDA?",
        context_status="partial",
    )

    system_content = messages[0]["content"]
    user_content = messages[-1]["content"]

    assert "answer cautiously" in system_content.lower()
    assert "partially relevant" in user_content.lower()
    assert "Do not invent financial figures, years, or comparative-period values" in user_content
    assert "exact requested figure or period is not clearly supported" in user_content
    assert "Do not automatically refuse merely because the context is partial" in user_content
    assert "For broad or explanatory questions, answer from the relevant available context" in user_content
    assert "This information is not found in the document." not in system_content
    assert "ONLY using" not in system_content


def test_no_context_prompt_allows_general_finance_answers():
    messages = build_prompt_messages([], "What is EBITDA?")

    system_content = messages[0]["content"]

    assert "Answer general finance" in system_content
    assert "provided document context" in system_content
    assert messages[-1]["content"] == "What is EBITDA?"


def test_statement_prompt_uses_only_structured_currency_metadata():
    messages = build_prompt_messages(
        ["Statement of financial position\nCurrency: MYR\nUnit: RM'000\nTotal assets 120,000"],
        "What are the total assets?",
        financial_metadata={"currency": None, "unit_scale": None},
    )

    user_content = messages[-1]["content"]

    assert "resolved_currency: unavailable" in user_content
    assert "resolved_unit_scale: unavailable" in user_content
    assert "Do not infer, derive, normalize, or guess currency or unit scale" in user_content
    assert "MYR, RM, Ringgit Malaysia, Malaysian Ringgit" in user_content
    assert "thousand, million, billion, 000, and '000 patterns" in user_content
    assert "| Item | Amount | Note |" in user_content
    assert "| Item | Amount (MYR) | Note |" not in user_content
    assert "Currency: not stated." not in user_content
    assert "Unit: not stated." not in user_content


def test_statement_prompt_known_currency_only_omits_missing_unit_placeholder():
    messages = build_prompt_messages(
        ["Amounts are presented in thousands of Malaysian Ringgit."],
        "List the balance sheet line items.",
        financial_metadata={"currency": "MYR", "unit_scale": None},
    )

    user_content = messages[-1]["content"]

    assert "resolved_currency: MYR" in user_content
    assert "resolved_unit_scale: unavailable" in user_content
    assert "Unit: not stated." not in user_content
    assert "Currency: not stated." not in user_content
    assert "Do not multiply, divide, convert, or rescale numeric values" in user_content
    assert "| Item | Amount (MYR) | Note |" in user_content


def test_statement_prompt_known_unit_only_omits_missing_currency_placeholder():
    messages = build_prompt_messages(
        ["Amounts are presented in millions."],
        "List the balance sheet line items.",
        financial_metadata={"currency": None, "unit_scale": "million"},
    )

    user_content = messages[-1]["content"]

    assert "resolved_currency: unavailable" in user_content
    assert "resolved_unit_scale: million" in user_content
    assert "Currency: not stated." not in user_content
    assert "Unit: not stated." not in user_content
    assert "| Item | Amount | Note |" in user_content
    assert "| Item | Amount (" not in user_content


def test_liability_breakdown_prompt_requests_compact_plain_markdown_table():
    messages = build_prompt_messages(
        ["Total liabilities 50,000\nTrade payables 12,000\nBorrowings not stated"],
        "Give me a liabilities breakdown.",
        financial_metadata={"currency": "USD", "unit_scale": "million"},
    )

    user_content = messages[-1]["content"]

    assert "resolved_currency: USD" in user_content
    assert "resolved_unit_scale: million" in user_content
    assert "If resolved_currency or resolved_unit_scale is available and useful" in user_content
    assert "| Item | Amount (USD) | Note |" in user_content
    assert "Do not put nested bullets" in user_content
    assert "Do not invent missing liabilities" in user_content


def test_note_composition_prompt_distinguishes_totals_from_a_disclosed_breakdown():
    messages = build_prompt_messages(
        ["Other payables | 2024 | 2023"],
        "What are Fine Batik's other payables made up of?",
    )

    user_content = messages[-1]["content"]
    assert "distinguish a disclosed yearly amount from a disclosed line-item breakdown" in user_content
    assert "report the totals and say that no further breakdown was found" in user_content
    assert "do not say the line item itself is absent" in user_content


def test_missing_metadata_policy_omits_placeholder_labels_for_normal_answers():
    messages = build_prompt_messages(
        ["Total assets 120,000\nTotal liabilities 50,000"],
        "What are the balance sheet totals?",
    )

    user_content = messages[-1]["content"]

    assert "resolved_currency: unavailable" in user_content
    assert "resolved_unit_scale: unavailable" in user_content
    assert "If currency or unit scale is unavailable, omit that metadata note entirely" in user_content
    assert "Currency: not stated." not in user_content
    assert "Unit: not stated." not in user_content
    assert "not stated in concise prose" not in user_content
    assert "Do not multiply, divide, convert, or rescale numeric values" in user_content
    assert "| Item | Amount | Note |" in user_content


def test_explicit_metadata_question_allows_not_stated_prose_when_missing():
    messages = build_prompt_messages(
        ["Total assets 120,000\nTotal liabilities 50,000"],
        "Is the currency or unit scale stated?",
        financial_metadata={"currency": None, "unit_scale": None},
    )

    user_content = messages[-1]["content"]

    assert "resolved_currency: unavailable" in user_content
    assert "resolved_unit_scale: unavailable" in user_content
    assert "not stated in concise prose" in user_content
    assert "Currency: not stated." not in user_content
    assert "Unit: not stated." not in user_content


def test_unknown_unit_scale_policy_prevents_silent_rescaling():
    messages = build_prompt_messages(
        ["Statement of financial position\nRM'000\nTotal assets 120,000"],
        "What are the total assets?",
        financial_metadata={"currency": None, "unit_scale": None},
    )

    user_content = messages[-1]["content"]

    assert "Do not infer, derive, normalize, or guess currency or unit scale" in user_content
    assert "Do not multiply, divide, convert, or rescale numeric values unless resolved_unit_scale is available" in user_content
    assert "report document numbers as retrieved when unit scale is unavailable" in user_content


def test_prompt_uses_sequential_headings_instead_of_disconnected_ordered_lists():
    general_messages = build_prompt_messages([], "Explain how to assess a company")
    document_messages = build_prompt_messages(
        ["Revenue 120\nTotal assets 500"],
        "Explain the financial position in several sections",
    )

    assert "### 1. Section Title" in general_messages[0]["content"]
    assert "Do not create separated top-level ordered-list entries" in general_messages[0]["content"]
    assert "### 2. Section Title" in document_messages[0]["content"]


def test_prompt_requires_user_facing_cross_company_limitations_to_be_obeyed():
    messages = build_prompt_messages(
        [
            "The uploaded reports do not provide fully comparable currency or reporting-unit metadata. "
            "Absolute changes are shown by company and are not ranked across companies."
        ],
        "Which company changed the most?",
    )

    system_content = messages[0]["content"]

    assert "cross-company absolute ranking" in system_content
    assert "overall company winner" in system_content


def test_document_evidence_status_prompt_constrains_natural_not_found_wording():
    status = DocumentEvidenceStatus(
        status=DocumentEvidenceStatusType.REQUESTED_METRIC_NOT_FOUND,
        requested_metric="EBITDA",
        requested_year="2024",
        indexed_document_count=2,
        searched_document_ids=("doc-1", "doc-2"),
        searched_scope="all_indexed_documents",
        explicit_document_scope=False,
    )

    messages = build_prompt_messages(
        [],
        "What was EBITDA in 2024?",
        document_evidence_status=status,
    )

    user_content = messages[-1]["content"]

    assert "did not find a reported EBITDA for 2024" in user_content
    assert "Do not invent a value, calculate a value, or substitute" in user_content
    assert "Do not ask the user to upload a document" in user_content
    assert "searched_document_ids" not in user_content
    assert "requested_metric_not_found" not in user_content


def test_document_evidence_status_prompt_requests_metric_clarification_for_entity_year():
    status = DocumentEvidenceStatus(
        status=DocumentEvidenceStatusType.METRIC_CLARIFICATION_NEEDED,
        requested_year="2024",
        indexed_document_count=1,
        searched_document_ids=("doc-1",),
        searched_scope="matching_indexed_document",
        explicit_document_scope=False,
        entity_reference="BEZLIFE",
    )

    messages = build_prompt_messages(
        [],
        "What was BEZLIFE in 2024?",
        document_evidence_status=status,
    )

    user_content = messages[-1]["content"]

    assert (
        'Respond with exactly this one sentence: "Please specify which financial metric '
        'you want for 2024 in the matching indexed document."'
        in user_content
    )
    assert "Do not ask them to upload another document" in user_content
    assert "metric_clarification_needed" not in user_content
