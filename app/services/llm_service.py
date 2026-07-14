from dataclasses import dataclass
import re
from typing import Generator, List

from huggingface_hub import InferenceClient

from app.core.config import settings
from app.services.document_evidence_status import (
    DocumentEvidenceStatus,
    format_document_evidence_status_for_prompt,
)
from app.services.hf_errors import format_hf_error

_client = InferenceClient(provider=settings.LLM_PROVIDER, api_key=settings.hf_token)

DEFAULT_OUTPUT_TOKEN_LIMIT = 1024
FINANCIAL_ANALYSIS_OUTPUT_TOKEN_LIMIT = 512
TOKEN_ESTIMATE_CHARACTERS = 4
COMPLETED_FINISH_REASONS = {"stop", "eos_token", "end_turn"}


@dataclass(frozen=True)
class GenerationDiagnostics:
    prompt_character_count: int
    prompt_token_estimate: int
    output_token_limit: int
    stream_event_count: int
    accumulated_output_character_count: int
    generated_token_count: int
    generated_token_count_source: str
    finish_reason: str
    completion_status: str

    @classmethod
    def completed_for_test(cls, content: str) -> "GenerationDiagnostics":
        return cls._for_test(content, finish_reason="stop", completion_status="completed")

    @classmethod
    def interrupted_for_test(
        cls,
        content: str,
        *,
        finish_reason: str,
    ) -> "GenerationDiagnostics":
        return cls._for_test(
            content,
            finish_reason=finish_reason,
            completion_status="interrupted",
        )

    @classmethod
    def _for_test(
        cls,
        content: str,
        *,
        finish_reason: str,
        completion_status: str,
    ) -> "GenerationDiagnostics":
        return cls(
            prompt_character_count=0,
            prompt_token_estimate=0,
            output_token_limit=DEFAULT_OUTPUT_TOKEN_LIMIT,
            stream_event_count=1,
            accumulated_output_character_count=len(content),
            generated_token_count=_estimate_tokens(content),
            generated_token_count_source="estimate",
            finish_reason=finish_reason,
            completion_status=completion_status,
        )

FINANCIAL_STATEMENT_TERMS = (
    "amount",
    "assets",
    "balance sheet",
    "breakdown",
    "cash",
    "currency",
    "equity",
    "financial position",
    "income statement",
    "liabilities",
    "line item",
    "line items",
    "net income",
    "operating income",
    "payables",
    "profit or loss",
    "revenue",
    "rm",
    "statement",
    "total",
    "unit",
)


def build_prompt_messages(
    context_chunks: List[str],
    question: str,
    history: List[dict] = [],
    memory_context: List[str] | None = None,
    context_status: str = "strong",
    financial_metadata: dict | None = None,
    document_evidence_status: DocumentEvidenceStatus | None = None,
    bounded_financial_analysis: bool = False,
) -> List[dict]:
    context = "\n\n---\n\n".join(context_chunks)
    memory_context = memory_context or []
    memory_block = "\n".join(f"- {memory}" for memory in memory_context)

    if context_chunks or document_evidence_status is not None:
        system_message = """You are FinDoc Copilot, an expert financial document analyst.
Answer document-grounded questions using the financial document context provided.

Rules:
1. Use the document context as the evidence for document-specific facts and figures.
2. If the retrieved context is only partial, answer cautiously from what is available. Prefer wording like "Based on the available document context..." or "From the retrieved sections...".
3. Do not invent missing document facts. If the available context does not contain a requested figure, say which part is not available.
4. Always cite specific numbers and figures when available.
5. Be concise and precise - this is financial data, accuracy matters.
6. If the user refers to a previous answer ("that figure", "what you said"), use chat history.
7. Long-term memory may contain user preferences or user-provided facts. Use it only to personalize responses or resolve user preferences; never use memory as evidence for financial document figures.
8. For multi-section explanations, use sequential headings such as `### 1. Section Title` and `### 2. Section Title`, or use unnumbered headings. Do not create separated top-level ordered-list entries with nested bullets.
9. When deterministic financial analysis context includes comparison limitations, obey them exactly. Do not make a cross-company absolute ranking or assert an overall company winner when the context prohibits it. Describe supported per-company figures instead.

JSON OUTPUT RULE:
- If the user asks for data "in JSON", "as JSON", or asks to "extract" specific fields,
  respond with ONLY a valid JSON object - no explanation, no markdown fences, no extra text.
- Example: {"total_assets": 3208601.11, "share_capital": 5032604}
- For all other questions, respond in plain conversational text."""
        memory_section = (
            f"Relevant long-term memory:\n{memory_block}\n\n---\n\n"
            if memory_context
            else ""
        )
        context_guidance = (
            "The retrieved context is partially relevant. Answer cautiously from the available evidence. "
            "Do not invent financial figures, years, or comparative-period values. "
            "If the exact requested figure or period is not clearly supported, state that limitation. "
            "For broad or explanatory questions, answer from the relevant available context. "
            "Do not automatically refuse merely because the context is partial."
            if context_status == "partial"
            else "The retrieved context appears relevant. Answer directly from the document evidence."
        )
        evidence_status_guidance = (
            "Backend document evidence status is authoritative. Do not reveal internal status names, "
            "field names, flags, or document identifiers to the user. "
            f"{format_document_evidence_status_for_prompt(document_evidence_status)}\n\n"
            if document_evidence_status is not None
            else ""
        )
        formatting_guidance = _financial_statement_formatting_guidance(
            question,
            financial_metadata,
            bounded_financial_analysis=bounded_financial_analysis,
        )
        analysis_guidance = (
            "Bounded financial-analysis narrative policy:\n"
            "- Deterministic financial tables are already rendered separately. Return plain-text bullets only.\n"
            "- Never use Markdown tables, pipe characters, headings, table syntax, or citations.\n"
            "- Give at most one compact bullet per company, with at most 20 words per bullet, and one limitations bullet of at most 25 words.\n"
            "- Keep the complete narrative within 150 words.\n"
            "- Do not restate every table value or add an unsupported overall winner.\n\n"
            if bounded_financial_analysis
            else ""
        )
        user_content = (
            f"{memory_section}Document context policy: {context_guidance}\n\n"
            f"{evidence_status_guidance}"
            f"{formatting_guidance}"
            f"{analysis_guidance}"
            f"Context from the financial document:\n{context}\n\n---\n\n"
            f"Question: {question}\n\nAnswer:"
        )
    else:
        system_message = """You are FinDoc Copilot, a helpful financial AI assistant.
The user has not provided document context for this response.

Rules:
1. Answer general finance, accounting, document workflow, and product-use questions normally.
2. If the user asks about a specific uploaded document or figures from it, ask them to attach or select a PDF first.
3. Use long-term memory only when it is relevant to the user's current question.
4. Be concise and clear.
5. For multi-section explanations, use sequential headings such as `### 1. Section Title` and `### 2. Section Title`, or use unnumbered headings. Do not create separated top-level ordered-list entries with nested bullets."""
        user_content = (
            f"Relevant long-term memory:\n{memory_block}\n\n---\n\nQuestion: {question}"
            if memory_context
            else question
        )

    messages = [{"role": "system", "content": system_message}]

    # Include last 6 messages (3 Q&A pairs) for context.
    if history:
        messages.extend(history[-6:])

    messages.append({"role": "user", "content": user_content})

    return messages


def _financial_statement_formatting_guidance(
    question: str,
    financial_metadata: dict | None = None,
    *,
    bounded_financial_analysis: bool = False,
) -> str:
    if not _is_financial_statement_question(question):
        return ""

    if bounded_financial_analysis:
        return (
            "The deterministic financial tables are already in the response. "
            "Do not add a second table or repeat their cells; provide only the bounded plain-text narrative requested below.\n\n"
        )

    financial_metadata = financial_metadata or {}
    resolved_currency = _clean_metadata_value(financial_metadata.get("currency"))
    resolved_unit_scale = _clean_metadata_value(financial_metadata.get("unit_scale"))
    currency_label = resolved_currency or "unavailable"
    unit_scale_label = resolved_unit_scale or "unavailable"
    amount_column = f"Amount ({resolved_currency})" if resolved_currency else "Amount"
    explicit_metadata_question = _asks_about_currency_or_unit(question)
    composition_question = re.search(
        r"\b(made\s+up\s+of|breakdown|composition|comprises?|consists?\s+of)\b",
        question,
        re.IGNORECASE,
    ) is not None
    missing_metadata_instruction = (
        "The user explicitly asked about currency or unit metadata. If a requested metadata value is unavailable, say it is not stated in concise prose."
        if explicit_metadata_question
        else "If currency or unit scale is unavailable, omit that metadata note entirely. Do not add placeholder metadata labels for unavailable values."
    )
    composition_instruction = (
        "For this composition question, distinguish a disclosed yearly amount from a disclosed line-item breakdown. "
        "If totals are present but no further components are supported, report the totals and say that no further breakdown was found; do not say the line item itself is absent."
        if composition_question
        else "Do not claim that a line-item composition is disclosed unless the context actually provides its components."
    )

    return f"""Financial statement answer-format policy:
Structured extraction metadata is authoritative for currency and unit scale:
- resolved_currency: {currency_label}
- resolved_unit_scale: {unit_scale_label}

- Use only resolved_currency and resolved_unit_scale above for currency/unit wording. Treat them as read-only deterministic metadata.
- Do not infer, derive, normalize, or guess currency or unit scale from retrieved context. This includes MYR, RM, Ringgit Malaysia, Malaysian Ringgit, thousand, million, billion, 000, and '000 patterns.
- {missing_metadata_instruction}
- If resolved_currency is unavailable, use "Amount" as the amount column header.
- Do not multiply, divide, convert, or rescale numeric values unless resolved_unit_scale is available; report document numbers as retrieved when unit scale is unavailable.
- If resolved_currency or resolved_unit_scale is available and useful to understanding the values, mention known metadata once in a natural note near the top. Do not repeat metadata on every row.
- Prefer this compact shape for amounts or breakdowns: first sentence direct answer, one currency/unit note when relevant, then a simple markdown table with columns like | Item | {amount_column} | Note |.
- Keep table cells plain. Do not put nested bullets, multi-paragraph prose, decorative symbols, or emojis inside financial tables.
- For multi-section explanations, use sequential headings such as `### 1. Section Title` and `### 2. Section Title`, or use unnumbered headings. Do not create separated top-level ordered-list entries with nested bullets.
- Do not invent missing liabilities, debt, subtotals, currency, units, or composition details. If evidence is partial, say that briefly after the table.
- {composition_instruction}

"""


def _is_financial_statement_question(question: str) -> bool:
    lowered = question.lower()
    return any(term in lowered for term in FINANCIAL_STATEMENT_TERMS)


def _asks_about_currency_or_unit(question: str) -> bool:
    lowered = question.lower()
    asks_about_metadata = any(
        phrase in lowered
        for phrase in (
            "what currency",
            "which currency",
            "currency stated",
            "currency used",
            "is currency",
            "what unit",
            "which unit",
            "unit stated",
            "unit scale",
            "units stated",
            "are units",
        )
    )
    return asks_about_metadata or (
        ("stated" in lowered or "shown" in lowered or "used" in lowered)
        and ("currency" in lowered or "unit" in lowered)
    )


def _clean_metadata_value(value) -> str | None:
    if value is None:
        return None
    cleaned = str(value).strip()
    return cleaned or None


def stream_answer(
    context_chunks: List[str],
    question: str,
    history: List[dict] = [],
    memory_context: List[str] | None = None,
    context_status: str = "strong",
    financial_metadata: dict | None = None,
    document_evidence_status: DocumentEvidenceStatus | None = None,
    bounded_financial_analysis: bool = False,
) -> Generator[str, None, GenerationDiagnostics]:
    if settings.E2E_TEST_MODE:
        content = _deterministic_test_answer(context_chunks, question)
        yield content
        return GenerationDiagnostics.completed_for_test(content)

    messages = build_prompt_messages(
        context_chunks,
        question,
        history,
        memory_context,
        context_status=context_status,
        financial_metadata=financial_metadata,
        document_evidence_status=document_evidence_status,
        bounded_financial_analysis=bounded_financial_analysis,
    )
    prompt_character_count = sum(
        len(str(message.get("content") or "")) for message in messages
    )
    output_token_limit = (
        FINANCIAL_ANALYSIS_OUTPUT_TOKEN_LIMIT
        if bounded_financial_analysis
        else DEFAULT_OUTPUT_TOKEN_LIMIT
    )

    try:
        stream = _client.chat_completion(
            model=settings.LLM_MODEL,
            messages=messages,
            stream=True,
            max_tokens=output_token_limit,
            temperature=0.1,
            stream_options={"include_usage": True},
        )
    except Exception as exc:
        raise RuntimeError(format_hf_error(exc)) from exc

    finish_reason = None
    stream_event_count = 0
    output_character_count = 0
    provider_generated_tokens = None
    try:
        for chunk in stream:
            stream_event_count += 1
            usage_tokens = _completion_tokens_from_usage(getattr(chunk, "usage", None))
            if usage_tokens is not None:
                provider_generated_tokens = usage_tokens
            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            observed_finish_reason = _normalize_finish_reason(
                getattr(choice, "finish_reason", None)
            )
            if observed_finish_reason is not None:
                finish_reason = observed_finish_reason
            token = choice.delta.content
            if token is not None:
                output_character_count += len(token)
                yield token
    except Exception as exc:
        raise RuntimeError(format_hf_error(exc)) from exc

    normalized_finish_reason = finish_reason or "unknown"
    completion_status = (
        "completed"
        if normalized_finish_reason in COMPLETED_FINISH_REASONS
        else "interrupted"
    )
    generated_token_count = (
        provider_generated_tokens
        if provider_generated_tokens is not None
        else _estimate_tokens_from_characters(output_character_count)
    )
    return GenerationDiagnostics(
        prompt_character_count=prompt_character_count,
        prompt_token_estimate=_estimate_tokens_from_characters(prompt_character_count),
        output_token_limit=output_token_limit,
        stream_event_count=stream_event_count,
        accumulated_output_character_count=output_character_count,
        generated_token_count=generated_token_count,
        generated_token_count_source=(
            "provider_usage" if provider_generated_tokens is not None else "estimate"
        ),
        finish_reason=normalized_finish_reason,
        completion_status=completion_status,
    )


def _completion_tokens_from_usage(usage) -> int | None:
    if usage is None:
        return None
    if isinstance(usage, dict):
        value = usage.get("completion_tokens")
    else:
        value = getattr(usage, "completion_tokens", None)
    return int(value) if isinstance(value, (int, float)) and value >= 0 else None


def _normalize_finish_reason(value) -> str | None:
    if value is None:
        return None
    normalized = str(getattr(value, "value", value)).strip().casefold()
    return normalized or None


def _estimate_tokens(content: str) -> int:
    return _estimate_tokens_from_characters(len(content))


def _estimate_tokens_from_characters(character_count: int) -> int:
    if character_count <= 0:
        return 0
    return (character_count + TOKEN_ESTIMATE_CHARACTERS - 1) // TOKEN_ESTIMATE_CHARACTERS


def extract_financial_json(context_chunks: List[str], instruction: str) -> str:
    if settings.E2E_TEST_MODE:
        return '{"status": "test_mode"}'

    context = "\n\n---\n\n".join(context_chunks)

    messages = [
        {
            "role": "system",
            "content": """You are a financial data extraction engine.
Extract the requested data and return ONLY valid JSON.
No explanation, no markdown fences, no extra text.
If a value is not found, use null.""",
        },
        {
            "role": "user",
            "content": f"Context:\n{context}\n\n---\n\nExtract as JSON: {instruction}",
        },
    ]

    try:
        response = _client.chat_completion(
            model=settings.LLM_MODEL,
            messages=messages,
            stream=False,
            max_tokens=1024,
            temperature=0.0,
        )
    except Exception as exc:
        raise RuntimeError(format_hf_error(exc)) from exc

    return response.choices[0].message.content


def extract_financial_assistance_json(
    context_chunks: List[str],
    missing_fields: list[str],
    missing_metrics: list[str] | None = None,
) -> str:
    if settings.E2E_TEST_MODE:
        return "{}"

    ordered_fields = [
        field
        for field in ("company_name", "reporting_period", "document_type")
        if field in missing_fields
    ]
    ordered_metrics = [
        metric
        for metric in (
            "revenue",
            "net income",
            "total assets",
            "total liabilities",
            "cash and cash equivalents",
            "equity",
            "operating income",
            "earnings per share",
            "gross profit",
        )
        if metric in (missing_metrics or [])
    ]
    context = "\n\n---\n\n".join(context_chunks)
    messages = [
        {
            "role": "system",
            "content": """You are FinDoc Copilot's conservative financial extraction engine.
Your task is evidence-grounded structured extraction from the provided document text only.

Hard constraints:
- Closed-world rule: extract only information explicitly supported by the provided text.
- Never guess, infer from company location, fill from general knowledge, or normalize unsupported values.
- Do not invent currency, unit scale, reporting period, totals, subtotals, line items, or missing labels.
- If evidence is missing, conflicting, partial, narrative-only, cross-period, or unclear, return null or omit the candidate.
- Do not silently convert units/currencies, rescale values, add signs, calculate totals, or merge inconsistent periods.
- Prefer partial valid output over overfilled output.
- Return ONLY strict JSON. No prose, markdown fences, explanations, or chain-of-thought.

Use these private stages, but do not reveal them:
Stage A - Document metadata:
- company_name: use explicit labels such as Company, Issuer, Registrant, cover/header names, or the clearest document title entity. Leave null for generic statement titles or auditor names.
- reporting_period: use explicit statement dates/period headers such as "year ended December 31, 2025" or "quarter ended ...". Do not convert "quarter ended" into a fiscal year unless stated.
- document_type: one of annual_report, quarterly_report, income_statement, balance_sheet, cash_flow_statement. Prefer explicit titles such as Annual Report, Form 10-K, Income Statement, Balance Sheet, Statement of Financial Position, or Cash Flow Statement.
- currency and unit_scale: identify only as evidence that may support metric candidates. Prefer explicit labels such as USD, MYR, RM, Ringgit Malaysia, in thousands, in millions, RM'000, or MYR million. Do not infer from country, company name, or symbols outside the relevant table/header.

Stage B - Candidate metrics:
- Extract only requested metric names.
- Prefer audited financial statement/table rows over narrative commentary. Use narrative only when it is the only explicit source and contains the metric label and value together.
- A valid metric candidate needs: canonical name, Decimal-compatible value as a string, and an exact evidence excerpt containing both the label and value.
- Keep source_text short and copied from the document text. Do not paraphrase.
- Do not include percentages as financial amount values.

Stage C - Conservative conflict resolution:
- If multiple values conflict and no single table/header/period clearly dominates, omit that candidate.
- Prefer the most explicit, nearest, statement-aligned evidence.
- Avoid cross-period contamination; do not combine a current-year label with a prior-year value.
- Do not merge values from different chunks unless the same period, statement, and unit context are explicit.

Stage D - Final output only:
- Emit the final JSON object grouped into document_meta, metrics, warnings, issues, and provenance.

Allowed JSON shape:
{
  "document_meta": {
    "company_name": {
      "value": "string or null",
      "status": "found|missing|conflicting",
      "evidence_excerpt": "exact supporting excerpt or null",
      "source_page": null,
      "source_chunk": null,
      "issues": []
    },
    "reporting_period": {
      "value": "string or null",
      "status": "found|missing|conflicting",
      "evidence_excerpt": "exact supporting excerpt or null",
      "source_page": null,
      "source_chunk": null,
      "issues": []
    },
    "document_type": {
      "value": "annual_report|quarterly_report|income_statement|balance_sheet|cash_flow_statement|null",
      "status": "found|missing|conflicting",
      "evidence_excerpt": "exact supporting excerpt or null",
      "source_page": null,
      "source_chunk": null,
      "issues": []
    },
    "currency": {
      "value": "string or null",
      "status": "found|missing|conflicting",
      "evidence_excerpt": "exact supporting excerpt or null",
      "source_page": null,
      "source_chunk": null,
      "issues": []
    },
    "unit_scale": {
      "value": "unit|thousand|million|billion|null",
      "status": "found|missing|conflicting",
      "evidence_excerpt": "exact supporting excerpt or null",
      "source_page": null,
      "source_chunk": null,
      "issues": []
    }
  },
  "metrics": [
    {
      "name": "one requested canonical metric name",
      "value": "Decimal-compatible string exactly supported by evidence_excerpt or null",
      "status": "found|missing|conflicting",
      "currency": "string or null",
      "unit": "unit|thousand|million|billion|null",
      "evidence_excerpt": "exact excerpt containing the label and value",
      "source_page": null,
      "source_chunk": null,
      "issues": []
    }
  ],
  "warnings": ["brief warning strings when evidence is partial or ambiguous"],
  "issues": [
    {
      "code": "missing|conflict|unsupported|cross_period|ambiguous",
      "field": "field or metric name",
      "message": "short validator-friendly issue",
      "evidence_excerpt": "exact excerpt or null",
      "source_page": null,
      "source_chunk": null
    }
  ],
  "provenance": {
    "source_chunks": [],
    "notes": []
  }
}""",
        },
        {
            "role": "user",
            "content": (
                f"Requested scalar fields in this exact order: {ordered_fields}\n"
                f"Requested missing metric candidates in this exact order: {ordered_metrics}\n\n"
                "Fill document_meta first, then metrics, then conflicts/missingness in issues, then provenance.\n"
                "For each requested scalar field, include its document_meta object with status found, missing, or conflicting.\n"
                "For unresolvable requested scalar fields, use value null, status missing or conflicting, and add an issue when helpful.\n"
                "For unresolvable, ambiguous, conflicting, unsupported, narrative-only, or cross-period metrics, omit the metric candidate.\n"
                "Do not include top-level currency or unit_scale fields outside document_meta. The backend will not accept document_meta currency/unit_scale as final metadata.\n"
                "Currency/unit may appear inside a metric only when explicitly supported by that metric evidence.\n"
                "Do not add any keys outside the allowed schema.\n\n"
                f"Document context:\n{context}\n\nReturn strict JSON only:"
            ),
        },
    ]

    try:
        response = _client.chat_completion(
            model=settings.LLM_MODEL,
            messages=messages,
            stream=False,
            max_tokens=1024,
            temperature=0.0,
        )
    except Exception as exc:
        raise RuntimeError(format_hf_error(exc)) from exc

    return response.choices[0].message.content


def _deterministic_test_answer(context_chunks: List[str], question: str) -> str:
    lowered_question = question.casefold()
    joined_context = "\n".join(context_chunks)
    lowered_context = joined_context.casefold()

    if context_chunks and "total assets" in lowered_question and "total assets" in lowered_context:
        return "From the retrieved sections, total assets were $42 million."
    if "ebitda" in lowered_question:
        return "EBITDA is earnings before interest, taxes, depreciation, and amortization."
    if context_chunks:
        return "Based on the available document context, I found relevant document information."
    return "I can help with general finance questions and uploaded PDF analysis."
