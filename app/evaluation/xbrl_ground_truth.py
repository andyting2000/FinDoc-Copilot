from __future__ import annotations

import json
import re
from decimal import Decimal
from pathlib import Path
from typing import Callable, Literal

from pydantic import BaseModel, Field, field_serializer

from app.services.xbrl_parser import XbrlDocument, XbrlFact, parse_decimal_text, parse_xbrl_file


DatasetFolderStatus = Literal["valid", "invalid"]
MetricStatus = Literal[
    "matched",
    "mismatch",
    "missing_in_pdf",
    "missing_in_xbrl",
    "ambiguous",
    "skipped",
]


DEFAULT_TOLERANCE = Decimal("0.01")

METRIC_CONCEPT_MAP: dict[str, tuple[str, ...]] = {
    "revenue": (
        "Revenue",
        "Revenues",
        "RevenueFromContractsWithCustomers",
        "Sales",
        "Turnover",
    ),
    "gross_profit": ("GrossProfit", "GrossProfitLoss", "GrossProfitOrLoss"),
    "profit_before_tax": (
        "ProfitBeforeTax",
        "ProfitBeforeTaxation",
        "ProfitLossBeforeTax",
    ),
    "profit_after_tax": (
        "ProfitAfterTax",
        "ProfitAfterTaxation",
        "ProfitLoss",
        "ProfitLossForThePeriod",
        "ProfitLossFromContinuingOperations",
        "ProfitLossAttributableToOwnersOfParent",
        "ProfitForTheFinancialYear",
        "ProfitForTheYear",
    ),
    "net_profit": (
        "NetProfit",
        "NetProfitLoss",
        "ProfitLoss",
        "ProfitForTheFinancialYear",
        "ProfitForTheYear",
    ),
    "total_assets": ("TotalAssets", "Assets"),
    "total_liabilities": ("TotalLiabilities", "Liabilities"),
    "total_equity": ("TotalEquity", "Equity"),
    "cash_and_bank_balances": (
        "CashAndBankBalances",
        "CashAtBankAndInHand",
        "CashAndCashEquivalents",
        "Cash",
        "CashEquivalents",
        "CashAndShortTermDeposits",
    ),
    "trade_receivables": (
        "TradeReceivables",
        "TradeAndOtherReceivables",
        "TradeAndOtherCurrentReceivables",
        "CurrentTradeReceivables",
        "NoncurrentTradeReceivables",
        "OtherCurrentTradeReceivables",
        "CurrentTradeReceivablesDueFromContractCustomers",
        "TradeDebtors",
    ),
    "trade_payables": (
        "TradePayables",
        "TradeAndOtherPayables",
        "TradeAndOtherCurrentPayables",
        "TradeAndOtherCurrentPayablesToTradeSuppliers",
        "NoncurrentPayablesToTradeSuppliers",
        "OtherNoncurrentTradePayables",
        "TradeCreditors",
    ),
    "other_payables": (
        "OtherPayables",
        "OtherPayable",
        "SundryPayables",
        "OtherCurrentPayables",
        "OtherCurrentNontradePayables",
        "CurrentNontradePayables",
        "OtherNoncurrentPayables",
        "OtherNoncurrentNontradePayables",
        "NoncurrentPayables",
    ),
    "borrowings": (
        "Borrowings",
        "LoansAndBorrowings",
        "BankBorrowings",
        "ShorttermBorrowings",
        "NoncurrentBorrowings",
        "CurrentSecuredBankLoansReceivedAndCurrentPortionOfNoncurrentSecuredBankLoansReceived",
        "NoncurrentPortionOfNoncurrentSecuredBankLoansReceived",
        "OtherCurrentPortionOfMiscellaneousBorrowings",
    ),
    "amount_due_to_director": (
        "AmountDueToDirector",
        "AmountDueToDirectors",
        "AmountOwingToDirector",
        "AmountOwingToDirectors",
        "AmountsPayableRelatedPartyTransactions",
        "OtherCurrentPayablesDueToRelatedParties",
        "OtherCurrentPayablesDueToOtherRelatedParties",
        "OtherNoncurrentPayablesDueToRelatedParties",
    ),
    "amount_due_from_director": (
        "AmountDueFromDirector",
        "AmountDueFromDirectors",
        "AmountOwingByDirector",
        "AmountOwingByDirectors",
        "AmountsReceivableRelatedPartyTransactions",
        "OtherCurrentReceivablesDueFromRelatedParties",
        "OtherCurrentReceivablesDueFromOtherRelatedParties",
        "OtherNoncurrentReceivablesDueFromRelatedParties",
    ),
    "share_capital": (
        "ShareCapital",
        "IssuedCapital",
        "OrdinaryShareCapital",
        "CapitalFromOrdinaryShares",
    ),
    "retained_earnings": (
        "RetainedEarnings",
        "AccumulatedProfits",
        "AccumulatedLosses",
    ),
    "accruals": (
        "Accruals",
        "AccruedExpenses",
        "AccrualsAndDeferredIncome",
        "CurrentNontradeAccruals",
        "NoncurrentNontradeAccruals",
    ),
    "tax_payable": (
        "TaxPayable",
        "IncomeTaxPayable",
        "CurrentTaxLiabilities",
        "CurrentTaxLiabilitiesCurrent",
    ),
    "inventories": ("Inventories", "Inventory", "InventoriesTotal"),
    "cost_of_sales": ("CostOfSales", "OtherCostOfSales", "CostOfRevenue", "CostOfGoodsSold"),
}

BALANCE_SHEET_METRICS = {
    "total_assets",
    "total_liabilities",
    "total_equity",
    "cash_and_bank_balances",
    "trade_receivables",
    "trade_payables",
    "other_payables",
    "borrowings",
    "amount_due_to_director",
    "amount_due_from_director",
    "share_capital",
    "retained_earnings",
    "accruals",
    "tax_payable",
    "inventories",
}

PROFIT_LOSS_METRICS = {
    "revenue",
    "gross_profit",
    "profit_before_tax",
    "profit_after_tax",
    "net_profit",
    "cost_of_sales",
}

STATEMENT_LEVEL_METRICS = BALANCE_SHEET_METRICS | PROFIT_LOSS_METRICS

IGNORED_DIMENSION_AXES = {
    "ConsolidatedAndSeparateFinancialStatementsAxis",
}

PREFERRED_CONCEPT_ORDER: dict[str, tuple[str, ...]] = {
    "profit_after_tax": (
        "ProfitLoss",
        "ProfitLossForThePeriod",
        "ProfitLossFromContinuingOperations",
        "ProfitLossAttributableToOwnersOfParent",
    ),
    "net_profit": (
        "ProfitLoss",
        "ProfitForTheFinancialYear",
        "ProfitForTheYear",
        "NetProfit",
        "NetProfitLoss",
    ),
    "cash_and_bank_balances": (
        "CashAndBankBalances",
        "CashAtBankAndInHand",
        "CashAndCashEquivalents",
        "Cash",
        "CashEquivalents",
    ),
    "share_capital": (
        "ShareCapital",
        "IssuedCapital",
        "OrdinaryShareCapital",
        "CapitalFromOrdinaryShares",
    ),
    "retained_earnings": (
        "RetainedEarnings",
        "AccumulatedProfits",
        "AccumulatedLosses",
    ),
    "cost_of_sales": (
        "CostOfSales",
        "OtherCostOfSales",
        "CostOfRevenue",
        "CostOfGoodsSold",
    ),
}

BROAD_PARENT_CONCEPTS: dict[str, tuple[str, ...]] = {
    "cash_and_bank_balances": ("CashEquivalents",),
    "other_payables": ("NoncurrentPayables", "OtherCurrentPayables", "OtherNoncurrentPayables"),
    "amount_due_to_director": ("AmountsPayableRelatedPartyTransactions",),
    "amount_due_from_director": ("AmountsReceivableRelatedPartyTransactions",),
}

PDF_METRIC_ALIASES: dict[str, tuple[str, ...]] = {
    "revenue": ("revenue", "sales", "turnover"),
    "gross_profit": ("gross profit",),
    "profit_before_tax": ("profit before tax", "profit before taxation"),
    "profit_after_tax": ("profit after tax", "profit after taxation", "net income"),
    "net_profit": ("net profit", "net income", "profit for the year"),
    "total_assets": ("total assets",),
    "total_liabilities": ("total liabilities",),
    "total_equity": ("total equity", "equity"),
    "cash_and_bank_balances": ("cash and bank balances", "cash and cash equivalents"),
    "trade_receivables": ("trade receivables", "trade debtors"),
    "trade_payables": ("trade payables", "trade creditors"),
    "other_payables": ("other payables", "other payable", "sundry payables"),
    "borrowings": ("borrowings", "loans and borrowings"),
    "amount_due_to_director": ("amount due to director", "amount due to directors"),
    "amount_due_from_director": ("amount due from director", "amount due from directors"),
    "share_capital": ("share capital",),
    "retained_earnings": ("retained earnings", "accumulated profits"),
    "accruals": ("accruals", "accrued expenses"),
    "tax_payable": ("tax payable", "income tax payable"),
    "inventories": ("inventories", "inventory"),
    "cost_of_sales": ("cost of sales", "cost of revenue", "cost of goods sold"),
}


class DatasetFolder(BaseModel):
    company_folder: str
    folder_path: str
    status: DatasetFolderStatus
    pdf_path: str | None = None
    xbrl_path: str | None = None
    message: str | None = None


class PdfMetricRecord(BaseModel):
    metric_name: str
    value: Decimal
    comparative_value: Decimal | None = None
    current_year: str | None = None
    comparative_year: str | None = None
    source_text: str | None = None
    source_page: int | None = None
    source_chunk: int | None = None
    source_table_index: int | None = None
    section_heading: str | None = None
    row_label: str | None = None
    source_type: str | None = None

    @field_serializer("value", "comparative_value")
    def serialize_decimal(self, value: Decimal | None) -> str | None:
        return format(value, "f") if value is not None else None


class XbrlCandidateDiagnostic(BaseModel):
    concept_name: str
    local_name: str
    context_ref: str | None = None
    unit_ref: str | None = None
    period_start: str | None = None
    period_end: str | None = None
    instant_date: str | None = None
    dimensions: dict[str, str] = Field(default_factory=dict)
    value: Decimal | None = None
    score: int | None = None

    @field_serializer("value")
    def serialize_decimal(self, value: Decimal | None) -> str | None:
        return format(value, "f") if value is not None else None


class MetricEvaluationResult(BaseModel):
    company_folder: str
    metric_name: str
    extracted_value: Decimal | None = None
    extracted_comparative_value: Decimal | None = None
    xbrl_value: Decimal | None = None
    xbrl_comparative_value: Decimal | None = None
    status: MetricStatus
    absolute_difference: Decimal | None = None
    relative_difference: Decimal | None = None
    pdf_source_page: int | None = None
    pdf_source_chunk: int | None = None
    pdf_table_index: int | None = None
    pdf_section_heading: str | None = None
    pdf_row_label: str | None = None
    pdf_source_type: str | None = None
    pdf_source_text: str | None = None
    xbrl_concept_name: str | None = None
    xbrl_local_name: str | None = None
    xbrl_context_ref: str | None = None
    xbrl_unit_ref: str | None = None
    xbrl_period_start: str | None = None
    xbrl_period_end: str | None = None
    xbrl_instant_date: str | None = None
    xbrl_candidate_count: int = 0
    xbrl_candidates: list[XbrlCandidateDiagnostic] = Field(default_factory=list)
    ambiguity_reasons: list[str] = Field(default_factory=list)
    mismatch_reason: str | None = None
    notes: list[str] = Field(default_factory=list)

    @field_serializer(
        "extracted_value",
        "extracted_comparative_value",
        "xbrl_value",
        "xbrl_comparative_value",
        "absolute_difference",
        "relative_difference",
    )
    def serialize_decimal(self, value: Decimal | None) -> str | None:
        return format(value, "f") if value is not None else None


class CompanyEvaluationReport(BaseModel):
    company_folder: str
    status: str
    phases: list[str] = Field(default_factory=list)
    pdf_file: str | None = None
    xbrl_file: str | None = None
    fact_count: int = 0
    numeric_fact_count: int = 0
    metric_results: list[MetricEvaluationResult] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class AggregateEvaluationReport(BaseModel):
    dataset_dir: str
    company_count: int
    valid_company_count: int
    invalid_company_count: int
    metric_status_counts: dict[str, int] = Field(default_factory=dict)
    company_status_counts: dict[str, int] = Field(default_factory=dict)
    companies: list[dict[str, object]] = Field(default_factory=list)


class FewShotCandidate(BaseModel):
    company_folder: str
    metric_name: str
    pdf_source_text: str | None = None
    pdf_row_label: str | None = None
    pdf_section_heading: str | None = None
    pdf_page: int | None = None
    pdf_table_index: int | None = None
    extracted_value: Decimal | None = None
    extracted_comparative_value: Decimal | None = None
    matched_xbrl_concept_name: str | None = None
    matched_xbrl_local_name: str | None = None
    matched_xbrl_value: Decimal | None = None
    matched_xbrl_context_ref: str | None = None
    matched_xbrl_period: str | None = None
    match_status: MetricStatus
    notes: list[str] = Field(default_factory=list)

    @field_serializer(
        "extracted_value",
        "extracted_comparative_value",
        "matched_xbrl_value",
    )
    def serialize_decimal(self, value: Decimal | None) -> str | None:
        return format(value, "f") if value is not None else None


ExtractionLoader = Callable[[DatasetFolder], dict | None]
PDF_EXTRACTION_SNAPSHOT = "pdf_extraction.json"


def scan_dataset(dataset_dir: str | Path, company_folder: str | None = None) -> list[DatasetFolder]:
    root = Path(dataset_dir)
    if company_folder:
        folders = [root / company_folder]
    else:
        folders = sorted(path for path in root.iterdir() if path.is_dir()) if root.exists() else []

    results: list[DatasetFolder] = []
    for folder in folders:
        if not folder.exists() or not folder.is_dir():
            results.append(
                DatasetFolder(
                    company_folder=folder.name,
                    folder_path=str(folder),
                    status="invalid",
                    message="Folder does not exist.",
                )
            )
            continue
        pdf_candidates = sorted(
            path for path in folder.rglob("*") if path.is_file() and path.suffix.lower() == ".pdf"
        )
        xbrl_candidates = sorted(
            path for path in folder.rglob("*") if path.is_file() and _is_xbrl_candidate(path)
        )
        issues = []
        if len(pdf_candidates) != 1:
            issues.append(f"Expected exactly one PDF, found {len(pdf_candidates)}.")
        if len(xbrl_candidates) != 1:
            issues.append(f"Expected exactly one XBRL/XML file, found {len(xbrl_candidates)}.")
        results.append(
            DatasetFolder(
                company_folder=folder.name,
                folder_path=str(folder),
                status="invalid" if issues else "valid",
                pdf_path=str(pdf_candidates[0]) if len(pdf_candidates) == 1 else None,
                xbrl_path=str(xbrl_candidates[0]) if len(xbrl_candidates) == 1 else None,
                message=" ".join(issues) if issues else None,
            )
        )
    return results


def evaluate_dataset(
    dataset_dir: str | Path,
    *,
    company_folder: str | None = None,
    extraction_loader: ExtractionLoader | None = None,
    tolerance: Decimal = DEFAULT_TOLERANCE,
) -> tuple[list[CompanyEvaluationReport], dict[str, XbrlDocument]]:
    folders = scan_dataset(dataset_dir, company_folder=company_folder)
    reports: list[CompanyEvaluationReport] = []
    xbrl_documents: dict[str, XbrlDocument] = {}
    for folder in folders:
        report, xbrl_document = evaluate_company_folder(
            folder,
            extraction_data=extraction_loader(folder) if extraction_loader and folder.status == "valid" else None,
            tolerance=tolerance,
        )
        reports.append(report)
        if xbrl_document is not None:
            xbrl_documents[folder.company_folder] = xbrl_document
    return reports, xbrl_documents


def evaluate_company_folder(
    folder: DatasetFolder,
    *,
    extraction_data: dict | None,
    tolerance: Decimal = DEFAULT_TOLERANCE,
) -> tuple[CompanyEvaluationReport, XbrlDocument | None]:
    if folder.status != "valid" or not folder.xbrl_path:
        return (
            CompanyEvaluationReport(
                company_folder=folder.company_folder,
                status="invalid_dataset_folder",
                pdf_file=Path(folder.pdf_path).name if folder.pdf_path else None,
                xbrl_file=Path(folder.xbrl_path).name if folder.xbrl_path else None,
                notes=[folder.message or "Invalid dataset folder."],
            ),
            None,
        )

    try:
        xbrl_document = parse_xbrl_file(folder.xbrl_path)
    except Exception as exc:
        return (
            CompanyEvaluationReport(
                company_folder=folder.company_folder,
                status="xbrl_parse_failed",
                pdf_file=Path(folder.pdf_path).name if folder.pdf_path else None,
                xbrl_file=Path(folder.xbrl_path).name,
                notes=[f"XBRL parse failed: {exc}"],
            ),
            None,
        )

    pdf_metrics = pdf_metrics_from_extraction_data(extraction_data)
    phases = ["xbrl_parsed"]
    if not pdf_metrics:
        phases.append("pdf_extraction_missing")
    else:
        phases.append("pdf_extraction_loaded")

    metric_results = [
        evaluate_metric(folder.company_folder, metric_name, pdf_metrics, xbrl_document.facts, tolerance)
        for metric_name in METRIC_CONCEPT_MAP
    ]
    status = "compared" if pdf_metrics else "pdf_extraction_missing"
    return (
        CompanyEvaluationReport(
            company_folder=folder.company_folder,
            status=status,
            phases=phases,
            pdf_file=Path(folder.pdf_path).name if folder.pdf_path else None,
            xbrl_file=Path(folder.xbrl_path).name,
            fact_count=len(xbrl_document.facts),
            numeric_fact_count=sum(1 for fact in xbrl_document.facts if fact.numeric_value is not None),
            metric_results=metric_results,
            notes=[] if pdf_metrics else ["PDF extraction output was not available."],
        ),
        xbrl_document,
    )


def pdf_metrics_from_extraction_data(extraction_data: dict | None) -> list[PdfMetricRecord]:
    if not extraction_data:
        return []
    data = extraction_data.get("data", extraction_data)
    top_level_metrics = extraction_data.get("metrics") if isinstance(extraction_data, dict) else None
    if not isinstance(data, dict) and not isinstance(top_level_metrics, list):
        return []
    raw_metrics = []
    if isinstance(data, dict):
        raw_metrics = data.get("metrics") or []
    if not raw_metrics and isinstance(top_level_metrics, list):
        raw_metrics = top_level_metrics
    records: list[PdfMetricRecord] = []
    for raw_metric in raw_metrics:
        if not isinstance(raw_metric, dict):
            continue
        raw_value = raw_metric.get("value", raw_metric.get("extracted_value"))
        value = raw_value if isinstance(raw_value, Decimal) else parse_decimal_text(str(raw_value))
        if value is None:
            continue
        raw_comparative = raw_metric.get(
            "comparative_value",
            raw_metric.get("extracted_comparative_value"),
        )
        comparative_value = (
            raw_comparative
            if isinstance(raw_comparative, Decimal)
            else parse_decimal_text(str(raw_comparative)) if raw_comparative is not None else None
        )
        try:
            records.append(
                PdfMetricRecord(
                    metric_name=str(raw_metric.get("name") or raw_metric.get("metric_name") or ""),
                    value=value,
                    comparative_value=comparative_value,
                    current_year=_clean_optional(raw_metric.get("current_year")),
                    comparative_year=_clean_optional(raw_metric.get("comparative_year")),
                    source_text=_clean_optional(raw_metric.get("source_text")),
                    source_page=raw_metric.get("source_page"),
                    source_chunk=raw_metric.get("source_chunk"),
                    source_table_index=raw_metric.get("source_table_index", raw_metric.get("table_index")),
                    section_heading=_clean_optional(raw_metric.get("section_heading")),
                    row_label=_clean_optional(raw_metric.get("row_label")),
                    source_type=_clean_optional(raw_metric.get("source_type")),
                )
            )
        except ValueError:
            continue
    return records


def load_local_pdf_extraction_snapshot(
    output_dir: str | Path,
    folder: DatasetFolder,
) -> dict | None:
    path = Path(output_dir) / folder.company_folder / PDF_EXTRACTION_SNAPSHOT
    if not path.exists():
        return None
    try:
        snapshot = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(snapshot, dict):
        return None
    if snapshot.get("status") not in {"succeeded", "partial"}:
        return None
    if not snapshot.get("data") and not snapshot.get("metrics"):
        return None
    return snapshot


def evaluate_metric(
    company_folder: str,
    metric_name: str,
    pdf_metrics: list[PdfMetricRecord],
    xbrl_facts: list[XbrlFact],
    tolerance: Decimal = DEFAULT_TOLERANCE,
) -> MetricEvaluationResult:
    pdf_candidates = find_pdf_metric_candidates(metric_name, pdf_metrics)
    xbrl_candidates = find_xbrl_fact_candidates(metric_name, xbrl_facts)
    result = MetricEvaluationResult(
        company_folder=company_folder,
        metric_name=metric_name,
        status="skipped",
    )
    if not pdf_candidates:
        selected = select_xbrl_fact(xbrl_candidates, metric_name=metric_name)
        if selected.status == "ambiguous":
            return result.model_copy(
                update={
                    "status": "missing_in_pdf",
                    "xbrl_candidate_count": selected.candidate_count,
                    "xbrl_candidates": selected.candidates,
                    "ambiguity_reasons": selected.ambiguity_reasons,
                    "notes": ["PDF metric missing; XBRL candidates are ambiguous."]
                    + selected.notes,
                }
            )
        return _result_with_xbrl_fact(
            result,
            selected.fact,
            status="missing_in_pdf" if selected.fact else "skipped",
            notes=["PDF metric missing."] + selected.notes
            if selected.fact
            else ["Metric missing in both PDF extraction and XBRL."] + selected.notes,
            selected=selected,
        )
    if len(pdf_candidates) > 1:
        return result.model_copy(
            update={
                "status": "ambiguous",
                "xbrl_candidate_count": len(xbrl_candidates),
                "xbrl_candidates": _candidate_diagnostics(xbrl_candidates, metric_name),
                "ambiguity_reasons": ["multiple_pdf_candidates"],
                "notes": [f"Multiple PDF extraction candidates found: {len(pdf_candidates)}."]
                + [_pdf_candidate_summary(candidate) for candidate in pdf_candidates[:5]],
            }
        )

    pdf_metric = pdf_candidates[0]
    result = _result_with_pdf_metric(result, pdf_metric)
    selected_current = select_xbrl_fact(
        xbrl_candidates,
        metric_name=metric_name,
        target_year=pdf_metric.current_year,
    )
    if selected_current.status == "ambiguous":
        return result.model_copy(
            update={
                "status": "ambiguous",
                "xbrl_candidate_count": selected_current.candidate_count,
                "xbrl_candidates": selected_current.candidates,
                "ambiguity_reasons": selected_current.ambiguity_reasons,
                "notes": selected_current.notes,
            }
        )
    if selected_current.fact is None:
        return result.model_copy(
            update={
                "status": "missing_in_xbrl",
                "xbrl_candidate_count": selected_current.candidate_count,
                "xbrl_candidates": selected_current.candidates,
                "notes": selected_current.notes or ["No matching XBRL fact found."],
            }
        )

    result = _result_with_xbrl_fact(
        result,
        selected_current.fact,
        status="matched",
        notes=[],
        selected=selected_current,
    )
    absolute_difference = abs(pdf_metric.value - selected_current.fact.numeric_value)
    relative_difference = _relative_difference(absolute_difference, selected_current.fact.numeric_value)
    status: MetricStatus = "matched" if absolute_difference <= tolerance else "mismatch"
    notes = list(selected_current.notes)
    mismatch_reason = (
        _mismatch_reason(metric_name, pdf_metric, selected_current.fact, absolute_difference)
        if status == "mismatch"
        else None
    )

    selected_comparative = select_comparative_xbrl_fact(
        xbrl_candidates,
        selected_current.fact,
        metric_name=metric_name,
        target_year=pdf_metric.comparative_year,
    )
    xbrl_comparative_value = selected_comparative.fact.numeric_value if selected_comparative.fact else None
    if selected_comparative.status == "ambiguous":
        status = "ambiguous"
        notes.extend(selected_comparative.notes)
        notes.append("Comparative XBRL candidate could not be selected safely.")
    elif pdf_metric.comparative_value is not None:
        if selected_comparative.fact is None:
            status = "missing_in_xbrl"
            notes.append("PDF comparative value exists, but no matching XBRL comparative fact was found.")
        else:
            comparative_difference = abs(pdf_metric.comparative_value - selected_comparative.fact.numeric_value)
            if comparative_difference > tolerance:
                status = "mismatch"
                mismatch_reason = mismatch_reason or _mismatch_reason(
                    metric_name,
                    pdf_metric,
                    selected_comparative.fact,
                    comparative_difference,
                    comparative=True,
                )
                notes.append("Comparative value differs from XBRL.")
    if mismatch_reason:
        notes.append(f"Mismatch reason: {mismatch_reason}.")

    return result.model_copy(
        update={
            "status": status,
            "xbrl_comparative_value": xbrl_comparative_value,
            "absolute_difference": absolute_difference,
            "relative_difference": relative_difference,
            "ambiguity_reasons": selected_comparative.ambiguity_reasons
            if selected_comparative.status == "ambiguous"
            else result.ambiguity_reasons,
            "mismatch_reason": mismatch_reason if status == "mismatch" else None,
            "notes": notes,
        }
    )


class _SelectedFact(BaseModel):
    fact: XbrlFact | None = None
    status: Literal["selected", "missing", "ambiguous"] = "missing"
    candidate_count: int = 0
    candidates: list[XbrlCandidateDiagnostic] = Field(default_factory=list)
    ambiguity_reasons: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


def find_pdf_metric_candidates(metric_name: str, metrics: list[PdfMetricRecord]) -> list[PdfMetricRecord]:
    aliases = {_normalize_name(alias) for alias in PDF_METRIC_ALIASES.get(metric_name, (metric_name,))}
    return [metric for metric in metrics if _normalize_name(metric.metric_name) in aliases]


def find_xbrl_fact_candidates(metric_name: str, facts: list[XbrlFact]) -> list[XbrlFact]:
    candidates = [fact for fact in facts if fact.numeric_value is not None]
    exact_names = {name.casefold() for name in METRIC_CONCEPT_MAP.get(metric_name, (metric_name,))}
    exact = [
        fact
        for fact in candidates
        if fact.local_name.casefold() in exact_names
        or fact.concept_name.casefold() in exact_names
        or fact.raw_tag.casefold() in exact_names
    ]
    if exact:
        return _filter_xbrl_candidates_for_metric(metric_name, _dedupe_facts(exact))

    normalized_names = {_normalize_name(name) for name in METRIC_CONCEPT_MAP.get(metric_name, (metric_name,))}
    normalized_names.add(_normalize_name(metric_name))
    normalized = [
        fact
        for fact in candidates
        if _normalize_name(fact.local_name) in normalized_names
        or _normalize_name(fact.concept_name) in normalized_names
        or _normalize_name(fact.raw_tag) in normalized_names
    ]
    return _filter_xbrl_candidates_for_metric(metric_name, _dedupe_facts(normalized))


def select_xbrl_fact(
    candidates: list[XbrlFact],
    *,
    metric_name: str | None = None,
    target_year: str | None = None,
    preferred_local_name: str | None = None,
    preferred_unit_ref: str | None = None,
    preferred_dimension_signature: tuple[tuple[str, str], ...] | None = None,
) -> _SelectedFact:
    if not candidates:
        return _SelectedFact(notes=["No XBRL candidates found."])
    notes: list[str] = []
    filtered = _dedupe_facts(candidates)
    if target_year:
        year = _year_from_text(target_year)
        filtered = [fact for fact in filtered if _fact_year(fact) == year]
        if not filtered:
            return _SelectedFact(
                candidate_count=len(candidates),
                candidates=_candidate_diagnostics(candidates, metric_name),
                notes=[f"No XBRL candidate found for year {target_year}."],
            )

    expected_period_type = _expected_period_type(metric_name)
    period_filtered = [fact for fact in filtered if _period_type(fact) == expected_period_type]
    if period_filtered:
        filtered = period_filtered
    elif expected_period_type:
        notes.append(f"No {expected_period_type} XBRL context was available for this metric.")

    if preferred_local_name:
        same_concept = [
            fact for fact in filtered if fact.local_name.casefold() == preferred_local_name.casefold()
        ]
        if same_concept:
            filtered = same_concept
    if preferred_unit_ref:
        same_unit = [fact for fact in filtered if fact.unit_ref == preferred_unit_ref]
        if same_unit:
            filtered = same_unit
    if preferred_dimension_signature is not None:
        same_dimensions = [
            fact
            for fact in filtered
            if _significant_dimension_signature(fact) == preferred_dimension_signature
        ]
        if same_dimensions:
            filtered = same_dimensions

    if not target_year and (period_key := _latest_period_key(filtered)) is not None:
        filtered = [fact for fact in filtered if _period_key(fact) == period_key]

    filtered = _filter_by_dimensions(metric_name, filtered)
    filtered = _dedupe_facts(filtered)
    if len(filtered) > 1:
        scored = _score_candidates(metric_name, filtered)
        top_score = max(score for _fact, score in scored)
        top = [fact for fact, score in scored if score == top_score]
        if len(top) == 1 and _has_clear_score_margin(scored, top_score):
            return _SelectedFact(
                fact=top[0],
                status="selected",
                candidate_count=len(filtered),
                candidates=_candidate_diagnostics(filtered, metric_name),
                notes=notes,
            )
        reasons = _ambiguity_reasons(filtered)
        return _SelectedFact(
            status="ambiguous",
            candidate_count=len(filtered),
            candidates=_candidate_diagnostics(filtered, metric_name),
            ambiguity_reasons=reasons,
            notes=[
                f"Multiple plausible XBRL facts found after context and dimension filtering: {len(filtered)}.",
                f"Ambiguity reasons: {', '.join(reasons) if reasons else 'unclassified'}.",
                "Could not choose safely because candidate scores remained tied or too close.",
            ]
            + notes,
        )
    return _SelectedFact(
        fact=filtered[0],
        status="selected",
        candidate_count=len(filtered),
        candidates=_candidate_diagnostics(filtered, metric_name),
        notes=notes,
    )


def select_comparative_xbrl_fact(
    candidates: list[XbrlFact],
    current_fact: XbrlFact,
    *,
    metric_name: str | None = None,
    target_year: str | None = None,
) -> _SelectedFact:
    if not candidates:
        return _SelectedFact(notes=["No XBRL comparative candidates found."])
    if target_year:
        return select_xbrl_fact(
            candidates,
            metric_name=metric_name,
            target_year=target_year,
            preferred_local_name=current_fact.local_name,
            preferred_unit_ref=current_fact.unit_ref,
            preferred_dimension_signature=_significant_dimension_signature(current_fact),
        )

    current_key = _period_key(current_fact)
    if current_key is None:
        return _SelectedFact(notes=["Current XBRL fact has no period key for comparative selection."])
    earlier = [
        fact
        for fact in candidates
        if _period_key(fact) is not None and _period_key(fact) != current_key and _period_key(fact) < current_key
    ]
    if not earlier:
        return _SelectedFact(notes=["No earlier XBRL comparative period found."])
    return select_xbrl_fact(
        earlier,
        metric_name=metric_name,
        preferred_local_name=current_fact.local_name,
        preferred_unit_ref=current_fact.unit_ref,
        preferred_dimension_signature=_significant_dimension_signature(current_fact),
    )


def aggregate_reports(
    dataset_dir: str | Path,
    reports: list[CompanyEvaluationReport],
) -> AggregateEvaluationReport:
    metric_status_counts: dict[str, int] = {}
    company_status_counts: dict[str, int] = {}
    for report in reports:
        company_status_counts[report.status] = company_status_counts.get(report.status, 0) + 1
        for metric in report.metric_results:
            metric_status_counts[metric.status] = metric_status_counts.get(metric.status, 0) + 1
    return AggregateEvaluationReport(
        dataset_dir=str(dataset_dir),
        company_count=len(reports),
        valid_company_count=sum(1 for report in reports if report.status != "invalid_dataset_folder"),
        invalid_company_count=sum(1 for report in reports if report.status == "invalid_dataset_folder"),
        metric_status_counts=dict(sorted(metric_status_counts.items())),
        company_status_counts=dict(sorted(company_status_counts.items())),
        companies=[
            {
                "company_folder": report.company_folder,
                "status": report.status,
                "fact_count": report.fact_count,
                "numeric_fact_count": report.numeric_fact_count,
                "metric_status_counts": _status_counts(report.metric_results),
            }
            for report in reports
        ],
    )


def few_shot_candidates_from_reports(
    reports: list[CompanyEvaluationReport],
    *,
    include_ambiguous: bool = False,
) -> list[FewShotCandidate]:
    candidates: list[FewShotCandidate] = []
    allowed_statuses = {"matched", "ambiguous"} if include_ambiguous else {"matched"}
    for report in reports:
        for result in report.metric_results:
            if result.status not in allowed_statuses:
                continue
            candidates.append(
                FewShotCandidate(
                    company_folder=result.company_folder,
                    metric_name=result.metric_name,
                    pdf_source_text=result.pdf_source_text,
                    pdf_row_label=result.pdf_row_label,
                    pdf_section_heading=result.pdf_section_heading,
                    pdf_page=result.pdf_source_page,
                    pdf_table_index=result.pdf_table_index,
                    extracted_value=result.extracted_value,
                    extracted_comparative_value=result.extracted_comparative_value,
                    matched_xbrl_concept_name=result.xbrl_concept_name,
                    matched_xbrl_local_name=result.xbrl_local_name,
                    matched_xbrl_value=result.xbrl_value,
                    matched_xbrl_context_ref=result.xbrl_context_ref,
                    matched_xbrl_period=(
                        result.xbrl_period_end
                        or result.xbrl_instant_date
                        or result.xbrl_period_start
                    ),
                    match_status=result.status,
                    notes=result.notes,
                )
            )
    return candidates


def write_reports(
    output_dir: str | Path,
    reports: list[CompanyEvaluationReport],
    xbrl_documents: dict[str, XbrlDocument],
    aggregate_report: AggregateEvaluationReport,
    few_shot_candidates: list[FewShotCandidate],
    *,
    write_json: bool = True,
    write_markdown: bool = True,
) -> None:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    for report in reports:
        company_dir = root / report.company_folder
        company_dir.mkdir(parents=True, exist_ok=True)
        document = xbrl_documents.get(report.company_folder)
        if write_json:
            if document is not None:
                _write_json(
                    company_dir / "xbrl_facts.json",
                    [fact.model_dump(mode="json") for fact in document.facts],
                )
            _write_json(company_dir / "evaluation.json", report.model_dump(mode="json"))
        if write_markdown:
            (company_dir / "evaluation.md").write_text(
                company_report_markdown(report),
                encoding="utf-8",
            )

    if write_json:
        _write_json(root / "aggregate_summary.json", aggregate_report.model_dump(mode="json"))
        _write_jsonl(root / "few_shot_candidates.jsonl", few_shot_candidates)
    if write_markdown:
        (root / "aggregate_summary.md").write_text(
            aggregate_report_markdown(aggregate_report),
            encoding="utf-8",
        )


def company_report_markdown(report: CompanyEvaluationReport) -> str:
    lines = [
        f"# {report.company_folder}",
        "",
        f"- Status: `{report.status}`",
        f"- PDF: `{report.pdf_file or 'missing'}`",
        f"- XBRL: `{report.xbrl_file or 'missing'}`",
        f"- Facts: {report.fact_count} total, {report.numeric_fact_count} numeric",
    ]
    if report.notes:
        lines.append(f"- Notes: {'; '.join(report.notes)}")
    lines.extend(
        [
            "",
            "| Metric | Status | PDF value | XBRL value | Difference | PDF source | XBRL concept | Notes |",
            "| --- | --- | ---: | ---: | ---: | --- | --- | --- |",
        ]
    )
    for metric in report.metric_results:
        lines.append(
            "| "
            + " | ".join(
                [
                    metric.metric_name,
                    metric.status,
                    _decimal_text(metric.extracted_value),
                    _decimal_text(metric.xbrl_value),
                    _decimal_text(metric.absolute_difference),
                    _pdf_source_summary(metric),
                    metric.xbrl_concept_name or "",
                    "; ".join(metric.notes),
                ]
            )
            + " |"
        )
    return "\n".join(lines) + "\n"


def aggregate_report_markdown(report: AggregateEvaluationReport) -> str:
    lines = [
        "# XBRL Ground Truth Evaluation",
        "",
        f"- Dataset: `{report.dataset_dir}`",
        f"- Companies: {report.company_count}",
        f"- Valid companies: {report.valid_company_count}",
        f"- Invalid companies: {report.invalid_company_count}",
        "",
        "## Metric Status Counts",
        "",
    ]
    for status, count in report.metric_status_counts.items():
        lines.append(f"- `{status}`: {count}")
    lines.extend(["", "## Companies", ""])
    for company in report.companies:
        lines.append(
            f"- `{company['company_folder']}`: {company['status']} "
            f"({company['numeric_fact_count']} numeric facts)"
        )
    return "\n".join(lines) + "\n"


def _is_xbrl_candidate(path: Path) -> bool:
    suffix = path.suffix.lower()
    if suffix in {".xml", ".xbrl"}:
        return True
    if suffix != ".html":
        return False
    try:
        sample = path.read_text(encoding="utf-8", errors="ignore")[:8192].casefold()
    except OSError:
        return False
    return any(marker in sample for marker in ("xbrli:", "xmlns:xbrli", "ix:", "nonfraction"))


def _result_with_pdf_metric(
    result: MetricEvaluationResult,
    metric: PdfMetricRecord,
) -> MetricEvaluationResult:
    return result.model_copy(
        update={
            "extracted_value": metric.value,
            "extracted_comparative_value": metric.comparative_value,
            "pdf_source_page": metric.source_page,
            "pdf_source_chunk": metric.source_chunk,
            "pdf_table_index": metric.source_table_index,
            "pdf_section_heading": metric.section_heading,
            "pdf_row_label": metric.row_label,
            "pdf_source_type": metric.source_type,
            "pdf_source_text": metric.source_text,
        }
    )


def _result_with_xbrl_fact(
    result: MetricEvaluationResult,
    fact: XbrlFact | None,
    *,
    status: MetricStatus,
    notes: list[str],
    selected: _SelectedFact | None = None,
) -> MetricEvaluationResult:
    candidate_updates = {}
    if selected is not None:
        candidate_updates = {
            "xbrl_candidate_count": selected.candidate_count,
            "xbrl_candidates": selected.candidates,
            "ambiguity_reasons": selected.ambiguity_reasons,
        }
    if fact is None:
        return result.model_copy(update={"status": status, "notes": notes, **candidate_updates})
    return result.model_copy(
        update={
            "status": status,
            "xbrl_value": fact.numeric_value,
            "xbrl_concept_name": fact.concept_name,
            "xbrl_local_name": fact.local_name,
            "xbrl_context_ref": fact.context_ref,
            "xbrl_unit_ref": fact.unit_ref,
            "xbrl_period_start": fact.period_start,
            "xbrl_period_end": fact.period_end,
            "xbrl_instant_date": fact.instant_date,
            "notes": notes,
            **candidate_updates,
        }
    )


def _latest_period_key(facts: list[XbrlFact]) -> str | None:
    keys = [_period_key(fact) for fact in facts]
    keys = [key for key in keys if key is not None]
    return max(keys) if keys else None


def _period_key(fact: XbrlFact) -> str | None:
    return fact.period_end or fact.instant_date or fact.period_start


def _period_type(fact: XbrlFact) -> Literal["instant", "duration"] | None:
    if fact.instant_date:
        return "instant"
    if fact.period_start or fact.period_end:
        return "duration"
    return None


def _expected_period_type(metric_name: str | None) -> Literal["instant", "duration"] | None:
    if metric_name in BALANCE_SHEET_METRICS:
        return "instant"
    if metric_name in PROFIT_LOSS_METRICS:
        return "duration"
    return None


def _fact_year(fact: XbrlFact) -> str | None:
    return _year_from_text(_period_key(fact))


def _year_from_text(value: str | None) -> str | None:
    if not value:
        return None
    match = re.search(r"(?:19|20)\d{2}", str(value))
    return match.group(0) if match else None


def _normalize_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).casefold())


def _dedupe_facts(facts: list[XbrlFact]) -> list[XbrlFact]:
    seen = set()
    deduped = []
    for fact in facts:
        key = (
            fact.local_name,
            fact.context_ref,
            str(fact.numeric_value),
            fact.unit_ref,
            fact.decimals,
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(fact)
    return deduped


def _filter_by_dimensions(metric_name: str | None, facts: list[XbrlFact]) -> list[XbrlFact]:
    if metric_name not in STATEMENT_LEVEL_METRICS:
        return facts
    without_significant_dimensions = [
        fact for fact in facts if not _significant_dimension_signature(fact)
    ]
    if without_significant_dimensions:
        return without_significant_dimensions
    if metric_name in {"total_equity", "share_capital", "retained_earnings", "profit_after_tax", "net_profit"}:
        without_equity_components = [
            fact for fact in facts if not _has_dimension_axis(fact, "ComponentsOfEquityAxis")
        ]
        if without_equity_components:
            return without_equity_components
    return facts


def _filter_xbrl_candidates_for_metric(
    metric_name: str,
    facts: list[XbrlFact],
) -> list[XbrlFact]:
    if metric_name not in {"total_equity", "share_capital", "retained_earnings"}:
        return facts
    preferred = [
        fact
        for fact in facts
        if not _has_dimension_axis(fact, "ComponentsOfEquityAxis")
    ]
    return preferred or facts


def _has_dimension_axis(fact: XbrlFact, axis_local_name: str) -> bool:
    return any(
        str(axis).casefold().endswith(axis_local_name.casefold())
        for axis in fact.dimensions
    )


def _significant_dimension_signature(fact: XbrlFact) -> tuple[tuple[str, str], ...]:
    return tuple(
        sorted(
            (str(axis), str(member))
            for axis, member in fact.dimensions.items()
            if _dimension_axis_local_name(axis) not in IGNORED_DIMENSION_AXES
        )
    )


def _dimension_axis_local_name(axis: str) -> str:
    return str(axis).split(":", 1)[-1]


def _score_candidates(metric_name: str | None, facts: list[XbrlFact]) -> list[tuple[XbrlFact, int]]:
    return [(fact, _concept_score(metric_name, fact)) for fact in facts]


def _concept_score(metric_name: str | None, fact: XbrlFact) -> int:
    if not metric_name:
        return 0
    local_name = fact.local_name.casefold()
    preferred = [name.casefold() for name in PREFERRED_CONCEPT_ORDER.get(metric_name, ())]
    if local_name in preferred:
        return 300 - preferred.index(local_name)
    configured = [name.casefold() for name in METRIC_CONCEPT_MAP.get(metric_name, ())]
    score = 100 if local_name in configured else 0
    if fact.local_name in BROAD_PARENT_CONCEPTS.get(metric_name, ()):
        score -= 25
    if _significant_dimension_signature(fact):
        score -= 10
    return score


def _has_clear_score_margin(scored: list[tuple[XbrlFact, int]], top_score: int) -> bool:
    lower_scores = [score for _fact, score in scored if score < top_score]
    if not lower_scores:
        return False
    return top_score > max(lower_scores)


def _candidate_diagnostics(
    facts: list[XbrlFact],
    metric_name: str | None = None,
) -> list[XbrlCandidateDiagnostic]:
    return [
        XbrlCandidateDiagnostic(
            concept_name=fact.concept_name,
            local_name=fact.local_name,
            context_ref=fact.context_ref,
            unit_ref=fact.unit_ref,
            period_start=fact.period_start,
            period_end=fact.period_end,
            instant_date=fact.instant_date,
            dimensions=dict(sorted(fact.dimensions.items())),
            value=fact.numeric_value,
            score=_concept_score(metric_name, fact),
        )
        for fact in facts
    ]


def _pdf_candidate_summary(metric: PdfMetricRecord) -> str:
    parts = [
        f"PDF candidate {metric.metric_name}",
        f"value={format(metric.value, 'f')}",
    ]
    if metric.comparative_value is not None:
        parts.append(f"comparative={format(metric.comparative_value, 'f')}")
    if metric.source_page is not None:
        parts.append(f"page={metric.source_page}")
    if metric.section_heading:
        parts.append(f"section={metric.section_heading}")
    if metric.row_label:
        parts.append(f"row={metric.row_label}")
    return "; ".join(parts) + "."


def _ambiguity_reasons(facts: list[XbrlFact]) -> list[str]:
    reasons = []
    period_keys = {_period_key(fact) for fact in facts if _period_key(fact)}
    local_names = {fact.local_name for fact in facts}
    dimension_signatures = {_significant_dimension_signature(fact) for fact in facts}
    context_refs = {fact.context_ref for fact in facts if fact.context_ref}
    if len(period_keys) > 1:
        reasons.append("multiple_periods")
    if len(dimension_signatures) > 1 or any(dimension_signatures):
        reasons.append("dimensions")
    if len(local_names) > 1:
        reasons.append("multiple_concepts")
    if len(local_names) == 1 and len(period_keys) == 1 and len(context_refs) > 1:
        reasons.append("same_concept_multiple_contexts")
    return reasons or ["same_concept_multiple_contexts"]


def _mismatch_reason(
    metric_name: str,
    pdf_metric: PdfMetricRecord,
    fact: XbrlFact,
    difference: Decimal,
    *,
    comparative: bool = False,
) -> str:
    pdf_value = pdf_metric.comparative_value if comparative else pdf_metric.value
    if pdf_value is not None and fact.numeric_value is not None:
        if (pdf_value < 0 < fact.numeric_value) or (pdf_value > 0 > fact.numeric_value):
            return "sign_difference"
        if _possible_scale_difference(abs(pdf_value), abs(fact.numeric_value)):
            return "possible_scale_difference"
    target_year = pdf_metric.comparative_year if comparative else pdf_metric.current_year
    if target_year and _fact_year(fact) != _year_from_text(target_year):
        return "period_mismatch"
    if _significant_dimension_signature(fact):
        return "dimension_mismatch"
    text = " ".join(
        part
        for part in (
            pdf_metric.row_label or "",
            pdf_metric.section_heading or "",
        )
        if part
    ).casefold()
    if any(word in text for word in ("increase", "decrease", "proceeds", "statement of cash flows")):
        return "extracted_value_suspect"
    if fact.local_name in BROAD_PARENT_CONCEPTS.get(metric_name, ()):
        return "concept_mapping_suspect"
    return "value_difference" if difference else "xbrl_candidate_selection_suspect"


def _possible_scale_difference(left: Decimal, right: Decimal) -> bool:
    if left == 0 or right == 0:
        return False
    ratio = max(left, right) / min(left, right)
    return any(abs(ratio - candidate) <= Decimal("0.01") for candidate in (Decimal("1000"), Decimal("100")))


def _relative_difference(diff: Decimal, xbrl_value: Decimal) -> Decimal | None:
    if xbrl_value == 0:
        return None
    return (diff / abs(xbrl_value)).quantize(Decimal("0.000001"))


def _status_counts(metric_results: list[MetricEvaluationResult]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for result in metric_results:
        counts[result.status] = counts.get(result.status, 0) + 1
    return dict(sorted(counts.items()))


def _write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, candidates: list[FewShotCandidate]) -> None:
    lines = [json.dumps(candidate.model_dump(mode="json"), sort_keys=True) for candidate in candidates]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _clean_optional(value) -> str | None:
    if value is None:
        return None
    cleaned = " ".join(str(value).strip().split())
    return cleaned or None


def _decimal_text(value: Decimal | None) -> str:
    return format(value, "f") if value is not None else ""


def _pdf_source_summary(metric: MetricEvaluationResult) -> str:
    parts = []
    if metric.pdf_source_page is not None:
        parts.append(f"page {metric.pdf_source_page}")
    if metric.pdf_source_chunk is not None:
        parts.append(f"chunk {metric.pdf_source_chunk}")
    if metric.pdf_table_index is not None:
        parts.append(f"table {metric.pdf_table_index}")
    return ", ".join(parts)
