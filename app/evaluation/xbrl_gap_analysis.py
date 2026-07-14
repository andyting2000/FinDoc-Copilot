from __future__ import annotations

import json
from pathlib import Path
from typing import Any


GAP_ANALYSIS_JSON = "gap_analysis.json"
GAP_ANALYSIS_MARKDOWN = "gap_analysis.md"


def analyze_xbrl_extraction_gaps(report_dir: str | Path) -> dict[str, Any]:
    root = Path(report_dir)
    aggregate = _read_json(root / "aggregate_summary.json")
    company_reports = _load_company_reports(root)
    snapshots = _load_pdf_snapshots(root)

    status_counts = aggregate.get("metric_status_counts", {}) if isinstance(aggregate, dict) else {}
    missing_results = _results_with_status(company_reports, "missing_in_pdf")
    ambiguous_results = _results_with_status(company_reports, "ambiguous")
    mismatch_results = _results_with_status(company_reports, "mismatch")
    skipped_results = _results_with_status(company_reports, "skipped")

    mapped_metric_names = {
        str(metric.get("metric_name") or "")
        for report in company_reports
        for metric in report.get("metric_results", [])
        if isinstance(metric, dict)
    }

    extracted_without_clean_mapping = []
    for company, snapshot in snapshots.items():
        report = next(
            (item for item in company_reports if item.get("company_folder") == company),
            {},
        )
        results_by_metric = {
            str(metric.get("metric_name") or ""): metric
            for metric in report.get("metric_results", [])
            if isinstance(metric, dict)
        }
        for metric in snapshot.get("metrics", []) or []:
            if not isinstance(metric, dict):
                continue
            metric_name = str(metric.get("metric_name") or "")
            evaluation = results_by_metric.get(_mapped_metric_name(metric_name, mapped_metric_names))
            if evaluation is None or evaluation.get("status") in {"ambiguous", "missing_in_xbrl"}:
                extracted_without_clean_mapping.append(
                    {
                        "company_folder": company,
                        "metric_name": metric_name,
                        "row_label": _clean_optional(metric.get("row_label")),
                        "section_heading": _clean_optional(metric.get("section_heading")),
                        "source_page": metric.get("source_page"),
                        "source_type": _clean_optional(metric.get("source_type")),
                        "evaluation_status": evaluation.get("status") if evaluation else "unmapped",
                        "possible_improvement_category": _category_for_unmapped_extracted_metric(
                            metric,
                            evaluation,
                        ),
                    }
                )

    analysis = {
        "report_dir": str(root),
        "company_count": aggregate.get("company_count", len(company_reports)) if isinstance(aggregate, dict) else len(company_reports),
        "valid_company_count": aggregate.get("valid_company_count") if isinstance(aggregate, dict) else None,
        "metric_status_counts": status_counts,
        "few_shot_candidate_rows": _count_jsonl_rows(root / "few_shot_candidates.jsonl"),
        "most_common_missing_in_pdf_metrics": _status_metric_counts(missing_results),
        "ambiguous_metrics_by_internal_name": _status_metric_counts(ambiguous_results),
        "ambiguity_cause_counts": _ambiguity_cause_counts(ambiguous_results),
        "mismatch_cases": [_mismatch_case(metric) for metric in mismatch_results],
        "mismatch_reason_counts": _mismatch_reason_counts(mismatch_results),
        "skipped_cases": [_skipped_case(metric) for metric in skipped_results],
        "per_company_extraction_coverage": [
            _company_coverage(report, snapshots.get(str(report.get("company_folder") or ""), {}))
            for report in company_reports
        ],
        "xbrl_facts_without_pdf_extraction": [
            _missing_case(metric) for metric in missing_results if metric.get("xbrl_concept_name")
        ],
        "extracted_pdf_metrics_without_clean_xbrl_mapping": extracted_without_clean_mapping,
        "failure_category_counts": _failure_category_counts(
            missing_results,
            ambiguous_results,
            mismatch_results,
            skipped_results,
            extracted_without_clean_mapping,
        ),
    }
    return analysis


def write_gap_analysis(
    report_dir: str | Path,
    *,
    write_json: bool = True,
    write_markdown: bool = True,
) -> dict[str, Any]:
    root = Path(report_dir)
    analysis = analyze_xbrl_extraction_gaps(root)
    if write_json:
        (root / GAP_ANALYSIS_JSON).write_text(
            json.dumps(analysis, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    if write_markdown:
        (root / GAP_ANALYSIS_MARKDOWN).write_text(
            gap_analysis_markdown(analysis),
            encoding="utf-8",
        )
    return analysis


def gap_analysis_markdown(analysis: dict[str, Any]) -> str:
    lines = [
        "# XBRL Extraction Gap Analysis",
        "",
        f"- Report directory: `{analysis.get('report_dir')}`",
        f"- Companies: {analysis.get('company_count')}",
        f"- Valid companies: {analysis.get('valid_company_count')}",
        f"- Few-shot candidate rows: {analysis.get('few_shot_candidate_rows')}",
        "",
        "## Metric Status Counts",
        "",
    ]
    for status, count in sorted((analysis.get("metric_status_counts") or {}).items()):
        lines.append(f"- `{status}`: {count}")

    lines.extend(["", "## Top Missing PDF Metrics", ""])
    for item in analysis.get("most_common_missing_in_pdf_metrics", [])[:20]:
        lines.append(f"- `{item['metric_name']}`: {item['count']} ({item['possible_improvement_category']})")

    lines.extend(["", "## Ambiguous Metrics", ""])
    for item in analysis.get("ambiguous_metrics_by_internal_name", [])[:20]:
        lines.append(f"- `{item['metric_name']}`: {item['count']} ({item['possible_improvement_category']})")

    lines.extend(["", "## Ambiguity Cause Counts", ""])
    if not analysis.get("ambiguity_cause_counts"):
        lines.append("- None")
    for category, count in sorted((analysis.get("ambiguity_cause_counts") or {}).items()):
        lines.append(f"- `{category}`: {count}")

    lines.extend(["", "## Mismatch Cases", ""])
    if not analysis.get("mismatch_cases"):
        lines.append("- None")
    for item in analysis.get("mismatch_cases", []):
        lines.append(
            "- "
            f"`{item['company_folder']}` `{item['metric_name']}`: "
            f"PDF `{item.get('extracted_value')}` vs XBRL `{item.get('xbrl_value')}` "
            f"({item.get('mismatch_reason') or item['possible_improvement_category']})"
        )

    lines.extend(["", "## Mismatch Reason Counts", ""])
    if not analysis.get("mismatch_reason_counts"):
        lines.append("- None")
    for category, count in sorted((analysis.get("mismatch_reason_counts") or {}).items()):
        lines.append(f"- `{category}`: {count}")

    lines.extend(["", "## Skipped Cases", ""])
    if not analysis.get("skipped_cases"):
        lines.append("- None")
    for item in analysis.get("skipped_cases", []):
        lines.append(
            f"- `{item['company_folder']}` `{item['metric_name']}`: "
            f"{'; '.join(item.get('notes') or []) or 'No notes'}"
        )

    lines.extend(["", "## Per-Company Coverage", ""])
    lines.append("| Company | Extracted metrics | Matched | Mismatch | Ambiguous | Missing in PDF | Skipped |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for item in analysis.get("per_company_extraction_coverage", []):
        counts = item.get("metric_status_counts") or {}
        lines.append(
            "| "
            + " | ".join(
                [
                    item["company_folder"],
                    str(item.get("extracted_metric_count", 0)),
                    str(counts.get("matched", 0)),
                    str(counts.get("mismatch", 0)),
                    str(counts.get("ambiguous", 0)),
                    str(counts.get("missing_in_pdf", 0)),
                    str(counts.get("skipped", 0)),
                ]
            )
            + " |"
        )

    lines.extend(["", "## Failure Category Counts", ""])
    for category, count in sorted((analysis.get("failure_category_counts") or {}).items()):
        lines.append(f"- `{category}`: {count}")
    return "\n".join(lines) + "\n"


def _load_company_reports(root: Path) -> list[dict[str, Any]]:
    reports = []
    for path in sorted(root.glob("*/evaluation.json")):
        payload = _read_json(path)
        if isinstance(payload, dict):
            reports.append(payload)
    return reports


def _load_pdf_snapshots(root: Path) -> dict[str, dict[str, Any]]:
    snapshots = {}
    for path in sorted(root.glob("*/pdf_extraction.json")):
        payload = _read_json(path)
        if isinstance(payload, dict):
            snapshots[path.parent.name] = payload
    return snapshots


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _results_with_status(reports: list[dict[str, Any]], status: str) -> list[dict[str, Any]]:
    return [
        metric
        for report in reports
        for metric in report.get("metric_results", [])
        if isinstance(metric, dict) and metric.get("status") == status
    ]


def _status_metric_counts(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    counts: dict[str, int] = {}
    examples: dict[str, list[str]] = {}
    for metric in results:
        name = str(metric.get("metric_name") or "")
        counts[name] = counts.get(name, 0) + 1
        examples.setdefault(name, [])
        company = str(metric.get("company_folder") or "")
        if company and company not in examples[name]:
            examples[name].append(company)
    return [
        {
            "metric_name": metric_name,
            "count": count,
            "companies": examples.get(metric_name, []),
            "possible_improvement_category": _category_for_status_group(metric_name, results),
        }
        for metric_name, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    ]


def _mismatch_case(metric: dict[str, Any]) -> dict[str, Any]:
    return {
        "company_folder": metric.get("company_folder"),
        "metric_name": metric.get("metric_name"),
        "extracted_value": metric.get("extracted_value"),
        "xbrl_value": metric.get("xbrl_value"),
        "absolute_difference": metric.get("absolute_difference"),
        "mismatch_reason": metric.get("mismatch_reason"),
        "pdf_row_label": metric.get("pdf_row_label"),
        "pdf_section_heading": metric.get("pdf_section_heading"),
        "xbrl_concept_name": metric.get("xbrl_concept_name"),
        "possible_improvement_category": _category_for_metric(metric),
    }


def _skipped_case(metric: dict[str, Any]) -> dict[str, Any]:
    return {
        "company_folder": metric.get("company_folder"),
        "metric_name": metric.get("metric_name"),
        "notes": metric.get("notes") or [],
        "possible_improvement_category": _category_for_metric(metric),
    }


def _missing_case(metric: dict[str, Any]) -> dict[str, Any]:
    return {
        "company_folder": metric.get("company_folder"),
        "metric_name": metric.get("metric_name"),
        "xbrl_concept_name": metric.get("xbrl_concept_name"),
        "xbrl_local_name": metric.get("xbrl_local_name"),
        "xbrl_value": metric.get("xbrl_value"),
        "possible_improvement_category": _category_for_metric(metric),
    }


def _company_coverage(report: dict[str, Any], snapshot: dict[str, Any]) -> dict[str, Any]:
    metrics = [metric for metric in report.get("metric_results", []) if isinstance(metric, dict)]
    counts: dict[str, int] = {}
    for metric in metrics:
        status = str(metric.get("status") or "unknown")
        counts[status] = counts.get(status, 0) + 1
    return {
        "company_folder": report.get("company_folder"),
        "status": report.get("status"),
        "fact_count": report.get("fact_count"),
        "numeric_fact_count": report.get("numeric_fact_count"),
        "metric_status_counts": dict(sorted(counts.items())),
        "evaluated_metric_count": len(metrics),
        "extracted_metric_count": len(snapshot.get("metrics") or []),
        "snapshot_status": snapshot.get("status"),
    }


def _failure_category_counts(*groups: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for group in groups:
        for item in group:
            category = str(
                item.get("possible_improvement_category")
                or _category_for_metric(item)
            )
            counts[category] = counts.get(category, 0) + 1
    return dict(sorted(counts.items()))


def _ambiguity_cause_counts(results: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for metric in results:
        reasons = metric.get("ambiguity_reasons") or _ambiguity_reasons_from_candidates(metric)
        for reason in reasons:
            counts[str(reason)] = counts.get(str(reason), 0) + 1
    return dict(sorted(counts.items()))


def _mismatch_reason_counts(results: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for metric in results:
        reason = str(metric.get("mismatch_reason") or _category_for_metric(metric))
        counts[reason] = counts.get(reason, 0) + 1
    return dict(sorted(counts.items()))


def _ambiguity_reasons_from_candidates(metric: dict[str, Any]) -> list[str]:
    candidates = [
        candidate
        for candidate in metric.get("xbrl_candidates") or []
        if isinstance(candidate, dict)
    ]
    if not candidates:
        return ["unclassified"]
    periods = {
        candidate.get("period_end") or candidate.get("instant_date") or candidate.get("period_start")
        for candidate in candidates
        if candidate.get("period_end") or candidate.get("instant_date") or candidate.get("period_start")
    }
    concepts = {candidate.get("local_name") for candidate in candidates if candidate.get("local_name")}
    contexts = {candidate.get("context_ref") for candidate in candidates if candidate.get("context_ref")}
    dimensions = {
        json.dumps(candidate.get("dimensions") or {}, sort_keys=True)
        for candidate in candidates
    }
    reasons = []
    if len(periods) > 1:
        reasons.append("multiple_periods")
    if len(dimensions) > 1 or any(item != "{}" for item in dimensions):
        reasons.append("dimensions")
    if len(concepts) > 1:
        reasons.append("multiple_concepts")
    if len(concepts) == 1 and len(periods) == 1 and len(contexts) > 1:
        reasons.append("same_concept_multiple_contexts")
    return reasons or ["same_concept_multiple_contexts"]


def _mapped_metric_name(metric_name: str, mapped_metric_names: set[str]) -> str:
    normalized = _normalize_name(metric_name)
    for mapped in mapped_metric_names:
        if _normalize_name(mapped) == normalized:
            return mapped
    return metric_name


def _category_for_unmapped_extracted_metric(
    metric: dict[str, Any],
    evaluation: dict[str, Any] | None,
) -> str:
    if evaluation and evaluation.get("status") == "ambiguous":
        return _category_for_metric(evaluation)
    if metric.get("source_type") == "deterministic_table":
        return "XBRL mapping too narrow"
    return "missing metric alias"


def _category_for_status_group(metric_name: str, results: list[dict[str, Any]]) -> str:
    matching = [item for item in results if item.get("metric_name") == metric_name]
    categories = [_category_for_metric(item) for item in matching]
    if not categories:
        return "genuinely absent/unsupported"
    return max(sorted(set(categories)), key=categories.count)


def _category_for_metric(metric: dict[str, Any]) -> str:
    status = metric.get("status")
    notes = " ".join(str(note) for note in metric.get("notes") or []).casefold()
    row_label = str(metric.get("pdf_row_label") or "").casefold()
    section = str(metric.get("pdf_section_heading") or "").casefold()
    metric_name = str(metric.get("metric_name") or "")

    if "ambiguous" in notes or status == "ambiguous":
        reasons = metric.get("ambiguity_reasons") or _ambiguity_reasons_from_candidates(metric)
        if "multiple_pdf_candidates" in reasons:
            return "PDF ambiguity: multiple_pdf_candidates"
        return f"XBRL ambiguity: {', '.join(reasons)}"
    if status == "mismatch":
        if metric.get("mismatch_reason"):
            return str(metric["mismatch_reason"])
        if any(word in row_label for word in ("increase", "decrease", "proceeds", "statement of")):
            return "table parsing missed row"
        return "value normalization issue"
    if status == "skipped":
        return "genuinely absent/unsupported"
    if "current" in notes and "comparative" in notes:
        return "year/current-comparative alignment issue"
    if "no matching xbrl" in notes:
        return "XBRL mapping too narrow"
    if metric.get("xbrl_concept_name"):
        return "table parsing missed row" if _likely_table_metric(metric_name) else "missing metric alias"
    if section:
        return "missing section alias"
    return "genuinely absent/unsupported"


def _likely_table_metric(metric_name: str) -> bool:
    return metric_name in {
        "total_assets",
        "total_liabilities",
        "total_equity",
        "trade_receivables",
        "trade_payables",
        "other_payables",
        "accruals",
        "share_capital",
        "retained_earnings",
    }


def _count_jsonl_rows(path: Path) -> int:
    try:
        return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    except OSError:
        return 0


def _clean_optional(value: Any) -> str | None:
    if value is None:
        return None
    cleaned = " ".join(str(value).strip().split())
    return cleaned or None


def _normalize_name(value: str) -> str:
    return "".join(ch for ch in str(value).casefold() if ch.isalnum())
