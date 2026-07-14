import json

from app.evaluation.xbrl_gap_analysis import analyze_xbrl_extraction_gaps, write_gap_analysis


def test_gap_analysis_generates_metric_status_and_company_coverage(tmp_path):
    report_dir = tmp_path / "reports"
    company_dir = report_dir / "company-a"
    company_dir.mkdir(parents=True)
    (report_dir / "aggregate_summary.json").write_text(
        json.dumps(
            {
                "company_count": 1,
                "valid_company_count": 1,
                "metric_status_counts": {
                    "missing_in_pdf": 1,
                    "mismatch": 1,
                    "ambiguous": 1,
                },
            }
        ),
        encoding="utf-8",
    )
    (report_dir / "few_shot_candidates.jsonl").write_text('{"metric_name":"revenue"}\n')
    (company_dir / "evaluation.json").write_text(
        json.dumps(
            {
                "company_folder": "company-a",
                "status": "compared",
                "fact_count": 10,
                "numeric_fact_count": 8,
                "metric_results": [
                    {
                        "company_folder": "company-a",
                        "metric_name": "trade_payables",
                        "status": "missing_in_pdf",
                        "xbrl_concept_name": "my:TradePayables",
                        "xbrl_local_name": "TradePayables",
                        "xbrl_value": "100",
                        "notes": ["PDF metric missing."],
                    },
                    {
                        "company_folder": "company-a",
                        "metric_name": "gross_profit",
                        "status": "mismatch",
                        "extracted_value": "90",
                        "xbrl_value": "100",
                        "absolute_difference": "10",
                        "mismatch_reason": "value_difference",
                        "pdf_row_label": "Gross profit",
                        "pdf_section_heading": "Statement of Comprehensive Income",
                        "xbrl_concept_name": "my:GrossProfit",
                    },
                    {
                        "company_folder": "company-a",
                        "metric_name": "total_equity",
                        "status": "ambiguous",
                        "extracted_value": "50",
                        "pdf_row_label": "Total equity",
                        "ambiguity_reasons": ["dimensions", "multiple_concepts"],
                        "xbrl_candidates": [
                            {
                                "concept_name": "my:Equity",
                                "local_name": "Equity",
                                "context_ref": "I2024",
                                "instant_date": "2024-12-31",
                                "dimensions": {"my:Axis": "my:Member"},
                                "value": "50",
                            }
                        ],
                        "notes": ["Multiple plausible XBRL facts found."],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    (company_dir / "pdf_extraction.json").write_text(
        json.dumps(
            {
                "status": "partial",
                "metrics": [
                    {
                        "metric_name": "gross profit",
                        "row_label": "Gross profit",
                        "section_heading": "Statement of Comprehensive Income",
                        "source_page": 4,
                        "source_type": "deterministic_table",
                        "source_text": "Gross profit | 90",
                    },
                    {
                        "metric_name": "total equity",
                        "row_label": "Total equity",
                        "section_heading": "Statement of Financial Position",
                        "source_page": 5,
                        "source_type": "deterministic_table",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    analysis = write_gap_analysis(report_dir)

    assert (report_dir / "gap_analysis.json").exists()
    assert (report_dir / "gap_analysis.md").exists()
    assert analysis["few_shot_candidate_rows"] == 1
    assert analysis["most_common_missing_in_pdf_metrics"][0]["metric_name"] == "trade_payables"
    assert analysis["mismatch_cases"][0]["extracted_value"] == "90"
    assert analysis["mismatch_cases"][0]["mismatch_reason"] == "value_difference"
    assert analysis["ambiguity_cause_counts"]["dimensions"] == 1
    assert analysis["ambiguity_cause_counts"]["multiple_concepts"] == 1
    assert analysis["mismatch_reason_counts"]["value_difference"] == 1
    assert analysis["ambiguous_metrics_by_internal_name"][0]["metric_name"] == "total_equity"
    assert analysis["per_company_extraction_coverage"][0]["extracted_metric_count"] == 2
    assert "source_text" not in json.dumps(analysis)


def test_gap_analysis_aggregates_missing_mismatch_and_ambiguous_metrics(tmp_path):
    report_dir = tmp_path / "reports"
    for company in ("a", "b"):
        company_dir = report_dir / company
        company_dir.mkdir(parents=True)
        (company_dir / "evaluation.json").write_text(
            json.dumps(
                {
                    "company_folder": company,
                    "status": "compared",
                    "metric_results": [
                        {"company_folder": company, "metric_name": "revenue", "status": "missing_in_pdf"},
                        {"company_folder": company, "metric_name": "cash_and_bank_balances", "status": "ambiguous"},
                        {
                            "company_folder": company,
                            "metric_name": "gross_profit",
                            "status": "mismatch",
                            "extracted_value": "1",
                            "xbrl_value": "2",
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )
        (company_dir / "pdf_extraction.json").write_text(
            json.dumps({"status": "partial", "metrics": []}),
            encoding="utf-8",
        )

    analysis = analyze_xbrl_extraction_gaps(report_dir)

    assert analysis["most_common_missing_in_pdf_metrics"][0]["count"] == 2
    assert analysis["ambiguous_metrics_by_internal_name"][0]["count"] == 2
    assert len(analysis["mismatch_cases"]) == 2
