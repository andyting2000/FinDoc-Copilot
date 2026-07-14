from decimal import Decimal

from app.evaluation.xbrl_ground_truth import (
    CompanyEvaluationReport,
    MetricEvaluationResult,
    PdfMetricRecord,
    aggregate_reports,
    evaluate_company_folder,
    evaluate_metric,
    few_shot_candidates_from_reports,
    find_xbrl_fact_candidates,
    load_local_pdf_extraction_snapshot,
    scan_dataset,
    write_reports,
)
from app.services.xbrl_parser import XbrlFact


def test_dataset_scan_pairs_pdf_and_xbrl_by_folder_and_reports_invalid_folders(tmp_path):
    valid = tmp_path / "valid-company"
    valid.mkdir()
    (valid / "annual.pdf").write_bytes(b"%PDF")
    (valid / "facts.xml").write_text("<xbrli:xbrl xmlns:xbrli='http://www.xbrl.org/2003/instance'/>")
    invalid = tmp_path / "invalid-company"
    invalid.mkdir()
    (invalid / "one.pdf").write_bytes(b"%PDF")
    (invalid / "two.pdf").write_bytes(b"%PDF")

    folders = {folder.company_folder: folder for folder in scan_dataset(tmp_path)}

    assert folders["valid-company"].status == "valid"
    assert folders["valid-company"].pdf_path.endswith("annual.pdf")
    assert folders["valid-company"].xbrl_path.endswith("facts.xml")
    assert folders["invalid-company"].status == "invalid"
    assert "Expected exactly one PDF" in folders["invalid-company"].message
    assert "Expected exactly one XBRL/XML file" in folders["invalid-company"].message


def test_metric_mapping_finds_expected_xbrl_concept_candidates():
    facts = [
        make_fact("Revenue", "100", "D2024"),
        make_fact("UnrelatedDisclosure", "100", "D2024"),
    ]

    candidates = find_xbrl_fact_candidates("revenue", facts)

    assert [fact.local_name for fact in candidates] == ["Revenue"]


def test_evaluation_report_marks_matched_metric_with_decimal_comparison():
    result = evaluate_metric(
        "company",
        "revenue",
        [
            PdfMetricRecord(
                metric_name="revenue",
                value=Decimal("100.00"),
                comparative_value=Decimal("90"),
                current_year="2024",
                comparative_year="2023",
                source_page=4,
                source_chunk=7,
                source_table_index=2,
                section_heading="Statement of Profit or Loss",
                row_label="Revenue",
                source_type="deterministic_table",
                source_text="Revenue | 100 | 90",
            )
        ],
        [
            make_fact("Revenue", "100.00", "D2024", period_end="2024-12-31"),
            make_fact("Revenue", "90", "D2023", period_end="2023-12-31"),
        ],
    )

    assert result.status == "matched"
    assert result.absolute_difference == Decimal("0.00")
    assert result.xbrl_comparative_value == Decimal("90")
    assert result.pdf_source_page == 4
    assert result.pdf_table_index == 2
    assert result.xbrl_concept_name == "my:Revenue"
    assert result.xbrl_context_ref == "D2024"


def test_evaluation_report_marks_mismatch_metric_correctly():
    result = evaluate_metric(
        "company",
        "revenue",
        [PdfMetricRecord(metric_name="revenue", value=Decimal("99"), current_year="2024")],
        [make_fact("Revenue", "100", "D2024", period_end="2024-12-31")],
    )

    assert result.status == "mismatch"
    assert result.absolute_difference == Decimal("1")
    assert result.relative_difference == Decimal("0.010000")


def test_evaluation_report_marks_missing_in_pdf_and_missing_in_xbrl():
    missing_pdf = evaluate_metric(
        "company",
        "revenue",
        [],
        [make_fact("Revenue", "100", "D2024")],
    )
    missing_xbrl = evaluate_metric(
        "company",
        "revenue",
        [PdfMetricRecord(metric_name="revenue", value=Decimal("100"))],
        [],
    )

    assert missing_pdf.status == "missing_in_pdf"
    assert missing_pdf.xbrl_value == Decimal("100")
    assert missing_xbrl.status == "missing_in_xbrl"
    assert missing_xbrl.extracted_value == Decimal("100")


def test_ambiguous_candidate_facts_are_marked_ambiguous():
    result = evaluate_metric(
        "company",
        "revenue",
        [PdfMetricRecord(metric_name="revenue", value=Decimal("100"), current_year="2024")],
        [
            make_fact("Revenue", "100", "D2024A", period_end="2024-12-31"),
            make_fact("Revenue", "101", "D2024B", period_end="2024-12-31"),
        ],
    )

    assert result.status == "ambiguous"
    assert "Multiple plausible XBRL facts" in result.notes[0]


def test_total_equity_mapping_ignores_component_axis_facts_when_total_fact_exists():
    result = evaluate_metric(
        "company",
        "total_equity",
        [PdfMetricRecord(metric_name="equity", value=Decimal("-292608"), current_year="2024")],
        [
            make_fact("Equity", "-292608", "D2024", period_end="2024-12-31"),
            make_fact(
                "Equity",
                "100000",
                "D2024IssuedCapital",
                period_end="2024-12-31",
                dimensions={"ifrs-smes:ComponentsOfEquityAxis": "ifrs-smes:IssuedCapitalMember"},
            ),
            make_fact(
                "Equity",
                "-392608",
                "D2024RetainedEarnings",
                period_end="2024-12-31",
                dimensions={"ifrs-smes:ComponentsOfEquityAxis": "ifrs-smes:RetainedEarningsMember"},
            ),
        ],
    )

    assert result.status == "matched"
    assert result.xbrl_context_ref == "D2024"


def test_total_equity_mapping_keeps_true_same_period_ambiguity():
    result = evaluate_metric(
        "company",
        "total_equity",
        [PdfMetricRecord(metric_name="equity", value=Decimal("100"), current_year="2024")],
        [
            make_fact("Equity", "100", "D2024A", period_end="2024-12-31"),
            make_fact("Equity", "101", "D2024B", period_end="2024-12-31"),
        ],
    )

    assert result.status == "ambiguous"
    assert "Multiple plausible XBRL facts" in result.notes[0]


def test_balance_sheet_metrics_prefer_instant_contexts():
    result = evaluate_metric(
        "company",
        "total_assets",
        [PdfMetricRecord(metric_name="total assets", value=Decimal("100"), current_year="2024")],
        [
            make_fact("Assets", "999", "D2024", period_end="2024-12-31"),
            make_fact("Assets", "100", "I2024", instant_date="2024-12-31"),
        ],
    )

    assert result.status == "matched"
    assert result.xbrl_context_ref == "I2024"
    assert result.xbrl_instant_date == "2024-12-31"


def test_profit_loss_metrics_prefer_duration_contexts():
    result = evaluate_metric(
        "company",
        "revenue",
        [PdfMetricRecord(metric_name="revenue", value=Decimal("100"), current_year="2024")],
        [
            make_fact("Revenue", "999", "I2024", instant_date="2024-12-31"),
            make_fact("Revenue", "100", "D2024", period_end="2024-12-31"),
        ],
    )

    assert result.status == "matched"
    assert result.xbrl_context_ref == "D2024"
    assert result.xbrl_period_end == "2024-12-31"


def test_statement_level_metrics_prefer_without_significant_dimensions():
    result = evaluate_metric(
        "company",
        "total_assets",
        [PdfMetricRecord(metric_name="total assets", value=Decimal("100"), current_year="2024")],
        [
            make_fact("Assets", "100", "I2024", instant_date="2024-12-31"),
            make_fact(
                "Assets",
                "75",
                "I2024Segment",
                instant_date="2024-12-31",
                dimensions={"my:BusinessSegmentsAxis": "my:RetailMember"},
            ),
        ],
    )

    assert result.status == "matched"
    assert result.xbrl_context_ref == "I2024"


def test_dimensioned_facts_remain_ambiguous_when_no_safe_undimensioned_fact_exists():
    result = evaluate_metric(
        "company",
        "total_assets",
        [PdfMetricRecord(metric_name="total assets", value=Decimal("100"), current_year="2024")],
        [
            make_fact(
                "Assets",
                "100",
                "I2024Retail",
                instant_date="2024-12-31",
                dimensions={"my:BusinessSegmentsAxis": "my:RetailMember"},
            ),
            make_fact(
                "Assets",
                "100",
                "I2024Wholesale",
                instant_date="2024-12-31",
                dimensions={"my:BusinessSegmentsAxis": "my:WholesaleMember"},
            ),
        ],
    )

    assert result.status == "ambiguous"
    assert "dimensions" in result.ambiguity_reasons
    assert result.xbrl_candidate_count == 2


def test_share_capital_and_retained_earnings_select_concept_specific_facts():
    share_capital = evaluate_metric(
        "company",
        "share_capital",
        [PdfMetricRecord(metric_name="share capital", value=Decimal("100"), current_year="2024")],
        [
            make_fact("CapitalFromOrdinaryShares", "100", "I2024Ordinary", instant_date="2024-12-31"),
            make_fact("IssuedCapital", "100", "I2024Issued", instant_date="2024-12-31"),
        ],
    )
    retained_earnings = evaluate_metric(
        "company",
        "retained_earnings",
        [PdfMetricRecord(metric_name="retained earnings", value=Decimal("-50"), current_year="2024")],
        [
            make_fact(
                "Equity",
                "-50",
                "I2024RetainedComponent",
                instant_date="2024-12-31",
                dimensions={"ifrs-smes:ComponentsOfEquityAxis": "ifrs-smes:RetainedEarningsMember"},
            ),
            make_fact("RetainedEarnings", "-50", "I2024Retained", instant_date="2024-12-31"),
        ],
    )

    assert share_capital.status == "matched"
    assert share_capital.xbrl_local_name == "IssuedCapital"
    assert retained_earnings.status == "matched"
    assert retained_earnings.xbrl_local_name == "RetainedEarnings"


def test_mismatch_reason_category_is_produced():
    result = evaluate_metric(
        "company",
        "cost_of_sales",
        [PdfMetricRecord(metric_name="cost of sales", value=Decimal("-100"), current_year="2024")],
        [make_fact("CostOfSales", "100", "D2024", period_end="2024-12-31")],
    )

    assert result.status == "mismatch"
    assert result.mismatch_reason == "sign_difference"
    assert "Mismatch reason: sign_difference." in result.notes


def test_company_evaluation_uses_mocked_extraction_data_and_writes_reports(tmp_path):
    company = tmp_path / "company"
    company.mkdir()
    (company / "annual.pdf").write_bytes(b"%PDF")
    (company / "facts.xml").write_text(
        """<xbrli:xbrl xmlns:xbrli="http://www.xbrl.org/2003/instance" xmlns:my="http://example.com/mbrs">
        <xbrli:context id="D2024"><xbrli:entity><xbrli:identifier scheme="urn:test">E</xbrli:identifier></xbrli:entity><xbrli:period><xbrli:startDate>2024-01-01</xbrli:startDate><xbrli:endDate>2024-12-31</xbrli:endDate></xbrli:period></xbrli:context>
        <xbrli:unit id="MYR"><xbrli:measure>iso4217:MYR</xbrli:measure></xbrli:unit>
        <my:Revenue contextRef="D2024" unitRef="MYR" decimals="0">100</my:Revenue>
        </xbrli:xbrl>"""
    )
    folder = scan_dataset(tmp_path)[0]

    report, document = evaluate_company_folder(
        folder,
        extraction_data={
            "data": {
                "metrics": [
                    {
                        "name": "revenue",
                        "value": "100",
                        "current_year": "2024",
                        "source_page": 1,
                        "source_chunk": 2,
                        "source_text": "Revenue 100",
                    }
                ]
            }
        },
    )
    aggregate = aggregate_reports(tmp_path, [report])
    few_shot = few_shot_candidates_from_reports([report])
    write_reports(tmp_path / "reports", [report], {"company": document}, aggregate, few_shot)

    assert report.status == "compared"
    assert report.metric_results[0].status == "matched"
    assert (tmp_path / "reports" / "company" / "xbrl_facts.json").exists()
    assert (tmp_path / "reports" / "company" / "evaluation.md").exists()
    assert (tmp_path / "reports" / "aggregate_summary.json").exists()
    assert (tmp_path / "reports" / "few_shot_candidates.jsonl").read_text().count("\n") == 1


def test_company_evaluation_reads_local_pdf_extraction_snapshot_when_db_is_missing(tmp_path):
    company = tmp_path / "company"
    company.mkdir()
    (company / "annual.pdf").write_bytes(b"%PDF")
    (company / "facts.xml").write_text(
        """<xbrli:xbrl xmlns:xbrli="http://www.xbrl.org/2003/instance" xmlns:my="http://example.com/mbrs">
        <xbrli:context id="D2024"><xbrli:entity><xbrli:identifier scheme="urn:test">E</xbrli:identifier></xbrli:entity><xbrli:period><xbrli:startDate>2024-01-01</xbrli:startDate><xbrli:endDate>2024-12-31</xbrli:endDate></xbrli:period></xbrli:context>
        <xbrli:unit id="MYR"><xbrli:measure>iso4217:MYR</xbrli:measure></xbrli:unit>
        <my:Revenue contextRef="D2024" unitRef="MYR" decimals="0">100</my:Revenue>
        </xbrli:xbrl>"""
    )
    reports_dir = tmp_path / "reports"
    snapshot_dir = reports_dir / "company"
    snapshot_dir.mkdir(parents=True)
    (snapshot_dir / "pdf_extraction.json").write_text(
        """{
          "company_folder": "company",
          "status": "partial",
          "metrics": [
            {
              "metric_name": "revenue",
              "extracted_value": "100",
              "current_year": "2024",
              "source_page": 1,
              "source_chunk": 2,
              "table_index": 3,
              "section_heading": "Statement of Profit or Loss",
              "row_label": "Revenue",
              "source_text": "Revenue | 100",
              "source_type": "deterministic_table"
            }
          ]
        }""",
        encoding="utf-8",
    )
    folder = scan_dataset(tmp_path)[0]
    snapshot = load_local_pdf_extraction_snapshot(reports_dir, folder)

    report, _document = evaluate_company_folder(folder, extraction_data=snapshot)
    few_shot = few_shot_candidates_from_reports([report])

    assert report.status == "compared"
    assert report.metric_results[0].status == "matched"
    assert report.metric_results[0].pdf_table_index == 3
    assert len(few_shot) == 1
    assert few_shot[0].metric_name == "revenue"


def test_few_shot_candidates_include_only_matched_by_default():
    report = CompanyEvaluationReport(
        company_folder="company",
        status="compared",
        metric_results=[
            MetricEvaluationResult(
                company_folder="company",
                metric_name="revenue",
                status="matched",
                extracted_value=Decimal("100"),
                xbrl_value=Decimal("100"),
                pdf_source_text="Revenue 100",
                xbrl_concept_name="my:Revenue",
                xbrl_local_name="Revenue",
            ),
            MetricEvaluationResult(
                company_folder="company",
                metric_name="gross_profit",
                status="ambiguous",
            ),
        ],
    )

    candidates = few_shot_candidates_from_reports([report])

    assert len(candidates) == 1
    assert candidates[0].metric_name == "revenue"
    assert candidates[0].match_status == "matched"


def make_fact(
    local_name: str,
    value: str,
    context_ref: str,
    *,
    period_end: str = "2024-12-31",
    instant_date: str | None = None,
    dimensions: dict[str, str] | None = None,
) -> XbrlFact:
    numeric_value = Decimal(value)
    period_start = None if instant_date else f"{period_end[:4]}-01-01"
    duration_end = None if instant_date else period_end
    return XbrlFact(
        concept_name=f"my:{local_name}",
        namespace="http://example.com/mbrs",
        local_name=local_name,
        raw_tag=f"my:{local_name}",
        value=value,
        numeric_value=numeric_value,
        unit_ref="MYR",
        decimals="0",
        context_ref=context_ref,
        period_start=period_start,
        period_end=duration_end,
        instant_date=instant_date,
        entity_identifier="ENTITY",
        dimensions=dimensions or {},
        is_numeric=True,
        raw_text=value,
    )
