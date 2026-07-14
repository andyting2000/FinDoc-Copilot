from app.services.retrieval_validation import (
    INSUFFICIENT_EVIDENCE_MESSAGE,
    RetrievalEvidenceLevel,
    RetrievalQueryType,
    assess_retrieval_evidence,
    detect_query_type,
    validate_retrieval,
)


def test_validate_retrieval_accepts_strong_keyword_overlap():
    result = validate_retrieval(
        "What was revenue?",
        [
            {
                "content": "Revenue was $10 million.",
                "keyword_rank": 1,
                "keyword_score": 1.2,
                "hybrid_score": 0.02,
                "vector_score": 0.3,
            }
        ],
    )

    assert result.is_sufficient is True
    assert result.reason == "keyword_overlap"
    assert result.query_coverage > 0


def test_validate_retrieval_accepts_strong_vector_score_without_keyword_overlap():
    result = validate_retrieval(
        "What was revenue?",
        [
            {
                "content": "Sales were $10 million.",
                "hybrid_score": 0.02,
                "vector_score": 0.91,
            }
        ],
    )

    assert result.is_sufficient is True
    assert result.reason == "strong_vector_score"


def test_validate_retrieval_accepts_vector_only_content_overlap():
    result = validate_retrieval(
        "What are the total assets?",
        [
            {
                "content": "Total assets were $42 million.",
                "hybrid_score": 0.016,
                "vector_score": 0.45,
            }
        ],
    )

    assert result.is_sufficient is True
    assert result.reason == "financial_statement_direct_support"


def test_validate_retrieval_accepts_uppercase_punctuation_total_assets_variant():
    result = validate_retrieval(
        "What are the total assets?",
        [
            {
                "content": "TOTAL-ASSETS 42,000",
                "hybrid_score": 0.016,
                "vector_score": 0.45,
            }
        ],
    )

    assert result.is_sufficient is True
    assert result.reason == "financial_statement_direct_support"


def test_validate_retrieval_accepts_structural_statement_context_without_exact_phrase():
    result = validate_retrieval(
        "What are the total assets?",
        [
            {
                "content": "Statement of Financial Position\nAssets 42,000\nLiabilities and equity 42,000",
                "hybrid_score": 0.02,
                "vector_score": 0.32,
            }
        ],
    )

    assert result.is_sufficient is True
    assert result.reason == "financial_statement_partial_support"


def test_validate_retrieval_rejects_isolated_asset_line_items_without_statement_context():
    result = validate_retrieval(
        "What are the total assets?",
        [
            {
                "content": "Property, plant and equipment was $12 million.",
                "keyword_rank": 1,
                "keyword_score": 1.2,
                "hybrid_score": 0.03,
                "vector_score": 0.6,
            },
            {
                "content": "Net current assets were $30 million.",
                "hybrid_score": 0.02,
                "vector_score": 0.4,
            },
        ],
    )

    assert result.is_sufficient is False
    assert result.reason == "weak_financial_statement_support"


def test_validate_retrieval_accepts_broad_summary_query_with_results():
    result = validate_retrieval(
        "Summarize pdf",
        [
            {
                "content": "Revenue was $10 million. Total assets were $42 million.",
                "hybrid_score": 0.016,
                "vector_score": 0.25,
            }
        ],
    )

    assert result.is_sufficient is True
    assert result.reason == "broad_summary"


def test_validate_retrieval_accepts_multi_chunk_support():
    result = validate_retrieval(
        "Explain business strategy and customer risks",
        [
            {
                "content": "The business strategy focuses on enterprise customers.",
                "hybrid_score": 0.014,
                "vector_score": 0.22,
            },
            {
                "content": "Customer concentration is described as a risk factor.",
                "hybrid_score": 0.013,
                "vector_score": 0.2,
            },
        ],
    )

    assert result.is_sufficient is True
    assert result.reason == "multi_chunk_support"
    assert result.matched_result_count == 2


def test_validate_retrieval_accepts_metric_alias_table_support():
    result = validate_retrieval(
        "What was EPS?",
        [
            {
                "content": "Diluted earnings per share    3.45    3.10",
                "hybrid_score": 0.012,
                "vector_score": 0.28,
            }
        ],
    )

    assert result.is_sufficient is True
    assert result.reason == "metric_concept_overlap"
    assert result.concept_overlap_count == 1


def test_validate_retrieval_accepts_direct_fact_with_moderate_vector_support():
    result = validate_retrieval(
        "What was revenue?",
        [
            {
                "content": "The reported figure was $10 million.",
                "hybrid_score": 0.012,
                "vector_score": 0.42,
            }
        ],
    )

    assert result.is_sufficient is True
    assert result.reason == "direct_fact_vector_support"


def test_validate_retrieval_rejects_weak_evidence():
    result = validate_retrieval(
        "What was revenue?",
        [
            {
                "content": "The lease footnote discusses office space.",
                "hybrid_score": 0.01,
                "vector_score": 0.1,
            }
        ],
    )

    assert result.is_sufficient is False
    assert result.reason == "weak_evidence"
    assert INSUFFICIENT_EVIDENCE_MESSAGE.startswith("I don't have enough evidence")


def test_validate_retrieval_rejects_empty_results():
    result = validate_retrieval("What was revenue?", [])

    assert result.is_sufficient is False
    assert result.reason == "no_results"


def test_assessment_classifies_strong_hybrid_evidence():
    assessment = assess_retrieval_evidence(
        "What was revenue in 2024?",
        [
            {
                "content": "Revenue for 2024 was RM 10,000.",
                "hybrid_score": 0.04,
                "vector_score": 0.8,
                "vector_rank": 1,
                "keyword_rank": 1,
            }
        ],
    )

    assert assessment.level == RetrievalEvidenceLevel.STRONG
    assert assessment.should_answer is True
    assert assessment.should_retry is False
    assert assessment.should_abstain is False
    assert assessment.has_hybrid_support is True


def test_assessment_classifies_relevant_partial_evidence():
    assessment = assess_retrieval_evidence(
        "What was revenue?",
        [
            {
                "content": "The reported figure was RM 10,000.",
                "hybrid_score": 0.012,
                "vector_score": 0.42,
            }
        ],
    )

    assert assessment.level == RetrievalEvidenceLevel.USABLE_PARTIAL
    assert assessment.should_answer is True
    assert assessment.detected_query_type == RetrievalQueryType.EXACT_NUMERIC


def test_assessment_classifies_weak_but_related_evidence():
    assessment = assess_retrieval_evidence(
        "What was revenue in 2024?",
        [
            {
                "content": "Revenue is discussed in the management review without a figure.",
                "hybrid_score": 0.012,
                "vector_score": 0.24,
            }
        ],
    )

    assert assessment.level == RetrievalEvidenceLevel.WEAK_RELEVANT
    assert assessment.should_answer is False
    assert assessment.should_retry is True
    assert assessment.should_abstain is False


def test_assessment_classifies_irrelevant_evidence():
    assessment = assess_retrieval_evidence(
        "What was revenue?",
        [
            {
                "content": "The lease footnote discusses office space.",
                "hybrid_score": 0.005,
                "vector_score": 0.1,
            }
        ],
    )

    assert assessment.level == RetrievalEvidenceLevel.IRRELEVANT
    assert assessment.should_answer is False


def test_assessment_classifies_empty_evidence():
    assessment = assess_retrieval_evidence("What was revenue?", [])

    assert assessment.level == RetrievalEvidenceLevel.EMPTY
    assert assessment.should_answer is False
    assert assessment.should_retry is True


def test_query_type_detection_is_deterministic():
    assert detect_query_type("What was revenue in 2024?") == RetrievalQueryType.EXACT_NUMERIC
    assert detect_query_type("How did PBT change from 2023 to 2024?") == RetrievalQueryType.COMPARATIVE
    assert detect_query_type("Summarize the financial position") == RetrievalQueryType.BROAD_SUMMARY
    assert detect_query_type("What does note 8 say about other payables?") == RetrievalQueryType.EXPLANATORY


def test_alias_coverage_accepts_sales_query_with_turnover_evidence():
    assessment = assess_retrieval_evidence(
        "What were sales in 2024?",
        [
            {
                "content": "Turnover for 2024 was RM 6,715.",
                "hybrid_score": 0.02,
                "vector_score": 0.3,
            }
        ],
    )

    assert assessment.concept_coverage == 1.0
    assert assessment.should_answer is True


def test_alias_coverage_accepts_pbt_query_with_taxation_evidence():
    assessment = assess_retrieval_evidence(
        "What was profit before tax in 2024?",
        [
            {
                "content": "Profit before taxation for 2024 was RM 250,000.",
                "hybrid_score": 0.02,
                "vector_score": 0.3,
            }
        ],
    )

    assert assessment.concept_coverage == 1.0
    assert assessment.should_answer is True


def test_aliases_do_not_create_false_numeric_equivalence():
    assessment = assess_retrieval_evidence(
        "What were sales in 2024?",
        [
            {
                "content": "Profit before taxation for 2024 was RM 250,000.",
                "hybrid_score": 0.01,
                "vector_score": 0.1,
            }
        ],
    )

    assert assessment.concept_coverage == 0.0
    assert assessment.should_answer is False


def test_exact_numeric_without_numeric_grounding_does_not_answer():
    assessment = assess_retrieval_evidence(
        "What was revenue in 2024?",
        [
            {
                "content": "Revenue is discussed in the statement of comprehensive income.",
                "hybrid_score": 0.02,
                "vector_score": 0.3,
            }
        ],
    )

    assert assessment.level == RetrievalEvidenceLevel.WEAK_RELEVANT
    assert assessment.should_answer is False


def test_broad_summary_does_not_require_exact_keyword_overlap():
    assessment = assess_retrieval_evidence(
        "How did the company perform?",
        [
            {
                "content": "The statement of comprehensive income shows turnover and profit before taxation.",
                "hybrid_score": 0.01,
                "vector_score": 0.28,
            }
        ],
    )

    assert assessment.detected_query_type == RetrievalQueryType.BROAD_SUMMARY
    assert assessment.should_answer is True


def test_unsupported_ebitda_remains_safe_when_absent():
    assessment = assess_retrieval_evidence(
        "What was EBITDA?",
        [
            {
                "content": "Adjusted operating profit was RM 5,000.",
                "hybrid_score": 0.012,
                "vector_score": 0.24,
            }
        ],
    )

    assert assessment.detected_query_type == RetrievalQueryType.UNSUPPORTED
    assert assessment.should_answer is False
    assert assessment.should_retry is False
    assert assessment.should_abstain is True
