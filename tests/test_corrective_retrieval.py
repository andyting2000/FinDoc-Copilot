from app.services.corrective_retrieval import (
    CORRECTIVE_STRATEGY_LABEL,
    MAX_CORRECTIVE_RETRIES,
    corrective_regression_trace,
    merge_retrieval_results,
    query_repair_fingerprint,
    repair_financial_query,
    retrieve_with_correction,
)


def test_sales_query_expands_to_revenue_and_turnover():
    repair = repair_financial_query("What were Fine Batik's sales in 2024?")

    assert repair.repair_applied is True
    assert "revenue" in repair.expansion_terms
    assert "turnover" in repair.expansion_terms
    assert "terminology_mismatch" in repair.detected_intent


def test_profit_before_tax_query_expands_to_taxation_and_pbt():
    repair = repair_financial_query("How did profit before tax change from 2023 to 2024?")

    assert "profit before taxation" in repair.expansion_terms
    assert "PBT" in repair.expansion_terms
    assert "comparative_year" in repair.detected_intent
    assert "2023" not in repair.expansion_terms
    assert "2024" not in repair.expansion_terms


def test_note_table_and_director_balance_expansions_are_deterministic():
    first = repair_financial_query("Show the note breakdown for amount due to director.")
    second = repair_financial_query("Show the note breakdown for amount due to director.")

    assert "note_table" in first.detected_intent
    assert "director_balance" in first.detected_intent
    assert "amount due to directors" in first.expansion_terms
    assert "notes to the financial statements" in first.expansion_terms
    assert first == second
    assert first.repair_fingerprint == second.repair_fingerprint
    assert query_repair_fingerprint(first) == first.repair_fingerprint


def test_unrelated_and_unsupported_queries_are_not_over_expanded():
    unrelated = repair_financial_query("Who signed the audit report?")
    unsupported = repair_financial_query("What was Fine Batik's EBITDA margin?")

    assert unrelated.repair_applied is False
    assert unrelated.expansion_terms == ()
    assert unsupported.repair_applied is False
    assert unsupported.repair_reason == "unsupported_metric_no_repair"


def test_strong_initial_retrieval_does_not_retry():
    search_calls = []

    def fake_search(**kwargs):
        search_calls.append(kwargs)
        return [_record(1, "Revenue was RM 10,000.", hybrid_score=0.04, keyword_rank=1)]

    def fail_embed(_query):
        raise AssertionError("corrective embedding should not be requested")

    result = retrieve_with_correction(
        query="What was revenue?",
        query_embedding=[0.1],
        search_fn=fake_search,
        embed_fn=fail_embed,
        filename="report.pdf",
        owner_user_id="owner-1",
        document_id="doc-1",
    )

    assert len(search_calls) == 1
    assert result.diagnostics.correction_triggered is False
    assert result.diagnostics.final_status == "initial_sufficient"
    assert result.results[0]["retrieval_pass"] == "initial"


def test_weak_initial_retrieval_retries_once_with_repaired_query_and_scope():
    search_calls = []

    def fake_search(**kwargs):
        search_calls.append(kwargs)
        if len(search_calls) == 1:
            return [_record(1, "The lease footnote discusses office space.", hybrid_score=0.01)]
        return [_record(2, "Revenue and turnover for 2024 were RM 6,715.", hybrid_score=0.04, keyword_rank=1)]

    def fake_embed(query):
        assert "turnover" in query
        return [0.9]

    result = retrieve_with_correction(
        query="What were sales in 2024?",
        query_embedding=[0.1],
        search_fn=fake_search,
        embed_fn=fake_embed,
        filename="report.pdf",
        owner_user_id="owner-1",
        document_id="doc-1",
    )

    assert len(search_calls) == 2
    assert search_calls[0]["query"] == "What were sales in 2024?"
    assert "turnover" in search_calls[1]["query"]
    assert search_calls[1]["query_embedding"] == [0.9]
    assert search_calls[1]["owner_user_id"] == "owner-1"
    assert search_calls[1]["document_id"] == "doc-1"
    assert result.diagnostics.retry_count == MAX_CORRECTIVE_RETRIES
    assert result.diagnostics.final_status == "corrected_sufficient"
    assert result.results[0]["retrieval_pass"] == "corrective"


def test_empty_initial_retrieval_retries_once_but_still_weak_abstains():
    search_calls = []

    def fake_search(**kwargs):
        search_calls.append(kwargs)
        if len(search_calls) == 1:
            return []
        return [_record(1, "The lease footnote discusses office space.", hybrid_score=0.01)]

    result = retrieve_with_correction(
        query="What were sales in 2024?",
        query_embedding=[0.1],
        search_fn=fake_search,
        embed_fn=lambda _query: [0.2],
        filename="report.pdf",
        owner_user_id="owner-1",
        document_id="doc-1",
    )

    assert len(search_calls) == 2
    assert result.diagnostics.retry_count == 1
    assert result.diagnostics.final_status == "insufficient_after_correction"
    assert result.final_validation.is_sufficient is False


def test_empty_corrective_results_do_not_discard_initial_results():
    search_calls = []

    def fake_search(**kwargs):
        search_calls.append(kwargs)
        if len(search_calls) == 1:
            return [
                _record(
                    1,
                    "Adjusted operating profit was RM 5,000.",
                    hybrid_score=0.012,
                    vector_score=0.24,
                )
            ]
        return []

    result = retrieve_with_correction(
        query="What were sales in 2024?",
        query_embedding=[0.1],
        search_fn=fake_search,
        embed_fn=lambda _query: [0.2],
        filename="report.pdf",
        owner_user_id="owner-1",
        document_id="doc-1",
    )

    assert len(search_calls) == 2
    assert result.initial_results
    assert result.corrective_results == []
    assert [record["id"] for record in result.results] == [1]
    assert result.results[0]["retrieval_pass"] == "initial"


def test_corrective_embedding_failure_can_return_initial_results_for_chat_safety():
    def fake_search(**_kwargs):
        return [
            _record(
                1,
                "Adjusted operating profit was RM 5,000.",
                hybrid_score=0.012,
                vector_score=0.24,
            )
        ]

    result = retrieve_with_correction(
        query="What were sales in 2024?",
        query_embedding=[0.1],
        search_fn=fake_search,
        embed_fn=lambda _query: (_ for _ in ()).throw(RuntimeError("embedding down")),
        filename="report.pdf",
        owner_user_id="owner-1",
        document_id="doc-1",
        fallback_to_initial_on_correction_error=True,
    )

    assert result.results[0]["retrieval_pass"] == "initial"
    assert result.corrective_results == []
    assert result.diagnostics.correction_triggered is True
    assert "corrective_retry_failed:RuntimeError" in result.diagnostics.correction_reason
    assert result.diagnostics.final_status == "initial_returned_after_correction_failure"


def test_corrective_embedding_failure_still_raises_for_strict_evaluation_path():
    def fake_search(**_kwargs):
        return [
            _record(
                1,
                "Adjusted operating profit was RM 5,000.",
                hybrid_score=0.012,
                vector_score=0.24,
            )
        ]

    try:
        retrieve_with_correction(
            query="What were sales in 2024?",
            query_embedding=[0.1],
            search_fn=fake_search,
            embed_fn=lambda _query: (_ for _ in ()).throw(RuntimeError("embedding down")),
            filename="report.pdf",
            owner_user_id="owner-1",
            document_id="doc-1",
        )
    except RuntimeError as exc:
        assert str(exc) == "embedding down"
    else:
        raise AssertionError("strict corrective retrieval should propagate retry failures")


def test_initial_usable_partial_survives_empty_correction():
    search_calls = []

    def fake_search(**kwargs):
        search_calls.append(kwargs)
        if len(search_calls) == 1:
            return [
                _record(
                    1,
                    "Profit before taxation for 2024 was RM 5,000.",
                    hybrid_score=0.02,
                    vector_score=0.3,
                    keyword_rank=1,
                )
            ]
        return []

    result = retrieve_with_correction(
        query="How did profit before tax change from 2023 to 2024?",
        query_embedding=[0.1],
        search_fn=fake_search,
        embed_fn=lambda _query: [0.2],
        filename="report.pdf",
        owner_user_id="owner-1",
        document_id="doc-1",
    )

    assert len(search_calls) == 2
    assert result.results
    assert result.results[0]["retrieval_pass"] == "initial"
    assert result.final_validation.should_answer is True
    assert result.diagnostics.final_assessment_level == "usable_partial"


def test_initial_usable_partial_survives_corrective_search_error_for_chat_safety():
    search_calls = []

    def fake_search(**kwargs):
        search_calls.append(kwargs)
        if len(search_calls) == 1:
            return [
                _record(
                    1,
                    "Profit before taxation for 2024 was RM 5,000.",
                    hybrid_score=0.02,
                    vector_score=0.3,
                    keyword_rank=1,
                )
            ]
        raise RuntimeError("search down")

    result = retrieve_with_correction(
        query="How did profit before tax change from 2023 to 2024?",
        query_embedding=[0.1],
        search_fn=fake_search,
        embed_fn=lambda _query: [0.2],
        filename="report.pdf",
        owner_user_id="owner-1",
        document_id="doc-1",
        fallback_to_initial_on_correction_error=True,
    )

    assert len(search_calls) == 2
    assert result.results[0]["retrieval_pass"] == "initial"
    assert result.diagnostics.fallback_to_initial is True
    assert result.diagnostics.retry_count == MAX_CORRECTIVE_RETRIES
    assert result.final_validation.should_answer is True


def test_retry_count_never_exceeds_one():
    search_calls = []

    def fake_search(**kwargs):
        search_calls.append(kwargs)
        return [_record(1, "Revenue is mentioned without a figure.", hybrid_score=0.012, vector_score=0.24)]

    result = retrieve_with_correction(
        query="What were sales in 2024?",
        query_embedding=[0.1],
        search_fn=fake_search,
        embed_fn=lambda _query: [0.2],
        filename="report.pdf",
        owner_user_id="owner-1",
        document_id="doc-1",
    )

    assert len(search_calls) == 2
    assert result.diagnostics.retry_count == MAX_CORRECTIVE_RETRIES
    assert result.final_validation.should_answer is False


def test_unsupported_query_does_not_retry():
    search_calls = []

    def fake_search(**kwargs):
        search_calls.append(kwargs)
        return [_record(1, "Revenue was RM 10,000.", hybrid_score=0.04, keyword_rank=1)]

    result = retrieve_with_correction(
        query="What was EBITDA margin?",
        query_embedding=[0.1],
        search_fn=fake_search,
        embed_fn=lambda _query: (_ for _ in ()).throw(AssertionError("no retry")),
        filename="report.pdf",
        owner_user_id="owner-1",
        document_id="doc-1",
    )

    assert len(search_calls) == 1
    assert result.repair.repair_reason == "unsupported_metric_no_repair"
    assert result.diagnostics.correction_triggered is False


def test_merge_removes_duplicate_chunks_and_preserves_provenance():
    initial = [
        _record(1, "Heading.", hybrid_score=0.02),
        _record(2, "Revenue was RM 10,000.", hybrid_score=0.03),
    ]
    corrective = [
        _record(2, "Revenue was RM 10,000.", hybrid_score=0.04),
        _record(3, "Turnover was RM 10,000.", hybrid_score=0.035),
    ]

    merged = merge_retrieval_results(initial, corrective, top_k=5)

    assert [record["id"] for record in merged] == [2, 3, 1]
    assert merged[0]["retrieval_pass"] == "both"
    assert merged[0]["retrieval_passes"] == ["initial", "corrective"]
    assert merged[1]["retrieval_pass"] == "corrective"
    assert merged[2]["retrieval_pass"] == "initial"


def test_corrective_regression_trace_is_content_free_and_counts_candidate_paths():
    initial = [
        _record(1, "Heading.", hybrid_score=0.012, vector_rank=1),
        _record(2, "The lease note discusses office space.", hybrid_score=0.013, keyword_rank=1),
    ]
    corrective = [_record(2, "Revenue was RM 10,000.", hybrid_score=0.04, keyword_rank=1)]

    result = retrieve_with_correction(
        query="What were sales in 2024?",
        query_embedding=[0.1],
        search_fn=lambda **kwargs: initial if kwargs["query"] == "What were sales in 2024?" else corrective,
        embed_fn=lambda _query: [0.2],
        filename="report.pdf",
        owner_user_id="owner-1",
        document_id="doc-1",
    )

    trace = corrective_regression_trace(result)

    assert trace["baseline_like_path"]["rrf_result_count"] == 2
    assert trace["baseline_like_path"]["bm25_ranked_count"] == 1
    assert trace["baseline_like_path"]["vector_ranked_count"] == 1
    assert trace["corrective_production_path"]["correction_triggered"] is True
    assert trace["corrective_production_path"]["corrective_rrf_result_count"] == 1
    assert "Revenue was RM 10,000" not in str(trace)


def test_strategy_label_constant_is_corrective_hybrid_v2():
    assert CORRECTIVE_STRATEGY_LABEL == "corrective_hybrid_v2"


def _record(
    record_id: int,
    content: str,
    *,
    hybrid_score: float,
    keyword_rank: int | None = None,
    vector_rank: int | None = None,
    vector_score: float = 0.1,
) -> dict:
    record = {
        "id": record_id,
        "filename": "report.pdf",
        "document_id": "doc-1",
        "owner_user_id": "owner-1",
        "chunk_index": record_id,
        "page_number": 1,
        "char_start": 0,
        "char_end": 20,
        "content": content,
        "hybrid_score": hybrid_score,
        "vector_score": vector_score,
    }
    if keyword_rank is not None:
        record["keyword_rank"] = keyword_rank
        record["keyword_score"] = 1.0
    if vector_rank is not None:
        record["vector_rank"] = vector_rank
    return record
