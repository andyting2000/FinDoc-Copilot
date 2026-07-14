from __future__ import annotations

import json
from decimal import Decimal

import pytest

from app.evaluation.rag_evaluation import (
    CHUNKING_V2_STRATEGY_LABEL,
    CORRECTIVE_STRATEGY_LABEL,
    DEFAULT_STRATEGY_LABEL,
    FINAL_V84_STRATEGY_LABEL,
    CorrectiveProductionRetrievalAdapter,
    CorrectiveQueryEmbeddingCache,
    CorrectiveQueryEmbeddingCacheEntry,
    ProductionRetrievalAdapter,
    QueryEmbeddingCache,
    QueryEmbeddingCacheEntry,
    RagEvaluationBlocked,
    RagGoldCase,
    RetrievedEvidence,
    build_corrective_query_embedding_cache,
    build_query_embedding_cache,
    contains_decimal_value,
    embedding_config_fingerprint,
    embedding_config_metadata,
    evaluate_case,
    evaluate_rag_goldset,
    load_corrective_query_embedding_cache,
    load_goldset,
    load_query_embedding_cache,
    parse_decimal_value,
    query_hash,
    validate_corrective_query_embedding_cache,
    validate_query_embedding_cache,
    write_corrective_query_embedding_cache,
    write_reports,
    write_query_embedding_cache,
)
from app.services.corrective_retrieval import (
    QUERY_REPAIR_VERSION,
    query_repair_fingerprint,
    repair_financial_query,
)
from scripts.evaluate_rag import (
    _default_strategy_label,
    resolve_evaluation_owner_user_id,
    write_chunking_v2_comparison,
    write_final_v84_comparison,
)


def test_goldset_loads_curated_financial_cases():
    cases = load_goldset()

    assert len(cases) == 21
    assert len({case.id for case in cases}) == len(cases)
    assert {case.company_folder for case in cases} == {
        "bezlife-marketing-2024",
        "fine-batik-2024",
        "info-house-2024",
        "jconnector-2024",
        "Rahsia-Herbal-2024",
        "Shield-Plus-2024",
    }
    assert {
        "direct_metric_lookup",
        "terminology_mismatch",
        "comparative_year",
        "note_table",
        "exact_numeric_lookup",
        "balance_sheet",
        "profit_loss",
        "multi_evidence",
        "unsupported",
        "table_heavy",
    }.issubset({case.question_type for case in cases})


def test_goldset_validation_rejects_duplicate_case_ids(tmp_path):
    path = tmp_path / "goldset.json"
    path.write_text(
        json.dumps(
            [
                _case_payload("duplicate"),
                _case_payload("duplicate"),
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="unique"):
        load_goldset(path)


def test_recall_mrr_ndcg_and_financial_hits_are_deterministic():
    case = RagGoldCase.model_validate(
        _case_payload(
            "fine_revenue",
            expected_metric="revenue",
            expected_aliases=["revenue", "sales", "turnover"],
            expected_values=["6715", "56984"],
            expected_current_value="6715",
            expected_comparative_value="56984",
            expected_sections=["statement of comprehensive income"],
            expected_context_contains=["Turnover | 10 | 6,715 | 56,984"],
            expected_row_labels=["Turnover"],
            expected_source_types=["deterministic_table"],
            expected_pages=[14],
        )
    )
    retrieved = [
        RetrievedEvidence(
            rank=1,
            content="Administrative expenses were disclosed elsewhere.",
            chunk_id="wrong",
            document_name="FINE BATIK SDN BHD.pdf",
            page_number=2,
        ),
        RetrievedEvidence(
            rank=2,
            content="Turnover | 10 | 6,715 | 56,984",
            chunk_id="right",
            document_name="FINE BATIK SDN BHD.pdf",
            page_number=14,
            section_heading="STATEMENT OF COMPREHENSIVE INCOME",
            source_type="deterministic_table",
            table_index=5,
            scores={"hybrid_score": 0.42},
        ),
    ]

    result = evaluate_case(case, retrieved, top_k=5, strategy_label="dense_baseline")

    assert result.recall_at_k is True
    assert result.recall_by_k == {"1": False, "3": True, "5": True}
    assert result.reciprocal_rank == 0.5
    assert result.ndcg_at_k == pytest.approx(1 / 1.5849625007)
    assert result.evidence_hit_at_k is True
    assert result.metric_hit_at_k is True
    assert result.value_hit_at_k is True
    assert result.current_year_value_hit_at_k is True
    assert result.comparative_year_value_hit_at_k is True
    assert result.section_hit_at_k is True
    assert result.table_evidence_hit_at_k is True
    assert result.document_hit_at_k is True
    assert result.page_hit_at_k is True
    assert result.passed is True


def test_ndcg_perfect_and_reversed_explicit_rankings_are_bounded():
    case = RagGoldCase.model_validate(
        _case_payload(
            "graded_ranking",
            graded_relevance={"best": 3, "relevant": 1},
        )
    )
    perfect = evaluate_case(
        case,
        [
            RetrievedEvidence(rank=1, content="best", chunk_id="best"),
            RetrievedEvidence(rank=2, content="relevant", chunk_id="relevant"),
        ],
    )
    reversed_ranking = evaluate_case(
        case,
        [
            RetrievedEvidence(rank=1, content="relevant", chunk_id="relevant"),
            RetrievedEvidence(rank=2, content="best", chunk_id="best"),
        ],
    )

    assert perfect.ndcg_at_k == 1.0
    assert 0.0 <= reversed_ranking.ndcg_at_k < 1.0


def test_ndcg_no_relevance_is_zero_and_multiple_relevant_chunks_stay_bounded():
    no_relevance_case = RagGoldCase.model_validate(_case_payload("no_relevance"))
    no_relevance = evaluate_case(
        no_relevance_case,
        [RetrievedEvidence(rank=1, content="Unrelated disclosure.", chunk_id="wrong")],
    )
    multiple_relevant_case = RagGoldCase.model_validate(
        _case_payload(
            "multiple_relevant",
            graded_relevance={"first": 3, "second": 2},
        )
    )
    multiple_relevant = evaluate_case(
        multiple_relevant_case,
        [
            RetrievedEvidence(rank=1, content="first", chunk_id="first"),
            RetrievedEvidence(rank=2, content="second", chunk_id="second"),
            RetrievedEvidence(rank=3, content="duplicate", chunk_id="first"),
        ],
    )

    assert no_relevance.ndcg_at_k == 0.0
    assert 0.0 <= multiple_relevant.ndcg_at_k <= 1.0


def test_ndcg_aggregate_and_unsupported_safety_are_reported_separately():
    answerable = RagGoldCase.model_validate(
        _case_payload("answerable", graded_relevance={"right": 1})
    )
    unsupported = RagGoldCase.model_validate(
        _case_payload("unsupported", unsupported_expected=True, question_type="unsupported")
    )

    summary, results = evaluate_rag_goldset(
        [answerable, unsupported],
        lambda case, _top_k: [
            RetrievedEvidence(
                rank=1,
                content="Revenue | 1,300" if case.id == "answerable" else "No EBITDA reported.",
                chunk_id="right" if case.id == "answerable" else "unrelated",
                document_name=case.document_name,
            )
        ],
    )

    assert results[1].recall_at_k is False
    assert results[1].passed is True
    assert summary.answerable_case_count == 1
    assert summary.answerable_recall_at_5 == 1.0
    assert summary.unsupported_safety_case_count == 1
    assert summary.unsupported_safety_pass_rate == 1.0
    assert 0.0 <= summary.mean_ndcg_at_k <= 1.0


def test_current_and_comparative_values_are_not_collapsed():
    case = RagGoldCase.model_validate(
        _case_payload(
            "fine_revenue_current_only",
            expected_metric="revenue",
            expected_aliases=["turnover"],
            expected_values=["6715", "56984"],
            expected_current_value="6715",
            expected_comparative_value="56984",
        )
    )
    retrieved = [
        RetrievedEvidence(
            rank=1,
            content="Turnover | 10 | 6,715 |",
            document_name="FINE BATIK SDN BHD.pdf",
        )
    ]

    result = evaluate_case(case, retrieved, top_k=5)

    assert result.value_hit_at_k is True
    assert result.current_year_value_hit_at_k is True
    assert result.comparative_year_value_hit_at_k is False
    assert "comparative_year_value_hit_at_k" in result.failed_metrics


def test_decimal_normalization_is_conservative_and_decimal_safe():
    assert parse_decimal_value("RM 1,300") == Decimal("1300")
    assert parse_decimal_value("MYR 1 300") == Decimal("1300")
    assert parse_decimal_value("(392,608)") == Decimal("-392608")
    assert parse_decimal_value("-23,562") == Decimal("-23562")
    assert parse_decimal_value("\u221223,562") == Decimal("-23562")
    assert contains_decimal_value("Accumulated losses | (392,608)", "-392608")
    assert contains_decimal_value("Accruals | RM 1,300 | 1,600", "1300")
    assert not contains_decimal_value("Accruals were 1.3 million", "1300")


def test_document_and_page_hits_are_secondary_but_reported():
    case = RagGoldCase.model_validate(
        _case_payload(
            "wrong_doc",
            expected_metric="cash",
            expected_values=["821"],
            expected_pages=[13],
        )
    )
    result = evaluate_case(
        case,
        [
            RetrievedEvidence(
                rank=1,
                content="Bank balances | 821 | 81",
                document_name="Different.pdf",
                page_number=99,
            )
        ],
        top_k=5,
    )

    assert result.value_hit_at_k is True
    assert result.document_hit_at_k is False
    assert result.page_hit_at_k is False
    assert "document_hit_at_k" in result.failed_metrics
    assert "page_hit_at_k" in result.failed_metrics


def test_evaluate_goldset_uses_mocked_retriever_and_summarizes_by_type():
    case = RagGoldCase.model_validate(
        _case_payload(
            "summary_case",
            question_type="table_heavy",
            expected_metric="accruals",
            expected_aliases=["accruals"],
            expected_values=["1300"],
            expected_source_types=["deterministic_table"],
        )
    )
    calls = []

    def retriever(gold_case: RagGoldCase, top_k: int):
        calls.append((gold_case.id, top_k))
        return [
            {
                "content": "Accruals | 1,300 | 1,600",
                "filename": gold_case.document_name,
                "page_number": 15,
                "source_type": "deterministic_table",
                "table_index": 2,
                "hybrid_score": 0.9,
            }
        ]

    summary, results = evaluate_rag_goldset(
        [case],
        retriever,
        top_k=5,
        strategy_label="dense_baseline",
    )

    assert calls == [("summary_case", 5)]
    assert summary.status == "completed"
    assert summary.strategy_label == "dense_baseline"
    assert summary.case_count == 1
    assert summary.recall_at_1 == 1.0
    assert summary.mrr == 1.0
    assert summary.table_evidence_hit_rate_at_k == 1.0
    assert summary.breakdown_by_question_type["table_heavy"]["case_count"] == 1
    assert results[0].retrieved_scores == [{"hybrid_score": 0.9}]


def test_report_json_markdown_and_cases_jsonl_are_generated(tmp_path):
    case = RagGoldCase.model_validate(
        _case_payload(
            "report_case",
            expected_metric="revenue",
            expected_aliases=["revenue"],
            expected_values=["25258"],
        )
    )

    summary, results = evaluate_rag_goldset(
        [case],
        lambda gold_case, _top_k: [
            RetrievedEvidence(
                rank=1,
                content="Revenue | 25,258 | 26,933",
                document_name=gold_case.document_name,
            )
        ],
        top_k=5,
        strategy_label=DEFAULT_STRATEGY_LABEL,
        output_dir=str(tmp_path),
    )
    write_reports(tmp_path, summary, results)

    summary_json = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    cases_lines = (tmp_path / "cases.jsonl").read_text(encoding="utf-8").splitlines()
    summary_md = (tmp_path / "summary.md").read_text(encoding="utf-8")

    assert summary_json["status"] == "completed"
    assert summary_json["strategy_label"] == DEFAULT_STRATEGY_LABEL
    assert len(cases_lines) == 1
    assert json.loads(cases_lines[0])["case_id"] == "report_case"
    assert "Financial RAG Evaluation Summary" in summary_md
    assert "Recall@5" in summary_md


def test_query_embedding_cache_serializes_and_deserializes(tmp_path):
    case = RagGoldCase.model_validate(_case_payload("cache_case"))
    vector = _embedding([0.1, 0.2, 0.3])
    cache = _cache_for_cases([case], vector)
    path = tmp_path / "query_embedding_cache.json"

    write_query_embedding_cache(path, cache)
    loaded = load_query_embedding_cache(path, [case])

    assert loaded.schema_version == 1
    assert loaded.model_fingerprint == embedding_config_fingerprint()
    assert loaded.embedding_for_case(case) == vector


def test_query_embedding_cache_rejects_model_fingerprint_mismatch():
    case = RagGoldCase.model_validate(_case_payload("fingerprint_case"))
    cache = _cache_for_cases([case], _embedding([0.1, 0.2, 0.3])).model_copy(
        update={"model_fingerprint": "stale"}
    )

    with pytest.raises(RagEvaluationBlocked, match="fingerprint"):
        validate_query_embedding_cache(cache, [case])


def test_query_embedding_cache_rejects_dimension_mismatch():
    case = RagGoldCase.model_validate(_case_payload("dimension_case"))
    cache = _cache_for_cases([case], _embedding([0.1, 0.2, 0.3])).model_copy(
        update={"embedding_dimension": 999}
    )

    with pytest.raises(RagEvaluationBlocked, match="dimension"):
        validate_query_embedding_cache(cache, [case])


def test_query_embedding_cache_rejects_stale_question_hash():
    case = RagGoldCase.model_validate(_case_payload("stale_case"))
    changed = case.model_copy(update={"question": "What changed?"})
    cache = _cache_for_cases([case], _embedding([0.1, 0.2, 0.3]))

    with pytest.raises(RagEvaluationBlocked, match="stale"):
        validate_query_embedding_cache(cache, [changed])


def test_build_query_embedding_cache_requires_explicit_external_opt_in(monkeypatch, tmp_path):
    from app.core.config import settings

    monkeypatch.setattr(settings, "E2E_TEST_MODE", False)
    case = RagGoldCase.model_validate(_case_payload("external_opt_in_case"))

    with pytest.raises(RagEvaluationBlocked, match="allow-external-embedding"):
        build_query_embedding_cache([case], tmp_path / "cache.json")


def test_build_query_embedding_cache_writes_vectors_only_with_opt_in(monkeypatch, tmp_path):
    from app.core.config import settings

    monkeypatch.setattr(settings, "EMBEDDING_DIM", 3)
    monkeypatch.setattr(settings, "EMBEDDING_DIMENSION", 3)
    monkeypatch.setattr(
        "app.services.embedding_service.embed_text",
        lambda _text: [0.1, 0.2, 0.3],
    )
    case = RagGoldCase.model_validate(_case_payload("build_cache_case"))

    cache = build_query_embedding_cache(
        [case],
        tmp_path / "cache.json",
        allow_external_embedding=True,
    )

    assert len(cache.entries) == 1
    assert cache.entries[0].case_id == "build_cache_case"
    assert cache.entries[0].question == case.question
    assert cache.entries[0].query_hash == query_hash(case.question)
    assert cache.entries[0].embedding == [0.1, 0.2, 0.3]


def test_missing_query_embedding_cache_fails_clearly_in_offline_mode(tmp_path):
    case = RagGoldCase.model_validate(_case_payload("missing_cache_case"))

    with pytest.raises(RagEvaluationBlocked, match="Query embedding cache is missing"):
        load_query_embedding_cache(tmp_path / "missing.json", [case])


def test_corrective_query_embedding_cache_serializes_and_deserializes(tmp_path):
    case = RagGoldCase.model_validate(
        _case_payload("corrective_cache_case", question="What were sales in 2024?")
    )
    vector = _embedding([0.7, 0.8, 0.9])
    cache = _corrective_cache_for_cases([case], vector)
    path = tmp_path / "corrective_query_embedding_cache.json"

    write_corrective_query_embedding_cache(path, cache)
    loaded = load_corrective_query_embedding_cache(path, [case])

    repair = repair_financial_query(case.question)
    assert loaded.schema_version == 1
    assert loaded.embedding_for_case(case, repair) == vector


def test_corrective_query_embedding_cache_rejects_repair_fingerprint_mismatch():
    case = RagGoldCase.model_validate(
        _case_payload("corrective_fingerprint_case", question="What were sales in 2024?")
    )
    cache = _corrective_cache_for_cases([case], _embedding([0.1, 0.2, 0.3]))
    stale = cache.model_copy(
        update={
            "entries": [
                cache.entries[0].model_copy(update={"repair_fingerprint": "stale"})
            ]
        }
    )

    with pytest.raises(RagEvaluationBlocked, match="repair fingerprint"):
        validate_corrective_query_embedding_cache(stale, [case])


def test_corrective_query_embedding_cache_rejects_repaired_query_hash_mismatch():
    case = RagGoldCase.model_validate(
        _case_payload("corrective_hash_case", question="What were sales in 2024?")
    )
    cache = _corrective_cache_for_cases([case], _embedding([0.1, 0.2, 0.3]))
    stale = cache.model_copy(
        update={
            "entries": [
                cache.entries[0].model_copy(update={"repaired_query_hash": "stale"})
            ]
        }
    )

    with pytest.raises(RagEvaluationBlocked, match="repaired query changed"):
        validate_corrective_query_embedding_cache(stale, [case])


def test_corrective_query_embedding_cache_rejects_model_dimension_mismatch():
    case = RagGoldCase.model_validate(
        _case_payload("corrective_dimension_case", question="What were sales in 2024?")
    )
    cache = _corrective_cache_for_cases([case], _embedding([0.1, 0.2, 0.3]))
    stale = cache.model_copy(update={"embedding_dimension": 999})

    with pytest.raises(RagEvaluationBlocked, match="dimension"):
        validate_corrective_query_embedding_cache(stale, [case])


def test_build_corrective_query_embedding_cache_requires_explicit_external_opt_in(
    monkeypatch,
    tmp_path,
):
    from app.core.config import settings

    monkeypatch.setattr(settings, "E2E_TEST_MODE", False)
    case = RagGoldCase.model_validate(
        _case_payload("corrective_external_case", question="What were sales in 2024?")
    )

    with pytest.raises(RagEvaluationBlocked, match="allow-external-embedding"):
        build_corrective_query_embedding_cache([case], tmp_path / "cache.json")


def test_corrective_offline_adapter_uses_cached_vectors_without_embedding_service(
    monkeypatch,
):
    case = RagGoldCase.model_validate(
        _case_payload("corrective_offline_case", question="What were sales in 2024?")
    )
    original_vector = _embedding([0.1, 0.2, 0.3])
    corrective_vector = _embedding([0.7, 0.8, 0.9])
    original_cache = _cache_for_cases([case], original_vector)
    corrective_cache = _corrective_cache_for_cases([case], corrective_vector)
    calls = []

    def fail_embed(_text):
        raise AssertionError("embedding service must not be called")

    def fake_hybrid_search(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            return [
                {
                    "id": 1,
                    "content": "The lease footnote discusses office space.",
                    "filename": case.document_name,
                    "document_id": "doc-1",
                    "chunk_index": 1,
                    "page_number": 1,
                    "hybrid_score": 0.01,
                    "vector_score": 0.1,
                }
            ]
        return [
            {
                "id": 2,
                "content": "Revenue and turnover were RM 6,715.",
                "filename": case.document_name,
                "document_id": "doc-1",
                "chunk_index": 2,
                "page_number": 2,
                "hybrid_score": 0.04,
                "keyword_rank": 1,
                "keyword_score": 1.0,
                "vector_score": 0.8,
            }
        ]

    monkeypatch.setattr("app.services.embedding_service.embed_text", fail_embed)
    monkeypatch.setattr("app.db.vector_store.search_hybrid_chunk_records", fake_hybrid_search)

    adapter = CorrectiveProductionRetrievalAdapter(
        owner_user_id="user-1",
        query_embedding_cache=original_cache,
        corrective_query_embedding_cache=corrective_cache,
        offline=True,
        resolve_documents=False,
    )
    results = adapter(case, top_k=5)

    assert len(calls) == 2
    assert calls[0]["query_embedding"] == original_vector
    assert calls[1]["query_embedding"] == corrective_vector
    assert "turnover" in calls[1]["query"]
    assert calls[1]["owner_user_id"] == "user-1"
    assert results[0].retrieval_passes == ["corrective"]
    assert results[0].scores["corrective_fusion_score"] > 0


def test_offline_cached_embedding_path_does_not_call_embedding_service(monkeypatch):
    case = RagGoldCase.model_validate(_case_payload("cached_path_case"))
    vector = _embedding([0.1, 0.2, 0.3])
    cache = _cache_for_cases([case], vector)
    calls = []

    def fail_embed(_text):
        raise AssertionError("embedding service must not be called")

    def fake_hybrid_search(**kwargs):
        calls.append(kwargs)
        return [
            {
                "content": "Revenue | 1,300",
                "filename": case.document_name,
                "document_id": "doc-1",
                "chunk_index": 4,
                "page_number": 8,
                "char_start": 10,
                "char_end": 30,
                "hybrid_score": 0.4,
            }
        ]

    monkeypatch.setattr("app.services.embedding_service.embed_text", fail_embed)
    monkeypatch.setattr("app.db.vector_store.search_hybrid_chunk_records", fake_hybrid_search)

    adapter = ProductionRetrievalAdapter(
        owner_user_id="user-1",
        query_embedding_cache=cache,
        offline=True,
        resolve_documents=False,
    )
    results = adapter(case, top_k=5)

    assert len(results) == 1
    assert calls == [
        {
            "query": case.question,
            "query_embedding": vector,
            "filename": case.document_name,
            "top_k": 5,
            "owner_user_id": "user-1",
            "document_id": "",
        }
    ]


def test_offline_cached_embedding_reuses_hybrid_retrieval_with_original_query(monkeypatch):
    case = RagGoldCase.model_validate(
        _case_payload("hybrid_reuse_case", question="What were sales in 2024?")
    )
    vector = _embedding([0.4, 0.5, 0.6])
    cache = _cache_for_cases([case], vector)
    captured = {}

    def fake_hybrid_search(**kwargs):
        captured.update(kwargs)
        return []

    monkeypatch.setattr("app.db.vector_store.search_hybrid_chunk_records", fake_hybrid_search)

    adapter = ProductionRetrievalAdapter(
        owner_user_id="user-1",
        query_embedding_cache=cache,
        offline=True,
        resolve_documents=False,
    )
    adapter(case, top_k=3)

    assert captured["query"] == "What were sales in 2024?"
    assert captured["query_embedding"] == vector
    assert captured["top_k"] == 3
    assert captured["owner_user_id"] == "user-1"


def test_missing_owner_scope_blocks_safely_with_cached_query_embedding():
    case = RagGoldCase.model_validate(_case_payload("missing_owner_case"))
    cache = _cache_for_cases([case], _embedding([0.1, 0.2, 0.3]))
    adapter = ProductionRetrievalAdapter(
        query_embedding_cache=cache,
        offline=True,
        resolve_documents=False,
    )

    with pytest.raises(RagEvaluationBlocked, match="owner_user_id"):
        adapter(case, top_k=5)


def test_expected_document_resolution_is_owner_scoped(monkeypatch):
    case = RagGoldCase.model_validate(_case_payload("owner_scoped_document_case"))
    cache = _cache_for_cases([case], _embedding([0.1, 0.2, 0.3]))
    requested_owners = []
    captured = {}

    def fake_list_documents(owner_user_id):
        requested_owners.append(owner_user_id)
        return [
            {
                "document_id": "doc-owner-a",
                "owner_user_id": owner_user_id,
                "filename": case.document_name,
                "status": "indexed",
            }
        ]

    def fake_hybrid_search(**kwargs):
        captured.update(kwargs)
        return [
            {
                "content": "Revenue | 1,300",
                "filename": case.document_name,
                "document_id": "doc-owner-a",
                "chunk_index": 1,
            }
        ]

    monkeypatch.setattr("app.db.document_store.list_documents", fake_list_documents)
    monkeypatch.setattr("app.db.vector_store.count_chunks_by_document", lambda *_args: 3)
    monkeypatch.setattr("app.db.vector_store.search_hybrid_chunk_records", fake_hybrid_search)

    adapter = ProductionRetrievalAdapter(
        owner_user_id="owner-a",
        query_embedding_cache=cache,
        offline=True,
    )
    results = adapter(case, top_k=5)

    assert requested_owners == ["owner-a"]
    assert captured["owner_user_id"] == "owner-a"
    assert captured["document_id"] == "doc-owner-a"
    assert results[0].document_id == "doc-owner-a"


def test_duplicate_document_matches_are_blocked(monkeypatch):
    case = RagGoldCase.model_validate(_case_payload("duplicate_document_case"))
    cache = _cache_for_cases([case], _embedding([0.1, 0.2, 0.3]))

    monkeypatch.setattr(
        "app.db.document_store.list_documents",
        lambda _owner_user_id: [
            {"document_id": "doc-1", "filename": case.document_name, "status": "indexed"},
            {"document_id": "doc-2", "filename": case.document_name, "status": "indexed"},
        ],
    )
    adapter = ProductionRetrievalAdapter(
        owner_user_id="owner-a",
        query_embedding_cache=cache,
        offline=True,
    )

    with pytest.raises(RagEvaluationBlocked, match="duplicate_document_match"):
        adapter(case, top_k=5)


def test_nonindexed_document_match_is_blocked(monkeypatch):
    case = RagGoldCase.model_validate(_case_payload("nonindexed_document_case"))
    cache = _cache_for_cases([case], _embedding([0.1, 0.2, 0.3]))

    monkeypatch.setattr(
        "app.db.document_store.list_documents",
        lambda _owner_user_id: [
            {"document_id": "doc-1", "filename": case.document_name, "status": "processing"}
        ],
    )
    adapter = ProductionRetrievalAdapter(
        owner_user_id="owner-a",
        query_embedding_cache=cache,
        offline=True,
    )

    with pytest.raises(RagEvaluationBlocked, match="document_status_not_indexed"):
        adapter(case, top_k=5)


def test_indexed_document_without_vectors_is_blocked(monkeypatch):
    case = RagGoldCase.model_validate(_case_payload("no_vectors_case"))
    cache = _cache_for_cases([case], _embedding([0.1, 0.2, 0.3]))

    monkeypatch.setattr(
        "app.db.document_store.list_documents",
        lambda _owner_user_id: [
            {"document_id": "doc-1", "filename": case.document_name, "status": "indexed"}
        ],
    )
    monkeypatch.setattr("app.db.vector_store.count_chunks_by_document", lambda *_args: 0)
    adapter = ProductionRetrievalAdapter(
        owner_user_id="owner-a",
        query_embedding_cache=cache,
        offline=True,
    )

    with pytest.raises(RagEvaluationBlocked, match="no_vectors_for_document"):
        adapter(case, top_k=5)


def test_owner_email_resolves_through_registered_user_store(monkeypatch):
    monkeypatch.setattr(
        "app.db.user_store.list_users",
        lambda: [{"user_id": "user-1", "username": "owner@example.com"}],
    )

    assert (
        resolve_evaluation_owner_user_id(owner_email=" Owner@Example.COM ")
        == "user-1"
    )
    assert resolve_evaluation_owner_user_id(owner_user_id=" user-2 ") == "user-2"


def test_owner_email_rejects_missing_and_duplicate_resolution(monkeypatch):
    monkeypatch.setattr("app.db.user_store.list_users", lambda: [])
    with pytest.raises(RagEvaluationBlocked, match="not found"):
        resolve_evaluation_owner_user_id(owner_email="missing@example.com")

    monkeypatch.setattr(
        "app.db.user_store.list_users",
        lambda: [
            {"user_id": "user-1", "username": "owner@example.com"},
            {"user_id": "user-2", "username": "owner@example.com"},
        ],
    )
    with pytest.raises(RagEvaluationBlocked, match="ambiguously"):
        resolve_evaluation_owner_user_id(owner_email="owner@example.com")


def test_owner_user_id_and_owner_email_together_are_rejected():
    with pytest.raises(RagEvaluationBlocked, match="either --owner-user-id or --owner-email"):
        resolve_evaluation_owner_user_id(
            owner_user_id="user-1",
            owner_email="owner@example.com",
        )


def test_blocked_cases_are_reported_without_fake_metrics():
    good_case = RagGoldCase.model_validate(
        _case_payload("good_case", expected_metric="revenue", expected_values=["1300"])
    )
    blocked_case = RagGoldCase.model_validate(_case_payload("blocked_case"))

    def retriever(case: RagGoldCase, _top_k: int):
        if case.id == "blocked_case":
            raise RagEvaluationBlocked("indexed document missing")
        return [
            RetrievedEvidence(
                rank=1,
                content="Revenue | 1,300",
                document_name=case.document_name,
            )
        ]

    summary, results = evaluate_rag_goldset(
        [good_case, blocked_case],
        retriever,
        top_k=5,
        strategy_label=DEFAULT_STRATEGY_LABEL,
    )

    assert summary.status == "partial"
    assert summary.case_count == 2
    assert summary.evaluated_case_count == 1
    assert summary.blocked_case_count == 1
    assert summary.recall_at_5 == 1.0
    assert results[1].status == "blocked"
    assert results[1].blocker == "indexed document missing"


def test_strategy_label_remains_current_hybrid_baseline():
    assert DEFAULT_STRATEGY_LABEL == "current_hybrid_rrf_bm25_vector"


def test_chunking_v2_strategy_label_is_separate_from_feature_83_baseline():
    assert CHUNKING_V2_STRATEGY_LABEL == "hybrid_rrf_chunking_v2"
    assert _default_strategy_label(corrective=False, chunking_v2=True) == CHUNKING_V2_STRATEGY_LABEL
    assert _default_strategy_label(corrective=False, chunking_v2=False) == DEFAULT_STRATEGY_LABEL
    assert _default_strategy_label(corrective=True, chunking_v2=True) == FINAL_V84_STRATEGY_LABEL


def test_production_adapter_blocks_before_external_embedding_calls(monkeypatch):
    from app.core.config import settings

    monkeypatch.setattr(settings, "E2E_TEST_MODE", False)
    adapter = ProductionRetrievalAdapter()
    case = RagGoldCase.model_validate(_case_payload("blocked"))

    with pytest.raises(RagEvaluationBlocked, match="Live embedding calls are disabled"):
        adapter(case, top_k=5)


def test_evaluation_module_does_not_import_llm_or_azure_services():
    import app.evaluation.rag_evaluation as rag_evaluation

    source_names = set(rag_evaluation.__dict__)

    assert "stream_answer" not in source_names
    assert "AzureDocumentIntelligenceParser" not in source_names


def test_chunking_v2_comparison_writes_separate_report_names(tmp_path):
    baseline_case = RagGoldCase.model_validate(_case_payload("baseline_compare"))
    baseline_summary, _baseline_results = evaluate_rag_goldset(
        [baseline_case],
        lambda gold_case, _top_k: [
            RetrievedEvidence(
                rank=1,
                content="Revenue | 1,300",
                document_name=gold_case.document_name,
            )
        ],
        strategy_label=DEFAULT_STRATEGY_LABEL,
    )
    baseline_path = tmp_path / "baseline_summary.json"
    baseline_path.write_text(baseline_summary.model_dump_json(), encoding="utf-8")

    chunking_summary = baseline_summary.model_copy(
        update={"strategy_label": CHUNKING_V2_STRATEGY_LABEL}
    )
    output_dir = tmp_path / "comparison"

    write_chunking_v2_comparison(
        baseline_summary_path=baseline_path,
        chunking_v2_summary=chunking_summary,
        output_dir=output_dir,
    )

    assert (output_dir / "chunking_v2_summary.json").exists()
    assert (output_dir / "chunking_v2_summary.md").exists()
    assert not (output_dir / "feature_84_summary.json").exists()


def test_final_v84_comparison_reports_answerable_and_unsupported_cohorts(tmp_path):
    baseline_case = RagGoldCase.model_validate(_case_payload("final_compare"))
    baseline_summary, _ = evaluate_rag_goldset(
        [baseline_case],
        lambda gold_case, _top_k: [
            RetrievedEvidence(
                rank=1,
                content="Revenue | 1,300",
                document_name=gold_case.document_name,
            )
        ],
        strategy_label=DEFAULT_STRATEGY_LABEL,
    )
    baseline_path = tmp_path / "baseline_summary.json"
    baseline_path.write_text(baseline_summary.model_dump_json(), encoding="utf-8")
    final_summary = baseline_summary.model_copy(
        update={
            "strategy_label": FINAL_V84_STRATEGY_LABEL,
            "strategy_metadata": ["corrective", "chunking_v2"],
            "answerable_case_count": 20,
            "answerable_recall_at_5": 0.9,
            "unsupported_safety_case_count": 1,
            "unsupported_safety_pass_count": 1,
            "unsupported_safety_pass_rate": 1.0,
        }
    )
    output_dir = tmp_path / "comparison" / "final_v84"

    write_final_v84_comparison(
        baseline_summary_path=baseline_path,
        final_summary=final_summary,
        output_dir=output_dir,
    )

    payload = json.loads((output_dir / "final_v84_summary.json").read_text(encoding="utf-8"))
    assert payload["final_v84_strategy_metadata"] == ["corrective", "chunking_v2"]
    assert payload["answerable_case_count"] == 20
    assert payload["unsupported_safety_pass_rate"] == 1.0
    assert (output_dir / "final_v84_summary.md").exists()


def _case_payload(case_id: str, **overrides):
    payload = {
        "id": case_id,
        "company_folder": "fine-batik-2024",
        "document_name": "FINE BATIK SDN BHD.pdf",
        "question": "What was the financial metric?",
        "question_type": "direct_metric_lookup",
    }
    payload.update(overrides)
    return payload


def _cache_for_cases(cases: list[RagGoldCase], embedding: list[float]) -> QueryEmbeddingCache:
    metadata = embedding_config_metadata()
    return QueryEmbeddingCache(
        schema_version=1,
        embedding_provider=str(metadata["embedding_provider"]),
        embedding_model=str(metadata["embedding_model"]),
        embedding_dimension=len(embedding),
        model_fingerprint=embedding_config_fingerprint(metadata),
        created_at="2026-07-04T00:00:00+00:00",
        entries=[
            QueryEmbeddingCacheEntry(
                case_id=case.id,
                question=case.question,
                query_hash=query_hash(case.question),
                embedding=embedding,
            )
            for case in cases
        ],
    )


def _corrective_cache_for_cases(
    cases: list[RagGoldCase],
    embedding: list[float],
) -> CorrectiveQueryEmbeddingCache:
    metadata = embedding_config_metadata()
    entries = []
    for case in cases:
        repair = repair_financial_query(case.question)
        if not repair.repair_applied:
            continue
        entries.append(
            CorrectiveQueryEmbeddingCacheEntry(
                case_id=case.id,
                original_question=case.question,
                original_query_hash=query_hash(case.question),
                repaired_query=repair.repaired_query,
                repaired_query_hash=query_hash(repair.repaired_query),
                repair_fingerprint=repair.repair_fingerprint,
                embedding=embedding,
            )
        )
    return CorrectiveQueryEmbeddingCache(
        schema_version=1,
        embedding_provider=str(metadata["embedding_provider"]),
        embedding_model=str(metadata["embedding_model"]),
        embedding_dimension=len(embedding),
        model_fingerprint=embedding_config_fingerprint(metadata),
        query_repair_version=QUERY_REPAIR_VERSION,
        query_repair_version_fingerprint=query_repair_fingerprint(),
        created_at="2026-07-04T00:00:00+00:00",
        entries=entries,
    )


def _embedding(prefix: list[float]) -> list[float]:
    dimension = int(embedding_config_metadata()["embedding_dimension"])
    if len(prefix) > dimension:
        return prefix[:dimension]
    return prefix + [0.0] * (dimension - len(prefix))
