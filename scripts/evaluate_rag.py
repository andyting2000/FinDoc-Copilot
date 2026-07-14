from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.evaluation.rag_evaluation import (  # noqa: E402
    CHUNKING_V2_STRATEGY_LABEL,
    CORRECTIVE_STRATEGY_LABEL,
    DEFAULT_CORRECTIVE_QUERY_EMBEDDING_CACHE_PATH,
    DEFAULT_GOLDSET_PATH,
    DEFAULT_QUERY_EMBEDDING_CACHE_PATH,
    DEFAULT_STRATEGY_LABEL,
    DEFAULT_TOP_K,
    FINAL_V84_STRATEGY_LABEL,
    CorrectiveProductionRetrievalAdapter,
    ProductionRetrievalAdapter,
    RagEvaluationBlocked,
    RagEvaluationSummary,
    build_blocked_summary,
    build_corrective_query_embedding_cache,
    build_query_embedding_cache,
    evaluate_rag_goldset,
    filter_goldset,
    load_corrective_query_embedding_cache,
    load_goldset,
    load_query_embedding_cache,
    write_reports,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run deterministic retrieval-only financial RAG evaluation."
    )
    parser.add_argument("--goldset", default=str(DEFAULT_GOLDSET_PATH))
    parser.add_argument("--output-dir")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        default=True,
        help="Evaluate retrieval only. LLM generation is intentionally unsupported.",
    )
    parser.add_argument("--company-folder")
    parser.add_argument("--case-id")
    parser.add_argument("--owner-user-id")
    parser.add_argument("--owner-email")
    parser.add_argument("--query-embedding-cache")
    parser.add_argument("--corrective-query-embedding-cache")
    parser.add_argument(
        "--build-query-embedding-cache",
        action="store_true",
        help="Build the local gold-query embedding cache and exit.",
    )
    parser.add_argument(
        "--build-corrective-query-embedding-cache",
        action="store_true",
        help="Build the local repaired-query embedding cache and exit.",
    )
    parser.add_argument(
        "--use-query-embedding-cache",
        action="store_true",
        help="Use cached production-model query embeddings for retrieval.",
    )
    parser.add_argument(
        "--use-corrective-query-embedding-cache",
        action="store_true",
        help="Use cached repaired-query embeddings for corrective retrieval.",
    )
    parser.add_argument(
        "--allow-external-embedding",
        action="store_true",
        help="Explicitly allow production embedding calls when building the cache.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Refuse live embedding calls; requires --use-query-embedding-cache.",
    )
    parser.add_argument(
        "--corrective",
        action="store_true",
        help="Evaluate the corrective_hybrid_v2 one-retry retrieval strategy.",
    )
    parser.add_argument(
        "--chunking-v2",
        action="store_true",
        help="Evaluate current hybrid retrieval against a chunking_v2 index.",
    )
    parser.add_argument(
        "--baseline-summary",
        default="reports/rag_eval/summary.json",
        help="Feature #83 baseline summary used for corrective comparison.",
    )
    parser.add_argument(
        "--comparison-output-dir",
        default="reports/rag_eval_comparison",
        help="Directory for Feature #84 before/after comparison reports.",
    )
    parser.add_argument("--json", action="store_true", help="Write JSON outputs.")
    parser.add_argument("--markdown", action="store_true", help="Write Markdown output.")
    parser.add_argument("--strategy-label")
    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top-k must be >= 1")
    if args.owner_user_id and args.owner_email:
        parser.error("Use either --owner-user-id or --owner-email, not both.")
    write_json = args.json or not args.markdown
    write_markdown = args.markdown or not args.json
    strategy_label = args.strategy_label or _default_strategy_label(
        corrective=args.corrective,
        chunking_v2=args.chunking_v2,
    )
    output_dir = args.output_dir or (
        "reports/rag_eval_final_v84"
        if args.corrective and args.chunking_v2
        else
        "reports/rag_eval_corrective"
        if args.corrective
        else "reports/rag_eval_chunking_v2"
        if args.chunking_v2
        else "reports/rag_eval"
    )

    cases = filter_goldset(
        load_goldset(args.goldset),
        company_folder=args.company_folder,
        case_id=args.case_id,
    )
    try:
        owner_user_id = resolve_evaluation_owner_user_id(
            owner_user_id=args.owner_user_id,
            owner_email=args.owner_email,
        )
    except RagEvaluationBlocked as exc:
        summary = build_blocked_summary(
            blocker=str(exc),
            strategy_label=strategy_label,
            strategy_metadata=_strategy_metadata(
                corrective=args.corrective,
                chunking_v2=args.chunking_v2,
            ),
            top_k=args.top_k,
            case_count=len(cases),
            goldset_path=args.goldset,
            output_dir=output_dir,
        )
        write_reports(
            output_dir,
            summary,
            [],
            write_json=write_json,
            write_markdown=write_markdown,
        )
        print(f"RAG evaluation blocked: {exc}")
        print(f"Wrote blocked report to {output_dir}")
        return 2
    cache_path = Path(args.query_embedding_cache or DEFAULT_QUERY_EMBEDDING_CACHE_PATH)
    corrective_cache_path = Path(
        args.corrective_query_embedding_cache
        or DEFAULT_CORRECTIVE_QUERY_EMBEDDING_CACHE_PATH
    )

    if args.build_query_embedding_cache:
        try:
            cache = build_query_embedding_cache(
                cases,
                cache_path,
                allow_external_embedding=args.allow_external_embedding,
            )
        except RagEvaluationBlocked as exc:
            print(f"Query embedding cache build blocked: {exc}")
            return 2
        print(
            "Wrote query embedding cache to {path} with {count} entries for "
            "provider={provider}, model={model}, dimension={dimension}.".format(
                path=cache_path,
                count=len(cache.entries),
                provider=cache.embedding_provider,
                model=cache.embedding_model,
                dimension=cache.embedding_dimension,
            )
        )
        print("Embedding vectors were written to the local cache file and were not logged.")
        return 0

    if args.build_corrective_query_embedding_cache:
        try:
            cache = build_corrective_query_embedding_cache(
                cases,
                corrective_cache_path,
                allow_external_embedding=args.allow_external_embedding,
            )
        except RagEvaluationBlocked as exc:
            print(f"Corrective query embedding cache build blocked: {exc}")
            return 2
        print(
            "Wrote corrective query embedding cache to {path} with {count} entries for "
            "provider={provider}, model={model}, dimension={dimension}.".format(
                path=corrective_cache_path,
                count=len(cache.entries),
                provider=cache.embedding_provider,
                model=cache.embedding_model,
                dimension=cache.embedding_dimension,
            )
        )
        print("Embedding vectors were written to the local cache file and were not logged.")
        return 0

    query_embedding_cache = None
    if args.use_query_embedding_cache:
        try:
            query_embedding_cache = load_query_embedding_cache(cache_path, cases)
        except RagEvaluationBlocked as exc:
            summary = build_blocked_summary(
                blocker=str(exc),
                strategy_label=strategy_label,
                top_k=args.top_k,
                case_count=len(cases),
                goldset_path=args.goldset,
                output_dir=output_dir,
            )
            write_reports(
                output_dir,
                summary,
                [],
                write_json=write_json,
                write_markdown=write_markdown,
            )
            print(f"RAG evaluation blocked: {exc}")
            print(f"Wrote blocked report to {output_dir}")
            return 2
    elif args.offline:
        blocker = "Offline RAG evaluation requires --use-query-embedding-cache."
        summary = build_blocked_summary(
            blocker=blocker,
            strategy_label=strategy_label,
            top_k=args.top_k,
            case_count=len(cases),
            goldset_path=args.goldset,
            output_dir=output_dir,
        )
        write_reports(
            output_dir,
            summary,
            [],
            write_json=write_json,
            write_markdown=write_markdown,
        )
        print(f"RAG evaluation blocked: {blocker}")
        print(f"Wrote blocked report to {output_dir}")
        return 2

    corrective_query_embedding_cache = None
    if args.corrective:
        if args.use_corrective_query_embedding_cache:
            try:
                corrective_query_embedding_cache = load_corrective_query_embedding_cache(
                    corrective_cache_path,
                    cases,
                )
            except RagEvaluationBlocked as exc:
                summary = build_blocked_summary(
                    blocker=str(exc),
                    strategy_label=strategy_label,
                    top_k=args.top_k,
                    case_count=len(cases),
                    goldset_path=args.goldset,
                    output_dir=output_dir,
                )
                write_reports(
                    output_dir,
                    summary,
                    [],
                    write_json=write_json,
                    write_markdown=write_markdown,
                )
                print(f"RAG evaluation blocked: {exc}")
                print(f"Wrote blocked report to {output_dir}")
                return 2
        elif args.offline:
            blocker = "Offline corrective RAG evaluation requires --use-corrective-query-embedding-cache."
            summary = build_blocked_summary(
                blocker=blocker,
                strategy_label=strategy_label,
                top_k=args.top_k,
                case_count=len(cases),
                goldset_path=args.goldset,
                output_dir=output_dir,
            )
            write_reports(
                output_dir,
                summary,
                [],
                write_json=write_json,
                write_markdown=write_markdown,
            )
            print(f"RAG evaluation blocked: {blocker}")
            print(f"Wrote blocked report to {output_dir}")
            return 2

    if args.corrective:
        adapter = CorrectiveProductionRetrievalAdapter(
            strategy_label=strategy_label,
            owner_user_id=owner_user_id,
            query_embedding_cache=query_embedding_cache,
            corrective_query_embedding_cache=corrective_query_embedding_cache,
            offline=args.offline,
            allow_external_embedding=args.allow_external_embedding,
        )
    else:
        adapter = ProductionRetrievalAdapter(
            strategy_label=strategy_label,
            owner_user_id=owner_user_id,
            query_embedding_cache=query_embedding_cache,
            offline=args.offline,
            allow_external_embedding=args.allow_external_embedding,
        )

    try:
        summary, results = evaluate_rag_goldset(
            cases,
            adapter,
            top_k=args.top_k,
            strategy_label=strategy_label,
            strategy_metadata=_strategy_metadata(
                corrective=args.corrective,
                chunking_v2=args.chunking_v2,
            ),
            goldset_path=args.goldset,
            output_dir=output_dir,
        )
    except RagEvaluationBlocked as exc:
        summary = build_blocked_summary(
            blocker=str(exc),
            strategy_label=strategy_label,
            top_k=args.top_k,
            case_count=len(cases),
            goldset_path=args.goldset,
            output_dir=output_dir,
        )
        results = []
        write_reports(
            output_dir,
            summary,
            results,
            write_json=write_json,
            write_markdown=write_markdown,
        )
        print(f"RAG evaluation blocked: {exc}")
        print(f"Wrote blocked report to {output_dir}")
        return 2

    write_reports(
        output_dir,
        summary,
        results,
        write_json=write_json,
        write_markdown=write_markdown,
    )
    if args.corrective and summary.status == "completed":
        if args.chunking_v2:
            write_final_v84_comparison(
                baseline_summary_path=Path(args.baseline_summary),
                final_summary=summary,
                output_dir=Path(args.comparison_output_dir) / "final_v84",
            )
        else:
            write_feature_84_comparison(
                baseline_summary_path=Path(args.baseline_summary),
                corrective_summary=summary,
                output_dir=Path(args.comparison_output_dir),
            )
    elif args.chunking_v2 and summary.status == "completed":
        write_chunking_v2_comparison(
            baseline_summary_path=Path(args.baseline_summary),
            chunking_v2_summary=summary,
            output_dir=Path(args.comparison_output_dir),
        )
    print(f"Wrote RAG evaluation reports to {output_dir}")
    print(
        "Cases: {evaluated}/{total}, Recall@5: {recall}, MRR: {mrr}".format(
            evaluated=summary.evaluated_case_count,
            total=summary.case_count,
            recall=_format_optional(summary.recall_at_5),
            mrr=_format_optional(summary.mrr),
        )
    )
    return 0


def _default_strategy_label(*, corrective: bool, chunking_v2: bool) -> str:
    if corrective and chunking_v2:
        return FINAL_V84_STRATEGY_LABEL
    if corrective:
        return CORRECTIVE_STRATEGY_LABEL
    if chunking_v2:
        return CHUNKING_V2_STRATEGY_LABEL
    return DEFAULT_STRATEGY_LABEL


def _strategy_metadata(*, corrective: bool, chunking_v2: bool) -> list[str]:
    metadata = []
    if corrective:
        metadata.append("corrective")
    if chunking_v2:
        metadata.append("chunking_v2")
    return metadata


def _format_optional(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


COMPARISON_METRICS = (
    "recall_at_1",
    "recall_at_3",
    "recall_at_5",
    "mrr",
    "mean_ndcg_at_k",
    "evidence_hit_rate_at_k",
    "metric_hit_rate_at_k",
    "value_hit_rate_at_k",
    "current_year_value_hit_rate_at_k",
    "comparative_year_value_hit_rate_at_k",
    "section_hit_rate_at_k",
    "table_evidence_hit_rate_at_k",
    "document_hit_rate_at_k",
    "page_hit_rate_at_k",
)


def write_feature_84_comparison(
    *,
    baseline_summary_path: Path,
    corrective_summary: RagEvaluationSummary,
    output_dir: Path,
) -> None:
    if not baseline_summary_path.exists():
        raise RagEvaluationBlocked(
            f"Baseline summary is missing: {baseline_summary_path}."
        )
    baseline_summary = RagEvaluationSummary.model_validate_json(
        baseline_summary_path.read_text(encoding="utf-8")
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    baseline_metrics = _metrics_for_comparison(baseline_summary)
    corrective_metrics = _metrics_for_comparison(corrective_summary)
    delta = {
        key: (
            None
            if baseline_metrics[key] is None or corrective_metrics[key] is None
            else corrective_metrics[key] - baseline_metrics[key]
        )
        for key in COMPARISON_METRICS
    }
    payload = {
        "baseline_summary_path": str(baseline_summary_path),
        "baseline_strategy_label": baseline_summary.strategy_label,
        "feature_84_strategy_label": corrective_summary.strategy_label,
        "case_count": corrective_summary.case_count,
        "evaluated_case_count": corrective_summary.evaluated_case_count,
        "blocked_case_count": corrective_summary.blocked_case_count,
        "baseline_metrics": baseline_metrics,
        "feature_84_metrics": corrective_metrics,
        "delta": delta,
        "baseline_breakdown_by_question_type": baseline_summary.breakdown_by_question_type,
        "feature_84_breakdown_by_question_type": corrective_summary.breakdown_by_question_type,
    }
    (output_dir / "feature_84_summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (output_dir / "feature_84_summary.md").write_text(
        _render_feature_84_comparison_markdown(payload),
        encoding="utf-8",
    )


def write_chunking_v2_comparison(
    *,
    baseline_summary_path: Path,
    chunking_v2_summary: RagEvaluationSummary,
    output_dir: Path,
) -> None:
    if not baseline_summary_path.exists():
        raise RagEvaluationBlocked(
            f"Baseline summary is missing: {baseline_summary_path}."
        )
    baseline_summary = RagEvaluationSummary.model_validate_json(
        baseline_summary_path.read_text(encoding="utf-8")
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    baseline_metrics = _metrics_for_comparison(baseline_summary)
    chunking_v2_metrics = _metrics_for_comparison(chunking_v2_summary)
    delta = {
        key: (
            None
            if baseline_metrics[key] is None or chunking_v2_metrics[key] is None
            else chunking_v2_metrics[key] - baseline_metrics[key]
        )
        for key in COMPARISON_METRICS
    }
    payload = {
        "baseline_summary_path": str(baseline_summary_path),
        "baseline_strategy_label": baseline_summary.strategy_label,
        "chunking_v2_strategy_label": chunking_v2_summary.strategy_label,
        "case_count": chunking_v2_summary.case_count,
        "evaluated_case_count": chunking_v2_summary.evaluated_case_count,
        "blocked_case_count": chunking_v2_summary.blocked_case_count,
        "baseline_metrics": baseline_metrics,
        "chunking_v2_metrics": chunking_v2_metrics,
        "delta": delta,
        "baseline_breakdown_by_question_type": baseline_summary.breakdown_by_question_type,
        "chunking_v2_breakdown_by_question_type": chunking_v2_summary.breakdown_by_question_type,
    }
    (output_dir / "chunking_v2_summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (output_dir / "chunking_v2_summary.md").write_text(
        _render_chunking_v2_comparison_markdown(payload),
        encoding="utf-8",
    )


def write_final_v84_comparison(
    *,
    baseline_summary_path: Path,
    final_summary: RagEvaluationSummary,
    output_dir: Path,
) -> None:
    if not baseline_summary_path.exists():
        raise RagEvaluationBlocked(
            f"Baseline summary is missing: {baseline_summary_path}."
        )
    baseline_summary = RagEvaluationSummary.model_validate_json(
        baseline_summary_path.read_text(encoding="utf-8")
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    baseline_metrics = _metrics_for_comparison(baseline_summary)
    final_metrics = _metrics_for_comparison(final_summary)
    delta = {
        key: (
            None
            if baseline_metrics[key] is None or final_metrics[key] is None
            else final_metrics[key] - baseline_metrics[key]
        )
        for key in COMPARISON_METRICS
    }
    payload = {
        "baseline_summary_path": str(baseline_summary_path),
        "baseline_strategy_label": baseline_summary.strategy_label,
        "final_v84_strategy_label": final_summary.strategy_label,
        "final_v84_strategy_metadata": final_summary.strategy_metadata,
        "case_count": final_summary.case_count,
        "evaluated_case_count": final_summary.evaluated_case_count,
        "blocked_case_count": final_summary.blocked_case_count,
        "answerable_case_count": final_summary.answerable_case_count,
        "answerable_recall_at_1": final_summary.answerable_recall_at_1,
        "answerable_recall_at_3": final_summary.answerable_recall_at_3,
        "answerable_recall_at_5": final_summary.answerable_recall_at_5,
        "unsupported_safety_case_count": final_summary.unsupported_safety_case_count,
        "unsupported_safety_pass_count": final_summary.unsupported_safety_pass_count,
        "unsupported_safety_pass_rate": final_summary.unsupported_safety_pass_rate,
        "baseline_metrics": baseline_metrics,
        "final_v84_metrics": final_metrics,
        "delta": delta,
        "baseline_breakdown_by_question_type": baseline_summary.breakdown_by_question_type,
        "final_v84_breakdown_by_question_type": final_summary.breakdown_by_question_type,
    }
    (output_dir / "final_v84_summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (output_dir / "final_v84_summary.md").write_text(
        _render_final_v84_comparison_markdown(payload),
        encoding="utf-8",
    )


def _metrics_for_comparison(summary: RagEvaluationSummary) -> dict[str, float | None]:
    return {key: getattr(summary, key) for key in COMPARISON_METRICS}


def _render_feature_84_comparison_markdown(payload: dict) -> str:
    lines = [
        "# Feature #84 RAG Evaluation Comparison",
        "",
        f"- Baseline strategy: {payload['baseline_strategy_label']}",
        f"- Feature #84 strategy: {payload['feature_84_strategy_label']}",
        f"- Cases: {payload['evaluated_case_count']}/{payload['case_count']}",
        f"- Blocked cases: {payload['blocked_case_count']}",
        "",
        "## Metrics",
        "",
        "| Metric | Baseline | Feature #84 | Delta |",
        "| --- | ---: | ---: | ---: |",
    ]
    for key in COMPARISON_METRICS:
        baseline = payload["baseline_metrics"][key]
        corrective = payload["feature_84_metrics"][key]
        delta = payload["delta"][key]
        lines.append(
            "| {metric} | {baseline} | {corrective} | {delta} |".format(
                metric=key,
                baseline=_format_optional(baseline),
                corrective=_format_optional(corrective),
                delta=_format_optional(delta),
            )
        )
    lines.extend(["", "## Breakdown By Question Type", ""])
    lines.extend(
        [
            "| Question type | Baseline Recall@K | Feature #84 Recall@K | "
            "Baseline Evidence Hit@K | Feature #84 Evidence Hit@K | "
            "Baseline Value Hit@K | Feature #84 Value Hit@K |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    question_types = sorted(
        set(payload["baseline_breakdown_by_question_type"])
        | set(payload["feature_84_breakdown_by_question_type"])
    )
    for question_type in question_types:
        baseline = payload["baseline_breakdown_by_question_type"].get(question_type, {})
        corrective = payload["feature_84_breakdown_by_question_type"].get(question_type, {})
        lines.append(
            "| {question_type} | {baseline_recall} | {corrective_recall} | "
            "{baseline_evidence} | {corrective_evidence} | "
            "{baseline_value} | {corrective_value} |".format(
                question_type=question_type,
                baseline_recall=_format_optional(baseline.get("recall_at_k_rate")),
                corrective_recall=_format_optional(corrective.get("recall_at_k_rate")),
                baseline_evidence=_format_optional(baseline.get("evidence_hit_rate_at_k")),
                corrective_evidence=_format_optional(corrective.get("evidence_hit_rate_at_k")),
                baseline_value=_format_optional(baseline.get("value_hit_rate_at_k")),
                corrective_value=_format_optional(corrective.get("value_hit_rate_at_k")),
            )
        )
    lines.append("")
    return "\n".join(lines)


def _render_chunking_v2_comparison_markdown(payload: dict) -> str:
    lines = [
        "# chunking_v2 RAG Evaluation Comparison",
        "",
        f"- Baseline strategy: {payload['baseline_strategy_label']}",
        f"- chunking_v2 strategy: {payload['chunking_v2_strategy_label']}",
        f"- Cases: {payload['evaluated_case_count']}/{payload['case_count']}",
        f"- Blocked cases: {payload['blocked_case_count']}",
        "",
        "## Metrics",
        "",
        "| Metric | Baseline | chunking_v2 | Delta |",
        "| --- | ---: | ---: | ---: |",
    ]
    for key in COMPARISON_METRICS:
        baseline = payload["baseline_metrics"][key]
        chunking_v2 = payload["chunking_v2_metrics"][key]
        delta = payload["delta"][key]
        lines.append(
            "| {metric} | {baseline} | {chunking_v2} | {delta} |".format(
                metric=key,
                baseline=_format_optional(baseline),
                chunking_v2=_format_optional(chunking_v2),
                delta=_format_optional(delta),
            )
        )
    lines.extend(["", "## Breakdown By Question Type", ""])
    lines.extend(
        [
            "| Question type | Baseline Recall@K | chunking_v2 Recall@K | "
            "Baseline Evidence Hit@K | chunking_v2 Evidence Hit@K | "
            "Baseline Value Hit@K | chunking_v2 Value Hit@K |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    question_types = sorted(
        set(payload["baseline_breakdown_by_question_type"])
        | set(payload["chunking_v2_breakdown_by_question_type"])
    )
    for question_type in question_types:
        baseline = payload["baseline_breakdown_by_question_type"].get(question_type, {})
        chunking_v2 = payload["chunking_v2_breakdown_by_question_type"].get(question_type, {})
        lines.append(
            "| {question_type} | {baseline_recall} | {chunking_v2_recall} | "
            "{baseline_evidence} | {chunking_v2_evidence} | "
            "{baseline_value} | {chunking_v2_value} |".format(
                question_type=question_type,
                baseline_recall=_format_optional(baseline.get("recall_at_k_rate")),
                chunking_v2_recall=_format_optional(chunking_v2.get("recall_at_k_rate")),
                baseline_evidence=_format_optional(baseline.get("evidence_hit_rate_at_k")),
                chunking_v2_evidence=_format_optional(chunking_v2.get("evidence_hit_rate_at_k")),
                baseline_value=_format_optional(baseline.get("value_hit_rate_at_k")),
                chunking_v2_value=_format_optional(chunking_v2.get("value_hit_rate_at_k")),
            )
        )
    lines.append("")
    return "\n".join(lines)


def _render_final_v84_comparison_markdown(payload: dict) -> str:
    lines = [
        "# Feature #84 Final RAG Evaluation Comparison",
        "",
        f"- Baseline strategy: {payload['baseline_strategy_label']}",
        f"- Final Feature #84 strategy: {payload['final_v84_strategy_label']}",
        f"- Strategy metadata: {', '.join(payload['final_v84_strategy_metadata'])}",
        f"- Cases: {payload['evaluated_case_count']}/{payload['case_count']}",
        f"- Blocked cases: {payload['blocked_case_count']}",
        f"- Answerable cases: {payload['answerable_case_count']}",
        f"- Answerable-case Recall@5: {_format_optional(payload['answerable_recall_at_5'])}",
        f"- Unsupported safety: {payload['unsupported_safety_pass_count']}/{payload['unsupported_safety_case_count']} ({_format_optional(payload['unsupported_safety_pass_rate'])})",
        "",
        "## Metrics",
        "",
        "| Metric | Feature #83 | Final Feature #84 | Delta |",
        "| --- | ---: | ---: | ---: |",
    ]
    for key in COMPARISON_METRICS:
        lines.append(
            "| {metric} | {baseline} | {final} | {delta} |".format(
                metric=key,
                baseline=_format_optional(payload["baseline_metrics"][key]),
                final=_format_optional(payload["final_v84_metrics"][key]),
                delta=_format_optional(payload["delta"][key]),
            )
        )
    lines.append("")
    return "\n".join(lines)


def resolve_evaluation_owner_user_id(
    *,
    owner_user_id: str | None = None,
    owner_email: str | None = None,
) -> str | None:
    normalized_owner_user_id = owner_user_id.strip() if owner_user_id else None
    normalized_owner_email = owner_email.strip() if owner_email else None
    if normalized_owner_user_id and normalized_owner_email:
        raise RagEvaluationBlocked("Use either --owner-user-id or --owner-email, not both.")
    if normalized_owner_user_id:
        return normalized_owner_user_id
    if not normalized_owner_email:
        return None

    from app.db.user_store import list_users
    from app.schemas.auth import validate_email_like

    try:
        normalized_email = validate_email_like(normalized_owner_email)
    except ValueError as exc:
        raise RagEvaluationBlocked(f"Invalid --owner-email: {exc}") from exc

    matches = [
        user
        for user in list_users()
        if str(user.get("username") or "").strip().lower() == normalized_email
    ]
    if not matches:
        raise RagEvaluationBlocked(f"Owner email not found in registered user store: {normalized_email}.")
    if len(matches) > 1:
        raise RagEvaluationBlocked(f"Owner email resolves ambiguously: {normalized_email}.")
    user_id = str(matches[0].get("user_id") or "").strip()
    if not user_id:
        raise RagEvaluationBlocked(f"Owner email has no user_id: {normalized_email}.")
    return user_id


if __name__ == "__main__":
    raise SystemExit(main())
