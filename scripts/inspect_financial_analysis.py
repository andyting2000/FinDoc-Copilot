from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.db.document_store import list_documents  # noqa: E402
from app.db.vector_store import count_chunks_by_document  # noqa: E402
from app.db.user_store import get_user_by_username  # noqa: E402
from app.services.financial_analysis import (  # noqa: E402
    BASKET_METRICS,
    build_financial_analysis,
)
from app.services.financial_intent_router import route_financial_intent  # noqa: E402


MAX_CANDIDATES_PER_METRIC = 12


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Inspect deterministic financial-analysis coverage without external calls or DB mutation."
    )
    parser.add_argument("--owner-email", required=True)
    parser.add_argument("--document-name")
    parser.add_argument("--query", required=True)
    args = parser.parse_args()

    owner = get_user_by_username(args.owner_email.strip().lower())
    if owner is None:
        _print({"status": "owner_not_found", "final_fallback_reason": "owner_not_found"})
        return 2

    indexed_documents = [
        document
        for document in list_documents(owner["user_id"])
        if document.get("status") == "indexed"
    ]
    selected_documents = indexed_documents
    if args.document_name:
        requested_name = args.document_name.casefold()
        selected_documents = [
            document
            for document in indexed_documents
            if str(document.get("filename") or "").casefold() == requested_name
        ]

    route = route_financial_intent(
        args.query,
        selected_documents,
        filename=args.document_name or "",
    )
    if not selected_documents:
        _print(
            {
                "status": "no_selected_indexed_documents",
                "routed_intent": route.intent.value,
                "routed_scope": route.scope.value,
                "owner_indexed_document_count": len(indexed_documents),
                "selected_document_count": 0,
                "canonical_metric_basket": list(BASKET_METRICS),
                "final_fallback_reason": "no_selected_indexed_documents",
            }
        )
        return 2

    analysis = build_financial_analysis(owner["user_id"], selected_documents)
    documents = []
    for document in analysis.documents:
        candidates_by_metric: dict[str, list[dict]] = defaultdict(list)
        candidate_counts: dict[str, int] = defaultdict(int)
        unmapped_record_count = 0
        for candidate in document.diagnostics.candidates:
            if candidate.metric == "unmapped":
                unmapped_record_count += 1
                continue
            candidate_counts[candidate.metric] += 1
            if len(candidates_by_metric[candidate.metric]) >= MAX_CANDIDATES_PER_METRIC:
                continue
            candidates_by_metric[candidate.metric].append(
                {
                    "aliases_matched": list(candidate.aliases_matched),
                    "source_chunk": candidate.source_chunk,
                    "source_page": candidate.source_page,
                    "source_table_index": candidate.source_table_index,
                    "explicit_years": list(candidate.explicit_years),
                    "numeric_values_detected": candidate.numeric_values_detected,
                    "accepted": candidate.accepted,
                    "rejection_reason": candidate.rejection_reason,
                }
            )
        documents.append(
            {
                "document_id": document.document_id,
                "filename": document.filename,
                "stored_chunk_count": count_chunks_by_document(
                    document.document_id,
                    owner["user_id"],
                ),
                "chunks_inspected": document.diagnostics.chunks_inspected,
                "metrics_attempted": document.diagnostics.metrics_attempted,
                "metrics_with_evidence": document.diagnostics.metrics_with_evidence,
                "paired_metrics_found": document.diagnostics.paired_metrics_found,
                "metric_pairs": [
                    {
                        "metric": change.metric,
                        "source_chunk": change.source_chunk,
                        "source_page": change.source_page,
                        "source_table_index": change.source_table_index,
                    }
                    for change in document.metric_changes
                ],
                "evidence_candidates_by_metric": {
                    metric: {
                        "candidate_count": candidate_counts[metric],
                        "candidates": candidates,
                    }
                    for metric, candidates in candidates_by_metric.items()
                },
                "unmapped_record_count": unmapped_record_count,
                "missing_basket_metrics": document.missing_basket_metrics,
            }
        )

    paired_metric_count = sum(len(document.metric_changes) for document in analysis.documents)
    _print(
        {
            "status": "completed",
            "routed_intent": route.intent.value,
            "routed_scope": route.scope.value,
            "route_reason": route.reason,
            "owner_indexed_document_count": len(indexed_documents),
            "selected_document_count": len(selected_documents),
            "selected_document_ids": [document["document_id"] for document in selected_documents],
            "canonical_metric_basket": list(BASKET_METRICS),
            "coverage": analysis.coverage.model_dump(mode="json"),
            "documents": documents,
            "final_fallback_reason": (
                None if paired_metric_count else "no_supported_paired_metrics"
            ),
        }
    )
    return 0


def _print(payload: dict) -> None:
    print(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    raise SystemExit(main())
