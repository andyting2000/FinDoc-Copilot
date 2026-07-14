import json
from pathlib import Path
from typing import Any

from app.services.retrieval_validation import validate_retrieval


DEFAULT_FIXTURE_PATH = (
    Path(__file__).resolve().parent / "fixtures" / "retrieval_answer_cases.json"
)


def run_evaluation(fixture_path: str | Path = DEFAULT_FIXTURE_PATH) -> dict[str, Any]:
    cases = json.loads(Path(fixture_path).read_text(encoding="utf-8"))
    results = [_evaluate_case(case) for case in cases]
    passed = sum(1 for result in results if result["passed"])
    return {
        "case_count": len(results),
        "passed": passed,
        "failed": len(results) - passed,
        "results": results,
    }


def _evaluate_case(case: dict[str, Any]) -> dict[str, Any]:
    validation = validate_retrieval(case["query"], case["records"])
    joined_content = " ".join(record.get("content", "") for record in case["records"]).lower()
    expected_terms = [term.lower() for term in case.get("expected_answer_terms", [])]
    terms_supported = all(term in joined_content for term in expected_terms)
    expected_sufficient = bool(case["expected_sufficient"])
    reason_matches = validation.reason == case.get("expected_reason")
    sufficiency_matches = validation.is_sufficient is expected_sufficient
    passed = sufficiency_matches and reason_matches and terms_supported
    return {
        "id": case["id"],
        "passed": passed,
        "expected_sufficient": expected_sufficient,
        "actual_sufficient": validation.is_sufficient,
        "expected_reason": case.get("expected_reason"),
        "actual_reason": validation.reason,
        "terms_supported": terms_supported,
        "query_coverage": validation.query_coverage,
        "best_vector_score": validation.best_vector_score,
        "best_hybrid_score": validation.best_hybrid_score,
    }


def main() -> int:
    report = run_evaluation()
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
