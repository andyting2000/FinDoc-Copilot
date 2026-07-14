from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.evaluation.xbrl_gap_analysis import write_gap_analysis  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze XBRL evaluation extraction gaps from existing local reports.",
    )
    parser.add_argument(
        "--report-dir",
        "--reports-dir",
        dest="report_dir",
        default="reports/xbrl_evaluation",
        help="Directory containing aggregate_summary.json and per-company evaluation reports.",
    )
    parser.add_argument(
        "--no-json",
        action="store_true",
        help="Do not write gap_analysis.json.",
    )
    parser.add_argument(
        "--no-markdown",
        action="store_true",
        help="Do not write gap_analysis.md.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report_dir = Path(args.report_dir)
    analysis = write_gap_analysis(
        report_dir,
        write_json=not args.no_json,
        write_markdown=not args.no_markdown,
    )
    print(
        json.dumps(
            {
                "report_dir": str(report_dir),
                "company_count": analysis["company_count"],
                "metric_status_counts": analysis["metric_status_counts"],
                "few_shot_candidate_rows": analysis["few_shot_candidate_rows"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
