from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.evaluation.pdf_extraction_snapshots import generate_dataset_snapshots  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate local PDF extraction snapshots for XBRL evaluation."
    )
    parser.add_argument("--dataset-dir", default="annual-financial-statements")
    parser.add_argument("--output-dir", default="reports/xbrl_evaluation")
    parser.add_argument("--company-folder")
    parser.add_argument("--force", action="store_true", help="Regenerate snapshots even if they exist.")
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Leave existing pdf_extraction.json files unchanged unless --force is set.",
    )
    parser.add_argument("--json", action="store_true", help="Write JSON snapshots.")
    parser.add_argument("--markdown", action="store_true", help="Write Markdown summaries.")
    parser.add_argument(
        "--save-parse-cache",
        action="store_true",
        help="Save Azure DI parsed/chunked output beside each extraction snapshot.",
    )
    parser.add_argument(
        "--use-parse-cache",
        action="store_true",
        help="Replay extraction from azure_di_parse_snapshot.json when available.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Require --use-parse-cache and fail instead of calling Azure DI when cache is missing.",
    )
    args = parser.parse_args()
    if args.offline and not args.use_parse_cache:
        parser.error("--offline requires --use-parse-cache.")

    write_json = args.json or not args.markdown
    write_markdown = args.markdown or not args.json
    results = generate_dataset_snapshots(
        args.dataset_dir,
        args.output_dir,
        company_folder=args.company_folder,
        force=args.force,
        skip_existing=args.skip_existing,
        write_json=write_json,
        write_markdown=write_markdown,
        save_parse_cache=args.save_parse_cache,
        use_parse_cache=args.use_parse_cache,
        offline=args.offline,
    )
    print_summary(args.output_dir, results)
    return 1 if any(result.status == "failed" for result in results) else 0


def print_summary(output_dir: str, results) -> None:
    print(f"Wrote PDF extraction snapshots under {output_dir}")
    counts = {}
    for result in results:
        counts[result.status] = counts.get(result.status, 0) + 1
    print(", ".join(f"{status}={count}" for status, count in sorted(counts.items())))
    for result in results:
        detail = f"{result.company_folder}: status={result.status}"
        if result.pdf_file:
            detail += f", pdf={result.pdf_file}"
        detail += f", metrics={result.metric_count}"
        if result.output_parse_cache:
            detail += f", parse_cache={result.output_parse_cache}"
        if result.message:
            detail += f", message={result.message}"
        print(detail)


if __name__ == "__main__":
    raise SystemExit(main())
