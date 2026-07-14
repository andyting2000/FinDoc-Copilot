from __future__ import annotations

import argparse
import hashlib
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.evaluation.xbrl_ground_truth import (  # noqa: E402
    DEFAULT_TOLERANCE,
    DatasetFolder,
    aggregate_reports,
    evaluate_dataset,
    few_shot_candidates_from_reports,
    load_local_pdf_extraction_snapshot,
    write_reports,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate PDF financial extraction snapshots against local XBRL ground truth."
    )
    parser.add_argument("--dataset-dir", default="annual-financial-statements")
    parser.add_argument("--output-dir", default="reports/xbrl_evaluation")
    parser.add_argument("--company-folder")
    parser.add_argument("--document-id")
    parser.add_argument("--owner-user-id")
    parser.add_argument(
        "--allow-missing-pdf-extraction",
        action="store_true",
        help="Explicitly allow XBRL-only reports when no PDF extraction snapshot is available.",
    )
    parser.add_argument("--json", action="store_true", help="Write JSON outputs.")
    parser.add_argument("--markdown", action="store_true", help="Write Markdown outputs.")
    parser.add_argument("--tolerance", default=str(DEFAULT_TOLERANCE))
    args = parser.parse_args()

    if args.document_id and not args.company_folder:
        parser.error("--document-id requires --company-folder to avoid applying one extraction to every company.")

    try:
        tolerance = Decimal(args.tolerance)
    except InvalidOperation:
        parser.error("--tolerance must be Decimal-compatible.")

    write_json = args.json or not args.markdown
    write_markdown = args.markdown or not args.json
    loader = build_extraction_loader(
        document_id=args.document_id,
        company_folder=args.company_folder,
        owner_user_id=args.owner_user_id,
        output_dir=args.output_dir,
    )
    reports, xbrl_documents = evaluate_dataset(
        args.dataset_dir,
        company_folder=args.company_folder,
        extraction_loader=loader,
        tolerance=tolerance,
    )
    aggregate = aggregate_reports(args.dataset_dir, reports)
    few_shot_candidates = few_shot_candidates_from_reports(reports)
    write_reports(
        args.output_dir,
        reports,
        xbrl_documents,
        aggregate,
        few_shot_candidates,
        write_json=write_json,
        write_markdown=write_markdown,
    )
    print_summary(args.output_dir, reports, aggregate, len(few_shot_candidates))
    return 0


def build_extraction_loader(
    *,
    document_id: str | None,
    company_folder: str | None,
    owner_user_id: str | None,
    output_dir: str | Path,
):
    warned = {"db": False}

    def load(folder: DatasetFolder) -> dict | None:
        if document_id:
            if company_folder and folder.company_folder != company_folder:
                return None
            stored = _safe_db_lookup(
                lambda: _load_extraction_by_document_id(document_id, owner_user_id),
                warned,
            )
            if stored is not None:
                return stored
        elif folder.pdf_path:
            stored = _safe_db_lookup(
                lambda: _load_extraction_by_pdf_hash(Path(folder.pdf_path), owner_user_id),
                warned,
            )
            if stored is not None:
                return stored
        return load_local_pdf_extraction_snapshot(output_dir, folder)

    return load


def _safe_db_lookup(loader, warned: dict[str, bool]) -> dict | None:
    try:
        return loader()
    except Exception as exc:
        if not warned["db"]:
            print(f"PDF extraction DB lookup unavailable: {exc.__class__.__name__}")
            warned["db"] = True
        return None


def _load_extraction_by_document_id(
    document_id: str,
    owner_user_id: str | None,
) -> dict | None:
    from app.db.connection import get_conn, release_conn

    conn = get_conn()
    try:
        cur = conn.cursor()
        if owner_user_id:
            cur.execute(
                """
                SELECT data, status, error_message, document_id::text, owner_user_id
                FROM financial_extractions
                WHERE document_id = %s AND owner_user_id = %s
                """,
                (document_id, owner_user_id),
            )
        else:
            cur.execute(
                """
                SELECT data, status, error_message, document_id::text, owner_user_id
                FROM financial_extractions
                WHERE document_id = %s
                """,
                (document_id,),
            )
        rows = cur.fetchall()
        if len(rows) != 1:
            return None
        row = rows[0]
        if row[1] not in {"succeeded", "partial"} or row[0] is None:
            return None
        return {
            "data": row[0],
            "status": row[1],
            "error_message": row[2],
            "document_id": row[3],
            "owner_user_id": row[4],
        }
    finally:
        release_conn(conn)


def _load_extraction_by_pdf_hash(
    pdf_path: Path,
    owner_user_id: str | None,
) -> dict | None:
    from app.db.connection import get_conn, release_conn

    content_hash = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
    conn = get_conn()
    try:
        cur = conn.cursor()
        params: list[str] = [content_hash]
        owner_clause = ""
        if owner_user_id:
            owner_clause = "AND d.owner_user_id = %s"
            params.append(owner_user_id)
        cur.execute(
            f"""
            SELECT
                fe.data,
                fe.status,
                fe.error_message,
                d.document_id::text,
                d.owner_user_id
            FROM documents d
            LEFT JOIN financial_extractions fe
              ON fe.document_id = d.document_id
             AND fe.owner_user_id = d.owner_user_id
            WHERE d.content_hash = %s
              AND d.status = 'indexed'
              {owner_clause}
            """,
            params,
        )
        rows = cur.fetchall()
        usable = [row for row in rows if row[0] is not None and row[1] in {"succeeded", "partial"}]
        if len(usable) != 1:
            return None
        row = usable[0]
        return {
            "data": row[0],
            "status": row[1],
            "error_message": row[2],
            "document_id": row[3],
            "owner_user_id": row[4],
        }
    finally:
        release_conn(conn)


def print_summary(output_dir: str, reports, aggregate, few_shot_count: int) -> None:
    print(f"Wrote XBRL evaluation reports to {output_dir}")
    print(
        f"Companies: {aggregate.company_count}, valid: {aggregate.valid_company_count}, "
        f"invalid: {aggregate.invalid_company_count}, few-shot candidates: {few_shot_count}"
    )
    for report in reports:
        metric_counts = {}
        for metric in report.metric_results:
            metric_counts[metric.status] = metric_counts.get(metric.status, 0) + 1
        counts_text = ", ".join(f"{status}={count}" for status, count in sorted(metric_counts.items()))
        print(
            f"{report.company_folder}: status={report.status}, "
            f"pdf={report.pdf_file or 'missing'}, xbrl={report.xbrl_file or 'missing'}, "
            f"facts={report.fact_count}, numeric_facts={report.numeric_fact_count}, {counts_text}"
        )


if __name__ == "__main__":
    raise SystemExit(main())
