#!/usr/bin/env python3
"""
Query tool for WaveFake audio QA data in OCI Object Storage (or local).

Uses DuckDB to query Parquet files directly from S3 or local filesystem.

Usage:
    # Count records for a date
    python -m src.query_wavefake_oci --date 2026-12-10 count

    # QA summary by vocoder
    python -m src.query_wavefake_oci --date 2026-12-10 qa-summary

    # Schema validation
    python -m src.query_wavefake_oci --date 2026-12-10 schema-check

    # Check for duplicates
    python -m src.query_wavefake_oci --date 2026-12-10 duplicates

    # Export to CSV
    python -m src.query_wavefake_oci --date 2026-12-10 export-csv --output results.csv
"""

import argparse
import os
import sys
from pathlib import Path

import duckdb

from dotenv import load_dotenv

load_dotenv()

OCI_NAMESPACE = os.environ.get("OCI_NAMESPACE")
OCI_REGION = os.getenv("OCI_REGION", "sa-saopaulo-1")
OCI_BUCKET = os.getenv("OCI_BUCKET", "mlaad-audio-lakehouse")

if OCI_NAMESPACE:
    OCI_ENDPOINT = f"https://{OCI_NAMESPACE}.compat.objectstorage.{OCI_REGION}.oraclecloud.com"
    S3_OPTS = {
        "aws_access_key_id": os.environ.get("AWS_ACCESS_KEY_ID"),
        "aws_secret_access_key": os.environ.get("AWS_SECRET_ACCESS_KEY"),
        "aws_region": OCI_REGION,
        "aws_endpoint_url": OCI_ENDPOINT,
    }
else:
    S3_OPTS = None


def build_s3_path(date: str, split: str = "all") -> str:
    """Build the S3 path pattern for querying."""
    if split == "all":
        split_pattern = "split=*/"
    else:
        split_pattern = f"split={split}/"
    if S3_OPTS:
        return f"s3://{OCI_BUCKET}/silver/wavefake_audio_qa/date={date}/{split_pattern}*.parquet"
    else:
        base = Path("./data").resolve()
        return str(base / "silver" / "wavefake_audio_qa" / f"date={date}" / split_pattern / "*.parquet")


def get_connection() -> duckdb.DuckDBPyConnection:
    """Create DuckDB connection with S3 config if available."""
    conn = duckdb.connect()
    if S3_OPTS:
        conn.execute(f"""
            CREATE SECRET IF NOT EXISTS oci_s3 (
                TYPE S3,
                KEY_ID '{S3_OPTS["aws_access_key_id"]}',
                SECRET '{S3_OPTS["aws_secret_access_key"]}',
                REGION '{S3_OPTS["aws_region"]}',
                ENDPOINT '{S3_OPTS["aws_endpoint_url"]}',
                URL_STYLE 'path'
            );
        """)
    return conn


def cmd_count(date: str, split: str) -> None:
    conn = get_connection()
    path = build_s3_path(date, split)
    result = conn.execute(f"SELECT COUNT(*) FROM read_parquet('{path}')").fetchone()
    print(f"Records for {date} (split={split}): {result[0]:,}")


def cmd_qa_summary(date: str, split: str) -> None:
    conn = get_connection()
    path = build_s3_path(date, split)
    query = f"""
        SELECT
            vocoder_architecture,
            source_type,
            COUNT(*) as count,
            AVG(integrated_lufs) as avg_lufs,
            AVG(crest_factor_db) as avg_crest_db,
            AVG(spectral_flatness) as avg_flatness,
            AVG(silence_ratio) as avg_silence_ratio,
            SUM(CASE WHEN qa_passed THEN 1 ELSE 0 END) as passed,
            SUM(CASE WHEN NOT qa_passed THEN 1 ELSE 0 END) as failed,
            ROUND(100.0 * SUM(CASE WHEN qa_passed THEN 1 ELSE 0 END) / COUNT(*), 2) as pass_rate_pct
        FROM read_parquet('{path}')
        GROUP BY vocoder_architecture, source_type
        ORDER BY source_type, vocoder_architecture
    """
    result = conn.execute(query).fetchall()
    print(f"\n{'Vocoder':<20} {'Type':<10} {'Count':>8} {'Avg LUFS':>10} {'Avg Crest':>10} {'Avg Flat':>10} {'Avg Silence':>12} {'Passed':>8} {'Failed':>8} {'Pass%':>8}")
    print("-" * 120)
    for row in result:
        print(f"{row[0]:<20} {row[1]:<10} {row[2]:>8,} {row[3]:>10.2f} {row[4]:>10.2f} {row[5]:>10.4f} {row[6]:>12.4f} {row[7]:>8} {row[8]:>8} {row[9]:>8.2f}%")


def cmd_schema_check(date: str, split: str) -> None:
    conn = get_connection()
    path = build_s3_path(date, split)
    query = f"DESCRIBE SELECT * FROM read_parquet('{path}') LIMIT 0"
    result = conn.execute(query).fetchall()
    print(f"\nSchema for {date} (split={split}):")
    print(f"{'Column':<30} {'Type':<15} {'Nullable':<10} {'Key':<10}")
    print("-" * 70)
    for row in result:
        print(f"{row[0]:<30} {row[1]:<15} {str(row[2]):<10} {str(row[3]):<10}")


def cmd_duplicates(date: str, split: str) -> None:
    conn = get_connection()
    path = build_s3_path(date, split)
    query = f"""
        SELECT record_hash, COUNT(*) as cnt
        FROM read_parquet('{path}')
        GROUP BY record_hash
        HAVING COUNT(*) > 1
        ORDER BY cnt DESC
    """
    result = conn.execute(query).fetchall()
    if result:
        print(f"\nDuplicate hashes found for {date} (split={split}):")
        for row in result:
            print(f"  {row[0]}: {row[1]} occurrences")
    else:
        print(f"\nNo duplicate hashes found for {date} (split={split})")


def cmd_export_csv(date: str, split: str, output: str) -> None:
    conn = get_connection()
    path = build_s3_path(date, split)
    query = f"COPY (SELECT * FROM read_parquet('{path}')) TO '{output}' (FORMAT CSV, HEADER TRUE)"
    conn.execute(query)
    print(f"Exported to {output}")


def cmd_list_dates() -> None:
    if S3_OPTS:
        print("Listing dates requires local filesystem or explicit S3 listing. Use --date with specific date.")
        return
    base = Path("./data/silver/wavefake_audio_qa").resolve()
    if not base.exists():
        print("No local data found")
        return
    dates = sorted([d.name.replace("date=", "") for d in base.iterdir() if d.is_dir() and d.name.startswith("date=")])
    print("Available dates:")
    for d in dates:
        print(f"  {d}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Query WaveFake audio QA data in OCI Object Storage or local filesystem",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--date", type=str, help="Date partition (YYYY-MM-DD)")
    parser.add_argument(
        "--split",
        type=str,
        default="all",
        choices=["all", "train", "test"],
        help="Split to query",
    )
    parser.add_argument("--output", type=str, help="Output file for export-csv")

    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("count", help="Count records")
    subparsers.add_parser("qa-summary", help="QA pass rate by vocoder and source type")
    subparsers.add_parser("schema-check", help="Show Parquet schema")
    subparsers.add_parser("duplicates", help="Check for duplicate hashes")
    subparsers.add_parser("export-csv", help="Export to CSV")
    subparsers.add_parser("list-dates", help="List available date partitions (local only)")

    args = parser.parse_args()

    if args.command == "list-dates":
        cmd_list_dates()
        return

    if not args.date:
        parser.error("--date is required for this command")

    if args.command == "count":
        cmd_count(args.date, args.split)
    elif args.command == "qa-summary":
        cmd_qa_summary(args.date, args.split)
    elif args.command == "schema-check":
        cmd_schema_check(args.date, args.split)
    elif args.command == "duplicates":
        cmd_duplicates(args.date, args.split)
    elif args.command == "export-csv":
        if not args.output:
            parser.error("--output is required for export-csv")
        cmd_export_csv(args.date, args.split, args.output)


if __name__ == "__main__":
    main()