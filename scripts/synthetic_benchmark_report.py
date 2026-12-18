"""Export report-ready CSVs or render a report from an existing CSV bundle."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from gridtwin.reporting.synthetic_benchmark_report import (
    export_synthetic_benchmark_report_csvs,
    generate_synthetic_benchmark_report_from_csvs,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export report CSV data or render the HTML report from that data."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser(
        "export",
        help="filter benchmark data and save report tables as CSV",
    )
    export.add_argument(
        "--dataset-dir",
        type=Path,
        default=REPOSITORY_ROOT / "results" / "synthetic-benchmark",
    )
    render = commands.add_parser(
        "render",
        help="render the report using an existing report-data CSV directory",
    )
    render.add_argument(
        "--report-data-dir",
        type=Path,
        default=REPOSITORY_ROOT / "results" / "synthetic-benchmark" / "report-data",
    )
    args = parser.parse_args(argv)

    try:
        if args.command == "export":
            report_data = export_synthetic_benchmark_report_csvs(args.dataset_dir)
            print(f"Report CSVs: {report_data}")
        else:
            report_path = generate_synthetic_benchmark_report_from_csvs(
                args.report_data_dir
            )
            print(f"Report: {report_path}")
    except (OSError, ValueError, TypeError, KeyError) as error:
        print(f"Could not process synthetic benchmark report: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
