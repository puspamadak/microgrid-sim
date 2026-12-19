#!/usr/bin/env python3
"""Summarize experiment-suite execution times by algorithm and scenario."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


SUCCESS_STATUSES = {"completed", "infeasible", "assessment_incomplete"}
CSV_FIELDS = (
    "scope",
    "scenario",
    "algorithm",
    "statcom_mode",
    "run_count",
    "mean_seconds",
    "median_seconds",
    "std_dev_seconds",
    "min_seconds",
    "max_seconds",
)


def _latest_attempts(attempts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    for index, attempt in enumerate(attempts):
        key = attempt.get("run_key")
        if not isinstance(key, str):
            algorithm = (
                attempt.get("strategy")
                or attempt.get("algorithm")
                or attempt.get("controller", "unknown")
            )
            key = (
                f"{attempt.get('scenario', 'unknown')}/"
                f"{algorithm}/"
                f"{attempt.get('statcom_mode', 'configured')}/"
                f"{attempt.get('random_seed', index)}"
            )
        latest[key] = attempt
    return list(latest.values())


def _read_timed_cases(suite_directory: Path) -> tuple[list[dict[str, Any]], int]:
    manifest_path = suite_directory / "run_manifest.json"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"{manifest_path} must contain a JSON list")

    cases = []
    omitted_count = 0
    for attempt in _latest_attempts(payload):
        duration = attempt.get("execution_time_seconds")
        if (
            attempt.get("status") not in SUCCESS_STATUSES
            or isinstance(duration, bool)
            or not isinstance(duration, (int, float))
            or not math.isfinite(duration)
            or duration < 0
        ):
            omitted_count += 1
            continue
        cases.append(
            {
                "scenario": str(attempt.get("scenario", "unknown")),
                "algorithm": str(
                    attempt.get("strategy")
                    or attempt.get("algorithm")
                    or attempt.get("controller", "unknown")
                ),
                "statcom_mode": str(attempt.get("statcom_mode", "configured")),
                "duration": float(duration),
            }
        )
    return cases, omitted_count


def _summarize(
    suite_directory: Path,
    output_path: Path,
) -> int:
    cases, omitted_count = _read_timed_cases(suite_directory)
    if not cases:
        raise ValueError(
            "no latest successful suite attempts with execution-time data were found"
        )

    grouped: dict[tuple[str, str, str, str], list[float]] = defaultdict(list)
    for case in cases:
        dimensions = (
            (case["scenario"], case["statcom_mode"]),
            (case["scenario"], "all"),
            ("ALL_SCENARIOS", case["statcom_mode"]),
            ("ALL_SCENARIOS", "all"),
        )
        for scenario, statcom_mode in dimensions:
            scope = "overall" if scenario == "ALL_SCENARIOS" else "scenario"
            grouped[
                (scope, scenario, case["algorithm"], statcom_mode)
            ].append(case["duration"])

    rows = []
    for (scope, scenario, algorithm, statcom_mode), durations in sorted(
        grouped.items(),
        key=lambda item: (
            item[0][0] != "overall",
            item[0][1],
            item[0][2],
            item[0][3],
        ),
    ):
        rows.append(
            {
                "scope": scope,
                "scenario": scenario,
                "algorithm": algorithm,
                "statcom_mode": statcom_mode,
                "run_count": len(durations),
                "mean_seconds": f"{statistics.mean(durations):.3f}",
                "median_seconds": f"{statistics.median(durations):.3f}",
                "std_dev_seconds": (
                    f"{statistics.stdev(durations):.3f}"
                    if len(durations) > 1
                    else ""
                ),
                "min_seconds": f"{min(durations):.3f}",
                "max_seconds": f"{max(durations):.3f}",
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    overall_rows = [
        row
        for row in rows
        if row["scope"] == "overall" and row["statcom_mode"] == "all"
    ]
    print(f"Suite: {suite_directory}")
    print("Average execution time across all scenarios and STATCOM modes:")
    print(f"{'Algorithm':<20} {'Cases':>7} {'Mean (s)':>12} {'Median (s)':>12}")
    for row in overall_rows:
        print(
            f"{row['algorithm']:<20} {row['run_count']:>7} "
            f"{row['mean_seconds']:>12} {row['median_seconds']:>12}"
        )
    print(f"Detailed CSV: {output_path}")
    if omitted_count:
        print(f"Latest attempts omitted (failed or missing timing): {omitted_count}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Report mean and median simulation execution times from an "
            "experiment-suite run manifest."
        )
    )
    parser.add_argument(
        "suite_directory",
        type=Path,
        help="suite output directory containing run_manifest.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="CSV output path (default: <suite_directory>/algorithm-average-times.csv)",
    )
    args = parser.parse_args()
    suite_directory = args.suite_directory.resolve()
    output_path = (
        args.output.resolve()
        if args.output
        else suite_directory / "algorithm-average-times.csv"
    )
    try:
        return _summarize(suite_directory, output_path)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
