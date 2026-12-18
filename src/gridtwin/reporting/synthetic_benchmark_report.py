"""Public entry point for the scenario-focused synthetic benchmark report."""

from gridtwin.reporting.synthetic_benchmark_research_report import (
    export_synthetic_benchmark_report_csvs,
    generate_synthetic_benchmark_report,
    generate_synthetic_benchmark_report_from_csvs,
)

__all__ = [
    "export_synthetic_benchmark_report_csvs",
    "generate_synthetic_benchmark_report",
    "generate_synthetic_benchmark_report_from_csvs",
]
