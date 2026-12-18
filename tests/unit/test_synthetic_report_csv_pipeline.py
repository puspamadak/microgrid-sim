import csv
import json
from pathlib import Path

from gridtwin.reporting.synthetic_benchmark_report import (
    export_synthetic_benchmark_report_csvs,
    generate_synthetic_benchmark_report_from_csvs,
)

SCENARIOS = (
    "normal",
    "high-demand",
    "excess-renewable",
    "grid-outage-islanding",
    "battery-depletion",
    "network-voltage-constraints",
    "line-overload",
    "reactive-shortage",
)
ALGORITHMS = ("rule-based", "pso", "ga", "fa", "gwo", "nsga2", "smo-fa")


def _write_csv(path: Path, fields: tuple[str, ...], rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_report_renders_from_exported_csvs_without_raw_inputs(tmp_path) -> None:
    summary_fields = (
        "scenario",
        "controller",
        "algorithm",
        "statcom",
        "synthetic_operating_cost",
        "weighted_unserved_energy_kwh",
        "total_unserved_energy_kwh",
        "grid_import_kwh",
        "active_loss_kwh",
        "total_load_demand_kwh",
        "renewable_utilization",
        "minimum_voltage_pu",
        "maximum_branch_loading_percent",
        "load_switching_events",
        "voltage_violation_intervals",
        "overloaded_branch_intervals",
        "battery_1_discharge_kwh",
        "battery_2_discharge_kwh",
        "reactive_loss_kvarh",
        "reactive_shortage_intervals",
    )
    summaries = []
    for scenario in SCENARIOS:
        for statcom in ("off", "on"):
            for algorithm in ALGORITHMS:
                summaries.append({
                    "scenario": scenario,
                    "controller": "rule-based" if algorithm == "rule-based" else "optimization",
                    "algorithm": "" if algorithm == "rule-based" else algorithm,
                    "statcom": statcom,
                    "synthetic_operating_cost": "1.0",
                    "weighted_unserved_energy_kwh": "0.0",
                    "total_unserved_energy_kwh": "0.0",
                    "grid_import_kwh": "2.0",
                    "active_loss_kwh": "0.1",
                    "total_load_demand_kwh": "5.0",
                    "renewable_utilization": "0.5",
                    "minimum_voltage_pu": "0.99",
                    "maximum_branch_loading_percent": "30.0",
                    "load_switching_events": "0",
                    "voltage_violation_intervals": "0",
                    "overloaded_branch_intervals": "0",
                    "battery_1_discharge_kwh": "0.2",
                    "battery_2_discharge_kwh": "0.2",
                    "reactive_loss_kvarh": "0.1",
                    "reactive_shortage_intervals": "0",
                })

    _write_csv(tmp_path / "summary.csv", summary_fields, summaries)
    _write_csv(
        tmp_path / "timeseries.csv",
        ("scenario", "controller", "statcom", "step"),
        [],
    )
    (tmp_path / "metadata.json").write_text(
        json.dumps({
            "timestep_minutes": 5,
            "duration_minutes": 60,
            "optimizer_executed": False,
            "reactive_device_capabilities_validated": False,
        }),
        encoding="utf-8",
    )
    (tmp_path / "configuration.json").write_text(
        json.dumps({"voltage_limits_pu": [0.95, 1.05]}),
        encoding="utf-8",
    )
    (tmp_path / "run_manifest.json").write_text("[]", encoding="utf-8")

    report_data = export_synthetic_benchmark_report_csvs(tmp_path)
    assert len(_read_csv(report_data / "summary.csv")) == 112
    assert len(_read_csv(report_data / "algorithm_comparison.csv")) == 7
    assert len(_read_csv(report_data / "scenario_comparison.csv")) == 8

    source_files = (
        "summary.csv",
        "timeseries.csv",
        "metadata.json",
        "configuration.json",
        "run_manifest.json",
    )
    hidden_sources = []
    try:
        for filename in source_files:
            source = tmp_path / filename
            hidden = source.with_name(f"{source.name}.unavailable")
            source.rename(hidden)
            hidden_sources.append((source, hidden))
        report = generate_synthetic_benchmark_report_from_csvs(report_data)
    finally:
        for source, hidden in hidden_sources:
            hidden.rename(source)

    assert report.is_file()
    report_text = report.read_text(encoding="utf-8")
    assert "grid-outage-islanding" in report_text
    assert "scenario-overview.png" in report_text
