import csv

import matplotlib.pyplot as plt

from gridtwin.reporting.synthetic_benchmark_research_report import (
    _apply_y_axis_break,
    regenerate_synthetic_benchmark_summary_plots,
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
ALGORITHMS = ("", "pso", "ga", "fa", "gwo", "nsga2", "smo-fa")
SUMMARY_FIELDS = (
    "scenario",
    "algorithm",
    "total_unserved_energy_kwh",
    "minimum_voltage_pu",
    "maximum_branch_loading_percent",
    "renewable_utilization",
    "grid_import_kwh",
    "active_loss_kwh",
    "weighted_unserved_energy_kwh",
    "synthetic_operating_cost",
)


def test_axis_break_limits_view_to_top_data_range() -> None:
    figure, axis = plt.subplots()
    values = [0.971, 0.974, 0.978]

    _apply_y_axis_break(axis, values)

    lower, upper = axis.get_ylim()
    assert 0 < lower < min(values)
    assert upper > max(values)
    assert len(axis.lines) == 2
    plt.close(figure)


def test_regenerates_only_selected_summary_plots(tmp_path) -> None:
    root = tmp_path / "dataset"
    root.mkdir()
    summary_path = root / "summary.csv"
    with summary_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        for scenario_index, scenario in enumerate(SCENARIOS):
            for algorithm_index, algorithm in enumerate(ALGORITHMS):
                writer.writerow(
                    {
                        "scenario": scenario,
                        "algorithm": algorithm,
                        "total_unserved_energy_kwh": "0.1",
                        "minimum_voltage_pu": str(0.97 + scenario_index * 0.001),
                        "maximum_branch_loading_percent": "70",
                        "renewable_utilization": str(0.99 - scenario_index * 0.001),
                        "grid_import_kwh": str(100 + algorithm_index * 0.1),
                        "active_loss_kwh": str(5 + algorithm_index * 0.01),
                        "weighted_unserved_energy_kwh": str(
                            0.2 + algorithm_index * 0.001
                        ),
                        "synthetic_operating_cost": str(20 + algorithm_index * 0.1),
                    }
                )
    original_summary = summary_path.read_bytes()
    report_path = root / "report.html"
    report_path.write_text("unchanged report", encoding="utf-8")
    other_plot = root / "plots" / "report" / "statcom-impact.png"
    other_plot.parent.mkdir(parents=True)
    other_plot.write_bytes(b"unchanged plot")

    generated = regenerate_synthetic_benchmark_summary_plots(root)

    assert set(generated) == {"scenario-overview", "algorithm-summary"}
    assert all(path.is_file() for path in generated.values())
    assert summary_path.read_bytes() == original_summary
    assert report_path.read_text(encoding="utf-8") == "unchanged report"
    assert other_plot.read_bytes() == b"unchanged plot"
