"""Static comparison and topology plots for a completed experiment suite."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _plot_metric(
    metrics: list[dict[str, Any]],
    output: Path,
    metric_name: str,
    title: str,
    ylabel: str,
    filename: str,
) -> Path:
    import matplotlib.pyplot as plt
    import numpy as np

    scenarios = sorted({item["scenario"] for item in metrics})
    controllers = ("rule-based", "optimization")
    positions = np.arange(len(scenarios))
    width = 0.36
    figure, axis = plt.subplots(figsize=(max(9, len(scenarios) * 1.6), 5))
    plotted = False
    for controller_index, controller in enumerate(controllers):
        means: list[float] = []
        deviations: list[float] = []
        xs: list[float] = []
        for index, scenario in enumerate(scenarios):
            records = [
                item for item in metrics
                if item["scenario"] == scenario
                and item["controller"] == controller
                and item.get(metric_name) is not None
            ]
            if not records:
                continue
            values = [float(item[metric_name]) for item in records]
            xs.append(float(positions[index] + (controller_index - 0.5) * width))
            means.append(sum(values) / len(values))
            deviations.append(
                float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            )
        if xs:
            axis.bar(
                xs,
                means,
                width,
                yerr=deviations,
                capsize=3,
                label=controller,
            )
            plotted = True
    if plotted:
        axis.set_xticks(positions, scenarios, rotation=25, ha="right")
        axis.legend()
    else:
        axis.text(0.5, 0.5, "Metric unavailable in completed runs",
                  ha="center", va="center", transform=axis.transAxes)
    axis.set(title=title, ylabel=ylabel, xlabel="Scenario")
    figure.tight_layout()
    path = output / filename
    figure.savefig(path, dpi=140)
    plt.close(figure)
    return path


def _plot_network_topology(suite_directory: Path, output: Path) -> Path:
    import matplotlib.pyplot as plt
    import numpy as np

    manifest = _read_json(suite_directory / "run_manifest.json")
    network_rows: list[dict[str, str]] = []
    configuration: dict[str, Any] | None = None
    for item in manifest:
        if item.get("status") not in {
            "completed", "infeasible", "assessment_incomplete"
        }:
            continue
        run_directory = Path(item.get("run_directory", ""))
        network_path = run_directory / "network_results.csv"
        if network_path.is_file():
            with network_path.open(encoding="utf-8", newline="") as stream:
                network_rows = list(csv.DictReader(stream))
            configuration = _read_json(run_directory / "configuration.json")
            if network_rows:
                break

    figure, axis = plt.subplots(figsize=(9, 8))
    if not network_rows or configuration is None:
        axis.text(0.5, 0.5, "No IEEE-33 network snapshots available",
                  ha="center", va="center", transform=axis.transAxes)
    else:
        line_rows = [
            row for row in network_rows
            if row["record_type"] == "line" and row["step"] == "0"
        ]
        bus_ids = {
            int(row["bus"])
            for row in network_rows
            if row["record_type"] == "bus" and row["step"] == "0"
        }
        angles = np.linspace(0, 2 * np.pi, max(1, len(bus_ids)), endpoint=False)
        positions = {
            bus: (float(np.cos(angle)), float(np.sin(angle)))
            for bus, angle in zip(sorted(bus_ids), angles)
        }
        for row in line_rows:
            left = int(row["from_bus"])
            right = int(row["to_bus"])
            if left not in positions or right not in positions:
                continue
            x_values = [positions[left][0], positions[right][0]]
            y_values = [positions[left][1], positions[right][1]]
            active = row.get("in_service", "").lower() == "true"
            axis.plot(
                x_values,
                y_values,
                color="#3d596e" if active else "#9a9a9a",
                linestyle="-" if active else "--",
                linewidth=1.1,
                zorder=1,
            )
        load_buses = {
            int(item["bus"]) for item in configuration.get("loads", [])
        }
        der_buses = {
            int(item["bus"])
            for key in ("pv", "wind", "battery", "pvs", "winds", "batteries")
            for item in (
                configuration.get(key, [])
                if isinstance(configuration.get(key), list)
                else [configuration[key]]
                if configuration.get(key)
                else []
            )
        }
        for bus, (x, y) in positions.items():
            color = "#c74343" if bus in load_buses else "#287c59" if bus in der_buses else "#345a7c"
            axis.scatter([x], [y], s=130, color=color, edgecolor="white", zorder=2)
            axis.text(x, y, str(bus), color="white", ha="center", va="center", fontsize=7, zorder=3)
        axis.scatter([], [], color="#c74343", label="Configured load bus")
        axis.scatter([], [], color="#287c59", label="Configured DER bus")
        axis.plot([], [], color="#3d596e", label="In-service branch")
        axis.plot([], [], color="#9a9a9a", linestyle="--", label="Out-of-service branch")
        axis.legend(loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=2, fontsize=8)
        axis.set_title("IEEE-33 network topology (schematic bus layout)")
        axis.text(
            0.5,
            -0.13,
            "Circular positions are for legibility only; they do not represent geographic distance.",
            ha="center",
            transform=axis.transAxes,
            fontsize=8,
        )
        axis.set_aspect("equal")
        axis.axis("off")
    figure.tight_layout()
    path = output / "network_topology.png"
    figure.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(figure)
    return path


def _plot_optimizer_convergence(suite_directory: Path, output: Path) -> Path:
    import matplotlib.pyplot as plt

    manifest = _read_json(suite_directory / "run_manifest.json")
    figure, axis = plt.subplots(figsize=(9, 5))
    plotted = False
    labeled_scenarios: set[str] = set()
    for item in manifest:
        if item.get("controller") != "optimization" or item.get("status") not in {
            "completed", "infeasible", "assessment_incomplete"
        }:
            continue
        path = Path(item["run_directory"]) / "optimization.json"
        if not path.is_file():
            continue
        records = _read_json(path)
        for record in records:
            history = record.get("convergence_history", [])
            points = [
                (point["generation"], point["best_objectives"][0])
                for point in history
                if point.get("best_objectives")
            ]
            if points:
                scenario = item["scenario"]
                axis.plot(
                    [point[0] for point in points],
                    [point[1] for point in points],
                    alpha=0.55,
                    label=(
                        scenario
                        if scenario not in labeled_scenarios
                        else "_nolegend_"
                    ),
                )
                labeled_scenarios.add(scenario)
                plotted = True
    if plotted:
        axis.set_xlabel("Optimizer generation")
        axis.set_ylabel("Best objective value (configured objective units)")
        axis.legend(fontsize=7, ncol=3)
    else:
        axis.text(0.5, 0.5, "No optimizer convergence history available",
                  ha="center", va="center", transform=axis.transAxes)
    axis.set_title("Optimization convergence (descriptive; not an optimality proof)")
    figure.tight_layout()
    path = output / "optimizer_convergence.png"
    figure.savefig(path, dpi=140)
    plt.close(figure)
    return path


def generate_suite_plots(suite_directory: str | Path) -> tuple[Path, ...]:
    """Generate labelled suite comparisons from persisted result metrics."""
    root = Path(suite_directory)
    output = root / "plots"
    output.mkdir(exist_ok=True)
    metrics = _read_json(root / "metrics.json")
    paths = [
        _plot_metric(
            metrics, output, "total_cost_including_unserved_energy",
            "Operating cost by scenario and controller",
            "Cost (configured currency units)", "operating_cost_comparison.png",
        ),
        _plot_metric(
            metrics, output, "renewable_utilization",
            "Renewable utilization by scenario and controller",
            "Utilization (fraction)", "renewable_utilization_comparison.png",
        ),
        _plot_metric(
            metrics, output, "renewable_curtailment_kwh",
            "Renewable curtailment by scenario and controller",
            "Energy (kWh)", "renewable_curtailment_comparison.png",
        ),
        _plot_metric(
            metrics, output, "total_unserved_energy_kwh",
            "Total involuntary unserved energy",
            "Energy (kWh)", "unserved_energy_comparison.png",
        ),
        _plot_metric(
            metrics, output, "weighted_unserved_energy_kwh",
            "Priority-weighted unserved energy",
            "Weighted energy (kWh × priority weight)",
            "weighted_unserved_energy_comparison.png",
        ),
        _plot_metric(
            metrics, output, "battery_throughput_kwh",
            "Battery throughput",
            "Energy throughput (kWh)", "battery_throughput_comparison.png",
        ),
        _plot_metric(
            metrics, output, "battery_final_soc",
            "Final battery state of charge",
            "State of charge (fraction)", "battery_final_soc_comparison.png",
        ),
        _plot_metric(
            metrics, output, "minimum_voltage_pu",
            "Minimum bus voltage",
            "Voltage (pu)", "minimum_voltage_comparison.png",
        ),
        _plot_metric(
            metrics, output, "voltage_deviation_pu",
            "Average voltage deviation",
            "Voltage deviation (pu)", "voltage_deviation_comparison.png",
        ),
        _plot_metric(
            metrics, output, "active_network_losses_kwh",
            "Network active-energy losses",
            "Energy losses (kWh)", "network_losses_comparison.png",
        ),
        _plot_metric(
            metrics, output, "maximum_line_loading_percent",
            "Maximum branch loading where explicit ratings are available",
            "Loading (%)", "branch_loading_comparison.png",
        ),
        _plot_metric(
            metrics, output, "execution_time_seconds",
            "Execution time by scenario and controller",
            "Wall-clock time (s)", "execution_time_comparison.png",
        ),
        _plot_metric(
            metrics, output, "selected_objective_mean",
            "Mean selected optimizer objective",
            "Objective (configured objective units)",
            "optimization_objective_comparison.png",
        ),
    ]
    paths.append(_plot_network_topology(root, output))
    paths.append(_plot_optimizer_convergence(root, output))
    return tuple(paths)
