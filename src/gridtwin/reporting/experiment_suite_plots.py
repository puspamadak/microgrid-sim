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


def _numeric_mean(records: list[dict[str, Any]], field: str) -> float | None:
    values = [
        float(record[field])
        for record in records
        if isinstance(record.get(field), (int, float))
        and not isinstance(record.get(field), bool)
    ]
    return sum(values) / len(values) if values else None


def _plot_candidate_diversity(
    manifest: list[dict[str, Any]],
    output: Path,
    *,
    group_key: str,
    filename: str,
    title: str,
) -> Path:
    """Plot per-generation diversity, repair, and feasibility diagnostics."""

    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    grouped: dict[str, dict[int, list[dict[str, Any]]]] = {}
    for item in manifest:
        if item.get("status") is not None and item.get("status") not in {
            "completed",
            "infeasible",
            "assessment_incomplete",
        }:
            continue
        run_directory = item.get("run_directory")
        if not run_directory:
            continue
        optimization_path = Path(str(run_directory)) / "optimization.json"
        if not optimization_path.is_file():
            continue
        group = str(item.get(group_key, "unclassified"))
        for record in _read_json(optimization_path):
            if not isinstance(record, dict):
                continue
            diagnostics = record.get("candidate_diagnostics") or {}
            for generation in diagnostics.get("per_generation") or []:
                if not isinstance(generation, dict):
                    continue
                generation_index = generation.get("generation")
                if not isinstance(generation_index, (int, float)) or isinstance(
                    generation_index, bool
                ):
                    continue
                grouped.setdefault(group, {}).setdefault(
                    int(generation_index), []
                ).append(generation)

    figure, axes = plt.subplots(2, 2, figsize=(12, 8))
    flat_axes = list(axes.flat)
    plotted = False
    if grouped:
        colors = plt.get_cmap("tab10")
        handles: list[Any] = []
        for index, group in enumerate(sorted(grouped)):
            color = colors(index % 10)
            handles.append(Line2D([0], [0], color=color, label=group))
            generations = sorted(grouped[group])
            series = {
                field: [
                    _numeric_mean(grouped[group][generation], field)
                    for generation in generations
                ]
                for field in (
                    "unique_raw_candidates",
                    "unique_repaired_candidates",
                    "feasible_before_repair",
                    "feasible_after_repair",
                    "repair_modified_fraction",
                    "repair_induced_collapse_fraction",
                )
            }

            def draw(axis: Any, field: str, **kwargs: Any) -> None:
                nonlocal plotted
                points = [
                    (generation, value)
                    for generation, value in zip(generations, series[field])
                    if value is not None
                ]
                if points:
                    axis.plot(
                        [item[0] for item in points],
                        [item[1] for item in points],
                        color=color,
                        marker=".",
                        **kwargs,
                    )
                    plotted = True

            draw(flat_axes[0], "unique_repaired_candidates", linestyle="-")
            draw(flat_axes[0], "unique_raw_candidates", linestyle="--")
            draw(flat_axes[1], "feasible_after_repair", linestyle="-")
            draw(flat_axes[1], "feasible_before_repair", linestyle="--")
            draw(flat_axes[2], "repair_modified_fraction", linestyle="-")
            draw(flat_axes[3], "repair_induced_collapse_fraction", linestyle="-")
        if plotted:
            figure.legend(
                handles=handles,
                loc="lower center",
                ncol=min(4, len(handles)),
                fontsize=7,
            )
    if not plotted:
        for axis in flat_axes:
            axis.text(
                0.5,
                0.5,
                "No per-generation candidate diagnostics available",
                ha="center",
                va="center",
                transform=axis.transAxes,
            )
    flat_axes[0].set_title(
        "Unique candidates (solid: repaired, dashed: raw)"
    )
    flat_axes[1].set_title(
        "Feasible candidates (solid: after repair, dashed: before)"
    )
    flat_axes[2].set_title("Repair-modified candidate fraction")
    flat_axes[3].set_title("Repair-induced candidate collapse fraction")
    for axis in flat_axes:
        axis.set_xlabel("Optimizer generation")
    flat_axes[0].set_ylabel("Unique candidates (count)")
    flat_axes[1].set_ylabel("Feasible candidates (count)")
    flat_axes[2].set_ylabel("Modified fraction (0-1)")
    flat_axes[3].set_ylabel("Collapsed fraction (0-1)")
    for axis in flat_axes[2:]:
        axis.set_ylim(bottom=0.0, top=1.05)
    figure.suptitle(title)
    figure.tight_layout(rect=(0, 0.06 if plotted else 0, 1, 0.96))
    path = output / filename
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
    paths.append(
        _plot_candidate_diversity(
            _read_json(root / "run_manifest.json"),
            output,
            group_key="scenario",
            filename="optimizer_candidate_diversity.png",
            title=(
                "Per-generation candidate diversity and repair diagnostics "
                "(mean across matched runs; descriptive)"
            ),
        )
    )
    return tuple(paths)
