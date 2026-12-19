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
    statcom_mode: str,
) -> Path:
    import matplotlib.pyplot as plt
    import numpy as np

    scenarios = sorted({item["scenario"] for item in metrics})
    strategies = ("rule-based", "pso", "ga", "fa", "gwo", "smo-fa", "nsga2")
    positions = np.arange(len(scenarios))
    width = min(0.82 / len(strategies), 0.16)
    figure, axis = plt.subplots(figsize=(max(12, len(scenarios) * 1.8), 5))
    plotted = False
    for strategy_index, strategy in enumerate(strategies):
        means: list[float] = []
        deviations: list[float] = []
        xs: list[float] = []
        for index, scenario in enumerate(scenarios):
            records = [
                item for item in metrics
                if item["scenario"] == scenario
                and (
                    item.get("strategy")
                    or item.get("optimization_algorithm")
                    or item.get("controller")
                ) == strategy
                and item.get("statcom_mode", "configured") == statcom_mode
                and item.get(metric_name) is not None
            ]
            if not records:
                continue
            values = [float(item[metric_name]) for item in records]
            xs.append(
                float(
                    positions[index]
                    + (strategy_index - (len(strategies) - 1) / 2) * width
                )
            )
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
                label=strategy,
            )
            plotted = True
    if plotted:
        axis.set_xticks(positions, scenarios, rotation=25, ha="right")
        axis.legend(ncol=4, fontsize=8)
    else:
        axis.text(0.5, 0.5, "Metric unavailable in completed runs",
                  ha="center", va="center", transform=axis.transAxes)
    axis.set(title=f"{title} (STATCOM {statcom_mode})", ylabel=ylabel, xlabel="Scenario")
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


def _plot_optimizer_convergence(
    suite_directory: Path, output: Path
) -> tuple[Path, ...]:
    import matplotlib.pyplot as plt

    manifest = _read_json(suite_directory / "run_manifest.json")
    grouped: dict[
        str, dict[str, dict[str, dict[int, list[float]]]]
    ] = {}
    for item in manifest:
        if item.get("controller") != "optimization" or item.get("status") not in {
            "completed", "infeasible", "assessment_incomplete"
        }:
            continue
        path = Path(item["run_directory"]) / "optimization.json"
        if not path.is_file():
            continue
        algorithm = item.get("algorithm") or item.get("strategy") or "optimization"
        mode = item.get("statcom_mode", "configured")
        scenario = item["scenario"]
        records = _read_json(path)
        for record in records:
            history = record.get("convergence_history", [])
            for point in history:
                objectives = point.get("best_objectives")
                if not objectives or not isinstance(point.get("generation"), int):
                    continue
                generation = int(point["generation"])
                grouped.setdefault(mode, {}).setdefault(
                    algorithm, {}
                ).setdefault(scenario, {}).setdefault(generation, []).append(
                    float(objectives[0])
                )

    paths = []
    modes = sorted({item.get("statcom_mode", "configured") for item in manifest})
    for mode in modes:
        figure, axes = plt.subplots(2, 3, figsize=(15, 8), squeeze=False)
        colors = plt.get_cmap("tab10")
        mode_groups = grouped.get(mode, {})
        for axis, algorithm in zip(
            axes.flat, ("pso", "ga", "fa", "gwo", "smo-fa", "nsga2")
        ):
            algorithm_groups = mode_groups.get(algorithm, {})
            plotted = False
            for scenario_index, (scenario, generations) in enumerate(
                sorted(algorithm_groups.items())
            ):
                ordered_generations = sorted(generations)
                means = [
                    sum(generations[generation]) / len(generations[generation])
                    for generation in ordered_generations
                ]
                axis.plot(
                    ordered_generations,
                    means,
                    color=colors(scenario_index % 10),
                    label=scenario,
                    alpha=0.85,
                )
                plotted = True
            if plotted:
                axis.legend(fontsize=6, loc="best")
            else:
                axis.text(
                    0.5,
                    0.5,
                    "No convergence history",
                    ha="center",
                    va="center",
                    transform=axis.transAxes,
                )
            axis.set_title(algorithm.upper())
            axis.set_xlabel("Optimizer generation")
            axis.set_ylabel("Best first objective component")
        figure.suptitle(
            f"Optimizer convergence, STATCOM {mode} "
            "(descriptive only; NSGA-II is multi-objective)"
        )
        figure.tight_layout(rect=(0, 0, 1, 0.95))
        filename = f"optimizer_convergence_statcom_{mode}.png"
        path = output / filename
        figure.savefig(path, dpi=140)
        plt.close(figure)
        paths.append(path)
    return tuple(paths)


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
        group_value = item.get(group_key) or item.get("algorithm") or "unclassified"
        group = f"{group_value} / STATCOM {item.get('statcom_mode', 'configured')}"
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


def _plot_statcom_delta(
    metrics: list[dict[str, Any]],
    output: Path,
    metric_name: str,
    title: str,
    filename: str,
) -> Path | None:
    import matplotlib.pyplot as plt
    import numpy as np

    paired: dict[tuple[str, str, int], dict[str, float]] = {}
    for item in metrics:
        mode = item.get("statcom_mode")
        value = item.get(metric_name)
        if mode not in {"on", "off"} or not isinstance(value, (int, float)):
            continue
        strategy = (
            item.get("strategy")
            or item.get("optimization_algorithm")
            or item.get("controller")
        )
        key = (item["scenario"], str(strategy), int(item.get("seed", 0)))
        paired.setdefault(key, {})[mode] = float(value)
    differences: dict[tuple[str, str], list[float]] = {}
    for (scenario, strategy, _seed), values in paired.items():
        if {"on", "off"} <= values.keys():
            differences.setdefault((scenario, strategy), []).append(
                values["on"] - values["off"]
            )
    if not differences:
        return None

    scenarios = sorted({scenario for scenario, _strategy in differences})
    strategy_order = ("rule-based", "pso", "ga", "fa", "gwo", "smo-fa", "nsga2")
    strategies = [
        strategy
        for strategy in strategy_order
        if any(key[1] == strategy for key in differences)
    ]
    matrix = np.full((len(strategies), len(scenarios)), np.nan)
    for row_index, strategy in enumerate(strategies):
        for column_index, scenario in enumerate(scenarios):
            values = differences.get((scenario, strategy))
            if values:
                matrix[row_index, column_index] = sum(values) / len(values)

    finite = matrix[np.isfinite(matrix)]
    extent = max(abs(float(finite.min())), abs(float(finite.max())), 1e-9)
    figure, axis = plt.subplots(
        figsize=(max(10, len(scenarios) * 1.45), max(4, len(strategies) * 0.62))
    )
    image = axis.imshow(
        matrix,
        cmap="RdBu_r",
        vmin=-extent,
        vmax=extent,
        aspect="auto",
    )
    axis.set_xticks(range(len(scenarios)), scenarios, rotation=25, ha="right")
    axis.set_yticks(range(len(strategies)), strategies)
    for row_index in range(len(strategies)):
        for column_index in range(len(scenarios)):
            value = matrix[row_index, column_index]
            if np.isfinite(value):
                axis.text(
                    column_index,
                    row_index,
                    f"{value:.3g}",
                    ha="center",
                    va="center",
                    fontsize=8,
                )
    axis.set_title(f"{title} (STATCOM on − off)")
    axis.set_xlabel("Scenario")
    axis.set_ylabel("EMS strategy")
    figure.colorbar(image, ax=axis, label="On − off")
    figure.tight_layout()
    path = output / filename
    figure.savefig(path, dpi=140)
    plt.close(figure)
    return path


def _plot_source_usage(
    metrics: list[dict[str, Any]], output: Path
) -> tuple[Path, ...]:
    import matplotlib.pyplot as plt
    import numpy as np

    source_fields = (
        ("pv_used_kw", "PV"),
        ("wind_used_kw", "Wind"),
        ("conventional_generation_kw", "Conventional"),
        ("grid_import_kw", "Grid import"),
        ("battery_discharge_kw", "Battery discharge"),
    )
    disposition_fields = (
        ("served_load_kw", "Served load"),
        ("battery_charge_kw", "Battery charge"),
        ("grid_export_kw", "Grid export"),
        ("renewable_curtailment_kw", "Curtailment"),
        ("unserved_load_kw", "Unserved load"),
        ("active_network_losses_kw", "Network losses"),
    )
    grouped: dict[tuple[str, str, str, int], dict[str, float]] = {}
    for item in metrics:
        run_directory = item.get("run_directory")
        if not run_directory:
            continue
        path = Path(str(run_directory)) / "source_dispatch.csv"
        if not path.is_file():
            continue
        key = (
            item["scenario"],
            item.get("statcom_mode", "configured"),
            item.get("strategy")
            or item.get("optimization_algorithm")
            or item.get("controller"),
            int(item.get("seed", 0)),
        )
        totals = grouped.setdefault(key, {})
        with path.open(encoding="utf-8", newline="") as stream:
            for record in csv.DictReader(stream):
                timestep_hours = float(record["timestep_minutes"]) / 60
                for field, _label in (*source_fields, *disposition_fields):
                    totals[field] = totals.get(field, 0.0) + (
                        float(record.get(field) or 0.0) * timestep_hours
                    )

    modes = sorted({key[1] for key in grouped})
    scenarios = sorted({key[0] for key in grouped})
    strategy_order = ("rule-based", "pso", "ga", "fa", "gwo", "smo-fa", "nsga2")
    paths = []
    for scenario in scenarios:
        for mode in modes:
            selections = {
                strategy: [
                    values
                    for (case_scenario, case_mode, case_strategy, _seed), values
                    in grouped.items()
                    if case_scenario == scenario
                    and case_mode == mode
                    and case_strategy == strategy
                ]
                for strategy in strategy_order
            }
            strategies = [strategy for strategy, values in selections.items() if values]
            if not strategies:
                continue
            positions = np.arange(len(strategies))
            figure, axes = plt.subplots(1, 2, figsize=(15, 5))
            bottom = np.zeros(len(strategies))
            for field, label in source_fields:
                heights = [
                    sum(item.get(field, 0.0) for item in selections[strategy])
                    / len(selections[strategy])
                    for strategy in strategies
                ]
                axes[0].bar(positions, heights, bottom=bottom, label=label)
                bottom += np.asarray(heights)
            axes[0].set_title("Energy supplied by source")
            axes[0].set_ylabel("Energy (kWh)")
            axes[0].legend(fontsize=8)
            bar_width = 0.8 / len(disposition_fields)
            for field_index, (field, label) in enumerate(disposition_fields):
                heights = [
                    sum(item.get(field, 0.0) for item in selections[strategy])
                    / len(selections[strategy])
                    for strategy in strategies
                ]
                axes[1].bar(
                    positions
                    + (field_index - (len(disposition_fields) - 1) / 2)
                    * bar_width,
                    heights,
                    bar_width,
                    label=label,
                )
            axes[1].set_title("Energy served, stored, exported, or unserved")
            axes[1].set_ylabel("Energy (kWh)")
            axes[1].legend(fontsize=7, ncol=2)
            for axis in axes:
                axis.set_xticks(positions, strategies, rotation=25, ha="right")
                axis.set_xlabel("EMS strategy")
            figure.suptitle(
                f"Source use and energy disposition: {scenario}, STATCOM {mode}"
            )
            figure.tight_layout()
            path = output / f"source_usage_{scenario}_statcom_{mode}.png"
            figure.savefig(path, dpi=140)
            plt.close(figure)
            paths.append(path)
    return tuple(paths)


def generate_suite_plots(suite_directory: str | Path) -> tuple[Path, ...]:
    """Generate labelled suite comparisons from persisted result metrics."""
    root = Path(suite_directory)
    output = root / "plots"
    output.mkdir(exist_ok=True)
    metrics = _read_json(root / "metrics.json")
    modes = sorted(
        {item.get("statcom_mode", "configured") for item in metrics}
    ) or ["configured"]
    metric_specs = (
        (
            "total_cost_including_unserved_energy",
            "Operating cost by scenario and strategy",
            "Cost (configured currency units)",
            "operating_cost_comparison",
        ),
        (
            "renewable_utilization",
            "Renewable utilization by scenario and strategy",
            "Utilization (fraction)",
            "renewable_utilization_comparison",
        ),
        (
            "renewable_curtailment_kwh",
            "Renewable curtailment by scenario and strategy",
            "Energy (kWh)",
            "renewable_curtailment_comparison",
        ),
        (
            "total_unserved_energy_kwh",
            "Total involuntary unserved energy",
            "Energy (kWh)",
            "unserved_energy_comparison",
        ),
        (
            "weighted_unserved_energy_kwh",
            "Priority-weighted unserved energy",
            "Weighted energy (kWh × priority weight)",
            "weighted_unserved_energy_comparison",
        ),
        (
            "battery_throughput_kwh",
            "Battery throughput",
            "Energy throughput (kWh)",
            "battery_throughput_comparison",
        ),
        (
            "battery_final_soc",
            "Final battery state of charge",
            "State of charge (fraction)",
            "battery_final_soc_comparison",
        ),
        (
            "minimum_voltage_pu",
            "Minimum bus voltage",
            "Voltage (pu)",
            "minimum_voltage_comparison",
        ),
        (
            "maximum_voltage_pu",
            "Maximum bus voltage",
            "Voltage (pu)",
            "maximum_voltage_comparison",
        ),
        (
            "voltage_deviation_pu",
            "Average voltage deviation",
            "Voltage deviation (pu)",
            "voltage_deviation_comparison",
        ),
        (
            "active_network_losses_kwh",
            "Network active-energy losses",
            "Energy losses (kWh)",
            "network_losses_comparison",
        ),
        (
            "reactive_network_losses_kvarh",
            "Network reactive-energy losses",
            "Reactive energy losses (kvarh)",
            "reactive_network_losses_comparison",
        ),
        (
            "maximum_line_loading_percent",
            "Maximum branch loading where explicit ratings are available",
            "Loading (%)",
            "branch_loading_comparison",
        ),
        (
            "execution_time_seconds",
            "Execution time by scenario and strategy",
            "Wall-clock time (s)",
            "execution_time_comparison",
        ),
        (
            "selected_objective_mean",
            "Mean selected optimizer objective",
            "Objective (configured objective units)",
            "optimization_objective_comparison",
        ),
    )
    paths: list[Path] = []
    for mode in modes:
        suffix = "" if len(modes) == 1 and mode == "configured" else f"_statcom_{mode}"
        paths.extend(
            _plot_metric(
                metrics,
                output,
                metric_name,
                title,
                ylabel,
                f"{filename}{suffix}.png",
                mode,
            )
            for metric_name, title, ylabel, filename in metric_specs
        )
    if {"off", "on"} <= set(modes):
        delta_specs = (
            (
                "minimum_voltage_pu",
                "Change in minimum bus voltage",
                "statcom_delta_minimum_voltage.png",
            ),
            (
                "voltage_deviation_pu",
                "Change in voltage deviation",
                "statcom_delta_voltage_deviation.png",
            ),
            (
                "active_network_losses_kwh",
                "Change in active network losses",
                "statcom_delta_active_losses.png",
            ),
            (
                "reactive_network_losses_kvarh",
                "Change in reactive network losses",
                "statcom_delta_reactive_losses.png",
            ),
            (
                "weighted_unserved_energy_kwh",
                "Change in priority-weighted unserved energy",
                "statcom_delta_weighted_unserved.png",
            ),
        )
        for metric_name, title, filename in delta_specs:
            path = _plot_statcom_delta(
                metrics, output, metric_name, title, filename
            )
            if path is not None:
                paths.append(path)
    paths.extend(_plot_source_usage(metrics, output))
    paths.append(_plot_network_topology(root, output))
    paths.extend(_plot_optimizer_convergence(root, output))
    paths.append(
        _plot_candidate_diversity(
            _read_json(root / "run_manifest.json"),
            output,
            group_key="strategy",
            filename="optimizer_candidate_diversity.png",
            title=(
                "Per-generation candidate diversity and repair diagnostics "
                "(mean across matched runs; descriptive)"
            ),
        )
    )
    return tuple(paths)
