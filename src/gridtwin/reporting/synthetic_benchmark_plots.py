"""Plot synthetic IEEE-33 benchmark data."""

from __future__ import annotations

import ast
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")


def _read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _number(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _structured(value: Any, default: Any) -> Any:
    if not isinstance(value, str) or not value:
        return default
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        try:
            return ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return default


def _truth(value: Any) -> bool:
    return value is True or str(value).strip().lower() in {"1", "true", "yes"}


def _branch_loading_records(root: Path) -> list[dict[str, Any]]:
    aggregate = root / "branch_loading.csv"
    if aggregate.is_file():
        return _read_csv(aggregate)

    manifest = json.loads((root / "run_manifest.json").read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = []
    for run in manifest:
        run_directory = Path(run["run_directory"])
        if not run_directory.is_dir():
            run_parts = run_directory.parts
            if "runs" in run_parts:
                run_directory = root.joinpath(*run_parts[run_parts.index("runs"):])
        line_path = run_directory / "line_loadings.csv"
        if not line_path.is_file():
            continue
        for line in _read_csv(line_path):
            current_a = _number(line.get("current_a"))
            rated_current_a = _number(line.get("rated_current_a"))
            loading_percent = (
                100 * current_a / rated_current_a if rated_current_a > 0 else None
            )
            records.append({
                "scenario": run["scenario"],
                "controller": run["controller"],
                "algorithm": run.get("algorithm") or "",
                "statcom": run["statcom_mode"],
                "step": int(line["step"]),
                "time_hours": _number(line["time_hours"]),
                "branch_id": line["branch_id"],
                "from_bus": line["from_bus"],
                "to_bus": line["to_bus"],
                "current_a": current_a,
                "rated_current_a": rated_current_a or None,
                "loading_percent": loading_percent,
                "thermal_overload": (
                    loading_percent > 100 if loading_percent is not None else None
                ),
            })
    return records


def _case_artifact_records(root: Path, filename: str) -> list[dict[str, Any]]:
    aggregate = root / filename
    if aggregate.is_file():
        return _read_csv(aggregate)
    manifest_path = root / "run_manifest.json"
    if not manifest_path.is_file():
        return []

    records: list[dict[str, Any]] = []
    for run in json.loads(manifest_path.read_text(encoding="utf-8")):
        run_directory = Path(run["run_directory"])
        if not run_directory.is_dir():
            parts = run_directory.parts
            if "runs" in parts:
                run_directory = root.joinpath(*parts[parts.index("runs"):])
        artifact = run_directory / filename
        if not artifact.is_file():
            continue
        for record in _read_csv(artifact):
            records.append({
                "scenario": run["scenario"],
                "controller": run["controller"],
                "algorithm": run.get("algorithm") or "",
                "statcom": run.get("statcom_mode", ""),
                **record,
            })
    return records


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_comparison_tables(root: Path, summaries: list[dict[str, Any]],
                             timeseries: list[dict[str, Any]]) -> None:
    algorithms = ("rule-based",) + tuple(sorted({
        row["algorithm"] for row in summaries if row.get("algorithm")
    }))
    algorithm_comparison = []
    for algorithm in algorithms:
        group = [row for row in summaries
                 if (row.get("algorithm") or "rule-based") == algorithm]
        algorithm_comparison.append({
            "algorithm": algorithm,
            "case_count": len(group),
            "mean_unserved_energy_kwh": (
                sum(_number(row.get("total_unserved_energy_kwh")) for row in group) / len(group)
                if group else 0.0
            ),
            "mean_weighted_unserved_energy_kwh": (
                sum(_number(row.get("weighted_unserved_energy_kwh")) for row in group) / len(group)
                if group else 0.0
            ),
            "mean_grid_import_kwh": (
                sum(_number(row.get("grid_import_kwh")) for row in group) / len(group)
                if group else 0.0
            ),
            "mean_active_loss_kwh": (
                sum(_number(row.get("active_loss_kwh")) for row in group) / len(group)
                if group else 0.0
            ),
            "mean_synthetic_operating_cost": (
                sum(_number(row.get("synthetic_operating_cost")) for row in group) / len(group)
                if group else 0.0
            ),
        })

    statcom_comparison = []
    for mode in ("off", "on"):
        cases = [row for row in summaries if row.get("statcom") == mode]
        steps = [row for row in timeseries if row.get("statcom") == mode]
        statcom_comparison.append({
            "statcom": mode,
            "case_count": len(cases),
            "minimum_voltage_pu": min(
                (_number(row.get("minimum_voltage_pu")) for row in steps), default=0.0
            ),
            "maximum_voltage_pu": max(
                (_number(row.get("maximum_voltage_pu")) for row in steps), default=0.0
            ),
            "voltage_violation_bus_intervals": sum(
                int(_number(row.get("out_of_limit_bus_intervals"))) for row in steps
            ),
            "mean_weighted_unserved_energy_kwh": (
                sum(_number(row.get("weighted_unserved_energy_kwh")) for row in cases)
                / len(cases) if cases else 0.0
            ),
            "mean_active_loss_kwh": (
                sum(_number(row.get("active_loss_kwh")) for row in cases)
                / len(cases) if cases else 0.0
            ),
        })

    scenario_comparison = []
    for scenario in sorted({row["scenario"] for row in summaries}):
        group = [row for row in summaries if row["scenario"] == scenario]
        scenario_comparison.append({
            "scenario": scenario,
            "case_count": len(group),
            "mean_demand_kwh": (
                sum(_number(row.get("total_load_demand_kwh")) for row in group) / len(group)
                if group else 0.0
            ),
            "mean_unserved_energy_kwh": (
                sum(_number(row.get("total_unserved_energy_kwh")) for row in group) / len(group)
                if group else 0.0
            ),
            "mean_weighted_unserved_energy_kwh": (
                sum(_number(row.get("weighted_unserved_energy_kwh")) for row in group)
                / len(group) if group else 0.0
            ),
            "mean_grid_import_kwh": (
                sum(_number(row.get("grid_import_kwh")) for row in group) / len(group)
                if group else 0.0
            ),
            "minimum_voltage_pu": min(
                (_number(row.get("minimum_voltage_pu")) for row in group), default=0.0
            ),
            "maximum_branch_loading_percent": max(
                (_number(row.get("maximum_branch_loading_percent")) for row in group),
                default=0.0,
            ),
        })

    tables = {
        "algorithm_comparison": algorithm_comparison,
        "statcom_comparison": statcom_comparison,
        "scenario_comparison": scenario_comparison,
    }
    for name, table in tables.items():
        _write_csv(root / f"{name}.csv", table)
    (root / "comparisons.json").write_text(
        json.dumps(tables, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def generate_synthetic_benchmark_plots(
    directory: str | Path,
    selected_plot_names: set[str] | None = None,
) -> tuple[Path, ...]:
    """Generate aggregate plots and comparison tables from saved benchmark data."""
    root = Path(directory)
    required = (
        "summary.csv", "timeseries.csv", "source_availability.csv",
        "load_switching.csv", "branch_ratings.csv",
    )
    missing = [name for name in required if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Synthetic dataset is missing required files: {', '.join(missing)}"
        )
    summaries = _read_csv(root / "summary.csv")
    convergence = _read_csv(root / "convergence.csv") if (root / "convergence.csv").is_file() else []
    pareto = _read_csv(root / "pareto_front.csv") if (root / "pareto_front.csv").is_file() else []
    timeseries = _read_csv(root / "timeseries.csv")
    branch_rows = _branch_loading_records(root)
    if branch_rows and not (root / "branch_loading.csv").is_file():
        _write_csv(root / "branch_loading.csv", branch_rows)
    bus_rows = _case_artifact_records(root, "bus_voltages.csv")
    load_records = _case_artifact_records(root, "load_results.csv")
    source_records = _read_csv(root / "source_availability.csv")
    source_by_step = {
        (row["scenario"], int(row["step"])): row for row in source_records
    }
    buses_by_step: dict[tuple[str, str, str, str, int], list[dict[str, Any]]] = {}
    for row in bus_rows:
        key = (row["scenario"], row["controller"], row.get("algorithm", ""),
               row["statcom"], int(row["step"]))
        buses_by_step.setdefault(key, []).append(row)
    loads_by_step: dict[tuple[str, str, str, str, int], list[dict[str, Any]]] = {}
    for row in load_records:
        key = (row["scenario"], row["controller"], row.get("algorithm", ""),
               row["statcom"], int(row["step"]))
        loads_by_step.setdefault(key, []).append(row)

    enriched_timeseries: list[dict[str, Any]] = []
    for original in timeseries:
        row = dict(original)
        key = (row["scenario"], row["controller"], row.get("algorithm", ""),
               row["statcom"], int(row["step"]))
        buses = buses_by_step.get(key, [])
        if buses:
            voltages = [_number(item.get("voltage_pu")) for item in buses]
            row["minimum_voltage_pu"] = min(voltages)
            row["maximum_voltage_pu"] = max(voltages)
            row["voltage_deviation_pu"] = sum(abs(v - 1.0) for v in voltages) / len(voltages)
            row["out_of_limit_bus_intervals"] = sum(v < 0.95 or v > 1.05 for v in voltages)
        else:
            row["minimum_voltage_pu"] = _number(row.get("minimum_voltage_pu"))
            row["maximum_voltage_pu"] = _number(row.get("maximum_voltage_pu"))
            row["voltage_deviation_pu"] = 0.0
            row["out_of_limit_bus_intervals"] = 0

        scenario_sources = source_by_step.get((row["scenario"], int(row["step"])), {})
        row["load_demand_kw"] = _number(row.get("load_demand_kw", row.get("load_kw")))
        row["pv_used_kw"] = _number(row.get("pv_used_kw", row.get("pv_generation_kw")))
        row["wind_used_kw"] = _number(row.get("wind_used_kw", row.get("wind_generation_kw")))
        row["pv_available_kw"] = _number(row.get("pv_available_kw")) or sum(
            _number(scenario_sources.get(f"pv-{device}_available_kw"))
            for device in (1, 2)
        )
        row["wind_available_kw"] = _number(row.get("wind_available_kw")) or sum(
            _number(scenario_sources.get(f"wind-{device}_available_kw"))
            for device in (1, 2)
        )
        row["renewable_available_kw"] = row["pv_available_kw"] + row["wind_available_kw"]
        row["battery_1_power_kw"] = _number(
            row.get("battery_1_power_kw", row.get("battery_battery-1_power_kw"))
        )
        row["battery_2_power_kw"] = _number(
            row.get("battery_2_power_kw", row.get("battery_battery-2_power_kw"))
        )
        row["battery_1_soc"] = _number(
            row.get("battery_1_soc", row.get("battery_battery-1_soc"))
        )
        row["battery_2_soc"] = _number(
            row.get("battery_2_soc", row.get("battery_battery-2_soc"))
        )
        row["battery_1_charge_kw"] = max(0.0, -row["battery_1_power_kw"])
        row["battery_2_charge_kw"] = max(0.0, -row["battery_2_power_kw"])
        row["active_loss_kw"] = _number(
            row.get("active_loss_kw", row.get("active_network_losses_kw"))
        )
        row["reactive_demand_kvar"] = sum(
            _number(load.get("requested_reactive_power_kvar"))
            for load in loads_by_step.get(key, [])
        )
        statcom_values = _structured(row.get("statcom_reactive_kvar"), {})
        row["statcom_reactive_kvar"] = sum(
            _number(value) for value in statcom_values.values()
        ) if isinstance(statcom_values, dict) else _number(statcom_values)
        row["weighted_unserved_energy_kwh"] = sum(
            _number(load.get("weighted_unserved_energy_kwh"))
            for load in loads_by_step.get(key, [])
        )
        enriched_timeseries.append(row)
    timeseries = enriched_timeseries
    _write_comparison_tables(root, summaries, timeseries)
    output = root / "plots"
    output.mkdir(exist_ok=True)
    paths: list[Path] = []

    import matplotlib.pyplot as plt
    import numpy as np

    def save(figure: Any, name: str) -> Path:
        path = output / name
        if selected_plot_names is None or path.stem in selected_plot_names:
            figure.savefig(path, dpi=150, bbox_inches="tight")
            paths.append(path)
        plt.close(figure)
        return path

    algorithms = ("rule-based",) + tuple(sorted({row["algorithm"] for row in summaries if row["algorithm"]}))
    figure, axes = plt.subplots(1, 3, figsize=(16, 5))
    for axis, metric, title in (
        (axes[0], "weighted_unserved_energy_kwh", "Weighted unserved energy"),
        (axes[1], "active_loss_kwh", "Active loss"),
        (axes[2], "synthetic_operating_cost", "Operating cost"),
    ):
        values = []
        for algorithm in algorithms:
            rows = [
                row for row in summaries
                if (row["algorithm"] or "rule-based") == algorithm
            ]
            values.append(sum(_number(row[metric]) for row in rows) / len(rows) if rows else 0)
        axis.bar(algorithms, values)
        axis.set(title=title, ylabel=metric.replace("_", " "), xlabel="EMS")
        axis.tick_params(axis="x", labelrotation=35)
    figure.suptitle("Benchmark: EMS comparison (all scenarios and STATCOM modes)")
    figure.tight_layout()
    save(figure, "ems_comparison.png")

    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    for axis, metric, title in (
        (axes[0], "minimum_voltage_pu", "Worst minimum voltage"),
        (axes[1], "active_loss_kw", "Average active loss"),
    ):
        off_values = []
        on_values = []
        labels = sorted({row["scenario"] for row in timeseries})
        for scenario in labels:
            off = [row for row in timeseries if row["scenario"] == scenario and row["statcom"] == "off"]
            on = [row for row in timeseries if row["scenario"] == scenario and row["statcom"] == "on"]
            off_values.append(min(_number(row[metric]) for row in off) if off and metric == "minimum_voltage_pu"
                              else sum(_number(row[metric]) for row in off) / len(off) if off else 0)
            on_values.append(min(_number(row[metric]) for row in on) if on and metric == "minimum_voltage_pu"
                             else sum(_number(row[metric]) for row in on) / len(on) if on else 0)
        positions = range(len(labels))
        axis.bar([p - 0.18 for p in positions], off_values, 0.36, label="STATCOM off")
        axis.bar([p + 0.18 for p in positions], on_values, 0.36, label="STATCOM on")
        axis.set_xticks(list(positions), labels, rotation=25, ha="right")
        axis.set(title=title)
        axis.legend()
    figure.tight_layout()
    save(figure, "statcom_comparison.png")

    figure, axis = plt.subplots(figsize=(8, 5))
    convergence_groups: dict[tuple[str, int], list[float]] = {}
    for row in convergence:
        if row.get("scenario") != "normal" or row.get("statcom") != "off":
            continue
        objectives = _structured(row.get("best_objectives"), [])
        objective = (
            _number(row.get("best_objective"))
            if row.get("best_objective") not in (None, "")
            else _number(objectives[0]) if objectives else 0.0
        )
        key = (row.get("algorithm", ""), int(_number(row.get("generation"))))
        convergence_groups.setdefault(key, []).append(objective)
    for algorithm in sorted({key[0] for key in convergence_groups}):
        points = sorted(
            (generation, sum(values) / len(values))
            for (name, generation), values in convergence_groups.items()
            if name == algorithm and values
        )
        if points:
            axis.plot(
                [point[0] for point in points],
                [point[1] for point in points],
                label=algorithm,
            )
    axis.set(title="Optimizer traces (normal scenario, STATCOM off)",
             xlabel="Generation", ylabel="Objective")
    if convergence_groups:
        axis.legend(fontsize=8)
    plotted = bool(convergence_groups)
    if not plotted:
        axis.text(0.5, 0.5, "No convergence data", ha="center", va="center", transform=axis.transAxes)
    figure.tight_layout()
    save(figure, "optimizer_convergence.png")

    figure, axis = plt.subplots(figsize=(8, 5))
    plotted = False
    for row in pareto:
        if row["statcom"] == "on":
            continue
        axis.scatter(
            _number(row["economic_cost"]),
            _number(row["weighted_unserved_energy_kwh"]),
            alpha=0.55,
            s=18,
        )
        plotted = True
    axis.set(title="NSGA-II Pareto candidates", xlabel="Economic cost",
              ylabel="Weighted unserved energy (kWh)")
    if not plotted:
        axis.text(0.5, 0.5, "No NSGA-II Pareto data", ha="center", va="center",
                  transform=axis.transAxes)
    figure.tight_layout()
    save(figure, "pareto_front.png")

    # One representative trajectory per case, matching the shapes of the
    # persisted simulation plotting outputs.
    representative = [
        row for row in timeseries
        if row["scenario"] == "normal"
        and row["controller"] == "rule-based"
        and row["statcom"] == "on"
    ]
    times = [_number(row["time_hours"]) for row in representative]

    figure, axis = plt.subplots(figsize=(11, 5))
    axis.plot(times, [_number(row["load_demand_kw"]) for row in representative], label="Load")
    axis.plot(times, [_number(row["pv_used_kw"]) for row in representative], label="PV")
    axis.plot(times, [_number(row["wind_used_kw"]) for row in representative], label="Wind")
    axis.plot(times, [
        max(0.0, _number(row["battery_1_power_kw"]))
        + max(0.0, _number(row["battery_2_power_kw"]))
        for row in representative
    ], label="Battery discharge")
    axis.plot(times, [
        _number(row["grid_import_kw"]) - _number(row["grid_export_kw"])
        for row in representative
    ], "--", label="Grid (import +)")
    axis.set(title="Microgrid power balance", xlabel="Simulation time (h)", ylabel="Power (kW)")
    axis.legend()
    save(figure, "power_balance.png")

    figure, axis = plt.subplots(figsize=(10, 4.5))
    axis.plot(times, [_number(row["battery_1_soc"]) for row in representative], label="Battery 1 SOC")
    axis.plot(times, [_number(row["battery_2_soc"]) for row in representative], label="Battery 2 SOC")
    axis.axhline(0.20, linestyle="--", color="#a12a23", label="Minimum SOC")
    axis.axhline(0.90, linestyle="--", color="#a12a23", label="Maximum SOC")
    axis.set_ylim(0, 1)
    axis.set(title="Battery state of charge", xlabel="Simulation time (h)",
              ylabel="State of charge (fraction)")
    axis.legend()
    save(figure, "battery_soc.png")

    figure, axis = plt.subplots(figsize=(11, 5))
    axis.plot(times, [_number(row["minimum_voltage_pu"]) for row in representative],
              label="Minimum bus voltage")
    axis.plot(times, [_number(row["maximum_voltage_pu"]) for row in representative],
              label="Maximum bus voltage")
    axis.axhline(0.95, linestyle="--", color="#a12a23", label="Voltage limits")
    axis.axhline(1.05, linestyle="--", color="#a12a23")
    axis.set(title="Voltage profile", xlabel="Simulation time (h)",
              ylabel="Voltage magnitude (pu)")
    axis.legend()
    save(figure, "bus_voltage_profiles.png")

    voltage_rows = [
        row for row in bus_rows
        if row["scenario"] == "normal"
        and row["controller"] == "rule-based"
        and row["statcom"] == "on"
    ]
    bus_ids = sorted({int(row["bus"]) for row in voltage_rows})
    heatmap = np.full((len(bus_ids), len(representative)), np.nan)
    voltage_by_step = {
        (int(row["bus"]), int(row["step"])): _number(row["voltage_pu"])
        for row in voltage_rows
    }
    for column, row in enumerate(representative):
        step = int(row["step"])
        for bus_index, bus in enumerate(bus_ids):
            heatmap[bus_index, column] = voltage_by_step.get((bus, step), np.nan)
    figure, axis = plt.subplots(figsize=(11, 6))
    image = axis.imshow(heatmap, aspect="auto", origin="lower", vmin=0.95, vmax=1.05,
                        cmap="viridis", interpolation="nearest")
    figure.colorbar(image, ax=axis, label="Voltage magnitude (pu)")
    axis.set_yticks(range(len(bus_ids)), bus_ids)
    axis.set(title="Bus voltage heatmap", xlabel="Time step", ylabel="Bus")
    save(figure, "bus_voltage_heatmap.png")

    figure, (active_axis, reactive_axis) = plt.subplots(2, 1, sharex=True, figsize=(11, 6))
    active_axis.plot(times, [_number(row["active_loss_kw"]) for row in representative])
    reactive_axis.plot(times, [_number(row["reactive_demand_kvar"]) for row in representative])
    active_axis.set(title="Active losses and reactive demand", ylabel="Active loss (kW)")
    reactive_axis.set(ylabel="Reactive demand (kvar)", xlabel="Simulation time (h)")
    save(figure, "network_losses.png")

    figure, axis = plt.subplots(figsize=(11, 4))
    axis.plot(times, [
        _number(row["pv_available_kw"]) - _number(row["pv_used_kw"])
        + _number(row["wind_available_kw"]) - _number(row["wind_used_kw"])
        for row in representative
    ], label="Renewable curtailment")
    axis.plot(times, [_number(row["unserved_load_kw"]) for row in representative],
              label="Unserved load")
    axis.set(title="Curtailment and unserved load",
              xlabel="Simulation time (h)", ylabel="Power (kW)")
    axis.legend()
    save(figure, "curtailment_unserved.png")

    figure, axis = plt.subplots(figsize=(11, 4))
    axis.plot(times, [_number(row["grid_import_kw"]) for row in representative], label="Grid import")
    axis.plot(times, [_number(row["grid_export_kw"]) for row in representative], label="Grid export")
    axis.set(title="Grid import and export", xlabel="Simulation time (h)",
              ylabel="Power (kW)")
    axis.legend()
    save(figure, "grid_import_export.png")

    figure, axis = plt.subplots(figsize=(11, 5))
    axis.plot(times, [
        _number(row["served_load_kw"]) / max(_number(row["load_demand_kw"]), 1e-9)
        for row in representative
    ], marker=".")
    axis.set(title="Aggregate load served fraction",
              xlabel="Simulation time (h)", ylabel="Served fraction", ylim=(0, 1.05))
    save(figure, "demand_served.png")

    figure, axis = plt.subplots(figsize=(11, 5))
    axis.plot(times, [_number(row["pv_used_kw"]) for row in representative], label="PV")
    axis.plot(times, [_number(row["wind_used_kw"]) for row in representative], label="Wind")
    axis.plot(times, [
        max(0.0, _number(row["battery_1_power_kw"]))
        + max(0.0, _number(row["battery_2_power_kw"]))
        for row in representative
    ], label="Battery discharge")
    axis.plot(times, [_number(row["grid_import_kw"]) for row in representative], label="Grid")
    axis.set(title="Source generation mix", xlabel="Simulation time (h)",
              ylabel="Power (kW)")
    axis.legend()
    save(figure, "source_generation_mix.png")

    figure, axis = plt.subplots(figsize=(11, 5))
    axis.plot(times, [
        _number(row["battery_1_charge_kw"]) + _number(row["battery_2_charge_kw"])
        for row in representative
    ], label="Battery charge")
    axis.plot(times, [
        max(0.0, _number(row["battery_1_power_kw"]))
        + max(0.0, _number(row["battery_2_power_kw"]))
        for row in representative
    ], label="Battery discharge")
    axis.set(title="Battery charge and discharge",
              xlabel="Simulation time (h)", ylabel="Power (kW)")
    axis.legend()
    save(figure, "battery_charge_discharge.png")

    figure, axis = plt.subplots(figsize=(11, 5))
    axis.plot(times, [_number(row["renewable_available_kw"]) for row in representative],
              label="Renewable available")
    axis.plot(times, [
        _number(row["pv_used_kw"]) + _number(row["wind_used_kw"])
        for row in representative
    ], label="Renewable used")
    axis.set(title="Renewable availability and utilization",
              xlabel="Simulation time (h)", ylabel="Power (kW)")
    axis.legend()
    save(figure, "renewable_availability_utilization.png")

    figure, axis = plt.subplots(figsize=(11, 5))
    axis.plot(times, [_number(row["reactive_demand_kvar"]) for row in representative],
              label="Reactive load")
    axis.plot(times, [_number(row["statcom_reactive_kvar"]) for row in representative],
              label="STATCOM")
    axis.set(title="Reactive power dispatch", xlabel="Simulation time (h)",
              ylabel="Reactive power (kvar)")
    axis.legend()
    save(figure, "reactive_power_dispatch.png")

    switching = _read_csv(root / "load_switching.csv")
    load_ids = sorted({row["load_id"] for row in switching})
    figure, axis = plt.subplots(figsize=(11, 6))
    normal_switches = [row for row in switching if row["scenario"] == "normal"]
    for index, load_id in enumerate(load_ids):
        rows = [row for row in normal_switches if row["load_id"] == load_id]
        axis.scatter([float(row["time_hours"]) for row in rows if _truth(row["available"])],
                     [index] * sum(_truth(row["available"]) for row in rows),
                     s=30, marker="|", label=load_id)
    axis.set_yticks(range(len(load_ids)), load_ids)
    axis.set(title="Load switching timeline", xlabel="Simulation time (h)",
              ylabel="Load")
    save(figure, "load_switching_timeline.png")

    for scenario in sorted({row["scenario"] for row in timeseries}):
        scenario_rows = [
            row for row in timeseries
            if row["scenario"] == scenario
            and row["controller"] == "rule-based"
            and row["statcom"] == "on"
        ]
        if not scenario_rows:
            continue
        if scenario == "normal":
            selected = [scenario_rows[index] for index in
                        sorted({0, len(scenario_rows) // 2, len(scenario_rows) - 1})]
            figure, axis = plt.subplots(figsize=(10, 4))
            axis.plot([float(row["time_hours"]) for row in selected],
                      [float(row["minimum_voltage_pu"]) for row in selected],
                      marker="o")
            axis.axhline(0.95, linestyle="--", color="#a12a23")
            axis.set(title="Selected voltage snapshots",
                      xlabel="Simulation time (h)", ylabel="Minimum voltage (pu)")
            save(figure, "voltage_selected_snapshots.png")
            break

    labels = sorted({row["scenario"] for row in summaries})
    for axis_name, metric, title, filename in (
        ("unserved", "total_unserved_energy_kwh", "Unserved energy",
         "unserved_energy_comparison.png"),
        ("weighted", "weighted_unserved_energy_kwh", "Weighted unserved energy",
         "weighted_unserved_comparison.png"),
        ("grid", "grid_import_kwh", "Grid import",
         "grid_import_comparison.png"),
        ("loss", "active_loss_kwh", "Active losses",
         "active_loss_comparison.png"),
    ):
        figure, axis = plt.subplots(figsize=(10, 5))
        for statcom in ("off", "on"):
            values = []
            for scenario in labels:
                rows = [row for row in summaries if row["scenario"] == scenario
                        and row["statcom"] == statcom]
                values.append(sum(_number(row[metric]) for row in rows) / len(rows) if rows else 0)
            positions = np.arange(len(labels))
            axis.bar(positions + (-0.18 if statcom == "off" else 0.18), values,
                     0.36, label=f"STATCOM {statcom}")
        axis.set_xticks(positions, labels, rotation=25, ha="right")
        axis.set(title=title, ylabel=metric.replace("_", " "), xlabel="Scenario")
        axis.legend()
        save(figure, filename)

    figure, axis = plt.subplots(figsize=(10, 6))
    for statcom in ("off", "on"):
        algorithm_means = []
        algorithm_labels = ("rule-based",) + tuple(sorted(
            {row["algorithm"] for row in summaries if row["algorithm"]}
        ))
        for algorithm in algorithm_labels:
            rows = [row for row in summaries if row["statcom"] == statcom
                    and (row["algorithm"] or "rule-based") == algorithm]
            algorithm_means.append(
                sum(_number(row["weighted_unserved_energy_kwh"]) for row in rows) / len(rows)
                if rows else 0
            )
        axis.plot(algorithm_labels, algorithm_means, marker="o", label=f"STATCOM {statcom}")
    axis.set(title="EMS and STATCOM comparison",
              xlabel="EMS algorithm", ylabel="Weighted unserved energy (kWh)")
    axis.tick_params(axis="x", labelrotation=25)
    axis.legend()
    save(figure, "algorithm_statcom_comparison.png")

    figure, axis = plt.subplots(figsize=(10, 5))
    for algorithm in ("pso", "ga", "fa", "gwo", "smo-fa", "nsga2"):
        rows = [row for row in summaries if row["algorithm"] == algorithm]
        values = []
        for scenario in labels:
            scenario_rows = [row for row in rows if row["scenario"] == scenario]
            values.append(
                sum(_number(row["synthetic_operating_cost"]) for row in scenario_rows)
                / len(scenario_rows) if scenario_rows else 0
            )
        axis.plot(labels, values, marker="o", label=algorithm)
    axis.set(title="Optimizer cost by scenario",
              xlabel="Scenario", ylabel="Operating cost")
    axis.tick_params(axis="x", labelrotation=25)
    axis.legend(fontsize=8)
    save(figure, "optimizer_scenario_comparison.png")

    figure, axis = plt.subplots(figsize=(10, 6))
    for statcom in ("off", "on"):
        values = []
        for scenario in labels:
            rows = [row for row in timeseries if row["scenario"] == scenario
                    and row["statcom"] == statcom]
            values.append(
                sum(_number(row["out_of_limit_bus_intervals"]) for row in rows)
            )
        positions = np.arange(len(labels))
        axis.bar(positions + (-0.18 if statcom == "off" else 0.18),
                 values, 0.36, label=f"STATCOM {statcom}")
    axis.set_xticks(positions, labels, rotation=25, ha="right")
    axis.set(title="Voltage-limit interval counts",
              xlabel="Scenario", ylabel="Out-of-limit bus-interval count")
    axis.legend()
    save(figure, "constraint_violations.png")

    edge_branches = [
        row for row in branch_rows
        if row["scenario"] == "line-overload"
        and row["controller"] == "rule-based"
        and row["statcom"] == "off"
        and (row.get("in_service") is None or _truth(row["in_service"]))
    ]
    edge_steps = sorted({int(row["step"]) for row in edge_branches})
    edge_times = [
        next(row["time_hours"] for row in edge_branches if int(row["step"]) == step)
        for step in edge_steps
    ]
    max_loading_by_step = [
        max(
            _number(row["loading_percent"])
            for row in edge_branches if int(row["step"]) == step
            and row["loading_percent"] is not None
        )
        for step in edge_steps
    ]
    figure, axis = plt.subplots(figsize=(11, 4))
    axis.plot(edge_times, max_loading_by_step, marker=".", label="Maximum branch loading")
    axis.axhline(100, color="#a12a23", linestyle="--", label="Thermal rating (100%)")
    axis.set(title="Maximum branch loading: line-overload scenario",
             xlabel="Simulation time (h)", ylabel="Rated current (%)")
    axis.legend()
    save(figure, "maximum_line_loading.png")

    branch_peak_loading: dict[str, float] = {}
    for row in edge_branches:
        branch_id = row["branch_id"]
        branch_peak_loading[branch_id] = max(
            branch_peak_loading.get(branch_id, 0.0),
            _number(row.get("loading_percent")),
        )
    overload_branch_ids = [
        branch_id for branch_id, _ in sorted(
            branch_peak_loading.items(), key=lambda item: item[1], reverse=True
        )[:3]
    ]
    figure, axis = plt.subplots(figsize=(11, 5))
    for branch_id in overload_branch_ids:
        values = [
            row for row in edge_branches if row["branch_id"] == branch_id
        ]
        axis.plot(
            [row["time_hours"] for row in values],
            [_number(row["loading_percent"]) for row in values],
            label=branch_id,
        )
    axis.axhline(100, color="#a12a23", linestyle="--", label="Thermal rating")
    axis.set(title="Loading on the three most-loaded branches",
             xlabel="Simulation time (h)", ylabel="Rated current (%)")
    axis.legend()
    save(figure, "branch_loading.png")

    figure, axis = plt.subplots(figsize=(11, 6))
    loading_matrix = np.full((len(overload_branch_ids), len(edge_steps)), np.nan)
    for row in edge_branches:
        if row["branch_id"] in overload_branch_ids and int(row["step"]) in edge_steps:
            loading_matrix[
                overload_branch_ids.index(row["branch_id"]),
                edge_steps.index(int(row["step"])),
            ] = _number(row["loading_percent"])
    image = axis.imshow(loading_matrix, aspect="auto", origin="lower",
                        vmin=0, vmax=120, cmap="magma")
    figure.colorbar(image, ax=axis, label="Rated current (%)")
    axis.set_yticks(range(len(overload_branch_ids)), overload_branch_ids)
    axis.set(title="Branch loading heatmap: line-overload case",
             xlabel="Time step", ylabel="Branch")
    save(figure, "branch_loading_heatmap.png")

    figure, axis = plt.subplots(figsize=(11, 5))
    for branch_id in overload_branch_ids:
        values = [
            row for row in edge_branches if row["branch_id"] == branch_id
        ]
        axis.plot(
            [row["time_hours"] for row in values],
            [row["current_a"] for row in values],
            label=f"{branch_id} current",
        )
    axis.set(title="Branch current on the three most-loaded branches",
             xlabel="Simulation time (h)", ylabel="Current (A)")
    axis.legend()
    save(figure, "branch_currents.png")

    figure, axis = plt.subplots(figsize=(11, 4))
    axis.plot(edge_times, max_loading_by_step, label="Maximum current utilization")
    axis.axhline(100, color="#a12a23", linestyle="--", label="Rated current")
    axis.set(title="Relative branch current utilization",
             xlabel="Simulation time (h)", ylabel="Current / rating (%)")
    axis.legend()
    save(figure, "relative_current_utilization.png")

    comparison_groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    for row in branch_rows:
        key = (row["scenario"], row["controller"], row["algorithm"], row["statcom"])
        comparison_groups.setdefault(key, []).append(row)
    branch_comparisons: list[dict[str, Any]] = []
    for (scenario, controller, algorithm, statcom), records in sorted(comparison_groups.items()):
        by_step: dict[int, float] = {}
        for row in records:
            if row["loading_percent"] is None:
                continue
            by_step[row["step"]] = max(
                by_step.get(row["step"], 0.0), float(row["loading_percent"])
            )
        maximum = max(by_step.values()) if by_step else None
        branch_comparisons.append({
            "scenario": scenario,
            "controller": controller,
            "algorithm": algorithm,
            "statcom": statcom,
            "maximum_branch_loading_percent": maximum,
            "mean_of_timestep_peak_loading_percent": (
                sum(by_step.values()) / len(by_step) if by_step else None
            ),
            "overloaded_branch_intervals": sum(
                _truth(row.get("thermal_overload", False))
                or _number(row.get("loading_percent")) > 100.0
                for row in records
            ),
            "maximum_branch_current_a": max(
                (float(row["current_a"]) for row in records), default=None
            ),
        })
    _write_csv(root / "branch_loading_comparison.csv", branch_comparisons)
    comparison_tables = {
        name: _read_csv(root / f"{name}.csv")
        for name in (
            "algorithm_comparison",
            "statcom_comparison",
            "scenario_comparison",
            "branch_loading_comparison",
        )
    }
    (root / "comparisons.json").write_text(
        json.dumps(comparison_tables, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    labels = sorted({row["scenario"] for row in branch_comparisons})
    figure, axis = plt.subplots(figsize=(11, 5))
    positions = np.arange(len(labels))
    for statcom, offset in (("off", -0.18), ("on", 0.18)):
        values = []
        for scenario in labels:
            matches = [
                row["mean_of_timestep_peak_loading_percent"]
                for row in branch_comparisons
                if row["scenario"] == scenario and row["statcom"] == statcom
                and row["mean_of_timestep_peak_loading_percent"] is not None
            ]
            values.append(sum(matches) / len(matches) if matches else 0)
        axis.bar(positions + offset, values, 0.36, label=f"STATCOM {statcom}")
    axis.axhline(100, color="#a12a23", linestyle="--", label="Thermal rating")
    axis.set_xticks(positions, labels, rotation=25, ha="right")
    axis.set(title="Branch-loading comparison by scenario and STATCOM",
             xlabel="Scenario", ylabel="Mean timestep peak loading (%)")
    axis.legend()
    save(figure, "branch_loading_comparison.png")

    if edge_branches and overload_branch_ids:
        selected_branch = overload_branch_ids[0]
        selected_flows = [
            row for row in edge_branches if row["branch_id"] == selected_branch
        ]
        selected_flows.sort(key=lambda row: int(row["step"]))
        figure, axis = plt.subplots(figsize=(11, 5))
        axis.plot(
            [_number(row["time_hours"]) for row in selected_flows],
            [_number(row.get("active_power_from_kw")) for row in selected_flows],
            label="Active power",
        )
        axis.plot(
            [_number(row["time_hours"]) for row in selected_flows],
            [_number(row.get("reactive_power_from_kvar")) for row in selected_flows],
            label="Reactive power",
        )
        axis.set(
            title=f"Branch power flows: {selected_branch}",
            xlabel="Simulation time (h)",
            ylabel="Power (kW / kvar)",
        )
        axis.legend()
        save(figure, "branch_power_flows.png")
    else:
        figure, axis = plt.subplots(figsize=(9, 4))
        axis.text(0.5, 0.5, "No line-overload scenario branch data",
                  ha="center", va="center", transform=axis.transAxes)
        axis.set(title="Branch power flows")
        axis.axis("off")
        save(figure, "branch_power_flows.png")

    unavailable = (
        ("topology_changes.png", "Topology changes",
         "No switching/topology-change events were generated"),
        ("demand_response_recovery.png", "Demand-response recovery",
         "No demand-response schedule was generated"),
    )
    for filename, title, message in unavailable:
        figure, axis = plt.subplots(figsize=(9, 4))
        axis.text(0.5, 0.5, message, ha="center", va="center", transform=axis.transAxes)
        axis.set(title=title)
        axis.axis("off")
        save(figure, filename)

    switching = _read_csv(root / "load_switching.csv")
    load_ids = sorted({row["load_id"] for row in switching})
    figure, axis = plt.subplots(figsize=(11, 6))
    for load_id in load_ids:
        rows = [row for row in load_records if row["scenario"] == "normal"
                and row["controller"] == "rule-based" and row["statcom"] == "on"
                and row["load_id"] == load_id]
        rows.sort(key=lambda row: int(row["step"]))
        axis.plot([_number(row["time_hours"]) for row in rows],
                  [_number(row["served_fraction"]) for row in rows],
                  marker=".", label=load_id)
    axis.set(title="Per-load served fraction (normal, rule-based, STATCOM on)", xlabel="Simulation time (h)",
              ylabel="Served fraction", ylim=(-0.05, 1.05))
    axis.legend(fontsize=7, ncol=2)
    save(figure, "per_load_served_fraction.png")

    figure, axis = plt.subplots(figsize=(11, 5))
    axis.bar(load_ids, [
        sum(_number(row["involuntary_unserved_energy_kwh"])
            for row in load_records if row["load_id"] == load_id)
        for load_id in load_ids
    ])
    axis.set(title="Per-load unserved energy (all cases)",
              xlabel="Load", ylabel="Unserved energy (kWh)")
    axis.tick_params(axis="x", labelrotation=35)
    save(figure, "per_load_unserved_energy.png")

    figure, axis = plt.subplots(figsize=(11, 5))
    axis.bar(load_ids, [
        sum(_number(row["unserved_active_power_kw"]) > 1e-8
            for row in load_records if row["load_id"] == load_id)
        for load_id in load_ids
    ])
    axis.set(title="Per-load shedding intervals (all cases)",
              xlabel="Load", ylabel="Load-case intervals")
    axis.tick_params(axis="x", labelrotation=35)
    save(figure, "per_load_shedding.png")

    figure, axis = plt.subplots(figsize=(11, 5))
    axis.bar(load_ids, [
        sum(_number(row["weighted_unserved_energy_kwh"])
            for row in load_records if row["load_id"] == load_id)
        for load_id in load_ids
    ])
    axis.set(title="Weighted unserved energy by load (all cases)",
              xlabel="Load", ylabel="Weighted unserved energy (kWh)")
    axis.tick_params(axis="x", labelrotation=35)
    save(figure, "weighted_unserved_by_load.png")

    figure, axis = plt.subplots(figsize=(9, 8))
    branch_config = _read_csv(root / "branch_ratings.csv")
    topology_buses = sorted({
        int(branch[column])
        for branch in branch_config
        for column in ("from_bus", "to_bus")
    })
    angles = np.linspace(0, 2 * np.pi, len(topology_buses), endpoint=False)
    positions = {
        bus: (float(np.cos(angle)), float(np.sin(angle)))
        for bus, angle in zip(topology_buses, angles)
    }
    for branch in branch_config:
        start, end = int(branch["from_bus"]), int(branch["to_bus"])
        is_tie = branch["branch_id"] in {"line_33", "line_34", "line_35", "line_36", "line_37"}
        axis.plot(
            [positions[start][0], positions[end][0]],
            [positions[start][1], positions[end][1]],
            color="#8c98a4" if is_tie else "#3d596e",
            linewidth=1.0,
            linestyle="--" if is_tie else "-",
        )
    for bus in (5, 12, 25, 32):
        axis.scatter([positions[bus][0]], [positions[bus][1]], s=160,
                     color="#287c59", edgecolor="white", zorder=3)
    for bus in (2, 18, 7, 14, 21, 24, 29, 33):
        axis.scatter([positions[bus][0]], [positions[bus][1]], s=130,
                     color="#c74343", edgecolor="white", zorder=3)
    axis.scatter([positions[24][0]], [positions[24][1]], s=190,
                 color="#6f42c1", edgecolor="white", zorder=4)
    axis.scatter([positions[30][0]], [positions[30][1]], s=190,
                 color="#6f42c1", edgecolor="white", zorder=4)
    axis.scatter([positions[18][0]], [positions[18][1]], s=190,
                 color="#e69f00", edgecolor="white", zorder=4)
    for bus, (x, y) in positions.items():
        axis.text(x, y, str(bus), ha="center", va="center",
                  fontsize=6, color="white", zorder=5)
    axis.scatter([], [], color="#287c59", label="PV/wind")
    axis.scatter([], [], color="#c74343", label="Load")
    axis.scatter([], [], color="#6f42c1", label="Battery")
    axis.scatter([], [], color="#e69f00", label="STATCOM")
    axis.set_title("IEEE-33 topology")
    axis.axis("off")
    axis.legend(loc="lower center", ncol=4)
    save(figure, "network_topology.png")

    return tuple(paths)
