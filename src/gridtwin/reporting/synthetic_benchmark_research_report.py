"""Build a scenario-focused HTML research report from saved benchmark results."""

from __future__ import annotations

import ast
import csv
import html
import json
import math
import shutil
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

REPORT_SCENARIOS = (
    "normal",
    "high-demand",
    "excess-renewable",
    "grid-outage-islanding",
    "battery-depletion",
    "network-voltage-constraints",
    "line-overload",
    "reactive-shortage",
)

SCENARIO_DETAILS = {
    "normal": (
        "Normal operation",
        (
            "Baseline demand and renewable availability establish the reference "
            "for dispatch, storage use, and network conditions."
        ),
    ),
    "high-demand": (
        "High demand",
        (
            "Demand rises above baseline to examine dispatch response, service "
            "levels, grid support, and storage use."
        ),
    ),
    "excess-renewable": (
        "Excess renewable generation",
        (
            "High renewable availability and reduced demand expose utilization, "
            "charging, export, and curtailment behavior."
        ),
    ),
    "grid-outage-islanding": (
        "Grid outage and islanding",
        (
            "The utility connection is unavailable for a defined interval; "
            "renewables, batteries, and load service are examined during the outage."
        ),
    ),
    "battery-depletion": (
        "Battery depletion",
        (
            "Low initial SOC and reduced renewable availability test storage "
            "limits and load service under constrained energy."
        ),
    ),
    "network-voltage-constraints": (
        "Network voltage constraints",
        (
            "A short active/reactive demand stress examines bus voltage bounds "
            "and the recorded network feasibility screen."
        ),
    ),
    "line-overload": (
        "Branch thermal loading",
        (
            "A demand stress examines branch current/loading relative to the "
            "ratings configured for this dataset."
        ),
    ),
    "reactive-shortage": (
        "Reactive-power adequacy",
        (
            "Reactive demand is increased while active demand remains nominal to "
            "separate reactive feasibility from active-power balance."
        ),
    ),
}

ALGORITHM_NAMES = {
    "rule-based": "Rule-based",
    "fa": "Firefly (FA)",
    "ga": "Genetic algorithm (GA)",
    "gwo": "Grey Wolf Optimizer (GWO)",
    "nsga2": "NSGA-II",
    "pso": "Particle Swarm Optimization (PSO)",
    "smo-fa": "SMO-FA hybrid",
}


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _number(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def _mean(rows: list[dict[str, Any]], field: str) -> float:
    return mean(_number(row.get(field)) for row in rows) if rows else 0.0


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None or value == "":
        return "—"
    return f"{_number(value):,.{digits}f}"


def _table(headers: tuple[str, ...], rows: list[dict[str, Any]]) -> str:
    head = "".join(f"<th>{html.escape(header)}</th>" for header in headers)
    body = "".join(
        "<tr>"
        + "".join(
            f"<td>{html.escape(str(row.get(header, '—')))}</td>"
            for header in headers
        )
        + "</tr>"
        for row in rows
    )
    return (
        "<div class='table-wrap'><table><thead><tr>"
        + head
        + "</tr></thead><tbody>"
        + body
        + "</tbody></table></div>"
    )


def _write_csv(
    path: Path,
    rows: list[dict[str, Any]],
    fieldnames: tuple[str, ...] | None = None,
) -> None:
    if not rows and fieldnames is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=fieldnames or tuple(rows[0]),
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def _write_mapping_csv(path: Path, values: dict[str, Any]) -> None:
    _write_csv(
        path,
        [
            {"key": key, "value": json.dumps(value, sort_keys=True)}
            for key, value in sorted(values.items())
        ],
        ("key", "value"),
    )


def _read_mapping_csv(path: Path) -> dict[str, Any]:
    return {
        row["key"]: json.loads(row["value"])
        for row in _read_csv(path)
    }


def _read_csv_with_fieldnames(path: Path) -> tuple[tuple[str, ...], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        return tuple(reader.fieldnames or ()), list(reader)


def _run_directory(root: Path, case: dict[str, Any]) -> Path:
    run_directory = Path(case["run_directory"])
    if not run_directory.is_absolute():
        run_directory = root / run_directory
    if not run_directory.is_dir() and "runs" in run_directory.parts:
        run_directory = root.joinpath(*run_directory.parts[run_directory.parts.index("runs"):])
    return run_directory


def _mapping_total(value: Any) -> float:
    if isinstance(value, dict):
        return sum(_number(item) for item in value.values())
    if isinstance(value, (int, float)):
        return _number(value)
    if not isinstance(value, str) or not value.strip():
        return 0.0
    for parser in (json.loads, ast.literal_eval):
        try:
            parsed = parser(value)
        except (ValueError, SyntaxError, json.JSONDecodeError):
            continue
        if isinstance(parsed, dict):
            return sum(_number(item) for item in parsed.values())
        if isinstance(parsed, (int, float)):
            return _number(parsed)
    return 0.0


def _apply_y_axis_break(axis: Any, values: list[float]) -> None:
    finite_values = [value for value in values if math.isfinite(value)]
    if not finite_values or min(finite_values) <= 0:
        return
    minimum = min(finite_values)
    maximum = max(finite_values)
    padding = max((maximum - minimum) * 0.2, maximum * 0.003, 1e-6)
    axis.set_ylim(max(0.0, minimum - padding), maximum + padding)
    mark = 0.012
    for x_position in (0.0, 1.0):
        axis.plot(
            (x_position - mark, x_position + mark),
            (-mark, mark),
            transform=axis.transAxes,
            color="black",
            linewidth=1.1,
            clip_on=False,
        )


def _save_scenario_overview(
    output: Path, summaries: list[dict[str, str]]
) -> Path:
    import matplotlib.pyplot as plt

    scenario_labels = [SCENARIO_DETAILS[name][0] for name in REPORT_SCENARIOS]
    figure, axes = plt.subplots(2, 2, figsize=(13, 8))
    overview_metrics = (
        ("Mean unserved energy (kWh)", "total_unserved_energy_kwh", "mean"),
        ("Minimum voltage (p.u.)", "minimum_voltage_pu", "min"),
        ("Peak branch loading (%)", "maximum_branch_loading_percent", "max"),
        ("Renewable utilization (%)", "renewable_utilization", "mean"),
    )
    for axis, (title, field, reducer) in zip(axes.flat, overview_metrics):
        values = []
        for scenario in REPORT_SCENARIOS:
            rows = [row for row in summaries if row["scenario"] == scenario]
            measurements = [_number(row.get(field)) for row in rows]
            if not measurements:
                values.append(0.0)
            elif reducer == "min":
                values.append(min(measurements))
            elif reducer == "max":
                values.append(max(measurements))
            else:
                values.append(mean(measurements))
        if field == "renewable_utilization":
            values = [value * 100 for value in values]
        axis.bar(range(len(values)), values, color="#2878a5")
        axis.set_title(title)
        axis.set_xticks(range(len(values)), scenario_labels, rotation=35, ha="right")
        axis.grid(axis="y", alpha=0.25)
        if field in {"minimum_voltage_pu", "renewable_utilization"}:
            _apply_y_axis_break(axis, values)
    figure.suptitle("Eight-scenario operating overview")
    figure.text(
        0.5,
        0.01,
        "Voltage and renewable-utilization axes are truncated; slashes mark omitted ranges.",
        ha="center",
        fontsize=8,
    )
    figure.tight_layout(rect=(0, 0.04, 1, 0.95))
    path = output / "scenario-overview.png"
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return path


def _save_algorithm_summary(
    output: Path, summaries: list[dict[str, str]]
) -> Path:
    import matplotlib.pyplot as plt

    algorithms = ("rule-based", "pso", "ga", "fa", "gwo", "nsga2", "smo-fa")
    algorithm_rows = {
        algorithm: [
            row for row in summaries
            if (row["algorithm"] or "rule-based") == algorithm
        ]
        for algorithm in algorithms
    }
    figure, axes = plt.subplots(2, 2, figsize=(12, 8))
    for axis, (title, field) in zip(
        axes.flat,
        (
            ("Mean grid import (kWh)", "grid_import_kwh"),
            ("Mean active loss (kWh)", "active_loss_kwh"),
            ("Mean weighted unserved energy (kWh)", "weighted_unserved_energy_kwh"),
            ("Recorded cost proxy ($; synthetic)", "synthetic_operating_cost"),
        ),
    ):
        values = [_mean(algorithm_rows[algorithm], field) for algorithm in algorithms]
        axis.bar(range(len(values)), values, color="#528b65")
        axis.set_title(title)
        axis.set_xticks(
            range(len(values)),
            [ALGORITHM_NAMES[algorithm] for algorithm in algorithms],
            rotation=35,
            ha="right",
        )
        axis.grid(axis="y", alpha=0.25)
        _apply_y_axis_break(axis, values)
    figure.suptitle("EMS summary across eight scenarios (descriptive averages)")
    figure.text(
        0.5,
        0.01,
        "Y axes are truncated to show differences; slashes mark omitted ranges.",
        ha="center",
        fontsize=8,
    )
    figure.tight_layout(rect=(0, 0.04, 1, 0.95))
    path = output / "algorithm-summary.png"
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return path


def regenerate_synthetic_benchmark_summary_plots(
    directory: str | Path,
) -> dict[str, Path]:
    """Regenerate only the scenario-overview and algorithm-summary PNGs."""
    root = Path(directory).resolve()
    summaries = [
        row
        for row in _read_csv(root / "summary.csv")
        if row["scenario"] in REPORT_SCENARIOS
    ]
    available = {row["scenario"] for row in summaries}
    missing = set(REPORT_SCENARIOS) - available
    if missing:
        raise ValueError(
            "Benchmark is missing report scenarios: " + ", ".join(sorted(missing))
        )
    output = root / "plots" / "report"
    output.mkdir(parents=True, exist_ok=True)
    return {
        "scenario-overview": _save_scenario_overview(output, summaries),
        "algorithm-summary": _save_algorithm_summary(output, summaries),
    }


def _save_report_figures(
    root: Path,
    summaries: list[dict[str, str]],
    timeseries: list[dict[str, str]],
    sources: list[dict[str, str]],
    buses: list[dict[str, str]],
    loads: list[dict[str, str]],
    branch_comparisons: list[dict[str, str]],
    line_loadings: list[dict[str, str]],
    configuration: dict[str, Any],
) -> dict[str, Path]:
    import matplotlib.pyplot as plt
    import numpy as np

    output = root / "plots" / "report"
    output.mkdir(parents=True, exist_ok=True)
    figure_paths: dict[str, Path] = {}
    scenario_labels = [SCENARIO_DETAILS[name][0] for name in REPORT_SCENARIOS]
    grouped_summary: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in summaries:
        grouped_summary[(row["scenario"], row["statcom"])].append(row)

    overview_path = _save_scenario_overview(output, summaries)
    figure_paths["scenario-overview"] = overview_path

    figure, axes = plt.subplots(2, 3, figsize=(15, 10))
    statcom_metrics = (
        ("Mean case minimum voltage (p.u.)", "minimum_voltage_pu"),
        ("Mean active loss (kWh)", "active_loss_kwh"),
        ("Mean weighted unserved energy (kWh)", "weighted_unserved_energy_kwh"),
    )
    positions = np.arange(len(REPORT_SCENARIOS))
    for axis, (title, field) in zip(axes[0], statcom_metrics):
        off_values = [_mean(grouped_summary[(scenario, "off")], field)
                      for scenario in REPORT_SCENARIOS]
        on_values = [_mean(grouped_summary[(scenario, "on")], field)
                     for scenario in REPORT_SCENARIOS]
        axis.bar(positions - 0.18, off_values, 0.36, label="STATCOM off")
        axis.bar(positions + 0.18, on_values, 0.36, label="STATCOM on")
        axis.set_title(title)
        axis.set_xticks(positions, scenario_labels, rotation=45, ha="right")
        axis.grid(axis="y", alpha=0.25)
    axes[0, 0].legend(fontsize=8)

    algorithms = ("rule-based", "pso", "ga", "fa", "gwo", "nsga2", "smo-fa")
    grouped_by_algorithm: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in summaries:
        grouped_by_algorithm[(row["algorithm"] or "rule-based", row["statcom"])].append(row)
    algorithm_positions = np.arange(len(algorithms))
    for axis, (title, field) in zip(axes[1], statcom_metrics):
        off_values = [
            _mean(grouped_by_algorithm[(algorithm, "off")], field)
            for algorithm in algorithms
        ]
        on_values = [
            _mean(grouped_by_algorithm[(algorithm, "on")], field)
            for algorithm in algorithms
        ]
        axis.bar(algorithm_positions - 0.18, off_values, 0.36, label="STATCOM off")
        axis.bar(algorithm_positions + 0.18, on_values, 0.36, label="STATCOM on")
        axis.set_title(title)
        axis.set_xticks(
            algorithm_positions,
            [ALGORITHM_NAMES[algorithm] for algorithm in algorithms],
            rotation=45,
            ha="right",
        )
        axis.grid(axis="y", alpha=0.25)
    figure.suptitle(
        "Paired STATCOM comparison: mean across cases by scenario (top) "
        "and mean across scenarios by EMS algorithm (bottom)"
    )
    figure.tight_layout()
    statcom_path = output / "statcom-impact.png"
    figure.savefig(statcom_path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    figure_paths["statcom-impact"] = statcom_path

    algorithm_path = _save_algorithm_summary(output, summaries)
    figure_paths["algorithm-summary"] = algorithm_path

    voltage_limits = configuration.get("voltage_limits_pu", (0.95, 1.05))
    voltage_min_limit, voltage_max_limit = (
        _number(voltage_limits[0], 0.95),
        _number(voltage_limits[1], 1.05),
    )
    for scenario in REPORT_SCENARIOS:
        scenario_rows = sorted(
            (
                row for row in timeseries
                if row["scenario"] == scenario
                and row["controller"] == "rule-based"
                and row["statcom"] == "off"
            ),
            key=lambda row: int(row["step"]),
        )
        if not scenario_rows:
            continue
        on_rows = sorted(
            (
                row for row in timeseries
                if row["scenario"] == scenario
                and row["controller"] == "rule-based"
                and row["statcom"] == "on"
            ),
            key=lambda row: int(row["step"]),
        )
        times = [_number(row["time_hours"]) for row in scenario_rows]
        figure, axes = plt.subplots(2, 2, figsize=(13, 8))
        dispatch_axis, soc_axis, constraint_axis, context_axis = axes.flat

        for field, label in (
            ("load_kw", "Demand"),
            ("served_load_kw", "Served load"),
            ("pv_generation_kw", "PV"),
            ("wind_generation_kw", "Wind"),
            ("battery_power_kw", "Battery (discharge +)"),
        ):
            dispatch_axis.plot(
                times,
                [_number(row.get(field)) for row in scenario_rows],
                label=label,
            )
        dispatch_axis.plot(
            times,
            [
                _number(row.get("grid_import_kw"))
                - _number(row.get("grid_export_kw"))
                for row in scenario_rows
            ],
            label="Grid (import +)",
            linestyle="--",
        )
        dispatch_axis.set(title="Dispatch and demand", xlabel="Time (h)", ylabel="Power (kW)")
        dispatch_axis.legend(fontsize=7, ncol=2)
        dispatch_axis.grid(alpha=0.2)

        soc_fields = (
            ("battery_battery-1_soc", "Battery 1"),
            ("battery_battery-2_soc", "Battery 2"),
        )
        for field, label in soc_fields:
            if any(row.get(field) not in (None, "") for row in scenario_rows):
                soc_axis.plot(
                    times, [_number(row.get(field)) for row in scenario_rows], label=label
                )
        if not soc_axis.lines and any(
            row.get("battery_soc") not in (None, "") for row in scenario_rows
        ):
            soc_axis.plot(
                times,
                [_number(row.get("battery_soc")) for row in scenario_rows],
                label="Battery SOC",
            )
        soc_axis.axhline(0.2, color="#b04a3a", linestyle="--", linewidth=0.9)
        soc_plotted = bool(soc_axis.lines[:-1])
        soc_axis.set(
            title="Battery state of charge",
            xlabel="Time (h)",
            ylabel="SOC (fraction)",
            ylim=(0, 1),
        )
        if soc_plotted:
            soc_axis.legend(fontsize=8)
        soc_axis.grid(alpha=0.2)

        if scenario == "network-voltage-constraints":
            voltage_by_step: dict[int, list[float]] = defaultdict(list)
            for row in buses:
                if (
                    row["scenario"] == scenario
                    and row["controller"] == "rule-based"
                    and row["statcom"] == "off"
                ):
                    voltage_by_step[int(row["step"])].append(
                        _number(row["voltage_pu"])
                    )
            step_ids = sorted(voltage_by_step)
            constraint_axis.plot(
                [step / 60 for step in step_ids],
                [min(voltage_by_step[step]) for step in step_ids],
                label="Minimum bus voltage",
            )
            constraint_axis.plot(
                [step / 60 for step in step_ids],
                [max(voltage_by_step[step]) for step in step_ids],
                label="Maximum bus voltage",
            )
            constraint_axis.axhline(
                voltage_min_limit, color="#b04a3a", linestyle="--", label="Limits"
            )
            constraint_axis.axhline(voltage_max_limit, color="#b04a3a", linestyle="--")
            constraint_axis.set(
                title="Voltage envelope", xlabel="Time (h)", ylabel="Voltage (p.u.)"
            )
        elif scenario == "line-overload":
            line_rows = [
                row for row in line_loadings
                if row.get("scenario") == scenario
                and row.get("controller") == "rule-based"
                and row.get("statcom") == "off"
            ]
            line_by_step: dict[int, list[float]] = defaultdict(list)
            for row in line_rows:
                if row.get("loading_percent") not in (None, ""):
                    line_by_step[int(row["step"])].append(
                        _number(row["loading_percent"])
                    )
            step_ids = sorted(line_by_step)
            constraint_axis.plot(
                [step / 60 for step in step_ids],
                [max(line_by_step[step]) for step in step_ids],
                label="Peak branch loading",
                color="#94552e",
            )
            constraint_axis.axhline(
                100, color="#b04a3a", linestyle="--", label="Configured rating"
            )
            constraint_axis.set(
                title="Thermal loading envelope",
                xlabel="Time (h)",
                ylabel="Loading (%)",
            )
        elif scenario == "reactive-shortage":
            demand_by_step: dict[int, float] = defaultdict(float)
            for row in loads:
                if (
                    row["scenario"] == scenario
                    and row["controller"] == "rule-based"
                    and row["statcom"] == "off"
                ):
                    demand_by_step[int(row["step"])] += _number(
                        row.get("requested_reactive_power_kvar")
                    )
            constraint_axis.plot(
                [step / 60 for step in sorted(demand_by_step)],
                [demand_by_step[step] for step in sorted(demand_by_step)],
                label="Reactive demand",
            )
            if on_rows:
                constraint_axis.plot(
                    [_number(row["time_hours"]) for row in on_rows],
                    [_mapping_total(row.get("statcom_reactive_kvar")) for row in on_rows],
                    label="STATCOM output (on case)",
                )
            constraint_axis.set(
                title="Reactive demand and STATCOM response",
                xlabel="Time (h)",
                ylabel="Reactive power (kvar)",
            )
        else:
            unserved_by_step: dict[int, float] = defaultdict(float)
            dr_by_step: dict[int, float] = defaultdict(float)
            for row in loads:
                if (
                    row["scenario"] == scenario
                    and row["controller"] == "rule-based"
                    and row["statcom"] == "off"
                ):
                    step = int(row["step"])
                    unserved_by_step[step] += _number(
                        row.get("unserved_active_power_kw")
                    )
                    dr_by_step[step] += _number(
                        row.get("demand_response_reduction_kw")
                    )
            steps = sorted(set(unserved_by_step) | set(dr_by_step))
            constraint_axis.plot(
                [step / 60 for step in steps],
                [unserved_by_step[step] for step in steps],
                label="Involuntary unserved load",
            )
            constraint_axis.plot(
                [step / 60 for step in steps],
                [dr_by_step[step] for step in steps],
                label="Demand-response reduction",
            )
            constraint_axis.set(
                title="Load service and demand response",
                xlabel="Time (h)",
                ylabel="Power (kW)",
            )
        constraint_axis.legend(fontsize=8)
        constraint_axis.grid(alpha=0.2)

        if scenario in {"normal", "excess-renewable"}:
            source_rows = sorted(
                (row for row in sources if row["scenario"] == scenario),
                key=lambda row: int(row["step"]),
            )
            source_times = [_number(row["time_hours"]) for row in source_rows]
            context_axis.plot(
                source_times,
                [_number(row.get("renewable_available_kw")) for row in source_rows],
                label="Renewable available",
            )
            context_axis.plot(
                times,
                [
                    _number(row.get("pv_generation_kw"))
                    + _number(row.get("wind_generation_kw"))
                    for row in scenario_rows
                ],
                label="Renewable generation",
            )
            context_axis.plot(
                times,
                [_number(row.get("renewable_curtailment_kw")) for row in scenario_rows],
                label="Curtailment",
            )
            context_axis.set(
                title="Renewable availability and use",
                xlabel="Time (h)",
                ylabel="Power (kW)",
            )
        elif scenario == "grid-outage-islanding":
            context_axis.step(
                times,
                [1 if str(row.get("grid_available", "")).lower() == "true" else 0
                 for row in scenario_rows],
                where="post",
                label="Grid available (1=yes)",
            )
            context_axis.plot(
                times,
                [_number(row.get("grid_import_kw")) for row in scenario_rows],
                label="Grid import",
            )
            context_axis.plot(
                times,
                [_number(row.get("unserved_load_kw")) for row in scenario_rows],
                label="Unserved load",
            )
            context_axis.set(
                title="Grid outage and island service",
                xlabel="Time (h)",
                ylabel="Availability / power",
            )
        elif scenario == "high-demand":
            context_axis.plot(
                times,
                [_number(row.get("load_kw")) for row in scenario_rows],
                label="Demand",
            )
            context_axis.plot(
                times,
                [_number(row.get("served_load_kw")) for row in scenario_rows],
                label="Served load",
            )
            context_axis.set(
                title="Demand and load service", xlabel="Time (h)", ylabel="Power (kW)"
            )
        else:
            context_axis.plot(
                times,
                [_number(row.get("grid_import_kw")) for row in scenario_rows],
                label="Grid import",
            )
            context_axis.plot(
                times,
                [_number(row.get("grid_export_kw")) for row in scenario_rows],
                label="Grid export",
            )
            context_axis.set(
                title="Grid exchange", xlabel="Time (h)", ylabel="Power (kW)"
            )
        context_axis.legend(fontsize=8)
        context_axis.grid(alpha=0.2)

        title = SCENARIO_DETAILS[scenario][0]
        figure.suptitle(f"{title}: representative rule-based, STATCOM-off trajectory")
        figure.tight_layout()
        chart_path = output / f"scenario-{scenario}.png"
        figure.savefig(chart_path, dpi=150, bbox_inches="tight")
        plt.close(figure)
        figure_paths[f"scenario-{scenario}"] = chart_path

    return figure_paths


def _resolve_image(root: Path, path: Path, caption: str) -> str:
    relative = path.relative_to(root).as_posix()
    return (
        f"<figure><img loading='lazy' src='{html.escape(relative, quote=True)}' "
        f"alt='{html.escape(caption, quote=True)}'>"
        f"<figcaption>{html.escape(caption)}</figcaption></figure>"
    )


def _comparison_rows(
    summaries: list[dict[str, str]],
    timeseries: list[dict[str, str]],
    bus_voltages: list[dict[str, str]],
    branch_comparisons: list[dict[str, str]],
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    algorithms = ("rule-based", "fa", "ga", "gwo", "nsga2", "pso", "smo-fa")
    algorithm_rows = []
    for algorithm in algorithms:
        rows = [
            row for row in summaries
            if (row["algorithm"] or "rule-based") == algorithm
        ]
        algorithm_rows.append({
            "EMS": ALGORITHM_NAMES[algorithm],
            "Cases": str(len(rows)),
            "Mean weighted unserved (kWh)": _fmt(_mean(rows, "weighted_unserved_energy_kwh")),
            "Mean unserved (kWh)": _fmt(_mean(rows, "total_unserved_energy_kwh")),
            "Mean grid import (kWh)": _fmt(_mean(rows, "grid_import_kwh")),
            "Mean active loss (kWh)": _fmt(_mean(rows, "active_loss_kwh")),
            "Mean cost proxy ($)": _fmt(_mean(rows, "synthetic_operating_cost")),
        })

    statcom_rows = []
    for mode in ("off", "on"):
        cases = [row for row in summaries if row["statcom"] == mode]
        buses = [row for row in bus_voltages if row["statcom"] == mode]
        branch_rows = [row for row in branch_comparisons if row["statcom"] == mode]
        voltages = [_number(row.get("voltage_pu")) for row in buses]
        statcom_rows.append({
            "STATCOM": mode,
            "Cases": str(len(cases)),
            "Minimum voltage (p.u.)": _fmt(min(voltages), 4) if voltages else "—",
            "Maximum voltage (p.u.)": _fmt(max(voltages), 4) if voltages else "—",
            "Mean weighted unserved (kWh)": _fmt(_mean(cases, "weighted_unserved_energy_kwh")),
            "Mean active loss (kWh)": _fmt(_mean(cases, "active_loss_kwh")),
            "Peak branch loading (%)": _fmt(
                max((_number(row.get("maximum_branch_loading_percent")) for row in branch_rows),
                    default=0.0),
                2,
            ),
        })

    scenario_rows = []
    for scenario in REPORT_SCENARIOS:
        rows = [row for row in summaries if row["scenario"] == scenario]
        branches = [row for row in branch_comparisons if row["scenario"] == scenario]
        scenario_rows.append({
            "Scenario": SCENARIO_DETAILS[scenario][0],
            "Cases": str(len(rows)),
            "Mean demand (kWh)": _fmt(_mean(rows, "total_load_demand_kwh")),
            "Mean unserved (kWh)": _fmt(_mean(rows, "total_unserved_energy_kwh")),
            "Mean weighted unserved (kWh)": _fmt(_mean(rows, "weighted_unserved_energy_kwh")),
            "Renewable utilization (%)": _fmt(100 * _mean(rows, "renewable_utilization"), 2),
            "Mean grid import (kWh)": _fmt(_mean(rows, "grid_import_kwh")),
            "Worst minimum voltage (p.u.)": _fmt(
                min((_number(row.get("minimum_voltage_pu")) for row in rows), default=0.0),
                4,
            ),
            "Peak branch loading (%)": _fmt(
                max(
                    (_number(row.get("maximum_branch_loading_percent")) for row in branches),
                    default=0.0,
                ),
                2,
            ),
            "Mean switching events": _fmt(_mean(rows, "load_switching_events"), 1),
            "Voltage violation intervals": str(
                sum(int(_number(row.get("voltage_violation_intervals"))) for row in rows)
            ),
            "Overload intervals": str(
                sum(int(_number(row.get("overloaded_branch_intervals"))) for row in rows)
            ),
        })
    return algorithm_rows, statcom_rows, scenario_rows


def _scenario_metric_rows(
    scenario: str,
    summaries: list[dict[str, str]],
    branch_comparisons: list[dict[str, str]],
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    case_rows = [row for row in summaries if row["scenario"] == scenario]
    branch_by_key = {
        (
            row["algorithm"] or "rule-based",
            row["statcom"],
        ): row
        for row in branch_comparisons
        if row["scenario"] == scenario
    }
    strategy_rows = []
    for row in sorted(
        case_rows,
        key=lambda item: (
            ("rule-based", "pso", "ga", "fa", "gwo", "nsga2", "smo-fa").index(
                item["algorithm"] or "rule-based"
            ),
            item["statcom"],
        ),
    ):
        algorithm = row["algorithm"] or "rule-based"
        branch = branch_by_key.get((algorithm, row["statcom"]), {})
        strategy_rows.append({
            "EMS": ALGORITHM_NAMES[algorithm],
            "STATCOM": row["statcom"],
            "Cost proxy ($)": _fmt(row.get("synthetic_operating_cost"), 2),
            "Unserved (kWh)": _fmt(row.get("total_unserved_energy_kwh")),
            "Weighted unserved (kWh)": _fmt(row.get("weighted_unserved_energy_kwh")),
            "Renewables used (%)": _fmt(100 * _number(row.get("renewable_utilization")), 2),
            "Grid import (kWh)": _fmt(row.get("grid_import_kwh")),
            "Battery discharge (kWh)": _fmt(
                _number(row.get("battery_1_discharge_kwh"))
                + _number(row.get("battery_2_discharge_kwh"))
            ),
            "Active losses (kWh)": _fmt(row.get("active_loss_kwh")),
            "Minimum voltage (p.u.)": _fmt(row.get("minimum_voltage_pu"), 4),
            "Peak loading (%)": _fmt(
                branch.get("maximum_branch_loading_percent",
                           row.get("maximum_branch_loading_percent")),
                2,
            ),
            "Voltage violations": str(int(_number(row.get("voltage_violation_intervals")))),
            "Overload intervals": str(
                int(_number(branch.get("overloaded_branch_intervals",
                                      row.get("overloaded_branch_intervals"))))
            ),
        })

    by_algorithm_mode = {
        (row["algorithm"] or "rule-based", row["statcom"]): row
        for row in case_rows
    }
    delta_rows = []
    for algorithm in ("rule-based", "pso", "ga", "fa", "gwo", "nsga2", "smo-fa"):
        off = by_algorithm_mode.get((algorithm, "off"))
        on = by_algorithm_mode.get((algorithm, "on"))
        if off is None or on is None:
            continue
        off_branch = branch_by_key.get((algorithm, "off"), {})
        on_branch = branch_by_key.get((algorithm, "on"), {})
        delta_rows.append({
            "EMS": ALGORITHM_NAMES[algorithm],
            "Δ minimum voltage (p.u.)": _fmt(
                _number(on.get("minimum_voltage_pu"))
                - _number(off.get("minimum_voltage_pu")),
                5,
            ),
            "Δ active losses (kWh)": _fmt(
                _number(on.get("active_loss_kwh")) - _number(off.get("active_loss_kwh"))
            ),
            "Δ reactive losses (kvarh)": _fmt(
                _number(on.get("reactive_loss_kvarh"))
                - _number(off.get("reactive_loss_kvarh"))
            ),
            "Δ weighted unserved (kWh)": _fmt(
                _number(on.get("weighted_unserved_energy_kwh"))
                - _number(off.get("weighted_unserved_energy_kwh"))
            ),
            "Δ peak loading (percentage points)": _fmt(
                _number(on_branch.get("maximum_branch_loading_percent"))
                - _number(off_branch.get("maximum_branch_loading_percent")),
                2,
            ),
        })
    return strategy_rows, delta_rows


def _scenario_observation(
    scenario: str,
    rows: list[dict[str, str]],
    timeseries: list[dict[str, str]],
    buses: list[dict[str, str]],
    loads: list[dict[str, str]],
    branch_comparisons: list[dict[str, str]],
    metadata: dict[str, Any],
) -> str:
    scenario_ts = [
        row for row in timeseries
        if row["scenario"] == scenario
        and row["controller"] == "rule-based"
        and row["statcom"] == "off"
    ]
    scenario_buses = [row for row in buses if row["scenario"] == scenario]
    scenario_loads = [row for row in loads if row["scenario"] == scenario]
    scenario_branches = [
        row for row in branch_comparisons if row["scenario"] == scenario
    ]
    violations = sum(
        int(_number(row.get("voltage_violation_intervals"))) for row in rows
    )
    overloads = sum(
        int(_number(row.get("overloaded_branch_intervals"))) for row in rows
    )
    worst_voltage = min(
        (_number(row.get("minimum_voltage_pu")) for row in rows), default=0.0
    )
    peak_loading = max(
        (_number(row.get("maximum_branch_loading_percent"))
         for row in scenario_branches),
        default=0.0,
    )
    unserved = mean(_number(row.get("total_unserved_energy_kwh")) for row in rows) if rows else 0.0

    if scenario == "grid-outage-islanding":
        outage_steps = sorted({
            int(row["step"]) for row in scenario_ts
            if str(row.get("grid_available", "")).lower() == "false"
        })
        return (
            f"The saved grid signal shows {len(outage_steps)} unavailable one-minute "
            f"intervals. Mean unserved energy is {unserved:.3f} kWh per case. "
            "This is a quasi-static islanding result, not a frequency-stability result."
        )
    if scenario == "battery-depletion":
        soc_values = [
            _number(row.get(field))
            for row in scenario_ts
            for field in ("battery_battery-1_soc", "battery_battery-2_soc")
            if row.get(field) not in (None, "")
        ]
        lowest_soc = min(soc_values, default=0.0)
        return (
            f"Lowest recorded battery SOC is {lowest_soc:.3f}; mean unserved energy is "
            f"{unserved:.3f} kWh per case. Grid imports remain available in this case."
        )
    if scenario == "network-voltage-constraints":
        return (
            f"The worst case minimum bus voltage is {worst_voltage:.4f} p.u.; "
            f"{violations} voltage-violation intervals are recorded across the 14 cases."
        )
    if scenario == "line-overload":
        return (
            f"Peak branch loading is {peak_loading:.2f}% against configured ratings; "
            f"{overloads} overload intervals are recorded. The report treats the "
            "ratings as dataset assumptions, not reference ampacities."
        )
    if scenario == "reactive-shortage":
        shortages = sum(
            int(_number(row.get("reactive_shortage_intervals"))) for row in rows
        )
        capability_validated = bool(metadata.get("reactive_device_capabilities_validated"))
        return (
            f"The scenario records {shortages} reactive-shortage intervals. Device "
            f"reactive capability validated: {'yes' if capability_validated else 'no'}. "
            "With unconstrained utility reactive exchange, this case does not by itself "
            "establish a system-level reactive-capacity deficit."
        )
    if scenario == "high-demand":
        demand = _mean(rows, "total_load_demand_kwh")
        return (
            f"Mean demand is {demand:.2f} kWh per case, with {unserved:.3f} kWh "
            "mean unserved energy. The load-service plot distinguishes requested "
            "demand-response reductions from involuntary unserved power."
        )
    if scenario == "excess-renewable":
        utilization = 100 * _mean(rows, "renewable_utilization")
        export = _mean(rows, "grid_export_kwh")
        return (
            f"Mean renewable utilization is {utilization:.2f}% and mean grid export "
            f"is {export:.2f} kWh per case. The figure compares availability with "
            "generation and curtailment."
        )
    if scenario == "normal":
        return (
            f"Baseline cases average {_mean(rows, 'total_load_demand_kwh'):.2f} kWh "
            f"demand and {worst_voltage:.4f} p.u. worst-case minimum voltage. "
            "Use this as the reference condition, not as evidence of superiority."
        )
    if scenario_buses:
        return (
            f"The case records {violations} voltage-violation intervals and "
            f"{overloads} overload intervals; worst minimum voltage is {worst_voltage:.4f} p.u."
        )
    if scenario_loads:
        return f"Mean unserved energy is {unserved:.3f} kWh per case."
    return "No scenario-specific saved records were available for this observation."


def export_synthetic_benchmark_report_csvs(
    directory: str | Path,
) -> Path:
    """Export filtered inputs and all derived report tables before rendering."""

    root = Path(directory).resolve()
    report_data = root / "report-data"
    report_data.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    configuration = json.loads((root / "configuration.json").read_text(encoding="utf-8"))

    input_files = {
        "summary.csv": ("scenario",),
        "timeseries.csv": ("scenario",),
        "source_availability.csv": ("scenario",),
        "bus_voltages.csv": ("scenario",),
        "load_results.csv": ("scenario",),
        "branch_loading_comparison.csv": ("scenario",),
        "power_flow.csv": ("scenario",),
    }
    inputs: dict[str, list[dict[str, str]]] = {}
    headers: dict[str, tuple[str, ...]] = {}
    for filename, empty_headers in input_files.items():
        path = root / filename
        if not path.is_file():
            if filename in ("summary.csv", "timeseries.csv"):
                raise FileNotFoundError(f"Required benchmark data is missing: {path}")
            headers[filename] = empty_headers
            inputs[filename] = []
            continue
        fieldnames, rows = _read_csv_with_fieldnames(path)
        headers[filename] = fieldnames
        inputs[filename] = [
            row for row in rows
            if row.get("scenario") in REPORT_SCENARIOS
        ]

    all_summaries = inputs["summary.csv"]
    available = {row["scenario"] for row in all_summaries}
    missing = set(REPORT_SCENARIOS) - available
    if missing:
        raise ValueError(
            "Benchmark is missing report scenarios: " + ", ".join(sorted(missing))
        )

    for filename, rows in inputs.items():
        _write_csv(report_data / filename, rows, headers[filename])

    manifest_path = root / "run_manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.is_file()
        else []
    )
    selected_manifest = [
        {
            "scenario": case.get("scenario", ""),
            "controller": case.get("controller", ""),
            "algorithm": case.get("algorithm", ""),
            "statcom_mode": case.get("statcom_mode", ""),
            "random_seed": case.get("random_seed", ""),
            "run_directory": case.get("run_directory", ""),
            "network_map_path": "",
        }
        for case in manifest
        if case.get("scenario") in REPORT_SCENARIOS
    ]
    line_loading_rows: list[dict[str, Any]] = []
    line_loading_fields = ["scenario", "controller", "algorithm", "statcom"]
    network_map_directory = report_data / "network_maps"
    for case in selected_manifest:
        run_directory = _run_directory(root, case)
        line_path = run_directory / "line_loadings.csv"
        if line_path.is_file():
            fields, rows = _read_csv_with_fieldnames(line_path)
            for field in fields:
                if field not in line_loading_fields:
                    line_loading_fields.append(field)
            line_loading_rows.extend(
                {
                    "scenario": case["scenario"],
                    "controller": case["controller"],
                    "algorithm": case["algorithm"],
                    "statcom": case["statcom_mode"],
                    **row,
                }
                for row in rows
            )
        map_path = run_directory / "plots" / "network_branch_loading_map.png"
        if map_path.is_file():
            network_map_directory.mkdir(parents=True, exist_ok=True)
            map_name = (
                f"{case['scenario']}-{case['controller']}-"
                f"{case['statcom_mode']}.png"
            )
            target_map = network_map_directory / map_name
            shutil.copy2(map_path, target_map)
            case["network_map_path"] = target_map.relative_to(report_data).as_posix()
    _write_csv(
        report_data / "run_manifest.csv",
        selected_manifest,
        (
            "scenario", "controller", "algorithm", "statcom_mode",
            "random_seed", "run_directory", "network_map_path",
        ),
    )
    _write_csv(
        report_data / "line_loadings.csv",
        line_loading_rows,
        tuple(line_loading_fields),
    )
    _write_mapping_csv(report_data / "metadata.csv", metadata)
    _write_mapping_csv(report_data / "configuration.csv", configuration)

    summaries = inputs["summary.csv"]
    timeseries = inputs["timeseries.csv"]
    buses = inputs["bus_voltages.csv"]
    branch_comparisons = inputs["branch_loading_comparison.csv"]
    algorithm_rows, statcom_rows, scenario_rows = _comparison_rows(
        summaries, timeseries, buses, branch_comparisons
    )
    comparison_tables = {
        "algorithm_comparison.csv": algorithm_rows,
        "statcom_comparison.csv": statcom_rows,
        "scenario_comparison.csv": scenario_rows,
    }
    for filename, rows in comparison_tables.items():
        _write_csv(report_data / filename, rows)
        _write_csv(root / filename, rows)

    scenario_ems_rows: list[dict[str, Any]] = []
    scenario_delta_rows: list[dict[str, Any]] = []
    observations = []
    for scenario in REPORT_SCENARIOS:
        scenario_rows_for_table = [
            row for row in summaries if row["scenario"] == scenario
        ]
        strategy_rows, delta_rows = _scenario_metric_rows(
            scenario, summaries, branch_comparisons
        )
        scenario_ems_rows.extend(
            {"scenario": scenario, **row} for row in strategy_rows
        )
        scenario_delta_rows.extend(
            {"scenario": scenario, **row} for row in delta_rows
        )
        observations.append({
            "scenario": scenario,
            "observation": _scenario_observation(
                scenario,
                scenario_rows_for_table,
                timeseries,
                buses,
                inputs["load_results.csv"],
                branch_comparisons,
                metadata,
            ),
        })
    _write_csv(report_data / "scenario_ems_results.csv", scenario_ems_rows)
    _write_csv(report_data / "scenario_statcom_deltas.csv", scenario_delta_rows)
    _write_csv(
        report_data / "scenario_observations.csv",
        observations,
        ("scenario", "observation"),
    )

    power_flow_rows = inputs["power_flow.csv"]
    converged = sum(
        str(row.get("converged", "")).lower() == "true"
        for row in power_flow_rows
    )
    voltage_limits = configuration.get("voltage_limits_pu", (0.95, 1.05))
    seeds = sorted({
        str(row.get("random_seed"))
        for row in selected_manifest
        if row.get("random_seed") not in (None, "")
    })
    overview = {
        "selected_case_count": len(summaries),
        "controller_count": len({
            (row["controller"], row["algorithm"] or "") for row in summaries
        }),
        "statcom_count": len({row["statcom"] for row in summaries}),
        "timestep_minutes": metadata.get("timestep_minutes", 1),
        "duration_minutes": metadata.get("duration_minutes", 60),
        "seeds": seeds,
        "voltage_limits_pu": voltage_limits,
        "power_flow_rows": len(power_flow_rows),
        "converged_power_flow_rows": converged,
        "optimizer_executed": bool(metadata.get("optimizer_executed")),
        "reactive_capability_validated": bool(
            metadata.get("reactive_device_capabilities_validated")
        ),
    }
    _write_mapping_csv(report_data / "report_overview.csv", overview)
    methodology_rows = [
        {"Item": "Report scenario scope", "Value": ", ".join(REPORT_SCENARIOS)},
        {"Item": "EMS strategies", "Value": "Rule-based, PSO, GA, FA, GWO, NSGA-II, SMO-FA"},
        {"Item": "STATCOM modes", "Value": "Off and on, paired within each scenario/EMS"},
        {"Item": "Cases in scope", "Value": str(overview["selected_case_count"])},
        {
            "Item": "Sampling",
            "Value": (
                f"{overview['timestep_minutes']}-minute interval; "
                f"{overview['duration_minutes']}-minute duration"
            ),
        },
        {"Item": "Random seed(s)", "Value": ", ".join(seeds) if seeds else "Not recorded"},
        {
            "Item": "Voltage limits (p.u.)",
            "Value": f"{_number(voltage_limits[0]):.3f}–{_number(voltage_limits[1]):.3f}",
        },
        {
            "Item": "Saved AC power-flow rows",
            "Value": f"{converged} converged of {len(power_flow_rows)}",
        },
    ]
    optimization_rows = [
        {
            "Evidence": "Optimizer execution",
            "Status": "Executed" if overview["optimizer_executed"] else "Not executed",
            "Interpretation": (
                "Measured candidate evaluations are available."
                if overview["optimizer_executed"]
                else "Optimizer-labelled costs/traces are synthetic; no measured "
                     "runtime, evaluation count, convergence, or Pareto result exists."
            ),
        },
        {
            "Evidence": "STATCOM reactive capability",
            "Status": "Validated" if overview["reactive_capability_validated"] else "Not validated",
            "Interpretation": (
                "Use the configured device capability with its stated limits."
                if overview["reactive_capability_validated"]
                else "Reactive capability is not validated; utility reactive exchange "
                     "is unconstrained in the reactive-shortage case."
            ),
        },
        {
            "Evidence": "Branch thermal ratings",
            "Status": "Configured assumptions",
            "Interpretation": "Reported branch-loading percentages depend on dataset ratings.",
        },
        {
            "Evidence": "Dynamic stability",
            "Status": "Not modeled",
            "Interpretation": "Steady-state AC power flow does not establish frequency stability.",
        },
        {
            "Evidence": "Statistical uncertainty",
            "Status": "Not estimated",
            "Interpretation": "One seed is available; repeated-seed confidence intervals/significance are absent.",
        },
    ]
    _write_csv(report_data / "methodology.csv", methodology_rows)
    _write_csv(report_data / "optimization_evidence.csv", optimization_rows)
    (root / "comparisons.json").write_text(
        json.dumps(
            {
                "algorithm_comparison": algorithm_rows,
                "statcom_comparison": statcom_rows,
                "scenario_comparison": scenario_rows,
                "branch_loading_comparison": branch_comparisons,
            },
            indent=2,
            sort_keys=True,
        ) + "\n",
        encoding="utf-8",
    )
    return report_data


def generate_synthetic_benchmark_report_from_csvs(
    report_data_directory: str | Path,
) -> Path:
    """Render the report using only the CSV bundle produced by the export phase."""

    report_data = Path(report_data_directory).resolve()
    root = report_data.parent
    root.mkdir(parents=True, exist_ok=True)
    required_csvs = (
        "summary.csv", "timeseries.csv", "metadata.csv", "configuration.csv",
        "run_manifest.csv", "algorithm_comparison.csv", "statcom_comparison.csv",
        "scenario_comparison.csv", "scenario_ems_results.csv",
        "scenario_statcom_deltas.csv", "scenario_observations.csv",
        "methodology.csv", "optimization_evidence.csv", "report_overview.csv",
        "source_availability.csv", "bus_voltages.csv", "load_results.csv",
        "branch_loading_comparison.csv", "power_flow.csv", "line_loadings.csv",
    )
    missing_csvs = [name for name in required_csvs if not (report_data / name).is_file()]
    if missing_csvs:
        raise FileNotFoundError(
            "Report CSV bundle is incomplete: " + ", ".join(missing_csvs)
        )
    configuration = _read_mapping_csv(report_data / "configuration.csv")
    overview = _read_mapping_csv(report_data / "report_overview.csv")
    summaries = _read_csv(report_data / "summary.csv")
    timeseries = _read_csv(report_data / "timeseries.csv")
    sources = _read_csv(report_data / "source_availability.csv")
    buses = _read_csv(report_data / "bus_voltages.csv")
    loads = _read_csv(report_data / "load_results.csv")
    branch_comparisons = _read_csv(report_data / "branch_loading_comparison.csv")
    line_loadings = _read_csv(report_data / "line_loadings.csv")
    selected_manifest = _read_csv(report_data / "run_manifest.csv")
    figures = _save_report_figures(
        root,
        summaries,
        timeseries,
        sources,
        buses,
        loads,
        branch_comparisons,
        line_loadings,
        configuration,
    )

    algorithm_rows = _read_csv(report_data / "algorithm_comparison.csv")
    statcom_rows = _read_csv(report_data / "statcom_comparison.csv")
    scenario_rows = _read_csv(report_data / "scenario_comparison.csv")
    methodology_rows = _read_csv(report_data / "methodology.csv")
    optimization_rows = _read_csv(report_data / "optimization_evidence.csv")
    observations = {
        row["scenario"]: row["observation"]
        for row in _read_csv(report_data / "scenario_observations.csv")
    }
    ems_rows_by_scenario: dict[str, list[dict[str, str]]] = defaultdict(list)
    delta_rows_by_scenario: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in _read_csv(report_data / "scenario_ems_results.csv"):
        ems_rows_by_scenario[row["scenario"]].append(row)
    for row in _read_csv(report_data / "scenario_statcom_deltas.csv"):
        delta_rows_by_scenario[row["scenario"]].append(row)

    case_lookup = {
        (
            case.get("scenario", ""),
            case.get("controller", ""),
            case.get("statcom_mode", ""),
        ): case
        for case in selected_manifest
    }
    scenario_sections = []
    all_strategy_headers = (
        "EMS", "STATCOM", "Cost proxy ($)", "Unserved (kWh)",
        "Weighted unserved (kWh)", "Renewables used (%)", "Grid import (kWh)",
        "Battery discharge (kWh)", "Active losses (kWh)", "Minimum voltage (p.u.)",
        "Peak loading (%)", "Voltage violations", "Overload intervals",
    )
    delta_headers = (
        "EMS", "Δ minimum voltage (p.u.)", "Δ active losses (kWh)",
        "Δ reactive losses (kvarh)", "Δ weighted unserved (kWh)",
        "Δ peak loading (percentage points)",
    )
    for scenario in REPORT_SCENARIOS:
        title, description = SCENARIO_DETAILS[scenario]
        figure = figures.get(f"scenario-{scenario}")
        figure_html = (
            _resolve_image(root, figure, f"{title}: dispatch and constraints")
            if figure
            else "<p>No scenario-specific plot was generated.</p>"
        )
        strategy_rows = ems_rows_by_scenario.get(scenario, [])
        delta_rows = delta_rows_by_scenario.get(scenario, [])
        maps = []
        for mode in ("off", "on"):
            case = case_lookup.get((scenario, "rule-based", mode))
            if not case:
                continue
            map_path = case.get("network_map_path", "")
            image_path = report_data / map_path if map_path else None
            if image_path is not None and image_path.is_file():
                maps.append(
                    _resolve_image(
                        root,
                        image_path,
                        f"{title}, rule-based EMS, STATCOM {mode}",
                    )
                )
        maps_html = "".join(maps) or (
            "<p>Per-run network snapshots are not available for this scenario.</p>"
        )
        observation = observations.get(
            scenario,
            "No scenario-specific saved records were available for this observation.",
        )
        scenario_sections.append(
            f"<section id='{html.escape(scenario, quote=True)}'>"
            f"<h2>{html.escape(title)}</h2>"
            f"<p>{html.escape(description)}</p>"
            f"<p class='finding'><strong>Observed in saved results:</strong> "
            f"{html.escape(observation)}</p>"
            f"{figure_html}"
            "<h3>EMS and STATCOM results</h3>"
            + _table(all_strategy_headers, strategy_rows)
            + "<h3>Paired STATCOM change (on minus off)</h3>"
            "<p>Positive voltage change is favorable; negative changes in losses, "
            "unserved energy, or loading are favorable.</p>"
            + _table(delta_headers, delta_rows)
            + "<details><summary>Representative branch-loading snapshots "
            "(rule-based EMS, STATCOM off/on)</summary>"
            f"<div class='figures'>{maps_html}</div></details></section>"
        )

    selected_case_count = overview["selected_case_count"]
    controller_count = overview["controller_count"]
    statcom_count = overview["statcom_count"]
    timestep = overview["timestep_minutes"]
    duration = overview["duration_minutes"]
    optimizer_executed = overview["optimizer_executed"]

    overview_headers = (
        "EMS", "Cases", "Mean weighted unserved (kWh)", "Mean unserved (kWh)",
        "Mean grid import (kWh)", "Mean active loss (kWh)", "Mean cost proxy ($)",
    )
    statcom_headers = (
        "STATCOM", "Cases", "Minimum voltage (p.u.)", "Maximum voltage (p.u.)",
        "Mean weighted unserved (kWh)", "Mean active loss (kWh)",
        "Peak branch loading (%)",
    )
    scenario_headers = (
        "Scenario", "Cases", "Mean demand (kWh)", "Mean unserved (kWh)",
        "Mean weighted unserved (kWh)", "Renewable utilization (%)",
        "Mean grid import (kWh)", "Worst minimum voltage (p.u.)",
        "Peak branch loading (%)", "Mean switching events",
        "Voltage violation intervals", "Overload intervals",
    )
    images = "".join(
        _resolve_image(root, figures[key], caption)
        for key, caption in (
            ("scenario-overview", "Eight-scenario operating overview"),
            ("statcom-impact", "Paired STATCOM comparison by scenario and EMS algorithm"),
            ("algorithm-summary", "EMS summary (cost is a synthetic proxy)"),
        )
        if key in figures
    )
    scenario_nav = "".join(
        f"<li><a href='#{html.escape(scenario, quote=True)}'>"
        f"{html.escape(SCENARIO_DETAILS[scenario][0])}</a></li>"
        for scenario in REPORT_SCENARIOS
    )
    report = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>EMS and STATCOM comparison | IEEE-33 benchmark</title>
<style>
:root {{color-scheme:light; --ink:#1d2733; --muted:#526171; --blue:#145b83;
--line:#d7e0e8; --panel:#f4f7fa; --warn:#fff3cd; --warn-line:#b7791f}}
body {{font-family:system-ui,-apple-system,Segoe UI,sans-serif; margin:0 auto;
max-width:1450px; padding:2rem; color:var(--ink); line-height:1.55}}
h1,h2,h3 {{line-height:1.2}} h1 {{font-size:2.2rem}} h2 {{margin-top:2.5rem;
border-bottom:2px solid var(--line); padding-bottom:.4rem}}
h3 {{margin-top:1.6rem}} a {{color:var(--blue)}} .lede {{font-size:1.1rem;
color:var(--muted)}} .notice {{padding:1rem 1.2rem; background:var(--warn);
border-left:5px solid var(--warn-line); margin:1.2rem 0}}
.cards {{display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr));
gap:.8rem; margin:1rem 0}} .card {{background:var(--panel); padding:.9rem;
border:1px solid var(--line); border-radius:8px}} .card strong {{display:block;
font-size:1.35rem}} .table-wrap {{overflow-x:auto; margin:1rem 0}}
table {{border-collapse:collapse; width:100%; font-size:.86rem}}
th,td {{border:1px solid var(--line); padding:.45rem .55rem; text-align:right;
white-space:nowrap}} th {{background:#eaf0f5; position:sticky; top:0}}
td:first-child, th:first-child {{text-align:left}} figure {{margin:1rem 0 1.7rem}}
figure img {{display:block; width:100%; max-width:1100px; height:auto; margin:auto}}
figcaption {{text-align:center; color:var(--muted); font-size:.9rem; margin-top:.4rem}}
.figures {{display:grid; grid-template-columns:repeat(auto-fit,minmax(300px,1fr)); gap:1rem}}
.finding {{background:var(--panel); padding:.9rem 1rem; border-radius:6px}}
details {{margin:1rem 0; border:1px solid var(--line); padding:.8rem 1rem;
border-radius:6px}} summary {{cursor:pointer; font-weight:650}}
nav ol {{columns:2; max-width:900px}} .small {{font-size:.9rem;color:var(--muted)}}
@media(max-width:700px) {{body {{padding:1rem}} nav ol {{columns:1}}}}
</style></head><body>
<header>
<p class="small">Research report · IEEE-33 distribution benchmark</p>
<h1>Energy Management and STATCOM Comparison</h1>
<p class="lede">Scenario-focused assessment of seven EMS strategies across the
eight specified operating conditions, with STATCOM disabled/enabled comparisons.</p>
<div class="cards">
<div class="card"><span>Scenarios</span><strong>8</strong></div>
<div class="card"><span>EMS strategies</span><strong>{controller_count}</strong></div>
<div class="card"><span>STATCOM modes</span><strong>{statcom_count}</strong></div>
<div class="card"><span>Scenario/controller/mode cases</span><strong>{selected_case_count}</strong></div>
<div class="card"><span>Sampling</span><strong>{timestep} min × {duration} min</strong></div>
</div>
</header>
<div class="notice"><strong>Research-use qualification.</strong> This report uses
fully synthetic data. Existing steady-state AC results are summarized, but the
optimizer was not executed: optimizer-labelled cost profiles and convergence
traces are synthetic and are not empirical algorithm-performance results.
{html.escape(f'{overview["converged_power_flow_rows"]} selected-scope power-flow intervals converged.' if overview["power_flow_rows"] else 'No selected-scope power-flow records were available.')}
Branch ratings are assumptions, reactive-device capability is not validated,
and no dynamic/frequency simulation or multi-seed statistical analysis is present.</div>
<nav aria-label="Report contents"><h2>Contents</h2><ol>
<li><a href="#design">Study design and metrics</a></li>
<li><a href="#cross-scenario">Cross-scenario comparisons</a></li>
<li><a href="#statcom">STATCOM impact</a></li>
<li><a href="#optimizer">Optimizer evidence</a></li>
{scenario_nav}
<li><a href="#limitations">Interpretation and limitations</a></li>
</ol></nav>

<section id="design"><h2>1. Study design and metrics</h2>
<p>This report includes only: {html.escape(', '.join(REPORT_SCENARIOS))}.
For each scenario, the table pairs the same EMS and scenario under STATCOM off
and on. The source availability and load-switching inputs are shared across
controller comparisons.</p>
{_table(("Item", "Value"), methodology_rows)}
<p>Metrics are reported in engineering units: energy in kWh, voltage in p.u.,
branch loading in percent of the configured rating, and reactive power in kvar.
The cost column is retained only as a dataset diagnostic and is explicitly
labelled as a synthetic proxy.</p>
</section>

<section id="cross-scenario"><h2>2. Cross-scenario comparison</h2>
<p>Scenario averages are descriptive and should not be read as a single
overall ranking: the eight scenarios have different operating objectives and
stress conditions. Scenario-level tables below preserve those differences.</p>
{images}
<h3>Scenario-level operating and feasibility summary</h3>
{_table(scenario_headers, scenario_rows)}
<h3>EMS summary (equal-weight mean across selected cases)</h3>
{_table(overview_headers, algorithm_rows)}
<p class="small">Each strategy has up to 16 records (eight scenarios × two
STATCOM modes). No confidence interval is available from the single saved seed.</p>
</section>

<section id="statcom"><h2>3. STATCOM comparison</h2>
<p>STATCOM effects are computed as paired on-minus-off differences for the same
scenario and EMS. Positive minimum-voltage changes are favorable; reductions
in losses, unserved energy, or branch loading are favorable. STATCOM support
is primarily reactive; it is not expected to resolve every active-energy shortage.</p>
{_table(statcom_headers, statcom_rows)}
</section>

<section id="optimizer"><h2>4. Optimization performance evidence</h2>
{_table(("Evidence", "Status", "Interpretation"), optimization_rows)}
<p>Although optimizer-labelled cost values and traces are present in the
dataset, metadata records <code>optimizer_executed = {str(optimizer_executed).lower()}</code>.
Therefore, this report does not claim measured convergence speed, execution
time, evaluation count, feasibility rate of candidate populations, or a
Pareto-front result. NSGA-II cannot be compared as if it used the same
single-objective formulation as the other optimizers; no measured Pareto set
is available.</p>
</section>
{''.join(scenario_sections)}

<section id="limitations"><h2>5. Interpretation and limitations</h2>
<ul>
<li>The voltage-stress scenario is evaluated against configured voltage bounds;
the saved results show the actual count and worst voltage, including zero
violations where none were recorded.</li>
<li>The line-loading scenario reports loading against dataset branch ratings.
Those ratings are assumptions, not independently validated physical ampacities.</li>
<li>The reactive-shortage scenario must be interpreted alongside its recorded
reactive-shortage intervals. Utility reactive exchange is unconstrained and
device capability is unvalidated, so zero reported shortage does not establish
adequate device capacity.</li>
<li>Grid-outage/islanding plots show quasi-static power-flow and energy-service
behavior only. They do not establish island frequency stability or transient
performance.</li>
<li>A single seed is available; uncertainty, statistical significance, and
robustness across independent runs are not estimated.</li>
</ul>
<p class="small">Representative per-case branch-loading maps are provided in
each scenario section where available. Full run-level CSV records and figures
remain in the corresponding scenario/controller/STATCOM directories.</p>
</section>
<footer><hr><p class="small">Generated from saved benchmark records. No simulation
or optimizer was run while producing this report.</p></footer>
</body></html>
"""
    report_path = root / "report.html"
    report_path.write_text(report, encoding="utf-8")
    return report_path


def generate_synthetic_benchmark_report(directory: str | Path) -> Path:
    """Export report CSVs, then render the HTML report from that CSV bundle."""

    report_data = export_synthetic_benchmark_report_csvs(directory)
    return generate_synthetic_benchmark_report_from_csvs(report_data)
