"""Matched IEEE-33 STATCOM-off/on simulations and standalone data exports.

Positive reactive power denotes injection into the network. Grid exchange and
device injections are positive supply; load demand and network losses are
positive sinks. Reactive losses are taken from solved line results and
integrated as kvar-hours for the experiment total.
"""

from __future__ import annotations

import csv
import json
import logging
import math
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any
from uuid import uuid4

import pandas as pd

from gridtwin.core.config import STATCOMRunConfig, SimulationConfig
from gridtwin.evaluation.validation import summarize_validation_runs
from gridtwin.experiments.simulation import run_simulation

logger = logging.getLogger(__name__)


def _new_comparison_directory(output_root: Path) -> Path:
    output_root.mkdir(parents=True, exist_ok=True)
    for _ in range(10):
        run_id = (
            datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            + "-"
            + uuid4().hex[:8]
        )
        directory = output_root / run_id
        try:
            directory.mkdir()
        except FileExistsError:
            continue
        return directory
    raise FileExistsError(f"could not allocate a unique comparison directory under {output_root}")


def _as_bool(value: Any) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def _as_float(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _json_value(value: Any) -> Any:
    if value is None or pd.isna(value):
        return None
    if isinstance(value, str):
        return json.loads(value)
    return value


def _case_data(
    run_directory: Path,
    *,
    case: str,
    config: SimulationConfig,
    configured_statcoms: tuple[STATCOMRunConfig, ...],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    flow = pd.read_csv(run_directory / "power_flow.csv")
    buses = pd.read_csv(run_directory / "bus_voltages.csv")
    timeseries = pd.read_csv(run_directory / "timeseries.csv")

    flow_by_step = {int(row["step"]): row for row in flow.to_dict("records")}
    buses_by_step = {
        int(step): rows
        for step, rows in buses.groupby("step", sort=False)
    }
    series_by_step = {
        int(row["step"]): row for row in timeseries.to_dict("records")
    }
    reactive_rows: list[dict[str, Any]] = []
    voltage_rows: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []
    statcom_by_id = {item.id: item for item in configured_statcoms}

    for step in range(config.time_steps):
        flow_row = flow_by_step.get(step, {})
        converged = _as_bool(flow_row.get("converged", False))
        time_hours = step * config.timestep_minutes / 60
        series_row = series_by_step.get(step, {})
        snapshot_buses = buses_by_step.get(step)
        bus_values: dict[int, float | None] = {}
        active_voltages: list[float] = []
        if converged and snapshot_buses is not None:
            for bus_row in snapshot_buses.to_dict("records"):
                bus = int(bus_row["bus"])
                voltage = _as_float(bus_row.get("voltage_pu"))
                if voltage is not None and _as_bool(bus_row.get("in_service", False)):
                    bus_values[bus] = voltage
                    active_voltages.append(voltage)

        for bus in range(1, 34):
            voltage = bus_values.get(bus)
            voltage_rows.append(
                {
                    "case": case,
                    "step": step,
                    "time_hours": time_hours,
                    "bus": bus,
                    "voltage_pu": voltage,
                    "in_service": voltage is not None,
                    "converged": converged,
                }
            )

        dispatch = _json_value(flow_row.get("reactive_dispatch", "[]"))
        dispatch = dispatch if isinstance(dispatch, list) else []
        constraints = _json_value(flow_row.get("constraint_violations", "[]"))
        constraints = constraints if isinstance(constraints, list) else []
        reactive_limit_violations = sum(
            "reactive_limit" in str(item.get("kind", ""))
            for item in constraints
        )
        dispatched_statcoms: set[str] = set()
        for item in dispatch:
            device_id = str(item.get("device_id", ""))
            kind = str(item.get("device_kind", "other"))
            q_kvar = _as_float(item.get("applied_reactive_kvar")) if converged else None
            limits = statcom_by_id.get(device_id) if kind == "statcom" else None
            spec = limits.component_spec() if limits is not None else None
            if kind == "statcom":
                dispatched_statcoms.add(device_id)
            reactive_rows.append(
                {
                    "case": case,
                    "step": step,
                    "time_hours": time_hours,
                    "entry_type": "supply",
                    "device_id": device_id,
                    "device_kind": kind,
                    "q_kvar": q_kvar,
                    "enabled": case == "statcom_on" if kind == "statcom" else None,
                    "q_min_kvar": spec.effective_min_q_kvar if spec is not None else None,
                    "q_max_kvar": spec.effective_max_q_kvar if spec is not None else None,
                    "converged": converged,
                }
            )

        for statcom in configured_statcoms:
            if statcom.id in dispatched_statcoms:
                continue
            q_kvar = (
                0.0
                if case == "statcom_off" and converged
                else None
            )
            spec = statcom.component_spec()
            reactive_rows.append(
                {
                    "case": case,
                    "step": step,
                    "time_hours": time_hours,
                    "entry_type": "supply",
                    "device_id": statcom.id,
                    "device_kind": "statcom",
                    "q_kvar": q_kvar,
                    "enabled": case == "statcom_on",
                    "q_min_kvar": spec.effective_min_q_kvar,
                    "q_max_kvar": spec.effective_max_q_kvar,
                    "converged": converged,
                }
            )

        grid_q = _as_float(flow_row.get("grid_reactive_exchange_kvar")) if converged else None
        reactive_rows.append(
            {
                "case": case,
                "step": step,
                "time_hours": time_hours,
                "entry_type": "supply",
                "device_id": "grid",
                "device_kind": "grid",
                "q_kvar": grid_q,
                "enabled": None,
                "q_min_kvar": None,
                "q_max_kvar": None,
                "converged": converged,
            }
        )

        load_q_values = (
            [_as_float(value) for value in snapshot_buses["reactive_load_kvar"]]
            if converged and snapshot_buses is not None
            else []
        )
        load_q = (
            sum(value for value in load_q_values if value is not None)
            if load_q_values and all(value is not None for value in load_q_values)
            else None
        )
        losses_q = _as_float(flow_row.get("reactive_losses_kvar")) if converged else None
        for entry_type, device_id, kind, q_kvar in (
            ("demand", "network_loads", "load", load_q),
            ("loss", "network", "network_losses", losses_q),
        ):
            reactive_rows.append(
                {
                    "case": case,
                    "step": step,
                    "time_hours": time_hours,
                    "entry_type": entry_type,
                    "device_id": device_id,
                    "device_kind": kind,
                    "q_kvar": q_kvar,
                    "enabled": None,
                    "q_min_kvar": None,
                    "q_max_kvar": None,
                    "converged": converged,
                }
            )

        generator = config.conventional_generator
        if generator is not None and not generator.grid_forming:
            generator_q = (
                _as_float(series_row.get("conventional_generator_reactive_kvar"))
                if converged
                else None
            )
            reactive_rows.append(
                {
                    "case": case,
                    "step": step,
                    "time_hours": time_hours,
                    "entry_type": "supply",
                    "device_id": generator.id,
                    "device_kind": "generator",
                    "q_kvar": generator_q,
                    "enabled": True,
                    "q_min_kvar": None,
                    "q_max_kvar": None,
                    "converged": converged,
                }
            )

        comparison_rows.append(
            {
                "step": step,
                "time_hours": time_hours,
                "load_kw": _as_float(series_row.get("load_kw")),
                "converged": converged,
                "voltage_min_pu": min(active_voltages) if active_voltages else None,
                "voltage_max_pu": max(active_voltages) if active_voltages else None,
                "voltage_average_pu": (
                    sum(active_voltages) / len(active_voltages) if active_voltages else None
                ),
                "voltage_max_deviation_pu": (
                    max(abs(voltage - 1.0) for voltage in active_voltages)
                    if active_voltages
                    else None
                ),
                "reactive_losses_kvar": losses_q,
                "grid_reactive_exchange_kvar": grid_q,
                "load_reactive_demand_kvar": load_q,
                "reactive_balance_residual_kvar": (
                    _as_float(flow_row.get("reactive_power_balance_residual_kvar"))
                    if converged
                    else None
                ),
                "reactive_power_limit_violations": reactive_limit_violations,
            }
        )

    voltage_frame = pd.DataFrame(voltage_rows)
    reactive_frame = pd.DataFrame(reactive_rows)
    case_frame = pd.DataFrame(comparison_rows)
    outside_counts: dict[int, int] = {}
    for step, values in voltage_frame.groupby("step", sort=True):
        if not bool(values["converged"].iloc[0]):
            continue
        valid = values["voltage_pu"].dropna()
        outside_counts[int(step)] = int(
            ((valid < config.min_voltage_pu) | (valid > config.max_voltage_pu)).sum()
        )
    case_frame["buses_outside_voltage_limits"] = [
        outside_counts.get(int(step))
        for step in case_frame["step"]
    ]
    return voltage_frame, reactive_frame, case_frame


def _case_metrics(
    voltage: pd.DataFrame,
    reactive: pd.DataFrame,
    timeseries: pd.DataFrame,
    *,
    config: SimulationConfig,
    configured_statcoms: tuple[STATCOMRunConfig, ...],
) -> dict[str, float | int | None]:
    valid_voltage = voltage.loc[voltage["converged"] & voltage["voltage_pu"].notna()]
    values = valid_voltage["voltage_pu"].astype(float)
    deviations = (values - 1.0).abs()
    valid_reactive = reactive.loc[reactive["converged"] & reactive["q_kvar"].notna()]
    losses = timeseries.loc[timeseries["converged"], "reactive_losses_kvar"].dropna()
    grid_q = timeseries.loc[
        timeseries["converged"], "grid_reactive_exchange_kvar"
    ].dropna()
    statcom_q = valid_reactive.loc[valid_reactive["device_kind"] == "statcom"]
    statcom_per_step = pd.Series(
        {
            step: (
                float(rows["q_kvar"].sum())
                if rows["q_kvar"].notna().all()
                and rows["device_id"].nunique() == len(configured_statcoms)
                else math.nan
            )
            for step, rows in statcom_q.groupby("step")
        },
        dtype=float,
    )
    expected_steps = config.time_steps
    converged_count = int(timeseries["converged"].sum())
    outside = timeseries["buses_outside_voltage_limits"].dropna()
    statcom_limit_violations = 0
    for statcom in configured_statcoms:
        spec = statcom.component_spec()
        enabled = statcom_q["enabled"].map(_as_bool)
        device_values = statcom_q.loc[
            (statcom_q["device_id"] == statcom.id)
            & enabled,
            "q_kvar",
        ]
        statcom_limit_violations += int(
            (
                (device_values < spec.effective_min_q_kvar - 1e-6)
                | (device_values > spec.effective_max_q_kvar + 1e-6)
            ).sum()
        )

    def mean_or_none(series: pd.Series) -> float | None:
        values = series.dropna()
        return float(values.mean()) if not values.empty else None

    def max_or_none(series: pd.Series) -> float | None:
        values = series.dropna()
        return float(values.max()) if not values.empty else None

    return {
        "minimum_bus_voltage_pu": float(values.min()) if not values.empty else None,
        "maximum_bus_voltage_pu": float(values.max()) if not values.empty else None,
        "average_bus_voltage_pu": mean_or_none(values),
        "maximum_voltage_deviation_from_1pu": (
            float(deviations.max()) if not deviations.empty else None
        ),
        "average_voltage_deviation_from_1pu": mean_or_none(deviations),
        "voltage_limit_violations_bus_intervals": int(outside.sum()) if not outside.empty else None,
        "maximum_buses_outside_voltage_limits_per_interval": (
            int(outside.max()) if not outside.empty else None
        ),
        "total_reactive_losses_kvarh": (
            float(losses.sum() * config.timestep_minutes / 60)
            if not losses.empty
            else None
        ),
        "average_reactive_losses_kvar": mean_or_none(losses),
        "maximum_reactive_losses_kvar": max_or_none(losses),
        "average_statcom_reactive_output_kvar": mean_or_none(statcom_per_step),
        "average_absolute_statcom_reactive_output_kvar": mean_or_none(
            statcom_per_step.abs()
        ),
        "maximum_absolute_statcom_reactive_output_kvar": max_or_none(
            statcom_per_step.abs()
        ),
        "average_grid_reactive_import_kvar": mean_or_none(grid_q.clip(lower=0)),
        "average_grid_reactive_export_kvar": mean_or_none((-grid_q).clip(lower=0)),
        "power_flow_convergence_failures": expected_steps - converged_count,
        "reactive_power_limit_violations": int(
            timeseries["reactive_power_limit_violations"].sum()
        ),
        "statcom_reactive_limit_violations": statcom_limit_violations,
    }


_METRIC_UNITS = {
    "minimum_bus_voltage_pu": "p.u.",
    "maximum_bus_voltage_pu": "p.u.",
    "average_bus_voltage_pu": "p.u.",
    "maximum_voltage_deviation_from_1pu": "p.u.",
    "average_voltage_deviation_from_1pu": "p.u.",
    "voltage_limit_violations_bus_intervals": "bus-intervals",
    "maximum_buses_outside_voltage_limits_per_interval": "buses",
    "total_reactive_losses_kvarh": "kvarh",
    "average_reactive_losses_kvar": "kvar",
    "maximum_reactive_losses_kvar": "kvar",
    "average_statcom_reactive_output_kvar": "kvar",
    "average_absolute_statcom_reactive_output_kvar": "kvar",
    "maximum_absolute_statcom_reactive_output_kvar": "kvar",
    "average_grid_reactive_import_kvar": "kvar",
    "average_grid_reactive_export_kvar": "kvar",
    "power_flow_convergence_failures": "snapshots",
    "reactive_power_limit_violations": "device-snapshots",
    "statcom_reactive_limit_violations": "device-snapshots",
}

_METRIC_INTERPRETATION = {
    "maximum_voltage_deviation_from_1pu": "lower is generally closer to nominal voltage",
    "average_voltage_deviation_from_1pu": "lower is generally closer to nominal voltage",
    "voltage_limit_violations_bus_intervals": "lower means fewer bus-interval limit violations",
    "total_reactive_losses_kvarh": (
        "signed net branch-loss integral; compare magnitude and interpret negative "
        "values as net capacitive contribution"
    ),
    "average_grid_reactive_import_kvar": "context-dependent grid reactive supply",
    "average_grid_reactive_export_kvar": "context-dependent grid reactive absorption",
}


def _write_summary(
    output_directory: Path,
    metrics: dict[str, dict[str, float | int | None]],
) -> dict[str, Any]:
    rows = []
    differences: dict[str, float | int | None] = {}
    for name, unit in _METRIC_UNITS.items():
        off = metrics["statcom_off"].get(name)
        on = metrics["statcom_on"].get(name)
        difference = (
            on - off
            if isinstance(on, (int, float)) and isinstance(off, (int, float))
            else None
        )
        differences[name] = difference
        rows.append(
            {
                "metric": name,
                "unit": unit,
                "statcom_off": off,
                "statcom_on": on,
                "on_minus_off": difference,
                "interpretation": _METRIC_INTERPRETATION.get(
                    name, "descriptive; interpret with context"
                ),
            }
        )
    with (output_directory / "comparison_summary.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "metrics": metrics,
        "differences_on_minus_off": differences,
        "metric_units": _METRIC_UNITS,
        "interpretation": _METRIC_INTERPRETATION,
    }
    (output_directory / "comparison_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return summary


def run_statcom_comparison(
    config: SimulationConfig,
    *,
    output_directory: str | Path = "results/statcom-comparison",
    source_config: str | Path | None = None,
) -> Path:
    """Run matched STATCOM-off/on cases, retaining failures and exporting results."""

    if config.environment != "ieee33":
        raise ValueError("STATCOM comparison requires an IEEE-33 scenario")
    if not config.statcoms:
        raise ValueError("STATCOM comparison requires at least one configured STATCOM")

    started = perf_counter()
    configured_statcoms = config.statcoms
    experiment_directory = _new_comparison_directory(Path(output_directory))
    cases = (
        ("statcom_off", ()),
        ("statcom_on", configured_statcoms),
    )
    run_directories: dict[str, Path] = {}
    failures: dict[str, dict[str, str]] = {}
    case_configs: dict[str, dict[str, Any]] = {}

    for case, statcoms in cases:
        case_root = experiment_directory / case
        case_root.mkdir()
        case_config = config.model_copy(
            update={"statcoms": statcoms, "output_directory": str(case_root)}
        )
        case_configs[case] = case_config.model_dump(mode="json")
        try:
            run_directories[case] = run_simulation(
                case_config,
                source_config=source_config,
            )
        except (OSError, ValueError, RuntimeError) as error:
            logger.exception("STATCOM comparison case %s failed", case)
            failures[case] = {
                "error_type": type(error).__name__,
                "reason": str(error),
            }
            child_runs = sorted(path for path in case_root.iterdir() if path.is_dir())
            if child_runs:
                run_directories[case] = child_runs[-1]

    comparable_values = config.model_dump(mode="json")
    comparable_values.pop("statcoms")
    comparable_values.pop("output_directory")
    input_configs_match = all(
        {
            key: value
            for key, value in case_configs[case].items()
            if key not in {"statcoms", "output_directory"}
        }
        == comparable_values
        for case, _ in cases
    )
    if not input_configs_match:
        raise RuntimeError(
            "STATCOM cases differ in simulation inputs other than STATCOM enablement"
        )

    metadata: dict[str, Any] = {
        "experiment": "statcom_off_on_comparison",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_config": str(source_config) if source_config is not None else None,
        "environment": config.environment,
        "duration_hours": config.duration_hours,
        "timestep_minutes": config.timestep_minutes,
        "random_seed": config.random_seed,
        "voltage_limits_pu": {
            "minimum": config.min_voltage_pu,
            "maximum": config.max_voltage_pu,
            "nominal": 1.0,
        },
        "input_configs_match_except_statcom_and_output_directory": input_configs_match,
        "statcom_configuration": [item.model_dump(mode="json") for item in configured_statcoms],
        "case_configurations": case_configs,
        "case_run_directories": {
            case: str(path.relative_to(experiment_directory))
            for case, path in run_directories.items()
        },
        "case_failures": failures,
        "sign_convention": {
            "device_and_grid_reactive_injection_kvar": "positive supply, negative absorption",
            "load_reactive_demand_kvar": "positive demand",
            "network_reactive_losses_kvar": (
                "signed net solved branch loss; positive is a sink, negative indicates "
                "a net capacitive contribution"
            ),
            "reactive_balance": "grid + device injections - load demand - network losses",
        },
        "limitations": [
            "STATCOMs are steady-state/quasi-static devices in the AC power-flow model.",
            "No converter switching or electromagnetic transient dynamics are modeled.",
            (
                "Reactive losses are signed net branch results; negative totals can "
                "indicate a net capacitive contribution."
            ),
            "Failed snapshots have no reactive-loss value.",
        ],
    }

    case_frames: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]] = {}
    metrics: dict[str, dict[str, float | int | None]] | None = None
    for case, _ in cases:
        run_directory = run_directories.get(case)
        if run_directory is None or not (run_directory / "power_flow.csv").exists():
            continue
        case_config = config.model_copy(
            update={
                "statcoms": () if case == "statcom_off" else configured_statcoms,
            }
        )
        case_frames[case] = _case_data(
            run_directory,
            case=case,
            config=case_config,
            configured_statcoms=configured_statcoms,
        )

    if case_frames:
        voltage_frames = []
        reactive_frames = []
        comparison_frames = []
        for case, frames in case_frames.items():
            voltage, reactive, series = frames
            voltage_frames.append(voltage)
            reactive_frames.append(reactive)
            comparison_frames.append(series.add_prefix(f"{case}_").rename(
                columns={f"{case}_step": "step", f"{case}_time_hours": "time_hours"}
            ))
        voltage_data = pd.concat(voltage_frames, ignore_index=True)
        reactive_data = pd.concat(reactive_frames, ignore_index=True)
        time_data = comparison_frames[0]
        for frame in comparison_frames[1:]:
            time_data = time_data.merge(frame, on=["step", "time_hours"], how="outer")
        time_data.to_csv(experiment_directory / "comparison_timeseries.csv", index=False)
        voltage_data.to_csv(experiment_directory / "bus_voltage_profiles.csv", index=False)
        reactive_data.to_csv(experiment_directory / "reactive_power.csv", index=False)
        if set(case_frames) == {"statcom_off", "statcom_on"}:
            metrics = {
                case: _case_metrics(
                    *frames,
                    config=config,
                    configured_statcoms=configured_statcoms,
                )
                for case, frames in case_frames.items()
            }
            metadata["metrics"] = metrics
            _write_summary(experiment_directory, metrics)
            from gridtwin.reporting.statcom_comparison_plots import (
                generate_statcom_comparison_plots,
            )

            metadata["plot_files"] = [
                str(path.relative_to(experiment_directory))
                for path in generate_statcom_comparison_plots(
                    experiment_directory,
                    min_voltage_pu=config.min_voltage_pu,
                    max_voltage_pu=config.max_voltage_pu,
                    statcoms=configured_statcoms,
                )
            ]
        else:
            metadata["status"] = "incomplete"
            metadata["incomplete_reason"] = "one or both simulation cases did not produce results"

    convergence_failures = bool(
        metrics
        and any(
            values["power_flow_convergence_failures"]
            for values in metrics.values()
        )
    )
    metadata["status"] = (
        "completed_with_failures"
        if failures or convergence_failures
        else "completed"
        if set(case_frames) == {"statcom_off", "statcom_on"}
        else "failed"
    )
    metadata["validation"] = summarize_validation_runs(
        [
            {"case": case, "run_directory": str(path)}
            for case, path in run_directories.items()
        ]
    )
    metadata["elapsed_seconds"] = perf_counter() - started
    (experiment_directory / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return experiment_directory
