"""CLI-oriented simulation execution and versioned result persistence."""

from __future__ import annotations

import csv
import json
from dataclasses import replace
from datetime import datetime, timezone
from math import pi, sin
from pathlib import Path
from time import perf_counter
from typing import Any
from uuid import uuid4

from gridtwin.config import SimulationConfig
from gridtwin.components.models import BatterySpec
from gridtwin.energy_management.optimization import EMSOptimizationInputs, EMSOptimizationProblem
from gridtwin.experiments.runner import ExperimentRecord, run_experiment
from gridtwin.networks.ieee33 import (
    BatteryConfig,
    IEEE33Config,
    NetworkInput,
    PandapowerIEEE33Simulator,
    PVConfig,
    PowerFlowConvergenceError,
    WindConfig,
)
from gridtwin.simulation.microgrid import TimeSeriesMicrogridSimulator
from gridtwin.simulation.types import MicrogridInput, ScheduledEnergyDispatch, SimulationResult

RESULT_SCHEMA_VERSION = "gridtwin.simulation.v1"


def _synthetic_profiles(config: SimulationConfig) -> dict[str, tuple[float, ...]]:
    steps = config.time_steps
    timestep_hours = config.timestep_minutes / 60
    load_base_kw = config.load_base_kw or (3715.0 if config.environment == "ieee33" else 10.0)
    load = []
    pv = []
    wind = []
    for step in range(steps):
        hour = (config.profile_start_hour + (step + 0.5) * timestep_hours) % 24
        daily_phase = 2 * pi * hour / 24
        load.append(load_base_kw * (0.85 + 0.15 * sin(daily_phase - pi / 2)))
        daylight = max(0.0, sin(pi * (hour - 6) / 12))
        pv.append((config.pv.capacity_kw if config.pv else 0.0) * daylight)
        wind_factor = 0.5 + 0.25 * sin(daily_phase + pi / 3)
        wind.append((config.wind.capacity_kw if config.wind else 0.0) * wind_factor)
    return {"load_kw": tuple(load), "pv_kw": tuple(pv), "wind_kw": tuple(wind)}


def _optimizer_for(config: SimulationConfig) -> object:
    from gridtwin.algorithms.fa import FireflyAlgorithm
    from gridtwin.algorithms.ga import GeneticAlgorithm
    from gridtwin.algorithms.gwo import GreyWolfOptimizer
    from gridtwin.algorithms.pso import ParticleSwarmOptimizer
    from gridtwin.algorithms.smo_fa import ExperimentalSMOFA

    optimizer_types = {
        "pso": ParticleSwarmOptimizer,
        "ga": GeneticAlgorithm,
        "gwo": GreyWolfOptimizer,
        "fa": FireflyAlgorithm,
        "smo-fa": ExperimentalSMOFA,
    }
    name = config.optimization_algorithm
    if name not in optimizer_types:
        raise ValueError(f"unsupported optimization algorithm: {name}")
    return optimizer_types[name](population_size=12, iterations=10)


def _optimized_schedule(
    config: SimulationConfig,
    profiles: dict[str, tuple[float, ...]],
    battery: BatterySpec,
    timestep_hours: float,
) -> tuple[ScheduledEnergyDispatch, ExperimentRecord]:
    inputs = EMSOptimizationInputs(
        load_by_priority_kw=(profiles["load_kw"],),
        pv_available_kw=profiles["pv_kw"],
        wind_available_kw=profiles["wind_kw"],
        import_price_per_kwh=(0.2,) * config.time_steps,
        export_price_per_kwh=(0.05,) * config.time_steps,
        timestep_hours=timestep_hours,
        initial_soc=config.battery.initial_soc,  # type: ignore[union-attr]
        battery=battery,
        grid_import_limit_kw=config.grid_import_limit_kw,
        grid_export_limit_kw=config.grid_export_limit_kw,
    )
    problem = EMSOptimizationProblem(inputs)
    record = run_experiment(
        "simulation",
        problem,
        _optimizer_for(config),  # type: ignore[arg-type]
        config.random_seed,
        algorithm=config.optimization_algorithm,
    )
    dispatch = problem.decode(record.decision)
    schedule = ScheduledEnergyDispatch(
        pv_generation_kw=dispatch.pv_used_kw,
        wind_generation_kw=dispatch.wind_used_kw,
        battery_power_kw=dispatch.battery_power_kw,
        battery_soc=dispatch.state_of_charge,
        grid_import_kw=dispatch.grid_import_kw,
        grid_export_kw=dispatch.grid_export_kw,
        unserved_load_kw=tuple(sum(step) for step in zip(*dispatch.load_shed_by_priority_kw)),
    )
    return schedule, record


def _new_run_directory(output_root: Path) -> Path:
    output_root.mkdir(parents=True, exist_ok=True)
    for _ in range(10):
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-" + uuid4().hex[:8]
        directory = output_root / run_id
        try:
            directory.mkdir()
        except FileExistsError:
            continue
        return directory
    raise FileExistsError(f"could not allocate a unique run directory under {output_root}")


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: tuple[str, ...]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _power_flow(
    config: SimulationConfig,
    profiles: dict[str, tuple[float, ...]],
    simulation: SimulationResult,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    flow_rows: list[dict[str, Any]] = []
    bus_rows: list[dict[str, Any]] = []
    line_rows: list[dict[str, Any]] = []
    log_lines = []
    if config.environment != "ieee33":
        return flow_rows, bus_rows, line_rows, log_lines

    simulator = PandapowerIEEE33Simulator()
    base_load = config.load_base_kw or 3715.0
    timestep_hours = config.timestep_minutes / 60
    for step in range(config.time_steps):
        step_config = IEEE33Config(
            min_voltage_pu=config.min_voltage_pu,
            max_voltage_pu=config.max_voltage_pu,
            max_line_loading_pct=config.max_line_loading_pct,
            load_scale=(profiles["load_kw"][step] / base_load,),
            pv=(
                (PVConfig(config.pv.bus, (simulation.pv_generation_kw[step],)),)
                if config.pv
                else ()
            ),
            wind=(
                (WindConfig(config.wind.bus, (simulation.wind_generation_kw[step],)),)
                if config.wind
                else ()
            ),
            batteries=(
                (
                    BatteryConfig(
                        config.battery.bus,
                        (simulation.battery_power_kw[step],),
                        config.battery.capacity_kwh,
                        config.battery.initial_soc,
                    ),
                )
                if config.battery
                else ()
            ),
            timestep_hours=timestep_hours,
            algorithm=config.power_flow_algorithm,
            max_iterations=config.power_flow_max_iterations,
            tolerance_mva=config.power_flow_tolerance_mva,
        )
        time_hours = step * timestep_hours
        try:
            result = simulator.simulate(NetworkInput(), step_config)
        except PowerFlowConvergenceError as error:
            flow_rows.append(
                {
                    "step": step,
                    "time_hours": time_hours,
                    "converged": False,
                    "constraint_feasible": "unknown",
                    "active_losses_kw": None,
                    "reactive_losses_kvar": None,
                    "maximum_line_loading_percent": None,
                    "constraint_violations": "[]",
                    "failure_reason": str(error),
                }
            )
            log_lines.append(f"step={step} power_flow=failed reason={error}")
            continue

        snapshot = replace(result.snapshots[0], step=step)
        violations = [
            {
                "kind": item.kind,
                "element": item.element,
                "measured": item.measured,
                "limit": item.limit,
                "excess": item.excess,
            }
            for item in snapshot.constraint_violations
        ]
        flow_rows.append(
            {
                "step": step,
                "time_hours": time_hours,
                "converged": True,
                "constraint_feasible": snapshot.feasible,
                "active_losses_kw": snapshot.total_active_losses_kw,
                "reactive_losses_kvar": snapshot.total_reactive_losses_kvar,
                "maximum_line_loading_percent": max(
                    (line.loading_percent for line in snapshot.lines if line.loading_percent is not None),
                    default=None,
                ),
                "constraint_violations": json.dumps(violations, sort_keys=True),
                "failure_reason": "",
            }
        )
        bus_rows.extend(
            {
                "step": step,
                "time_hours": time_hours,
                "bus": bus.bus,
                "voltage_pu": bus.voltage_pu,
                "voltage_angle_degree": bus.voltage_angle_degree,
            }
            for bus in snapshot.buses
        )
        line_rows.extend(
            {
                "step": step,
                "time_hours": time_hours,
                "line": line.line,
                "from_bus": line.from_bus,
                "to_bus": line.to_bus,
                "in_service": line.in_service,
                "active_loss_kw": line.active_loss_kw,
                "reactive_loss_kvar": line.reactive_loss_kvar,
                "loading_percent": line.loading_percent,
            }
            for line in snapshot.lines
        )
        log_lines.append(
            f"step={step} power_flow=converged constraints_feasible={snapshot.feasible}"
        )
    return flow_rows, bus_rows, line_rows, log_lines


def _summary(
    config: SimulationConfig,
    simulation: SimulationResult,
    flow_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    timestep_hours = config.timestep_minutes / 60
    converged = [row for row in flow_rows if row["converged"] is True]
    valid_constraint_results = [row for row in converged if isinstance(row["constraint_feasible"], bool)]
    voltage_rows = [row for row in flow_rows if row["converged"] is False]
    balance_tolerance = 1e-6
    max_balance_error = max((abs(value) for value in simulation.power_balance_error_kw), default=0.0)
    soc_bounds_ok = (
        config.battery is None
        or all(
            config.battery.min_soc - 1e-9 <= value <= config.battery.max_soc + 1e-9
            for value in simulation.battery_soc
        )
    )
    enabled = config.environment == "ieee33"
    return {
        "schema_version": RESULT_SCHEMA_VERSION,
        "interval_count": config.time_steps,
        "timestep_hours": timestep_hours,
        "energy_kwh": {
            "load_demand": sum(simulation.load_kw) * timestep_hours,
            "pv_generation_used": sum(simulation.pv_generation_kw) * timestep_hours,
            "wind_generation_used": sum(simulation.wind_generation_kw) * timestep_hours,
            "grid_import": sum(simulation.grid_import_kw) * timestep_hours,
            "grid_export": sum(simulation.grid_export_kw) * timestep_hours,
            "renewable_curtailment": sum(
                pv + wind
                for pv, wind in zip(simulation.pv_curtailed_kw, simulation.wind_curtailed_kw)
            )
            * timestep_hours,
            "unserved": sum(simulation.unserved_load_kw) * timestep_hours,
        },
        "maximum_absolute_power_balance_error_kw": max_balance_error,
        "power_balance_feasible": max_balance_error <= balance_tolerance,
        "battery_soc_feasible": soc_bounds_ok,
        "power_flow": {
            "enabled": enabled,
            "converged_intervals": len(converged),
            "failed_intervals": [row["step"] for row in voltage_rows],
            "convergence_rate": (
                len(converged) / config.time_steps if enabled and config.time_steps else None
            ),
            "network_constraints_feasible_on_converged_intervals": (
                all(row["constraint_feasible"] for row in valid_constraint_results)
                if valid_constraint_results
                else None
            ),
            "all_intervals_assessed": len(converged) == config.time_steps if enabled else None,
            "constraint_violation_count": sum(
                len(json.loads(row["constraint_violations"])) for row in converged
            ),
            "active_losses_kwh": sum(row["active_losses_kw"] for row in converged) * timestep_hours,
            "reactive_losses_kvarh": sum(row["reactive_losses_kvar"] for row in converged)
            * timestep_hours,
            "minimum_voltage_pu": None,
            "maximum_voltage_pu": None,
            "maximum_line_loading_percent": max(
                (row["maximum_line_loading_percent"] for row in converged if row["maximum_line_loading_percent"] is not None),
                default=None,
            ),
        },
    }


def run_simulation(
    config: SimulationConfig,
    *,
    source_config: str | Path | None = None,
) -> Path:
    """Execute a validated simulation and return its unique result directory."""

    started = perf_counter()
    output_root = Path(config.output_directory)
    run_directory = _new_run_directory(output_root)
    config_data = config.model_dump(mode="json")
    (run_directory / "configuration.json").write_text(
        json.dumps(config_data, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (run_directory / "execution.log").write_text(
        f"run_id={run_directory.name}\nstarted_utc={datetime.now(timezone.utc).isoformat()}\n",
        encoding="utf-8",
    )
    profiles = _synthetic_profiles(config)
    timestep_hours = config.timestep_minutes / 60
    battery_spec = config.battery.component_spec() if config.battery else None
    schedule = None
    experiment: ExperimentRecord | None = None
    if config.ems == "optimization":
        if battery_spec is None:
            raise ValueError("optimization EMS requires a configured battery")
        schedule, experiment = _optimized_schedule(config, profiles, battery_spec, timestep_hours)

    inputs = MicrogridInput(
        load_kw=profiles["load_kw"],
        renewable_generation_kw=tuple(
            pv + wind for pv, wind in zip(profiles["pv_kw"], profiles["wind_kw"])
        ),
        timestep_hours=timestep_hours,
        pv_generation_kw=profiles["pv_kw"],
        wind_generation_kw=profiles["wind_kw"],
        battery=battery_spec,
        initial_soc=config.battery.initial_soc if config.battery else 0.5,
        grid_import_limit_kw=config.grid_import_limit_kw,
        grid_export_limit_kw=config.grid_export_limit_kw,
        scheduled_dispatch=schedule,
    )
    simulation = TimeSeriesMicrogridSimulator().simulate(inputs)
    flow_rows, bus_rows, line_rows, flow_log = _power_flow(config, profiles, simulation)
    time_rows = [
        {
            "step": step,
            "time_hours": step * timestep_hours,
            "load_kw": simulation.load_kw[step],
            "pv_generation_kw": simulation.pv_generation_kw[step],
            "wind_generation_kw": simulation.wind_generation_kw[step],
            "battery_power_kw": simulation.battery_power_kw[step],
            "battery_soc": simulation.battery_soc[step] if simulation.battery_soc else None,
            "grid_import_kw": simulation.grid_import_kw[step],
            "grid_export_kw": simulation.grid_export_kw[step],
            "pv_curtailed_kw": simulation.pv_curtailed_kw[step],
            "wind_curtailed_kw": simulation.wind_curtailed_kw[step],
            "renewable_curtailment_kw": simulation.pv_curtailed_kw[step]
            + simulation.wind_curtailed_kw[step],
            "unserved_load_kw": simulation.unserved_load_kw[step],
            "power_balance_error_kw": simulation.power_balance_error_kw[step],
        }
        for step in range(config.time_steps)
    ]
    _write_csv(
        run_directory / "timeseries.csv",
        time_rows,
        (
            "step", "time_hours", "load_kw", "pv_generation_kw", "wind_generation_kw",
            "battery_power_kw", "battery_soc", "grid_import_kw", "grid_export_kw",
            "pv_curtailed_kw", "wind_curtailed_kw", "renewable_curtailment_kw",
            "unserved_load_kw", "power_balance_error_kw",
        ),
    )
    flow_fields = (
        "step", "time_hours", "converged", "constraint_feasible", "active_losses_kw",
        "reactive_losses_kvar", "maximum_line_loading_percent", "constraint_violations", "failure_reason",
    )
    _write_csv(run_directory / "power_flow.csv", flow_rows, flow_fields)
    _write_csv(
        run_directory / "bus_voltages.csv",
        bus_rows,
        ("step", "time_hours", "bus", "voltage_pu", "voltage_angle_degree"),
    )
    _write_csv(
        run_directory / "line_loadings.csv",
        line_rows,
        (
            "step", "time_hours", "line", "from_bus", "to_bus", "in_service",
            "active_loss_kw", "reactive_loss_kvar", "loading_percent",
        ),
    )
    summary = _summary(config, simulation, flow_rows)
    if bus_rows:
        voltages = [row["voltage_pu"] for row in bus_rows]
        summary["power_flow"]["minimum_voltage_pu"] = min(voltages)
        summary["power_flow"]["maximum_voltage_pu"] = max(voltages)
    (run_directory / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    runtime = perf_counter() - started
    metadata = {
        "schema_version": RESULT_SCHEMA_VERSION,
        "run_id": run_directory.name,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_config": str(source_config) if source_config is not None else None,
        "random_seed": config.random_seed,
        "configuration": config_data,
        "profile_generator": "deterministic_synthetic_v1",
        "simulation_scope": "quasi-static energy balance with independent steady-state AC power-flow snapshots",
        "transient_stability_simulated": False,
        "execution_time_seconds": runtime,
        "ems": {
            "name": config.ems,
            "algorithm": config.optimization_algorithm,
            "feasible": experiment.feasible if experiment else None,
            "constraint_violations": list(experiment.constraint_violations) if experiment else [],
            "parameters": dict(experiment.algorithm_parameters) if experiment else {},
            "objective_values": list(experiment.objective_values) if experiment else [],
            "evaluations": experiment.result.evaluations if experiment else None,
        },
    }
    (run_directory / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    with (run_directory / "execution.log").open("a", encoding="utf-8") as stream:
        stream.write("\n".join(flow_log))
        stream.write(f"\ncompleted runtime_seconds={runtime:.6f}\n")
    return run_directory


def resolve_run(run_id: str, results_root: str | Path = "results") -> Path:
    """Resolve a run identifier, explicit directory, or ``latest``."""

    candidate = Path(run_id)
    if candidate.is_dir():
        return candidate
    root = Path(results_root)
    if run_id == "latest":
        runs = [path for path in root.iterdir() if path.is_dir() and (path / "metadata.json").is_file()] if root.exists() else []
        if not runs:
            raise FileNotFoundError(f"no completed runs found under {root}")
        return max(runs, key=lambda path: path.name)
    selected = root / run_id
    if not selected.is_dir() or not (selected / "metadata.json").is_file():
        raise FileNotFoundError(f"run '{run_id}' was not found under {root}")
    return selected


def load_summary(run_id: str, results_root: str | Path = "results") -> dict[str, Any]:
    run_directory = resolve_run(run_id, results_root)
    return json.loads((run_directory / "summary.json").read_text(encoding="utf-8"))