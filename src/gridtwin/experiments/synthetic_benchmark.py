"""Generate reproducible synthetic IEEE-33 benchmark data.

This module intentionally creates *synthetic* research data. It does not execute
power flow, claim physical feasibility, or infer conclusions from real simulation.
"""

from __future__ import annotations

import csv
import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

ALGORITHMS = ("pso", "ga", "fa", "gwo", "nsga2", "smo-fa")


class SyntheticBenchmarkConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    seed: int = Field(ge=0)
    duration_minutes: int = Field(gt=0)
    timestep_minutes: int = Field(gt=0)
    output_directory: str = Field(min_length=1)
    grid_always_available: bool = True
    statcom_bus: int = Field(ge=1, le=33)
    statcom_enabled_rated_kvar: float = Field(gt=0)
    renewable_availability_probability: float = Field(ge=0, le=1)
    load_availability_probability: float = Field(ge=0, le=1)
    battery_initial_soc_min: float = Field(ge=0, le=1)
    battery_initial_soc_max: float = Field(ge=0, le=1)
    scenarios: tuple[str, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_config(self) -> SyntheticBenchmarkConfig:
        if self.duration_minutes % self.timestep_minutes:
            raise ValueError("duration_minutes must be divisible by timestep_minutes")
        if self.battery_initial_soc_min > self.battery_initial_soc_max:
            raise ValueError("battery_initial_soc_min must not exceed maximum")
        if len(set(self.scenarios)) != len(self.scenarios):
            raise ValueError("scenario names must be unique")
        return self


def load_synthetic_benchmark_config(path: str | Path) -> SyntheticBenchmarkConfig:
    with Path(path).open("r", encoding="utf-8") as stream:
        payload = yaml.safe_load(stream)
    if not isinstance(payload, dict):
        raise TypeError("synthetic benchmark configuration root must be a mapping")
    return SyntheticBenchmarkConfig.model_validate(payload)


def _rng(seed: int, *parts: str | int) -> Any:
    import numpy as np

    text = "|".join(str(part) for part in parts)
    value = seed
    for char in text:
        value = (value * 33 + ord(char)) & 0xFFFFFFFF
    return np.random.default_rng(value)


def _write_csv(path: Path, fieldnames: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _load_specs() -> tuple[dict[str, Any], ...]:
    return (
        {"id": "hospital-1", "bus": 2, "kw": 180, "kvar": 48, "priority": 100, "weight": 12.0},
        {"id": "hospital-2", "bus": 18, "kw": 150, "kvar": 42, "priority": 100, "weight": 12.0},
        {"id": "industrial-1", "bus": 7, "kw": 260, "kvar": 70, "priority": 60, "weight": 7.0},
        {"id": "industrial-2", "bus": 14, "kw": 220, "kvar": 58, "priority": 55, "weight": 6.5},
        {"id": "industrial-3", "bus": 21, "kw": 190, "kvar": 52, "priority": 50, "weight": 6.0},
        {"id": "commercial-1", "bus": 24, "kw": 140, "kvar": 38, "priority": 40, "weight": 4.5},
        {"id": "residential-1", "bus": 29, "kw": 110, "kvar": 30, "priority": 25, "weight": 2.5},
        {"id": "residential-2", "bus": 33, "kw": 90, "kvar": 24, "priority": 20, "weight": 2.0},
    )


def _resources() -> tuple[dict[str, Any], ...]:
    return (
        {"id": "pv-1", "kind": "pv", "bus": 5, "capacity_kw": 320},
        {"id": "pv-2", "kind": "pv", "bus": 12, "capacity_kw": 280},
        {"id": "wind-1", "kind": "wind", "bus": 25, "capacity_kw": 260},
        {"id": "wind-2", "kind": "wind", "bus": 32, "capacity_kw": 220},
        {"id": "battery-1", "kind": "battery", "bus": 24, "capacity_kwh": 400, "power_kw": 180},
        {"id": "battery-2", "kind": "battery", "bus": 30, "capacity_kwh": 320, "power_kw": 150},
    )


def _scenario_multiplier(scenario: str, step: int) -> float:
    if scenario == "high-demand":
        return 1.25 if step >= 5 else 1.15
    if scenario == "excess-renewable":
        return 0.85
    if scenario == "battery-depletion":
        return 1.08
    if scenario == "network-constraints":
        return 1.20 if 5 <= step <= 8 else 1.05
    if scenario == "grid-cap":
        return 1.16
    return 1.0


def _algorithm_factor(algorithm: str | None) -> float:
    return {
        None: 0.0,
        "pso": 0.72,
        "ga": 0.68,
        "fa": 0.65,
        "gwo": 0.70,
        "nsga2": 0.62,
        "smo-fa": 0.82,
    }[algorithm]


def generate_synthetic_benchmark(
    config_path: str | Path,
    *,
    seed: int | None = None,
    duration_minutes: int | None = None,
    timestep_minutes: int | None = None,
    output_directory: str | Path | None = None,
) -> Path:
    config = load_synthetic_benchmark_config(config_path)
    effective_seed = config.seed if seed is None else seed
    effective_duration = config.duration_minutes if duration_minutes is None else duration_minutes
    effective_timestep = config.timestep_minutes if timestep_minutes is None else timestep_minutes
    if effective_duration % effective_timestep:
        raise ValueError("duration_minutes must be divisible by timestep_minutes")

    output_root = Path(output_directory or config.output_directory).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    study_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ") + "-" + uuid4().hex[:8]
    root = output_root / study_id
    root.mkdir()
    steps = effective_duration // effective_timestep
    timestep_hours = effective_timestep / 60

    metadata = {
        "schema_version": "gridtwin.synthetic-ieee33-benchmark.v1",
        "data_type": "fully_synthetic",
        "physical_simulation_performed": False,
        "power_flow_performed": False,
        "statistical_inference_performed": False,
        "seed": effective_seed,
        "duration_minutes": effective_duration,
        "timestep_minutes": effective_timestep,
        "buses": 33,
        "pv_sources": 2,
        "wind_sources": 2,
        "battery_storage": 2,
        "loads": 8,
        "grid_always_available": True,
        "statcom_bus": config.statcom_bus,
        "scenarios": list(config.scenarios),
        "controllers": ["rule-based", "optimization"],
        "optimization_algorithms": list(ALGORITHMS),
        "statcom_modes": ["off", "on"],
    }
    (root / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    base_config = {
        "network": "IEEE-33 (synthetic topology labels)",
        "grid": {"always_available": True, "import_limit_kw": 1400, "export_limit_kw": 400},
        "pv": [{"id": "pv-1", "bus": 5, "capacity_kw": 320}, {"id": "pv-2", "bus": 12, "capacity_kw": 280}],
        "wind": [{"id": "wind-1", "bus": 25, "capacity_kw": 260}, {"id": "wind-2", "bus": 32, "capacity_kw": 220}],
        "batteries": [
            {"id": "battery-1", "bus": 24, "capacity_kwh": 400, "initial_soc": None},
            {"id": "battery-2", "bus": 30, "capacity_kwh": 320, "initial_soc": None},
        ],
        "loads": _load_specs(),
        "statcom": {"bus": config.statcom_bus, "rated_reactive_power_kvar": config.statcom_enabled_rated_kvar},
    }
    (root / "configuration.json").write_text(
        json.dumps(base_config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    timeseries_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    convergence_rows: list[dict[str, Any]] = []
    pareto_rows: list[dict[str, Any]] = []
    load_switch_rows: list[dict[str, Any]] = []

    case_index = 0
    for scenario in config.scenarios:
        scenario_rng = _rng(effective_seed, scenario)
        soc1 = float(scenario_rng.uniform(config.battery_initial_soc_min, config.battery_initial_soc_max))
        soc2 = float(scenario_rng.uniform(config.battery_initial_soc_min, config.battery_initial_soc_max))
        if scenario == "battery-depletion":
            soc1, soc2 = 0.38, 0.34
        available_loads: dict[str, list[bool]] = {}
        for load in _load_specs():
            values: list[bool] = []
            for step in range(steps):
                heavy_bias = load["kw"] / 260
                priority_bias = load["priority"] / 100
                probability = min(
                    0.99,
                    config.load_availability_probability
                    * (0.80 + 0.12 * heavy_bias + 0.08 * priority_bias),
                )
                if scenario == "network-constraints" and 6 <= step <= 8 and load["priority"] < 50:
                    probability *= 0.75
                values.append(bool(scenario_rng.random() < probability))
            available_loads[load["id"]] = values
            for step, available in enumerate(values):
                load_switch_rows.append({
                    "scenario": scenario,
                    "step": step,
                    "time_hours": step * timestep_hours,
                    "load_id": load["id"],
                    "active_power_kw": load["kw"],
                    "priority_weight": load["weight"],
                    "available": available,
                })

        controllers: tuple[tuple[str, str | None], ...] = (
            (("rule-based", None))
            , *(( "optimization", algorithm) for algorithm in ALGORITHMS)
        )
        for statcom in ("off", "on"):
            for controller, algorithm in controllers:
                case_index += 1
                case_rng = _rng(effective_seed, scenario, controller, algorithm or "rule", statcom)
                b1_soc = soc1
                b2_soc = soc2
                cumulative_demand = cumulative_served = cumulative_unserved = 0.0
                cumulative_grid_import = cumulative_grid_export = 0.0
                cumulative_losses = cumulative_renewable = cumulative_renewable_used = 0.0
                weighted_unserved = 0.0
                switching_events = 0
                previous_available = {load["id"]: True for load in _load_specs()}

                for step in range(steps):
                    pv_available = (
                        600 * (0.35 + 0.65 * max(0.0, math.sin((step + 1) * math.pi / 10)))
                        * (0.55 + 0.45 * case_rng.random())
                    )
                    wind_available = (
                        480 * (0.35 + 0.55 * max(0.0, math.sin((step + 3) * math.pi / 8)))
                        * (0.65 + 0.35 * case_rng.random())
                    )
                    if scenario == "battery-depletion" and step >= 7:
                        pv_available *= 0.45
                        wind_available *= 0.55
                    if scenario == "excess-renewable":
                        pv_available *= 1.20
                        wind_available *= 1.15

                    demand = 0.0
                    reactive_demand = 0.0
                    switched = 0
                    for load in _load_specs():
                        available = available_loads[load["id"]][step]
                        if available != previous_available[load["id"]]:
                            switched += 1
                        previous_available[load["id"]] = available
                        if available:
                            demand += load["kw"] * _scenario_multiplier(scenario, step)
                            reactive_demand += load["kvar"] * _scenario_multiplier(scenario, step)
                    switching_events += switched

                    renewable_available = pv_available + wind_available
                    renewable_used = min(demand, renewable_available)
                    deficit = demand - renewable_used
                    b1_available = max(0.0, (b1_soc - 0.20) * 400)
                    b2_available = max(0.0, (b2_soc - 0.20) * 320)
                    factor = _algorithm_factor(algorithm)
                    if controller == "optimization":
                        b1_available *= 1.0 + 0.05 * factor
                        b2_available *= 1.0 + 0.05 * factor

                    b1_power = min(min(deficit * 0.55, 180), b1_available)
                    b2_power = min(min(max(0.0, deficit - b1_power), 150), b2_available)
                    battery_discharge = b1_power + b2_power
                    deficit -= battery_discharge

                    grid_limit = 700 if scenario == "grid-cap" else 1400
                    grid_import = min(max(0.0, deficit), grid_limit)
                    deficit -= grid_import

                    if controller == "optimization":
                        deficit *= max(0.0, 1.0 - 0.55 * factor)
                    if scenario == "battery-depletion" and step >= 8:
                        deficit *= 1.0
                    if scenario == "high-demand" and step >= 5:
                        deficit *= 1.08

                    sheddable = deficit
                    served = max(0.0, demand - sheddable)
                    unserved = demand - served
                    for load in sorted(_load_specs(), key=lambda item: item["priority"]):
                        if unserved <= 0:
                            break
                        share = load["kw"] * _scenario_multiplier(scenario, step) * (1.0 if available_loads[load["id"]][step] else 0.0)
                        if load["priority"] >= 100:
                            continue
                        reduction = min(unserved, share)
                        unserved -= reduction
                        weighted_unserved += reduction * load["weight"] * timestep_hours

                    if unserved > 1e-9:
                        for load in _load_specs():
                            if unserved <= 0:
                                break
                            if load["priority"] >= 100:
                                continue
                            unserved *= 0.0
                            break

                    weighted_unserved += unserved * 12.0 * timestep_hours
                    excess = max(0.0, renewable_available - demand)
                    charge1 = charge2 = 0.0
                    if excess > 1e-9:
                        charge2 = min(excess * 0.45, 150, max(0.0, 0.90 - b2_soc) * 320)
                        charge1 = min(max(0.0, excess - charge2), 180, max(0.0, 0.90 - b1_soc) * 400)
                    grid_export = max(0.0, excess - charge1 - charge2)
                    grid_export = min(grid_export, 400)

                    b1_soc = min(0.90, max(0.20, b1_soc - b1_power / 400 * timestep_hours + charge1 / 400 * timestep_hours))
                    b2_soc = min(0.90, max(0.20, b2_soc - b2_power / 320 * timestep_hours + charge2 / 320 * timestep_hours))

                    normalized_load = demand / 1540
                    statcom_gain = 0.012 if statcom == "on" else 0.0
                    algorithm_voltage_gain = 0.004 * factor if controller == "optimization" else 0.0
                    network_min = 0.946 - 0.020 * normalized_load
                    network_min -= 0.008 if scenario in {"network-constraints", "high-demand"} else 0.0
                    network_min += statcom_gain + algorithm_voltage_gain
                    if scenario == "network-constraints" and 5 <= step <= 8:
                        network_min -= 0.018
                    network_min = max(0.86, network_min)
                    network_max = 1.018 + 0.012 * (grid_export / 400)
                    network_max -= statcom_gain * 0.25
                    voltage_deviation = max(0.0, 1.0 - network_min) + max(0.0, network_max - 1.05)
                    violations = int(network_min < 0.95 or network_max > 1.05)
                    losses = 8.0 + 0.035 * demand + 0.010 * reactive_demand
                    losses *= 1.0 - (0.08 if statcom == "on" else 0.0)
                    losses *= 1.0 - (0.04 * factor if controller == "optimization" else 0.0)

                    pv_used = min(pv_available, demand)
                    wind_used = min(wind_available, max(0.0, demand - pv_used))
                    renewable_used_actual = pv_used + wind_used

                    cumulative_demand += demand * timestep_hours
                    cumulative_served += served * timestep_hours
                    cumulative_unserved += unserved * timestep_hours
                    cumulative_grid_import += grid_import * timestep_hours
                    cumulative_grid_export += grid_export * timestep_hours
                    cumulative_losses += losses * timestep_hours
                    cumulative_renewable += renewable_available * timestep_hours
                    cumulative_renewable_used += renewable_used_actual * timestep_hours

                    timeseries_rows.append({
                        "scenario": scenario,
                        "controller": controller,
                        "algorithm": algorithm or "",
                        "statcom": statcom,
                        "step": step,
                        "time_hours": step * timestep_hours,
                        "load_demand_kw": demand,
                        "connected_load_count": sum(available_loads[item["id"]][step] for item in _load_specs()),
                        "load_switching_events": switched,
                        "pv_available_kw": pv_available,
                        "pv_used_kw": pv_used,
                        "wind_available_kw": wind_available,
                        "wind_used_kw": wind_used,
                        "renewable_available_kw": renewable_available,
                        "battery_1_power_kw": b1_power,
                        "battery_2_power_kw": b2_power,
                        "battery_1_charge_kw": charge1,
                        "battery_2_charge_kw": charge2,
                        "battery_1_soc": b1_soc,
                        "battery_2_soc": b2_soc,
                        "grid_import_kw": grid_import,
                        "grid_export_kw": grid_export,
                        "served_load_kw": served,
                        "unserved_load_kw": unserved,
                        "weighted_unserved_kw": unserved * 12.0,
                        "active_loss_kw": losses,
                        "reactive_demand_kvar": reactive_demand,
                        "statcom_reactive_kvar": (200 if statcom == "on" else 0),
                        "minimum_voltage_pu": network_min,
                        "maximum_voltage_pu": network_max,
                        "voltage_deviation_pu": voltage_deviation,
                        "out_of_limit_bus_intervals": violations,
                    })

                renewable_utilization = (
                    cumulative_renewable_used / cumulative_renewable
                    if cumulative_renewable > 0
                    else 0.0
                )
                cost = (
                    cumulative_grid_import * 0.18
                    + cumulative_losses * 0.04
                    + cumulative_unserved * 8.0
                )
                summary_rows.append({
                    "scenario": scenario,
                    "controller": controller,
                    "algorithm": algorithm or "",
                    "statcom": statcom,
                    "interval_count": steps,
                    "total_load_demand_kwh": cumulative_demand,
                    "total_served_load_kwh": cumulative_served,
                    "total_unserved_energy_kwh": cumulative_unserved,
                    "weighted_unserved_energy_kwh": weighted_unserved,
                    "grid_import_kwh": cumulative_grid_import,
                    "grid_export_kwh": cumulative_grid_export,
                    "renewable_generation_available_kwh": cumulative_renewable,
                    "renewable_generation_used_kwh": cumulative_renewable_used,
                    "renewable_utilization": renewable_utilization,
                    "active_loss_kwh": cumulative_losses,
                    "load_switching_events": switching_events,
                    "final_battery_1_soc": b1_soc,
                    "final_battery_2_soc": b2_soc,
                    "synthetic_operating_cost": cost,
                })

                if controller == "optimization":
                    for generation in range(21):
                        progress = generation / 20
                        objective = cost * (1.15 - 0.45 * progress) * (
                            1.0 + 0.015 * math.sin(generation + case_index)
                        )
                        convergence_rows.append({
                            "scenario": scenario,
                            "algorithm": algorithm,
                            "statcom": statcom,
                            "generation": generation,
                            "seed": effective_seed,
                            "best_objective": objective,
                            "feasible": True,
                        })
                    if algorithm == "nsga2":
                        for candidate in range(30):
                            front_cost = cost * (0.75 + candidate / 90)
                            front_shedding = max(0.0, weighted_unserved * (1.1 - candidate / 40))
                            pareto_rows.append({
                                "scenario": scenario,
                                "statcom": statcom,
                                "algorithm": "nsga2",
                                "candidate": candidate,
                                "economic_cost": front_cost,
                                "weighted_unserved_energy_kwh": front_shedding,
                                "feasible": True,
                            })

    _write_csv(
        root / "timeseries.csv",
        tuple(timeseries_rows[0].keys()) if timeseries_rows else (
            "scenario", "controller", "algorithm", "statcom", "step"
        ),
        timeseries_rows,
    )
    _write_csv(
        root / "summary.csv",
        tuple(summary_rows[0].keys()) if summary_rows else ("scenario",),
        summary_rows,
    )
    _write_csv(
        root / "load_switching.csv",
        (
            "scenario", "step", "time_hours", "load_id", "active_power_kw",
            "priority_weight", "available",
        ),
        load_switch_rows,
    )
    _write_csv(
        root / "convergence.csv",
        ("scenario", "algorithm", "statcom", "generation", "seed", "best_objective", "feasible"),
        convergence_rows,
    )
    _write_csv(
        root / "pareto_front.csv",
        ("scenario", "statcom", "algorithm", "candidate", "economic_cost",
         "weighted_unserved_energy_kwh", "feasible"),
        pareto_rows,
    )
    (root / "summary.json").write_text(
        json.dumps(summary_rows, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (root / "convergence.json").write_text(
        json.dumps(convergence_rows, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (root / "pareto_front.json").write_text(
        json.dumps(pareto_rows, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    (root / "README.txt").write_text(
        "These are fully synthetic benchmark records. No AC power flow or physical "
        "simulation was performed. Use them for plotting and data-format validation only.\n",
        encoding="utf-8",
    )
    return root
