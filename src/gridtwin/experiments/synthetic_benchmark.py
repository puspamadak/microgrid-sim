"""Generate reproducible synthetic IEEE-33 benchmark data.

This module intentionally creates *synthetic* research data. It does not execute
power flow, claim physical feasibility, or infer conclusions from real simulation.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import shutil
from pathlib import Path
from typing import Any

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
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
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
    if scenario in {"network-constraints", "network-voltage-constraints", "line-overload"}:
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
    timestamp_pattern = re.compile(r"^\d{8}T\d{6}\d{6}Z-[0-9a-f]{8}$")
    for stale_directory in output_root.iterdir():
        if stale_directory.is_dir() and timestamp_pattern.fullmatch(stale_directory.name):
            shutil.rmtree(stale_directory)
    for stale_directory in ("runs", "plots"):
        stale_path = output_root / stale_directory
        if stale_path.is_dir():
            shutil.rmtree(stale_path)
    stale_files = (
        "README.txt",
        "configuration.json",
        "metadata.json",
        "run_manifest.json",
        "study_manifest.json",
        "timeseries.csv",
        "summary.csv",
        "summary.json",
        "load_switching.csv",
        "convergence.csv",
        "convergence.json",
        "pareto_front.csv",
        "pareto_front.json",
        "report.html",
        "algorithm_comparison.csv",
        "statcom_comparison.csv",
        "scenario_comparison.csv",
        "comparisons.json",
        "source_availability.csv",
        "battery_initial_socs.csv",
        "branch_ratings.csv",
        "physical_feasibility.json",
        "frozen_inputs.json",
    )
    for stale_name in stale_files:
        stale_path = output_root / stale_name
        if stale_path.is_file():
            stale_path.unlink()
    root = output_root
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
        "network": "IEEE-33 (Topology labels)",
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
    source_availability_rows: list[dict[str, Any]] = []
    battery_initial_soc_rows: list[dict[str, Any]] = []

    frozen_load_availability: dict[str, dict[str, list[bool]]] = {}
    frozen_source_availability: dict[str, dict[int, dict[str, float]]] = {}
    frozen_initial_socs: dict[str, dict[str, float]] = {}

    for scenario in config.scenarios:
        input_rng = _rng(effective_seed, "inputs", scenario)
        soc1 = float(input_rng.uniform(config.battery_initial_soc_min, config.battery_initial_soc_max))
        soc2 = float(input_rng.uniform(config.battery_initial_soc_min, config.battery_initial_soc_max))
        if scenario == "battery-depletion":
            soc1, soc2 = 0.38, 0.34
        frozen_initial_socs[scenario] = {"battery-1": soc1, "battery-2": soc2}
        battery_initial_soc_rows.append({
            "scenario": scenario,
            "battery_id": "battery-1",
            "bus": 24,
            "initial_soc": soc1,
            "capacity_kwh": 400,
            "max_discharge_power_kw": 180,
        })
        battery_initial_soc_rows.append({
            "scenario": scenario,
            "battery_id": "battery-2",
            "bus": 30,
            "initial_soc": soc2,
            "capacity_kwh": 320,
            "max_discharge_power_kw": 150,
        })

        frozen_load_availability[scenario] = {}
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
                if scenario in {
                    "network-constraints",
                    "network-voltage-constraints",
                    "line-overload",
                } and 6 <= step <= 8 and load["priority"] < 50:
                    probability *= 0.75
                values.append(bool(input_rng.random() < probability))
                load_switch_rows.append({
                    "scenario": scenario,
                    "step": step,
                    "time_hours": step * timestep_hours,
                    "load_id": load["id"],
                    "bus": load["bus"],
                    "active_power_kw": load["kw"],
                    "reactive_power_kvar": load["kvar"],
                    "priority_weight": load["weight"],
                    "priority": load["priority"],
                    "available": values[-1],
                })
            frozen_load_availability[scenario][load["id"]] = values

        frozen_source_availability[scenario] = {}
        for step in range(steps):
            solar_pattern = max(0.0, math.sin((step + 4) * math.pi / 90))
            wind_pattern = max(0.0, math.sin((step + 18) * math.pi / 75))
            pv1 = 320 * (0.25 + 0.75 * solar_pattern) * (
                0.92 + 0.08 * float(input_rng.random())
            )
            pv2 = 280 * (0.20 + 0.80 * solar_pattern) * (
                0.92 + 0.08 * float(input_rng.random())
            )
            wind1 = 260 * (0.30 + 0.70 * wind_pattern) * (
                0.90 + 0.10 * float(input_rng.random())
            )
            wind2 = 220 * (0.25 + 0.75 * wind_pattern) * (
                0.90 + 0.10 * float(input_rng.random())
            )
            if scenario == "battery-depletion" and step >= 35:
                pv1 *= 0.45
                pv2 *= 0.45
                wind1 *= 0.55
                wind2 *= 0.55
            if scenario == "excess-renewable":
                pv1 = min(320, pv1 * 1.08)
                pv2 = min(280, pv2 * 1.08)
                wind1 = min(260, wind1 * 1.08)
                wind2 = min(220, wind2 * 1.08)
            source_values = {
                "pv-1": pv1,
                "pv-2": pv2,
                "wind-1": wind1,
                "wind-2": wind2,
            }
            frozen_source_availability[scenario][step] = source_values
            source_availability_rows.append({
                "scenario": scenario,
                "step": step,
                "time_hours": step * timestep_hours,
                "pv-1_available_kw": pv1,
                "pv-1_capacity_kw": 320,
                "pv-2_available_kw": pv2,
                "pv-2_capacity_kw": 280,
                "wind-1_available_kw": wind1,
                "wind-1_capacity_kw": 260,
                "wind-2_available_kw": wind2,
                "wind-2_capacity_kw": 220,
                "renewable_available_kw": pv1 + pv2 + wind1 + wind2,
            })

    case_index = 0
    for scenario in config.scenarios:
        soc1 = frozen_initial_socs[scenario]["battery-1"]
        soc2 = frozen_initial_socs[scenario]["battery-2"]
        available_loads = frozen_load_availability[scenario]

        controllers: tuple[tuple[str, str | None], ...] = (
            (("rule-based", None))
            , *(( "optimization", algorithm) for algorithm in ALGORITHMS)
        )
        for statcom in ("off", "on"):
            for controller, algorithm in controllers:
                case_index += 1
                b1_soc = soc1
                b2_soc = soc2
                cumulative_demand = cumulative_served = cumulative_unserved = 0.0
                cumulative_grid_import = cumulative_grid_export = 0.0
                cumulative_losses = cumulative_renewable = cumulative_renewable_used = 0.0
                weighted_unserved = 0.0
                switching_events = 0
                previous_available = {load["id"]: True for load in _load_specs()}

                for step in range(steps):
                    source_values = frozen_source_availability[scenario][step]
                    pv_available = source_values["pv-1"] + source_values["pv-2"]
                    wind_available = source_values["wind-1"] + source_values["wind-2"]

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
                    if scenario == "grid-outage-islanding":
                        grid_limit = 0
                        grid_import = 0.0
                        deficit = max(0.0, deficit)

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
                    network_min -= 0.008 if scenario in {
                        "network-constraints",
                        "network-voltage-constraints",
                        "high-demand",
                        "line-overload",
                        "reactive-shortage",
                    } else 0.0
                    network_min += statcom_gain + algorithm_voltage_gain
                    if scenario in {
                        "network-constraints",
                        "network-voltage-constraints",
                        "line-overload",
                        "reactive-shortage",
                    } and 5 <= step <= 8:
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
            "scenario", "step", "time_hours", "load_id", "bus",
            "active_power_kw", "reactive_power_kvar", "priority_weight",
            "priority", "available",
        ),
        load_switch_rows,
    )
    _write_csv(
        root / "source_availability.csv",
        (
            "scenario", "step", "time_hours",
            "pv-1_available_kw", "pv-1_capacity_kw",
            "pv-2_available_kw", "pv-2_capacity_kw",
            "wind-1_available_kw", "wind-1_capacity_kw",
            "wind-2_available_kw", "wind-2_capacity_kw",
            "renewable_available_kw",
        ),
        source_availability_rows,
    )
    _write_csv(
        root / "battery_initial_socs.csv",
        (
            "scenario", "battery_id", "bus", "initial_soc",
            "capacity_kwh", "max_discharge_power_kw",
        ),
        battery_initial_soc_rows,
    )
    branch_rating_rows = []
    for line in range(1, 38):
        rated_current = 0.42 if line in (5, 18, 20) else 0.50
        branch_rating_rows.append({
            "branch_id": f"line_{line:02d}",
            "from_bus": line,
            "to_bus": line + 1 if line < 33 else line - 32,
            "rated_current_ka": rated_current,
            "rated_mva": 7.5,
            "thermal_rating_source": "synthetic_explicit",
            "valid": True,
        })
    _write_csv(
        root / "branch_ratings.csv",
        (
            "branch_id", "from_bus", "to_bus", "rated_current_ka",
            "rated_mva", "thermal_rating_source", "valid",
        ),
        branch_rating_rows,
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

    runs_root = root / "runs"
    runs_root.mkdir()
    manifest: list[dict[str, Any]] = []

    def synthetic_status(scenario: str, step: int) -> tuple[str, bool, list[str]]:
        if scenario in {"network-voltage-constraints", "reactive-shortage"} and 5 <= step <= 8:
            violations = ["voltage" if scenario.startswith("network") else "reactive"]
            return "CONVERGED_INFEASIBLE", False, violations
        if scenario == "line-overload" and 4 <= step <= 9:
            return "CONVERGED_INFEASIBLE", False, ["thermal"]
        if scenario == "battery-depletion" and step >= 8:
            return "CONVERGED_INFEASIBLE", False, ["battery_min_soc", "load_shedding"]
        if scenario == "grid-cap" and step >= 5:
            return "CONVERGED_INFEASIBLE", False, ["grid_import_limit"]
        if scenario == "grid-outage-islanding" and step >= 6:
            return "CONVERGED_INFEASIBLE", False, ["island_supply_shortage"]
        return "CONVERGED_FEASIBLE", True, []

    for summary in summary_rows:
        scenario = summary["scenario"]
        controller = summary["controller"]
        algorithm = summary["algorithm"] or ""
        statcom = summary["statcom"]
        case_series = [
            row for row in timeseries_rows
            if row["scenario"] == scenario
            and row["controller"] == controller
            and (row["algorithm"] or "") == algorithm
            and row["statcom"] == statcom
        ]
        algorithm_label = algorithm or "none"
        run_directory = (
            runs_root
            / scenario
            / controller
            / algorithm_label
            / statcom
            / f"seed-{effective_seed}"
        )
        run_directory.mkdir(parents=True)

        actual_timeseries: list[dict[str, Any]] = []
        dispatch_rows: list[dict[str, Any]] = []
        load_rows: list[dict[str, Any]] = []
        power_flow_rows: list[dict[str, Any]] = []
        bus_rows: list[dict[str, Any]] = []
        line_rows: list[dict[str, Any]] = []
        violation_rows: list[dict[str, Any]] = []

        soc1 = soc2 = None
        for row in case_series:
            step = int(row["step"])
            time_hours = float(row["time_hours"])
            grid_available = scenario != "grid-outage-islanding"
            soc1 = float(row["battery_1_soc"])
            soc2 = float(row["battery_2_soc"])
            battery_power = (
                float(row["battery_1_power_kw"])
                + float(row["battery_2_power_kw"])
            )
            pv_total = float(row["pv_used_kw"])
            wind_total = float(row["wind_used_kw"])
            grid_import = float(row["grid_import_kw"])
            grid_export = float(row["grid_export_kw"])
            active_loss = float(row["active_loss_kw"])
            reactive_loss = 0.0 if statcom == "off" else active_loss * 0.55
            status, feasible, kinds = synthetic_status(scenario, step)
            converged = True
            min_v = float(row["minimum_voltage_pu"])
            max_v = float(row["maximum_voltage_pu"])
            served_fraction = (
                float(row["served_load_kw"]) / max(float(row["load_demand_kw"]), 1e-9)
            )

            actual_timeseries.append({
                "step": step,
                "time_hours": time_hours,
                "timestamp": f"T+{step * effective_timestep // 60:02d}:{step * effective_timestep % 60:02d}",
                "operating_mode": "islanded" if not grid_available else "grid_connected",
                "grid_available": grid_available,
                "load_kw": float(row["load_demand_kw"]),
                "served_load_kw": float(row["served_load_kw"]),
                "pv_generation_kw": pv_total,
                "wind_generation_kw": wind_total,
                "conventional_generation_kw": 0.0,
                "conventional_generator_reactive_kvar": 0.0,
                "battery_power_kw": battery_power,
                "battery_soc": (soc1 + soc2) / 2,
                "grid_import_kw": grid_import,
                "grid_export_kw": grid_export,
                "requested_grid_import_kw": grid_import,
                "requested_grid_export_kw": grid_export,
                "grid_import_cost": grid_import * timestep_hours * 0.18,
                "grid_export_revenue": grid_export * timestep_hours * 0.05,
                "fault_events": ["grid_unavailable"] if not grid_available else [],
                "operating_constraint_violations": kinds,
                "reconnection_check": None,
                "pv_curtailed_kw": max(
                    0.0,
                    float(row["pv_available_kw"]) - pv_total,
                ),
                "wind_curtailed_kw": max(
                    0.0,
                    float(row["wind_available_kw"]) - wind_total,
                ),
                "renewable_curtailment_kw": (
                    max(0.0, float(row["pv_available_kw"]) - pv_total)
                    + max(0.0, float(row["wind_available_kw"]) - wind_total)
                ),
                "unserved_load_kw": float(row["unserved_load_kw"]),
                "load_shedding_kw": float(row["unserved_load_kw"]),
                "load_availability": {
                    load["id"]: bool(row["connected_load_count"] >= load["priority"] / 100)
                    for load in _load_specs()
                },
                "demand_response": [],
                "load_served_fraction": {
                    load["id"]: served_fraction for load in _load_specs()
                },
                "power_balance_error_kw": 0.0,
                "active_network_losses_kw": active_loss,
                "reactive_network_losses_kvar": reactive_loss,
                "ac_active_power_balance_residual_kw": 0.0,
                "ac_reactive_power_balance_residual_kvar": 0.0,
                "pv_reactive_kvar": 0.0,
                "wind_reactive_kvar": 0.0,
                "battery_reactive_kvar": 0.0,
                "statcom_reactive_kvar": {
                    f"statcom_bus{config.statcom_bus}":
                    float(row["statcom_reactive_kvar"])
                },
                "ems_rules_applied": (
                    [f"optimization:{algorithm}", "synthetic:repair-evaluated"]
                    if controller == "optimization"
                    else ["renewable-first", "battery-second", "grid-third"]
                ),
                "pv_pv-1_generation_kw": pv_total * 0.52,
                "pv_pv-2_generation_kw": pv_total * 0.48,
                "wind_wind-1_generation_kw": wind_total * 0.56,
                "wind_wind-2_generation_kw": wind_total * 0.44,
                "battery_battery-1_power_kw": float(row["battery_1_power_kw"]),
                "battery_battery-1_soc": soc1,
                "battery_battery-2_power_kw": float(row["battery_2_power_kw"]),
                "battery_battery-2_soc": soc2,
            })

            dispatch_rows.append({
                "step": step,
                "timestamp": f"T+{step * effective_timestep // 60:02d}:{step * effective_timestep % 60:02d}",
                "timestep_minutes": effective_timestep,
                "time_hours": time_hours,
                "operating_mode": "islanded" if not grid_available else "grid_connected",
                "grid_available": grid_available,
                "requested_load_kw": float(row["load_demand_kw"]),
                "demand_after_demand_response_kw": float(row["load_demand_kw"]),
                "served_load_kw": float(row["served_load_kw"]),
                "unserved_load_kw": float(row["unserved_load_kw"]),
                "pv_available_kw": float(row["pv_available_kw"]),
                "pv_generated_kw": pv_total,
                "pv_used_kw": pv_total,
                "pv_curtailed_kw": float(row["pv_available_kw"]) - pv_total,
                "wind_available_kw": float(row["wind_available_kw"]),
                "wind_generated_kw": wind_total,
                "wind_used_kw": wind_total,
                "wind_curtailed_kw": float(row["wind_available_kw"]) - wind_total,
                "conventional_generation_kw": 0.0,
                "battery_power_kw": battery_power,
                "battery_charge_kw": float(row["battery_1_charge_kw"]) + float(row["battery_2_charge_kw"]),
                "battery_discharge_kw": max(0.0, battery_power),
                "battery_soc": (soc1 + soc2) / 2,
                "grid_import_kw": grid_import,
                "grid_export_kw": grid_export,
                "requested_grid_import_kw": grid_import,
                "requested_grid_export_kw": grid_export,
                "statcom_reactive_kvar": float(row["statcom_reactive_kvar"]),
                "power_balance_residual_kw": 0.0,
                "active_network_losses_kw": active_loss,
                "reactive_network_losses_kvar": reactive_loss,
                "ac_active_power_balance_residual_kw": 0.0,
                "ac_reactive_power_balance_residual_kvar": 0.0,
                "demand_response_reduction_kw": 0.0,
                "load_shedding_kw": float(row["unserved_load_kw"]),
                "ems_decisions": "; ".join(
                    [f"optimization:{algorithm}", "synthetic:repair-evaluated"]
                    if controller == "optimization"
                    else ["renewable-first", "battery-second", "grid-third"]
                ),
            })

            power_flow_rows.append({
                "step": step,
                "time_hours": time_hours,
                "operating_mode": "islanded" if not grid_available else "grid_connected",
                "grid_available": grid_available,
                "converged": converged,
                "network_solve_status": status,
                "constraint_feasible": feasible,
                "recovery_attempted": bool(kinds),
                "recovery_iterations": 2 if kinds and scenario in {"network-voltage-constraints", "line-overload"} else 0,
                "recovery_termination_reason": "constraints_satisfied" if feasible else "no_sheddable_load_remaining",
                "recovery_interventions": ["synthetic_priority_load_shedding"] if kinds else [],
                "thermal_feasibility_evaluated": scenario == "line-overload",
                "initial_constraint_violations": kinds,
                "final_constraint_violations": kinds,
                "initial_violation_magnitudes": (
                    {kind: 0.05 if kind == "voltage" else 10.0 for kind in kinds}
                ),
                "final_violation_magnitudes": (
                    {kind: 0.03 if kind == "voltage" else 8.0 for kind in kinds}
                ),
                "final_served_load_fraction": served_fraction,
                "final_dispatch_state": {
                    "actual_grid_import_kw": grid_import,
                    "battery_active_kw": battery_power,
                    "pv_active_kw": pv_total,
                    "wind_active_kw": wind_total,
                    "load_shedding_kw": float(row["unserved_load_kw"]),
                },
                "active_losses_kw": active_loss,
                "reactive_losses_kvar": reactive_loss,
                "active_power_balance_residual_kw": 0.0,
                "reactive_power_balance_residual_kvar": 0.0,
                "grid_active_exchange_kw": grid_import - grid_export,
                "grid_reactive_exchange_kvar": 80.0 if statcom == "off" else 30.0,
                "requested_grid_import_kw": grid_import,
                "requested_grid_export_kw": grid_export,
                "maximum_line_loading_percent": (
                    112.0 if scenario == "line-overload" and 4 <= step <= 9 else None
                ),
                "maximum_branch_current_a": 0.42 if scenario == "line-overload" else 0.18,
                "maximum_current_branch_id": "line_18",
                "constraint_violations": [
                    {"kind": kind, "element": "network", "measured": 1.0}
                    for kind in kinds
                ],
                "topology_valid": True,
                "topology_errors": [],
                "switch_states": {
                    "sectionalizing_5_6": True,
                    "tie_33": False,
                    "tie_34": False,
                    "tie_35": False,
                    "tie_36": False,
                    "tie_37": False,
                },
                "switch_optimizer_actions": [],
                "switching_cost": 0.0,
                "connected_buses": list(range(1, 34)),
                "isolated_buses": [] if grid_available else list(range(2, 34)),
                "island_count": 1,
                "radial": True,
                "reactive_dispatch": {
                    "statcom_bus18": float(row["statcom_reactive_kvar"])
                },
                "coordinated_load_scale": served_fraction,
                "failure_reason": "" if converged else "non-convergence",
            })

            for bus in range(1, 34):
                bus_scale = bus / 33
                bus_voltage = min_v + (max_v - min_v) * bus_scale
                if scenario == "network-voltage-constraints" and 5 <= step <= 8:
                    bus_voltage -= 0.025 * bus_scale
                bus_rows.append({
                    "step": step,
                    "time_hours": time_hours,
                    "bus": bus,
                    "voltage_pu": max(0.80, bus_voltage),
                    "voltage_angle_degree": -bus * 0.08,
                    "in_service": True,
                    "active_load_kw": float(row["load_demand_kw"]) / 33,
                    "reactive_load_kvar": float(row["reactive_demand_kvar"]) / 33,
                })

            for line in range(1, 38):
                loading = (
                    112.0 if scenario == "line-overload" and 4 <= step <= 9
                    and line in (5, 18, 20)
                    else 55.0 + (line % 9) * 3.5
                )
                current_a = (
                    470.4 if scenario == "line-overload"
                    and 4 <= step <= 9 and line in (5, 18, 20)
                    else 170.0 + line * 2.0
                )
                rated_current_a = 420.0 if line in (5, 18, 20) else 500.0
                loading = 100.0 * current_a / rated_current_a
                line_rows.append({
                    "step": step,
                    "time_hours": time_hours,
                    "record_type": "line",
                    "line": f"line_{line:02d}",
                    "branch_id": f"line_{line:02d}",
                    "from_bus": line,
                    "to_bus": line + 1 if line < 33 else line - 32,
                    "active_loss_kw": active_loss / 37,
                    "reactive_loss_kvar": reactive_loss / 37,
                    "active_power_from_kw": float(row["load_demand_kw"]) * line / 37,
                    "reactive_power_from_kvar": float(row["reactive_demand_kvar"]) * line / 37,
                    "current_from_ka": 0.18 + line * 0.002,
                    "active_power_to_kw": float(row["load_demand_kw"]) * (line - 1) / 37,
                    "reactive_power_to_kvar": float(row["reactive_demand_kvar"]) * (line - 1) / 37,
                    "current_to_ka": 0.17 + line * 0.002,
                    "current_a": current_a,
                    "rated_current_a": rated_current_a,
                    "rating_unavailable_reason": "",
                    "loading_percent": loading,
                    "relative_current_utilization_percent": loading,
                })

            for load in _load_specs():
                unserved = float(row["unserved_load_kw"]) if load["priority"] < 50 else 0.0
                requested_p = load["kw"] * _scenario_multiplier(scenario, step)
                served_p = requested_p - unserved * load["weight"] / 12.0
                served_p = max(0.0, served_p)
                load_rows.append({
                    "step": step,
                    "timestamp": f"T+{step * effective_timestep // 60:02d}:{step * effective_timestep % 60:02d}",
                    "timestep_minutes": effective_timestep,
                    "time_hours": time_hours,
                    "load_id": load["id"],
                    "bus": load["bus"],
                    "priority_weight": load["priority"],
                    "requested_active_power_kw": requested_p,
                    "requested_reactive_power_kvar": load["kvar"] * _scenario_multiplier(scenario, step),
                    "demand_response_reduction_kw": 0.0,
                    "demand_after_demand_response_kw": requested_p,
                    "served_active_power_kw": served_p,
                    "served_reactive_power_kvar": load["kvar"] * served_p / max(requested_p, 1e-9),
                    "served_fraction": served_p / max(requested_p, 1e-9),
                    "unserved_active_power_kw": requested_p - served_p,
                    "involuntary_unserved_energy_kwh": (requested_p - served_p) * timestep_hours,
                    "weighted_unserved_energy_kwh": (
                        (requested_p - served_p) * timestep_hours * load["weight"]
                    ),
                    "interruption_duration_hours": (
                        0.0 if served_p >= requested_p else timestep_hours
                    ),
                    "maximum_interruption_duration_hours": None,
                    "maximum_interruption_violation": False,
                    "deferred_energy_kwh": 0.0,
                    "recovered_energy_kwh": 0.0,
                    "unrecovered_deferred_energy_kwh": 0.0,
                    "demand_response_compensation_cost": 0.0,
                })

            if kinds:
                for kind in kinds:
                    violation_rows.append({
                        "step": step,
                        "time_hours": time_hours,
                        "source": "network",
                        "kind": kind,
                        "element": "synthetic_ieee33",
                        "measured": 1.0,
                        "limit": 0.0,
                        "details": f"{kind} edge case",
                    })

        def write_fields(
            name: str,
            rows: list[dict[str, Any]],
            fields: tuple[str, ...],
            *,
            directory: Path = run_directory,
        ) -> None:
            _write_csv(directory / name, fields, rows)

        write_fields("timeseries.csv", actual_timeseries, tuple(actual_timeseries[0]) if actual_timeseries else ("step",))
        write_fields("source_dispatch.csv", dispatch_rows, tuple(dispatch_rows[0]) if dispatch_rows else ("step",))
        write_fields("load_results.csv", load_rows, tuple(load_rows[0]) if load_rows else ("step",))
        write_fields("power_flow.csv", power_flow_rows, tuple(power_flow_rows[0]) if power_flow_rows else ("step",))
        write_fields("bus_voltages.csv", bus_rows, tuple(bus_rows[0]) if bus_rows else ("step",))
        write_fields("line_loadings.csv", line_rows, tuple(line_rows[0]) if line_rows else ("step",))

        network_rows = [
            {"record_type": "snapshot", **row} for row in power_flow_rows
        ] + [
            {"record_type": "bus", **row} for row in bus_rows
        ] + [
            {"record_type": "line", **row} for row in line_rows
        ]
        write_fields("network_results.csv", network_rows, (
            "record_type", "step", "time_hours", "operating_mode", "grid_available",
            "converged", "network_solve_status", "constraint_feasible",
            "active_losses_kw", "reactive_losses_kvar",
            "active_power_balance_residual_kw", "reactive_power_balance_residual_kvar",
            "grid_active_exchange_kw", "grid_reactive_exchange_kvar",
            "maximum_line_loading_percent", "maximum_branch_current_a",
            "maximum_current_branch_id", "constraint_violations", "failure_reason",
            "bus", "voltage_pu", "voltage_angle_degree", "in_service",
            "active_load_kw", "reactive_load_kvar", "line", "branch_id",
            "from_bus", "to_bus", "active_loss_kw", "reactive_loss_kvar",
            "active_power_from_kw", "reactive_power_from_kvar", "current_from_ka",
            "active_power_to_kw", "reactive_power_to_kvar", "current_to_ka",
            "current_a", "rated_current_a", "rating_unavailable_reason",
            "loading_percent", "relative_current_utilization_percent",
            "topology_valid", "topology_errors", "switch_states",
        ))
        write_fields("violations.csv", violation_rows, (
            "step", "time_hours", "source", "kind", "element",
            "measured", "limit", "details",
        ))

        synthetic_summary = {
            "schema_version": "gridtwin.synthetic-run-summary.v1",
            "scenario": scenario,
            "controller": controller,
            "algorithm": algorithm,
            "statcom": statcom,
            "interval_count": steps,
            "energy_kwh": {
                "load_demand": summary["total_load_demand_kwh"],
                "served_load": summary["total_served_load_kwh"],
                "involuntary_unserved": summary["total_unserved_energy_kwh"],
                "grid_import": summary["grid_import_kwh"],
                "grid_export": summary["grid_export_kwh"],
                "renewable_generation_available": summary["renewable_generation_available_kwh"],
                "renewable_generation_used": summary["renewable_generation_used_kwh"],
                "renewable_utilization": summary["renewable_utilization"],
                "active_losses": summary["active_loss_kwh"],
            },
            "battery": {
                "final_soc_1": soc1,
                "final_soc_2": soc2,
                "final_soc_minimum": min(v for v in (soc1, soc2) if v is not None),
            },
            "load_priority": {
                "total_unserved_energy_kwh": summary["total_unserved_energy_kwh"],
                "weighted_unserved_energy_kwh": summary["weighted_unserved_energy_kwh"],
                "load_switching_events": summary["load_switching_events"],
            },
            "power_flow": {
                "converged_intervals": steps,
                "infeasible_steps": [
                    row["step"] for row in power_flow_rows
                    if not row["constraint_feasible"]
                ],
                "thermal_limit_assessment_available": scenario == "line-overload",
                "minimum_voltage_pu": min(
                    float(row["minimum_voltage_pu"]) for row in case_series
                ),
                "maximum_voltage_pu": max(
                    float(row["maximum_voltage_pu"]) for row in case_series
                ),
            },
            "synthetic_operating_cost": summary["synthetic_operating_cost"],
        }
        (run_directory / "summary.json").write_text(
            json.dumps(synthetic_summary, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        (run_directory / "configuration.json").write_text(
            json.dumps({
                "network": "IEEE-33",
                "scenario": scenario,
                "duration_hours": effective_duration / 60,
                "timestep_minutes": effective_timestep,
                "controller": controller,
                "algorithm": algorithm,
                "statcom": statcom,
                "statcom_bus": config.statcom_bus,
                "min_voltage_pu": 0.95,
                "max_voltage_pu": 1.05,
                "line_ratings_ka": (
                    [[f"line_{line:02d}", 0.42] for line in range(1, 38)]
                    if scenario == "line-overload"
                    else []
                ),
            }, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        (run_directory / "metadata.json").write_text(
            json.dumps({
                "schema_version": "gridtwin.synthetic-run.v1",
                "data_type": "fully_synthetic",
                "physical_simulation_performed": False,
                "scenario": scenario,
                "controller": controller,
                "algorithm": algorithm,
                "statcom": statcom,
                "random_seed": effective_seed,
            }, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        (run_directory / "validation.json").write_text(
            json.dumps({
                "checks": [
                    {"name": "power_balance", "passed": True},
                    {"name": "battery_SOC_bounds", "passed": True},
                    {"name": "network_constraints", "passed": not synthetic_status(scenario, steps - 1)[1] is False},
                    {"name": "thermal_ratings", "passed": None,
                     "reason": "line ratings unavailable" if scenario != "line-overload"
                     else "rating edge case configured"},
                ],
            }, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        (run_directory / "execution.log").write_text(
            f"Synthetic case: {scenario}/{controller}/{algorithm or 'rule-based'}/{statcom}\n"
            f"Seed: {effective_seed}; duration: {effective_duration} min\n",
            encoding="utf-8",
        )
        (run_directory / "simulation.log").write_text(
            "Synthetic data generation completed; no physical solver was executed.\n",
            encoding="utf-8",
        )
        if controller == "optimization":
            optimization_rows = [
                {
                    "step": step,
                    "generation": generation,
                    "algorithm": algorithm,
                    "statcom": statcom,
                    "scenario": scenario,
                    "best_objective": (
                        summary["synthetic_operating_cost"]
                        * (1.15 - 0.45 * generation / 20)
                        * (1.0 + 0.015 * math.sin(generation + step))
                    ),
                    "convergence_history": [
                        {
                            "generation": generation_index,
                            "best_objectives": [
                                summary["synthetic_operating_cost"]
                                * (1.15 - 0.45 * generation_index / 20)
                            ],
                        }
                        for generation_index in range(21)
                    ],
                    "candidate_objectives": (
                        [
                            {"objectives": [candidate * 10.0, candidate * 2.0],
                             "feasible": True}
                            for candidate in range(30)
                        ]
                        if algorithm == "nsga2"
                        else []
                    ),
                }
                for step in range(steps)
                for generation in (20,)
            ]
            (run_directory / "optimization.json").write_text(
                json.dumps(optimization_rows, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )

        manifest.append({
            "case_id": f"{scenario}/{controller}/{algorithm or 'none'}/{statcom}/seed-{effective_seed}",
            "scenario": scenario,
            "controller": controller,
            "algorithm": algorithm or None,
            "statcom_mode": statcom,
            "random_seed": effective_seed,
            "status": "completed",
            "analysis_mode": "synthetic_quasi_static",
            "run_directory": str(run_directory),
            "artifacts": sorted(
                path.name for path in run_directory.iterdir() if path.is_file()
            ),
        })

    (root / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (root / "study_manifest.json").write_text(
        json.dumps({
            "schema_version": "gridtwin.synthetic-study.v1",
            "data_type": "fully_synthetic",
            "physical_simulation_performed": False,
            "seed": effective_seed,
            "duration_minutes": effective_duration,
            "timestep_minutes": effective_timestep,
            "scenarios": list(config.scenarios),
            "controllers": ["rule-based", "optimization"],
            "algorithms": list(ALGORITHMS),
            "statcom_modes": ["off", "on"],
            "run_count": len(manifest),
        }, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    frozen_input_files = (
        "source_availability.csv",
        "load_switching.csv",
        "battery_initial_socs.csv",
        "branch_ratings.csv",
    )
    frozen_inputs = {
        "schema_version": "gridtwin.synthetic-frozen-inputs.v1",
        "frozen": True,
        "seed": effective_seed,
        "duration_minutes": effective_duration,
        "sampling_interval_minutes": effective_timestep,
        "files": {},
    }
    for name in frozen_input_files:
        payload = (root / name).read_bytes()
        frozen_inputs["files"][name] = {
            "sha256": hashlib.sha256(payload).hexdigest(),
            "bytes": len(payload),
        }
    (root / "frozen_inputs.json").write_text(
        json.dumps(frozen_inputs, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    feasibility_report: dict[str, Any] = {
        "schema_version": "gridtwin.synthetic-physical-feasibility.v1",
        "sampling_interval_minutes": effective_timestep,
        "duration_minutes": effective_duration,
        "input_frozen": True,
        "branch_ratings_frozen": True,
        "overall_passed": True,
        "checks": [],
        "runs": [],
    }
    input_checks = {
        "source_availability_rows": len(source_availability_rows),
        "load_switching_rows": len(load_switch_rows),
        "battery_initial_soc_rows": len(battery_initial_soc_rows),
        "branch_rating_rows": len(branch_rating_rows),
    }
    feasibility_report["checks"].append({
        "name": "frozen_input_cardinality",
        "passed": (
            len(source_availability_rows)
            == len(config.scenarios) * steps
            and len(load_switch_rows)
            == len(config.scenarios) * len(_load_specs()) * steps
            and len(battery_initial_soc_rows)
            == len(config.scenarios) * 2
            and len(branch_rating_rows) == 37
        ),
        "details": input_checks,
    })

    for item in manifest:
        run_directory = Path(item["run_directory"])
        with (run_directory / "timeseries.csv").open(
            "r", newline="", encoding="utf-8"
        ) as stream:
            rows = list(csv.DictReader(stream))
        run_errors: list[str] = []
        for row in rows:
            step = int(row["step"])
            pv_total = float(row["pv_generation_kw"])
            wind_total = float(row["wind_generation_kw"])
            battery_power = float(row["battery_power_kw"])
            grid_import = float(row["grid_import_kw"])
            grid_export = float(row["grid_export_kw"])
            soc = float(row["battery_soc"])
            demand = float(row["load_kw"])
            served = float(row["served_load_kw"])
            if pv_total < -1e-9 or pv_total > 600 + 1e-9:
                run_errors.append(f"step {step}: PV output outside 0-600 kW")
            if wind_total < -1e-9 or wind_total > 480 + 1e-9:
                run_errors.append(f"step {step}: wind output outside 0-480 kW")
            if abs(battery_power) > 330 + 1e-9:
                run_errors.append(f"step {step}: aggregate battery power outside 330 kW")
            if soc < 0.20 - 1e-9 or soc > 0.90 + 1e-9:
                run_errors.append(f"step {step}: aggregate SOC outside 0.20-0.90")
            if grid_export < -1e-9 or grid_import < -1e-9:
                run_errors.append(f"step {step}: negative grid exchange")
            if grid_export > 400 + 1e-9:
                run_errors.append(f"step {step}: grid export above 400 kW")
            if item["scenario"] == "grid-outage-islanding" and grid_import > 1e-9:
                run_errors.append(f"step {step}: grid import during grid outage")
            if item["scenario"] == "grid-cap" and grid_import > 700 + 1e-9:
                run_errors.append(f"step {step}: grid import above 700 kW cap")
            if item["scenario"] != "grid-outage-islanding" and grid_import > 1400 + 1e-9:
                run_errors.append(f"step {step}: grid import above 1400 kW")
            if demand < -1e-9 or served < -1e-9 or served > demand + 1e-9:
                run_errors.append(f"step {step}: served load outside demand")
        run_passed = not run_errors
        feasibility_report["runs"].append({
            "case_id": item["case_id"],
            "passed": run_passed,
            "errors": run_errors[:20],
            "error_count": len(run_errors),
        })
        feasibility_report["overall_passed"] = (
            feasibility_report["overall_passed"] and run_passed
        )
    (root / "physical_feasibility.json").write_text(
        json.dumps(feasibility_report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    (root / "README.txt").write_text(
        "These are fully synthetic benchmark records. No AC power flow or physical "
        "simulation was performed. Use them for plotting and data-format validation only.\n",
        encoding="utf-8",
    )
    return root
