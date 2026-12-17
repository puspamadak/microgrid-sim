"""Seeded multi-device scenario preparation and raw research-study execution."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from gridtwin.experiments.research_study import (
    ALL_ALGORITHMS,
    StudyAlgorithm,
    StudyController,
    load_research_study_config,
    run_research_study,
)

DEFAULT_SCENARIOS = (
    "ieee33-normal",
    "ieee33-excess-renewable",
    "ieee33-high-demand",
    "ieee33-grid-outage-islanding",
    "ieee33-battery-depletion",
    "ieee33-network-constraints",
)


class RandomizedStatcomConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    bus: int = Field(gt=0)
    rated_reactive_power_kvar: float = Field(gt=0)
    min_reactive_power_kvar: float
    max_reactive_power_kvar: float = Field(gt=0)
    mode: Literal["volt_var_droop"] = "volt_var_droop"

    @model_validator(mode="after")
    def validate_limits(self) -> RandomizedStatcomConfig:
        if self.min_reactive_power_kvar >= self.max_reactive_power_kvar:
            raise ValueError("STATCOM minimum reactive power must be below its maximum")
        if self.rated_reactive_power_kvar < max(
            abs(self.min_reactive_power_kvar), abs(self.max_reactive_power_kvar)
        ):
            raise ValueError("STATCOM rating must cover its configured reactive limits")
        return self


class RandomizedStudyConfig(BaseModel):
    """Reproducible randomized input-generation and simulation settings."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    source_study: str = "research-study.yaml"
    scenarios: tuple[str, ...] = DEFAULT_SCENARIOS
    controllers: tuple[StudyController, ...] = ("rule-based", "optimization")
    algorithms: tuple[StudyAlgorithm, ...] = ALL_ALGORITHMS
    seed: int = Field(default=20261217, ge=0)
    duration_minutes: int = Field(default=30, gt=0)
    timestep_minutes: int = Field(default=5, gt=0)
    renewable_availability_probability: float = Field(default=0.7, ge=0, le=1)
    load_availability_probability: float = Field(default=0.9, ge=0, le=1)
    battery_initial_soc_min: float = Field(default=0.4, ge=0, le=1)
    battery_initial_soc_max: float = Field(default=0.85, ge=0, le=1)
    load_split_counts: tuple[int, ...] = (2, 3, 3)
    pv_buses: tuple[int, int] = (5, 12)
    wind_buses: tuple[int, int] = (25, 32)
    battery_buses: tuple[int, int] = (24, 30)
    zero_output_source_capacity_kw: float = Field(default=1.0, gt=0)
    statcom: RandomizedStatcomConfig = RandomizedStatcomConfig(
        bus=18,
        rated_reactive_power_kvar=200,
        min_reactive_power_kvar=-150,
        max_reactive_power_kvar=200,
    )
    include_frequency: bool = True
    output_directory: str = "results/randomized-study"

    @model_validator(mode="after")
    def validate_settings(self) -> RandomizedStudyConfig:
        if not self.scenarios or len(set(self.scenarios)) != len(self.scenarios):
            raise ValueError("randomized-study scenarios must be nonempty and unique")
        if not self.controllers or len(set(self.controllers)) != len(self.controllers):
            raise ValueError("randomized-study controllers must be nonempty and unique")
        if not self.algorithms or len(set(self.algorithms)) != len(self.algorithms):
            raise ValueError("randomized-study algorithms must be nonempty and unique")
        if sum(self.load_split_counts) != 8 or any(value <= 0 for value in self.load_split_counts):
            raise ValueError("load_split_counts must be positive values that sum to eight")
        if not (self.battery_initial_soc_min < self.battery_initial_soc_max):
            raise ValueError("battery SOC randomization minimum must be below its maximum")
        if self.duration_minutes % self.timestep_minutes:
            raise ValueError("duration_minutes must be divisible by timestep_minutes")
        if len(set(self.pv_buses)) != 2 or len(set(self.wind_buses)) != 2:
            raise ValueError("PV and wind sources must be assigned to distinct buses")
        if len(set(self.battery_buses)) != 2:
            raise ValueError("batteries must be assigned to distinct buses")
        return self


def load_randomized_study_config(path: str | Path) -> RandomizedStudyConfig:
    """Load and validate a randomized-study YAML configuration."""
    with Path(path).open("r", encoding="utf-8") as stream:
        payload = yaml.safe_load(stream)
    if not isinstance(payload, dict):
        raise TypeError("randomized-study configuration root must be a YAML mapping")
    return RandomizedStudyConfig.model_validate(payload)


def _read_yaml_mapping(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        payload = yaml.safe_load(stream)
    if not isinstance(payload, dict):
        raise TypeError(f"scenario configuration {path} must be a YAML mapping")
    return payload


def _write_yaml(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(payload, sort_keys=False, allow_unicode=False),
        encoding="utf-8",
    )


def _scenario_rng(seed: int, scenario_id: str) -> np.random.Generator:
    scenario_hash = int.from_bytes(
        hashlib.sha256(scenario_id.encode("utf-8")).digest()[:4],
        byteorder="big",
    )
    return np.random.default_rng(np.random.SeedSequence([seed, scenario_hash]))


def _source_definition(
    payload: dict[str, Any],
    plural_key: str,
    singular_key: str,
) -> tuple[dict[str, Any] | None, bool]:
    plural = payload.pop(plural_key, None)
    singular = payload.pop(singular_key, None)
    if plural is not None and singular is not None:
        raise ValueError(f"scenario cannot define both {plural_key} and {singular_key}")
    if plural is not None:
        if not isinstance(plural, list) or len(plural) != 1:
            raise ValueError(f"randomized study expects exactly one existing {plural_key} source")
        return dict(plural[0]), True
    if singular is not None:
        if not isinstance(singular, dict):
            raise TypeError(f"scenario {singular_key} must be a mapping")
        return dict(singular), True
    return None, False


def _split_profile(value: Any, pieces: int) -> Any:
    if isinstance(value, list):
        return [float(item) / pieces for item in value]
    if isinstance(value, tuple):
        return [float(item) / pieces for item in value]
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value) / pieces
    return value


def _make_renewables(
    payload: dict[str, Any],
    *,
    source_key: Literal["pv", "wind"],
    buses: tuple[int, int],
    scenario_id: str,
    steps: int,
    rng: np.random.Generator,
    availability_probability: float,
    zero_output_capacity_kw: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    plural_key = "pvs" if source_key == "pv" else "winds"
    source, existed = _source_definition(payload, plural_key, source_key)
    zero_output = not existed
    if source is None:
        source = {
            "capacity_kw": zero_output_capacity_kw,
            "profile_model": "constant",
            "generation_profile_kw": [0.0] * steps,
        }
    original_bus = source.get("bus")
    selected_buses = list(buses)
    if original_bus is not None:
        selected_buses[0] = int(original_bus)
        if selected_buses[1] == selected_buses[0]:
            selected_buses[1] = next(bus for bus in buses if bus != selected_buses[0])
    capacity = float(source.get("capacity_kw", 0.0))
    if capacity <= 0:
        raise ValueError(f"{scenario_id} {source_key} capacity must be positive")

    devices: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    source_id = str(source.get("id", source_key))
    for index, bus in enumerate(selected_buses, start=1):
        device = dict(source)
        device["id"] = f"{source_id}-{index}"
        device["bus"] = bus
        device["capacity_kw"] = capacity / 2
        if "generation_profile_kw" in device:
            device["generation_profile_kw"] = _split_profile(device["generation_profile_kw"], 2)
        if zero_output:
            device["generation_profile_kw"] = [0.0] * steps
        availability = (rng.random(steps) < availability_probability).tolist()
        device["availability_profile"] = availability
        devices.append(device)
        records.append(
            {
                "id": device["id"],
                "bus": bus,
                "availability": availability,
                "generation_is_zero": zero_output,
            }
        )
    payload[plural_key] = devices
    return devices, records


def _make_batteries(
    payload: dict[str, Any],
    *,
    buses: tuple[int, int],
    rng: np.random.Generator,
    soc_min: float,
    soc_max: float,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    source, _ = _source_definition(payload, "batteries", "battery")
    if source is None:
        raise ValueError("randomized study requires an existing battery")
    source_id = str(source.get("id", "battery"))
    selected_buses = list(buses)
    original_bus = source.get("bus")
    if original_bus is not None:
        selected_buses[0] = int(original_bus)
        if selected_buses[1] == selected_buses[0]:
            selected_buses[1] = next(bus for bus in buses if bus != selected_buses[0])
    additive_fields = (
        "capacity_kwh",
        "max_charge_power_kw",
        "max_discharge_power_kw",
        "apparent_power_kva",
        "max_active_power_kw",
        "rated_active_power_kw",
    )
    devices: list[dict[str, Any]] = []
    soc_values: dict[str, float] = {}
    for index, bus in enumerate(selected_buses, start=1):
        device = dict(source)
        device_id = f"{source_id}-{index}"
        device["id"] = device_id
        device["bus"] = bus
        for field in additive_fields:
            if field in device:
                device[field] = _split_profile(device[field], 2)
        min_soc = float(device.get("min_soc", 0))
        max_soc = float(device.get("max_soc", 1))
        low = max(soc_min, min_soc)
        high = min(soc_max, max_soc)
        if low >= high:
            raise ValueError(f"battery SOC randomization range is invalid for {device_id}")
        initial_soc = float(rng.uniform(low, high))
        device["initial_soc"] = initial_soc
        devices.append(device)
        soc_values[device_id] = initial_soc
    payload["batteries"] = devices
    return devices, soc_values


def _make_loads(
    payload: dict[str, Any],
    *,
    split_counts: tuple[int, ...],
    steps: int,
    rng: np.random.Generator,
    availability_probability: float,
) -> tuple[list[dict[str, Any]], dict[str, list[bool]]]:
    loads = payload.get("loads")
    if not isinstance(loads, list) or len(loads) != len(split_counts):
        raise ValueError(f"scenario must define {len(split_counts)} original load categories")

    split_fields = (
        "active_power_kw",
        "reactive_power_kvar",
        "active_power_profile_kw",
        "reactive_power_profile_kvar",
    )
    expanded: list[dict[str, Any]] = []
    schedules: dict[str, list[bool]] = {}
    for source, pieces in zip(loads, split_counts, strict=True):
        for index in range(1, pieces + 1):
            load = dict(source)
            load_id = f"{source['id']}-{index}"
            load["id"] = load_id
            for field in split_fields:
                if field in load:
                    load[field] = _split_profile(load[field], pieces)
            availability = (rng.random(steps) < availability_probability).tolist()
            load["availability_profile"] = availability
            expanded.append(load)
            schedules[load_id] = availability
    payload["loads"] = expanded
    return expanded, schedules


def _set_statcom(payload: dict[str, Any], statcom: RandomizedStatcomConfig) -> None:
    if payload.get("statcoms"):
        return
    payload["statcoms"] = [
        {
            "id": f"statcom_bus{statcom.bus}",
            "bus": statcom.bus,
            "rated_reactive_power_kvar": statcom.rated_reactive_power_kvar,
            "min_reactive_power_kvar": statcom.min_reactive_power_kvar,
            "max_reactive_power_kvar": statcom.max_reactive_power_kvar,
            "mode": statcom.mode,
        }
    ]


def generate_randomized_scenarios(
    source_manifest_path: str | Path,
    output_directory: str | Path,
    *,
    scenario_ids: tuple[str, ...],
    seed: int,
    duration_minutes: int,
    timestep_minutes: int,
    settings: RandomizedStudyConfig,
) -> dict[str, Any]:
    """Generate validated multi-device scenario files and explicit randomization records."""
    source_manifest_path = Path(source_manifest_path).resolve()
    source_study = load_research_study_config(source_manifest_path)
    source_scenarios = {scenario.id: scenario for scenario in source_study.scenarios}
    unknown = set(scenario_ids) - set(source_scenarios)
    if unknown:
        raise ValueError("unknown scenario id(s): " + ", ".join(sorted(unknown)))
    if duration_minutes % timestep_minutes:
        raise ValueError("duration_minutes must be divisible by timestep_minutes")
    steps = duration_minutes // timestep_minutes
    destination = Path(output_directory)
    destination.mkdir(parents=True, exist_ok=True)
    scenario_records: dict[str, Any] = {}

    for scenario_id in scenario_ids:
        scenario = source_scenarios[scenario_id]
        source_path = (source_manifest_path.parent / scenario.config).resolve()
        payload = _read_yaml_mapping(source_path)
        rng = _scenario_rng(seed, scenario_id)
        _, pv_records = _make_renewables(
            payload,
            source_key="pv",
            buses=settings.pv_buses,
            scenario_id=scenario_id,
            steps=steps,
            rng=rng,
            availability_probability=settings.renewable_availability_probability,
            zero_output_capacity_kw=settings.zero_output_source_capacity_kw,
        )
        _, wind_records = _make_renewables(
            payload,
            source_key="wind",
            buses=settings.wind_buses,
            scenario_id=scenario_id,
            steps=steps,
            rng=rng,
            availability_probability=settings.renewable_availability_probability,
            zero_output_capacity_kw=settings.zero_output_source_capacity_kw,
        )
        _, battery_socs = _make_batteries(
            payload,
            buses=settings.battery_buses,
            rng=rng,
            soc_min=settings.battery_initial_soc_min,
            soc_max=settings.battery_initial_soc_max,
        )
        _, load_schedules = _make_loads(
            payload,
            split_counts=settings.load_split_counts,
            steps=steps,
            rng=rng,
            availability_probability=settings.load_availability_probability,
        )
        _set_statcom(payload, settings.statcom)
        grid = payload.setdefault("grid", {})
        if not isinstance(grid, dict):
            raise TypeError(f"{scenario_id} grid configuration must be a mapping")
        grid.setdefault("available_at_start", True)
        payload["duration_hours"] = duration_minutes / 60
        payload["timestep_minutes"] = timestep_minutes
        payload["random_seed"] = seed

        scenario_path = destination / "scenarios" / f"{scenario_id}.yaml"
        _write_yaml(scenario_path, payload)

        # Validate the exact input the simulation runner will consume.
        from gridtwin.core.config import load_config

        load_config(scenario_path)
        scenario_records[scenario_id] = {
            "config": f"scenarios/{scenario_id}.yaml",
            "pvs": pv_records,
            "winds": wind_records,
            "battery_initial_soc": battery_socs,
            "load_availability": load_schedules,
        }

    randomization = {
        "seed": seed,
        "duration_minutes": duration_minutes,
        "timestep_minutes": timestep_minutes,
        "renewable_availability_probability": (settings.renewable_availability_probability),
        "load_availability_probability": settings.load_availability_probability,
        "scenarios": scenario_records,
    }
    (destination / "randomization.json").write_text(
        json.dumps(randomization, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    with (destination / "load_switching.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=("scenario_id", "step", "time_hours", "load_id", "available"),
        )
        writer.writeheader()
        for scenario_id, record in scenario_records.items():
            for load_id, values in record["load_availability"].items():
                for step, available in enumerate(values):
                    writer.writerow(
                        {
                            "scenario_id": scenario_id,
                            "step": step,
                            "time_hours": step * timestep_minutes / 60,
                            "load_id": load_id,
                            "available": str(available).lower(),
                        }
                    )
    return randomization


def run_randomized_study(
    config_path: str | Path,
    *,
    scenarios: tuple[str, ...] | None = None,
    controllers: tuple[StudyController, ...] | None = None,
    algorithms: tuple[StudyAlgorithm, ...] | None = None,
    seed: int | None = None,
    duration_minutes: int | None = None,
    timestep_minutes: int | None = None,
    output_directory: str | Path | None = None,
    include_frequency: bool | None = None,
    progress_callback: Callable[[int, int, str, str], None] | None = None,
) -> Path:
    """Generate one matched seeded case set and execute it through the raw-study runner."""
    random_config_path = Path(config_path).resolve()
    settings = load_randomized_study_config(random_config_path)
    source_manifest_path = Path(settings.source_study)
    if not source_manifest_path.is_absolute():
        source_manifest_path = random_config_path.parent / source_manifest_path
    source_manifest_path = source_manifest_path.resolve()
    source_study = load_research_study_config(source_manifest_path)

    selected_scenarios = scenarios or settings.scenarios
    selected_controllers = controllers or settings.controllers
    selected_algorithms = algorithms or settings.algorithms
    effective_seed = settings.seed if seed is None else seed
    effective_duration = settings.duration_minutes if duration_minutes is None else duration_minutes
    effective_timestep = settings.timestep_minutes if timestep_minutes is None else timestep_minutes
    include_frequency = (
        settings.include_frequency if include_frequency is None else include_frequency
    )
    if effective_duration % effective_timestep:
        raise ValueError("duration must be divisible by timestep")
    output_root = Path(output_directory or settings.output_directory).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    input_directory = output_root / f".inputs-{uuid.uuid4().hex}"
    randomization = generate_randomized_scenarios(
        source_manifest_path,
        input_directory,
        scenario_ids=tuple(selected_scenarios),
        seed=effective_seed,
        duration_minutes=effective_duration,
        timestep_minutes=effective_timestep,
        settings=settings,
    )

    frequency_config = None
    if include_frequency and source_study.frequency_scenario_config:
        frequency_config = str(
            (source_manifest_path.parent / source_study.frequency_scenario_config).resolve()
        )
    generated_manifest = {
        "scenarios": [
            {
                "id": scenario_id,
                "config": f"scenarios/{scenario_id}.yaml",
                "statcom_modes": ["off", "on"],
            }
            for scenario_id in selected_scenarios
        ],
        "controllers": list(selected_controllers),
        "algorithms": list(selected_algorithms),
        "runs": 1,
        "seed_start": effective_seed,
        "frequency_scenario_config": frequency_config,
        "output_directory": str(output_root),
    }
    manifest_path = input_directory / "study.yaml"
    _write_yaml(manifest_path, generated_manifest)
    study_directory = run_research_study(
        manifest_path,
        scenarios=tuple(selected_scenarios),
        controllers=tuple(selected_controllers),
        algorithms=tuple(selected_algorithms),
        runs=1,
        seed_start=effective_seed,
        duration_hours=effective_duration / 60,
        timestep_minutes=effective_timestep,
        statcom_mode="both",
        output_directory=output_root,
        include_frequency=include_frequency,
        progress_callback=progress_callback,
    )
    persisted_inputs = study_directory / "study_inputs"
    shutil.copytree(input_directory, persisted_inputs)
    run_manifest_path = study_directory / "run_manifest.json"
    run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
    for item in run_manifest:
        source_config = Path(item.get("scenario_config", ""))
        try:
            relative_config = source_config.relative_to(input_directory)
        except ValueError:
            continue
        item["scenario_config"] = str((persisted_inputs / relative_config).resolve())
    run_manifest_path.write_text(
        json.dumps(run_manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    shutil.rmtree(input_directory)
    root_randomization = {
        **randomization,
        "scenarios": {
            scenario_id: {
                **record,
                "config": f"study_inputs/{record['config']}",
            }
            for scenario_id, record in randomization["scenarios"].items()
        },
        "study_directory": str(study_directory),
    }
    (study_directory / "randomization.json").write_text(
        json.dumps(root_randomization, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return study_directory
