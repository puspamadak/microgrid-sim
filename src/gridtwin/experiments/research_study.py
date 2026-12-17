"""Raw, manifest-driven study execution without cross-run analysis."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from gridtwin import __version__
from gridtwin.core.config import SimulationConfig, load_config
from gridtwin.core.provenance import git_commit_sha
from gridtwin.experiments.dynamic import run_dynamic_simulation
from gridtwin.experiments.simulation import run_simulation
from gridtwin.simulation.dynamic_config import DynamicSimulationConfig, load_dynamic_config

StudyController = Literal["rule-based", "optimization"]
StudyAlgorithm = Literal["pso", "ga", "gwo", "fa", "smo-fa", "nsga2"]
StudyStatcomMode = Literal["configured", "off", "on"]
StatcomModeOverride = Literal["configured", "off", "on", "both"]

ALL_ALGORITHMS: tuple[StudyAlgorithm, ...] = (
    "pso",
    "ga",
    "gwo",
    "fa",
    "smo-fa",
    "nsga2",
)


class StudyScenario(BaseModel):
    """A quasi-static scenario and its STATCOM case selection."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    config: str = Field(min_length=1)
    statcom_modes: tuple[StudyStatcomMode, ...] = ("configured",)

    @model_validator(mode="after")
    def validate_modes(self) -> StudyScenario:
        if not self.statcom_modes:
            raise ValueError(f"scenario {self.id} must select at least one STATCOM mode")
        if len(set(self.statcom_modes)) != len(self.statcom_modes):
            raise ValueError(f"scenario {self.id} STATCOM modes must be unique")
        return self


class ResearchStudyConfig(BaseModel):
    """Validated study matrix. It defines cases, not comparisons or inference."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    scenarios: tuple[StudyScenario, ...] = ()
    controllers: tuple[StudyController, ...] = ("rule-based", "optimization")
    algorithms: tuple[StudyAlgorithm, ...] = ALL_ALGORITHMS
    runs: int = Field(default=3, gt=0)
    seed_start: int = Field(default=1729, ge=0)
    frequency_scenario_config: str | None = None
    output_directory: str = "results/research_study"

    @model_validator(mode="after")
    def validate_study(self) -> ResearchStudyConfig:
        scenario_ids = tuple(item.id for item in self.scenarios)
        if len(scenario_ids) != len(set(scenario_ids)):
            raise ValueError("research-study scenario ids must be unique")
        if not self.controllers or len(set(self.controllers)) != len(self.controllers):
            raise ValueError("research-study controllers must be nonempty and unique")
        if not self.algorithms or len(set(self.algorithms)) != len(self.algorithms):
            raise ValueError("research-study algorithms must be nonempty and unique")
        if not self.output_directory.strip():
            raise ValueError("research-study output_directory must not be empty")
        if not self.scenarios and self.frequency_scenario_config is None:
            raise ValueError("research study must configure at least one scenario")
        return self


def load_research_study_config(path: str | Path) -> ResearchStudyConfig:
    """Read and validate a research-study YAML manifest."""
    with Path(path).open("r", encoding="utf-8") as stream:
        payload = yaml.safe_load(stream)
    if not isinstance(payload, dict):
        raise TypeError("research-study configuration root must be a YAML mapping")
    return ResearchStudyConfig.model_validate(payload)


def parse_frequency_seconds(value: str) -> float:
    """Parse a positive dynamic-frequency duration/interval such as ``50ms`` or ``10s``."""
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(ms|s|m|h)\s*", value, re.IGNORECASE)
    if match is None:
        raise ValueError("frequency time must use ms, s, m, or h units (for example 50ms or 10s)")
    magnitude = float(match.group(1))
    seconds_per_unit = {
        "ms": 0.001,
        "s": 1.0,
        "m": 60.0,
        "h": 3600.0,
    }[match.group(2).lower()]
    seconds = magnitude * seconds_per_unit
    if seconds <= 0 or not seconds < float("inf"):
        raise ValueError("frequency time must be finite and positive")
    return seconds


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _new_study_directory(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for _ in range(10):
        study_id = (
            datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
            + "-"
            + uuid4().hex[:8]
        )
        directory = root / study_id
        try:
            directory.mkdir()
        except FileExistsError:
            continue
        return directory
    raise FileExistsError(f"could not allocate a study directory under {root}")


def _selected_modes(
    configured_modes: tuple[StudyStatcomMode, ...],
    override: StatcomModeOverride | None,
) -> tuple[StudyStatcomMode, ...]:
    if override is None:
        return configured_modes
    if override == "both":
        return ("off", "on")
    return (override,)


def _validate_time_grid(config: SimulationConfig, *, scenario_id: str) -> None:
    for label, profile in (
        *((f"load {load.id}", load.active_power_profile_kw) for load in config.loads),
        *((f"load {load.id} availability", load.availability_profile) for load in config.loads),
        *(
            (f"PV {device_id}", device.generation_profile_kw)
            for device_id, device in zip(config.pv_device_ids, config.pv_devices)
        ),
        *(
            (f"wind {device_id}", device.generation_profile_kw)
            for device_id, device in zip(config.wind_device_ids, config.wind_devices)
        ),
    ):
        if profile and len(profile) not in (1, config.time_steps):
            raise ValueError(
                f"scenario {scenario_id} {label} profile has {len(profile)} values; "
                f"duration/timestep requires 1 or {config.time_steps}"
            )


def _run_artifact_paths(run_directory: Path) -> list[str]:
    return sorted(
        str(path.relative_to(run_directory))
        for path in run_directory.rglob("*")
        if path.is_file()
    )


def _new_child_directory(root: Path, previous: set[Path]) -> Path | None:
    if not root.is_dir():
        return None
    candidates = [
        path for path in root.iterdir()
        if path.is_dir() and path not in previous
    ]
    return max(candidates, key=lambda path: path.name) if candidates else None


def run_research_study(
    config_path: str | Path,
    *,
    scenarios: tuple[str, ...] | None = None,
    controllers: tuple[StudyController, ...] | None = None,
    algorithms: tuple[StudyAlgorithm, ...] | None = None,
    runs: int | None = None,
    seed_start: int | None = None,
    duration_hours: float | None = None,
    timestep_minutes: int | None = None,
    frequency_duration_seconds: float | None = None,
    frequency_timestep_seconds: float | None = None,
    statcom_mode: StatcomModeOverride | None = None,
    output_directory: str | Path | None = None,
    include_frequency: bool = True,
    progress_callback: Callable[[int, int, str, str], None] | None = None,
) -> Path:
    """Run selected cases and save only per-run outputs plus a case manifest."""
    manifest_path = Path(config_path).resolve()
    study = load_research_study_config(manifest_path)
    selected_ids = (
        {item.id for item in study.scenarios}
        if scenarios is None
        else set(scenarios)
    )
    known_ids = {item.id for item in study.scenarios}
    if selected_ids - known_ids:
        raise ValueError(
            "unknown research-study scenario id(s): "
            + ", ".join(sorted(selected_ids - known_ids))
        )
    selected_controllers = tuple(controllers or study.controllers)
    selected_algorithms = tuple(algorithms or study.algorithms)
    if len(set(selected_controllers)) != len(selected_controllers):
        raise ValueError("selected controllers must be unique")
    if not selected_controllers or set(selected_controllers) - set(study.controllers):
        raise ValueError("selected controller is not enabled by the study manifest")
    if len(set(selected_algorithms)) != len(selected_algorithms):
        raise ValueError("selected algorithms must be unique")
    if not selected_algorithms or set(selected_algorithms) - set(study.algorithms):
        raise ValueError("selected algorithm is not enabled by the study manifest")
    run_count = study.runs if runs is None else runs
    first_seed = study.seed_start if seed_start is None else seed_start
    if run_count <= 0 or first_seed < 0:
        raise ValueError("runs must be positive and seed_start must be nonnegative")
    seeds = tuple(range(first_seed, first_seed + run_count))
    if any(seed > 2**32 - 1 for seed in seeds):
        raise ValueError("random seed exceeds NumPy's supported range")

    frequency_path = (
        (manifest_path.parent / study.frequency_scenario_config).resolve()
        if include_frequency and study.frequency_scenario_config
        else None
    )
    if (frequency_duration_seconds is not None or frequency_timestep_seconds is not None) and (
        frequency_path is None
    ):
        raise ValueError("frequency duration/interval overrides require a configured frequency scenario")
    if frequency_path is not None and not frequency_path.is_file():
        raise FileNotFoundError(f"frequency scenario config not found: {frequency_path}")
    if not selected_ids and frequency_path is None:
        raise ValueError("select at least one quasi-static scenario or enable frequency analysis")

    frequency_values: dict[str, Any] | None = None
    if frequency_path is not None:
        frequency_values = load_dynamic_config(frequency_path).model_dump(mode="python")
        if frequency_duration_seconds is not None:
            frequency_values["duration_seconds"] = frequency_duration_seconds
        if frequency_timestep_seconds is not None:
            frequency_values["timestep_seconds"] = frequency_timestep_seconds
        frequency_values = DynamicSimulationConfig.model_validate(
            frequency_values
        ).model_dump(mode="python")
        frequency_steps = (
            frequency_values["duration_seconds"] / frequency_values["timestep_seconds"]
        )
        if abs(frequency_steps - round(frequency_steps)) > 1e-9:
            raise ValueError(
                "frequency duration must be an integer number of frequency intervals"
            )

    scenario_paths = {
        item.id: (manifest_path.parent / item.config).resolve()
        for item in study.scenarios
        if item.id in selected_ids
    }
    scenario_configs: dict[str, SimulationConfig] = {
        scenario_id: load_config(path)
        for scenario_id, path in scenario_paths.items()
    }
    for scenario_id, config in scenario_configs.items():
        values = config.model_dump(mode="python")
        if duration_hours is not None:
            values["duration_hours"] = duration_hours
        if timestep_minutes is not None:
            values["timestep_minutes"] = timestep_minutes
        adjusted = SimulationConfig.model_validate(values)
        _validate_time_grid(adjusted, scenario_id=scenario_id)
        scenario_configs[scenario_id] = adjusted

    selected_modes_by_id = {
        item.id: _selected_modes(item.statcom_modes, statcom_mode)
        for item in study.scenarios
        if item.id in selected_ids
    }
    for scenario_id, modes in selected_modes_by_id.items():
        config = scenario_configs[scenario_id]
        if "on" in modes and (config.environment != "ieee33" or not config.statcoms):
            raise ValueError(
                f"scenario {scenario_id} cannot run STATCOM-on: configure an IEEE-33 STATCOM"
            )

    total_cases = sum(
        (1 if controller == "rule-based" else len(selected_algorithms))
        * len(selected_modes_by_id[scenario_id])
        * len(seeds)
        for scenario_id in selected_ids
        for controller in selected_controllers
    )
    if frequency_path is not None:
        total_cases += len(seeds)

    output_root = Path(output_directory or study.output_directory)
    study_directory = _new_study_directory(output_root)
    manifest: list[dict[str, Any]] = []
    completed_cases = 0
    execution_log = study_directory / "execution.log"
    execution_log.write_text(
        f"study_id={study_directory.name}\n"
        f"started_utc={datetime.now(UTC).isoformat()}\n",
        encoding="utf-8",
    )
    _write_json(
        study_directory / "configuration.json",
        {
            "manifest_path": str(manifest_path),
            "manifest": study.model_dump(mode="json"),
            "selected_scenarios": sorted(selected_ids),
            "selected_controllers": list(selected_controllers),
            "selected_algorithms": list(selected_algorithms),
            "seeds": list(seeds),
            "duration_hours_override": duration_hours,
            "timestep_minutes_override": timestep_minutes,
            "frequency_duration_seconds_override": frequency_duration_seconds,
            "frequency_timestep_seconds_override": frequency_timestep_seconds,
            "statcom_mode_override": statcom_mode,
            "frequency_config": str(frequency_path) if frequency_path else None,
        },
    )
    _write_json(
        study_directory / "metadata.json",
        {
            "schema_version": "gridtwin.raw-research-study.v1",
            "study_id": study_directory.name,
            "created_utc": datetime.now(UTC).isoformat(),
            "git_commit_sha": git_commit_sha(),
            "gridtwin_version": __version__,
            "analysis_mode": "raw_simulation_data_collection",
            "cross_run_comparisons_performed": False,
            "statistical_inference_performed": False,
            "visualizations_generated": False,
        },
    )
    _write_json(study_directory / "run_manifest.json", manifest)

    def persist_attempt(attempt: dict[str, Any]) -> None:
        manifest.append(attempt)
        _write_json(study_directory / "run_manifest.json", manifest)
        with execution_log.open("a", encoding="utf-8") as stream:
            stream.write(
                f"status={attempt['status']} case={attempt['case_id']} "
                f"run_directory={attempt.get('run_directory', '')} "
                f"error={attempt.get('error', '')}\n"
            )

    def start_case(case_id: str) -> None:
        if progress_callback is not None:
            progress_callback(
                completed_cases + 1, total_cases, case_id, "running"
            )

    for scenario_id in sorted(selected_ids):
        scenario_path = scenario_paths[scenario_id]
        scenario = scenario_configs[scenario_id]
        for controller in selected_controllers:
            algorithm_options: tuple[StudyAlgorithm | None, ...] = (
                (None,) if controller == "rule-based" else selected_algorithms
            )
            for algorithm in algorithm_options:
                for mode in selected_modes_by_id[scenario_id]:
                    for seed in seeds:
                        algorithm_id = algorithm or "none"
                        case_id = (
                            f"{scenario_id}/{controller}/{algorithm_id}/{mode}/seed-{seed}"
                        )
                        case_root = (
                            study_directory / "runs" / scenario_id / controller
                            / algorithm_id / mode / f"seed-{seed}"
                        )
                        values = scenario.model_dump(mode="python")
                        values.update(
                            {
                                "random_seed": seed,
                                "output_directory": str(case_root),
                                "statcoms": (
                                    () if mode == "off" else scenario.statcoms
                                ),
                            }
                        )
                        if controller == "rule-based":
                            values.update(
                                {
                                    "ems": "rule-based",
                                    "optimization_algorithm": None,
                                    "optimization_objective_mode": "economic",
                                }
                            )
                        else:
                            values.update(
                                {
                                    "ems": "optimization",
                                    "optimization_algorithm": algorithm,
                                    "optimization_objective_mode": (
                                        "multi_objective"
                                        if algorithm == "nsga2"
                                        else "economic"
                                    ),
                                }
                            )
                        attempt: dict[str, Any] = {
                            "case_id": case_id,
                            "analysis_mode": "quasi_static_ems",
                            "scenario": scenario_id,
                            "scenario_config": str(scenario_path),
                            "controller": controller,
                            "algorithm": algorithm,
                            "statcom_mode": mode,
                            "random_seed": seed,
                        }
                        start_case(case_id)
                        if controller == "optimization" and not scenario.battery_devices:
                            attempt.update(
                                {
                                    "status": "skipped",
                                    "skip_reason": (
                                        "optimization EMS requires a configured battery; "
                                        "no simulation was run"
                                    ),
                                }
                            )
                            persist_attempt(attempt)
                            completed_cases += 1
                            if progress_callback is not None:
                                progress_callback(
                                    completed_cases, total_cases, case_id, "skipped"
                                )
                            continue
                        previous_runs = (
                            set(case_root.iterdir()) if case_root.is_dir() else set()
                        )
                        try:
                            run_config = SimulationConfig.model_validate(values)
                            run_directory = run_simulation(
                                run_config,
                                source_config=scenario_path,
                                generate_plots=False,
                            )
                            attempt.update(
                                {
                                    "status": "completed",
                                    "run_directory": str(run_directory),
                                    "artifacts": _run_artifact_paths(run_directory),
                                }
                            )
                        except (
                            OSError, RuntimeError, ValueError, TypeError, KeyError
                        ) as error:
                            failed_run = _new_child_directory(case_root, previous_runs)
                            attempt.update(
                                {
                                    "status": "failed",
                                    "error_type": type(error).__name__,
                                    "error": str(error),
                                    "run_directory": (
                                        str(failed_run) if failed_run is not None else None
                                    ),
                                    "artifacts": (
                                        _run_artifact_paths(failed_run)
                                        if failed_run is not None
                                        else []
                                    ),
                                }
                            )
                        persist_attempt(attempt)
                        completed_cases += 1
                        if progress_callback is not None:
                            progress_callback(
                                completed_cases,
                                total_cases,
                                case_id,
                                attempt["status"],
                            )

    if frequency_path is not None:
        assert frequency_values is not None
        frequency_values["output_directory"] = str(study_directory / "frequency")
        for seed in seeds:
            frequency_values["random_seed"] = seed
            attempt = {
                "case_id": f"frequency/{frequency_path.stem}/seed-{seed}",
                "analysis_mode": "dynamic_frequency_reduced_order",
                "scenario": frequency_path.stem,
                "scenario_config": str(frequency_path),
                "random_seed": seed,
            }
            start_case(attempt["case_id"])
            frequency_root = study_directory / "frequency"
            previous_runs = (
                set(frequency_root.iterdir()) if frequency_root.is_dir() else set()
            )
            try:
                frequency_config = DynamicSimulationConfig.model_validate(frequency_values)
                run_directory = run_dynamic_simulation(
                    frequency_config,
                    source_config=frequency_path,
                    generate_plots=False,
                )
                attempt.update(
                    {
                        "status": "completed",
                        "run_directory": str(run_directory),
                        "artifacts": _run_artifact_paths(run_directory),
                    }
                )
            except (
                OSError, RuntimeError, ValueError, TypeError, KeyError
            ) as error:
                failed_run = _new_child_directory(frequency_root, previous_runs)
                attempt.update(
                    {
                        "status": "failed",
                        "error_type": type(error).__name__,
                        "error": str(error),
                        "run_directory": (
                            str(failed_run) if failed_run is not None else None
                        ),
                        "artifacts": (
                            _run_artifact_paths(failed_run)
                            if failed_run is not None
                            else []
                        ),
                    }
                )
            persist_attempt(attempt)
            completed_cases += 1
            if progress_callback is not None:
                progress_callback(
                    completed_cases, total_cases, attempt["case_id"], attempt["status"]
                )

    with execution_log.open("a", encoding="utf-8") as stream:
        stream.write(f"completed_utc={datetime.now(UTC).isoformat()}\n")
    return study_directory
