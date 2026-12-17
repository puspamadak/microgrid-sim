"""Manifest-driven execution and aggregation for the research experiment suite."""

from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from statistics import mean, median, stdev
from typing import Any, Literal
from uuid import uuid4

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from gridtwin import __version__
from gridtwin.core.config import SimulationConfig, load_config
from gridtwin.core.provenance import git_commit_sha
from gridtwin.evaluation.validation import summarize_validation_runs
from gridtwin.experiments.benchmark import _run_metrics
from gridtwin.experiments.simulation import run_simulation

SuiteController = Literal["rule-based", "optimization"]
SuiteAlgorithm = Literal["pso", "ga", "gwo", "fa", "smo-fa", "nsga2"]
REQUIRED_SCENARIOS = frozenset(
    {
        "ieee33-normal",
        "ieee33-excess-renewable",
        "ieee33-high-demand",
        "ieee33-grid-outage-islanding",
        "ieee33-battery-depletion",
        "ieee33-network-constraints",
    }
)


class SuiteScenario(BaseModel):
    """One named quasi-static scenario in a suite manifest."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    config: str = Field(min_length=1)


class ExperimentSuiteConfig(BaseModel):
    """Validated suite manifest for matched scenario/controller runs."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    scenarios: tuple[SuiteScenario, ...]
    controllers: tuple[SuiteController, ...] = ("rule-based", "optimization")
    optimization_algorithm: SuiteAlgorithm = "pso"
    runs: int = Field(default=1, gt=0)
    seed_start: int = Field(default=1729, ge=0)
    output_directory: str = "results/experiment_suite"
    value_of_lost_load_per_kwh: float | None = Field(default=None, ge=0)
    frequency_scenario_config: str | None = None

    @model_validator(mode="after")
    def validate_manifest(self) -> "ExperimentSuiteConfig":
        ids = tuple(item.id for item in self.scenarios)
        if len(ids) != len(set(ids)):
            raise ValueError("suite scenario ids must be unique")
        missing = REQUIRED_SCENARIOS - set(ids)
        unexpected = set(ids) - REQUIRED_SCENARIOS
        if missing:
            raise ValueError(
                "suite manifest is missing required scenarios: "
                + ", ".join(sorted(missing))
            )
        if unexpected:
            raise ValueError(
                "suite manifest contains unexpected scenarios: "
                + ", ".join(sorted(unexpected))
            )
        if len(self.controllers) != len(set(self.controllers)):
            raise ValueError("suite controllers must be unique")
        if set(self.controllers) != {"rule-based", "optimization"}:
            raise ValueError(
                "suite manifest must include both rule-based and optimization controllers"
            )
        if not self.output_directory.strip():
            raise ValueError("suite output_directory must not be empty")
        return self


def load_experiment_suite_config(path: str | Path) -> ExperimentSuiteConfig:
    """Load and validate a full-suite YAML manifest."""
    with Path(path).open("r", encoding="utf-8") as stream:
        payload = yaml.safe_load(stream)
    if not isinstance(payload, dict):
        raise ValueError("experiment-suite configuration root must be a YAML mapping")
    return ExperimentSuiteConfig.model_validate(payload)


def _new_suite_directory(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for _ in range(10):
        run_id = (
            datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            + "-"
            + uuid4().hex[:8]
        )
        directory = root / run_id
        try:
            directory.mkdir()
        except FileExistsError:
            continue
        return directory
    raise FileExistsError(f"could not allocate a suite directory under {root}")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _fingerprint(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _scenario_fingerprint(config: SimulationConfig) -> str:
    values = config.model_dump(mode="json")
    for key in (
        "ems",
        "optimization_algorithm",
        "optimization_objective_mode",
        "random_seed",
        "output_directory",
    ):
        values.pop(key, None)
    return _fingerprint(values)


def _suite_fingerprint(
    suite_config: ExperimentSuiteConfig,
    scenario_configs: dict[str, SimulationConfig],
    seed_values: tuple[int, ...],
    frequency_config: dict[str, Any] | None,
) -> str:
    return _fingerprint(
        {
            "manifest": suite_config.model_dump(mode="json"),
            "scenarios": {
                name: config.model_dump(mode="json")
                for name, config in sorted(scenario_configs.items())
            },
            "seeds": seed_values,
            "frequency_config": frequency_config,
        }
    )


def _read_state(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"attempts": [], "frequency_attempts": []}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return payload


def _latest_attempts(attempts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    for attempt in attempts:
        latest[attempt["run_key"]] = attempt
    return list(latest.values())


def _completed_artifact(attempt: dict[str, Any]) -> bool:
    if attempt.get("status") not in {
        "completed", "infeasible", "assessment_incomplete"
    }:
        return False
    run_directory = Path(attempt.get("run_directory", ""))
    try:
        summary = json.loads((run_directory / "summary.json").read_text(encoding="utf-8"))
        metadata = json.loads((run_directory / "metadata.json").read_text(encoding="utf-8"))
        config = SimulationConfig.model_validate(metadata["configuration"])
    except (OSError, ValueError, KeyError):
        return False
    expected_ems = (
        "rule-based" if attempt.get("controller") == "rule-based" else "optimization"
    )
    return bool(
        summary.get("schema_version")
        and metadata.get("random_seed") == attempt.get("random_seed")
        and config.ems == expected_ems
        and _scenario_fingerprint(config)
        == attempt.get("shared_scenario_fingerprint")
    )


def _run_is_feasible(summary: dict[str, Any]) -> bool:
    power_flow = summary.get("power_flow", {})
    return bool(
        summary.get("power_balance_feasible")
        and summary.get("battery_soc_feasible")
        and summary.get("operating_constraint_violation_count", 0) == 0
        and (
            not power_flow.get("enabled")
            or (
                power_flow.get("convergence_rate") == 1.0
                and power_flow.get(
                    "network_constraints_feasible_on_converged_intervals"
                )
                is True
            )
        )
    )


def _metrics_for_attempt(
    run_directory: Path,
    scenario_id: str,
    controller: str,
    seed: int,
    fingerprint: str,
    value_of_lost_load_per_kwh: float | None,
) -> dict[str, Any]:
    summary = json.loads((run_directory / "summary.json").read_text(encoding="utf-8"))
    metadata = json.loads((run_directory / "metadata.json").read_text(encoding="utf-8"))
    run_config = SimulationConfig.model_validate(metadata["configuration"])
    metrics = _run_metrics(run_directory, run_config, value_of_lost_load_per_kwh)
    metrics.update(
        {
            "scenario": scenario_id,
            "controller": controller,
            "seed": seed,
            "run_id": run_directory.name,
            "run_directory": str(run_directory),
            "shared_scenario_fingerprint": fingerprint,
            "status": (
                "infeasible"
                if not _run_is_feasible(summary)
                else "assessment_incomplete"
                if run_config.environment == "ieee33"
                and not metadata.get("thermal_limit_assessment_available", False)
                else "completed"
            ),
        }
    )
    return metrics


def _aggregate(records: list[dict[str, Any]], attempted_count: int) -> dict[str, Any]:
    successful = [
        item for item in records
        if item["status"] in {"completed", "infeasible", "assessment_incomplete"}
    ]
    numeric_keys = sorted(
        {
            key
            for item in successful
            for key, value in item.items()
            if isinstance(value, (int, float))
            and not isinstance(value, bool)
            and key not in {"seed", "timestep_hours", "optimization_dispatch_steps"}
        }
    )
    return {
        "attempted_run_count": attempted_count,
        "completed_run_count": sum(item["status"] == "completed" for item in successful),
        "infeasible_run_count": sum(item["status"] == "infeasible" for item in successful),
        "assessment_incomplete_run_count": sum(
            item["status"] == "assessment_incomplete" for item in successful
        ),
        "failed_run_count": attempted_count - len(successful),
        "feasibility_rate": (
            sum(item["status"] == "completed" for item in successful) / attempted_count
            if attempted_count
            else None
        ),
        "metrics": {
            name: {
                "count": len(values := [
                    float(item[name])
                    for item in successful
                    if item.get(name) is not None
                ]),
                "best": min(values),
                "mean": mean(values),
                "median": median(values),
                "worst": max(values),
                "standard_deviation": stdev(values) if len(values) > 1 else None,
            }
            for name in numeric_keys
            if (values := [
                float(item[name])
                for item in successful
                if item.get(name) is not None
            ])
        },
    }


def _aggregate_suite(attempts: list[dict[str, Any]]) -> dict[str, Any]:
    latest = _latest_attempts(attempts)
    groups: dict[str, dict[str, Any]] = {}
    for scenario_id in sorted(REQUIRED_SCENARIOS):
        for controller in ("rule-based", "optimization"):
            group = [
                item for item in latest
                if item["scenario"] == scenario_id and item["controller"] == controller
            ]
            groups[f"{scenario_id}/{controller}"] = _aggregate(
                group,
                attempted_count=len(group),
            )
    status_counts = {
        status: sum(item["status"] == status for item in latest)
        for status in ("completed", "infeasible", "assessment_incomplete", "failed")
    }
    status = (
        "completed_with_failures"
        if status_counts["failed"]
        else "completed_with_infeasibility"
        if status_counts["infeasible"]
        else "completed_with_incomplete_assessment"
        if status_counts["assessment_incomplete"]
        else "completed"
    )
    validation_entries = [
        item
        for item in latest
        if item.get("run_directory")
        and item.get("status") in {"completed", "infeasible", "assessment_incomplete"}
    ]
    return {
        "schema_version": "gridtwin.experiment-suite.v1",
        "analysis_mode": "matched_quasi_static_ems_suite",
        "status": status,
        "scenario_count": len(REQUIRED_SCENARIOS),
        "controller_count": 2,
        "run_count": len(latest),
        "status_counts": status_counts,
        "validation": summarize_validation_runs(validation_entries),
        "results_by_scenario_controller": groups,
        "limitations": [
            "AC power flow is steady-state and does not establish dynamic frequency stability.",
            "Frequency response, when included, is a separate reduced-order dynamic model.",
            "Thermal assessment is unavailable for any run without explicit line-rating overrides.",
            "The optimization controller is heuristic; no MILP or global-optimality claim is made.",
            "Synthetic deterministic profiles do not represent forecast uncertainty.",
        ],
    }


def _result_failure_directory(root: Path, before: set[Path]) -> Path | None:
    candidates = [
        path for path in root.iterdir()
        if path.is_dir() and path not in before
    ] if root.exists() else []
    return max(candidates, key=lambda item: item.name) if candidates else None


def _write_progress(directory: Path, payload: dict[str, Any]) -> None:
    _write_json(directory / "suite_state.json", payload)
    _write_json(directory / "run_manifest.json", payload["attempts"])


def run_experiment_suite(
    config_path: str | Path,
    *,
    scenarios: tuple[str, ...] | None = None,
    controllers: tuple[SuiteController, ...] | None = None,
    resume: str | Path | None = None,
) -> Path:
    """Run the configured suite, retaining failures and safely resuming completed runs."""
    manifest_path = Path(config_path).resolve()
    suite_config = load_experiment_suite_config(manifest_path)
    selected_scenarios = set(scenarios or (item.id for item in suite_config.scenarios))
    selected_controllers = tuple(controllers or suite_config.controllers)
    if not selected_scenarios:
        raise ValueError("at least one suite scenario must be selected")
    if len(selected_controllers) != len(set(selected_controllers)):
        raise ValueError("selected controllers must be unique")
    known_scenarios = {item.id for item in suite_config.scenarios}
    if selected_scenarios - known_scenarios:
        raise ValueError(
            "unknown suite scenario id(s): "
            + ", ".join(sorted(selected_scenarios - known_scenarios))
        )
    if not selected_controllers or set(selected_controllers) - set(suite_config.controllers):
        raise ValueError("selected controller is not enabled by the suite manifest")

    scenario_paths = {
        item.id: (manifest_path.parent / item.config).resolve()
        for item in suite_config.scenarios
    }
    scenario_configs = {
        name: load_config(path) for name, path in scenario_paths.items()
    }
    seed_values = tuple(
        range(suite_config.seed_start, suite_config.seed_start + suite_config.runs)
    )
    for seed in seed_values:
        if seed > 2**32 - 1:
            raise ValueError(f"random seed {seed} exceeds NumPy's supported range")
    frequency_payload: dict[str, Any] | None = None
    frequency_config_path: Path | None = None
    if suite_config.frequency_scenario_config:
        frequency_config_path = (
            manifest_path.parent / suite_config.frequency_scenario_config
        ).resolve()
        from gridtwin.simulation.dynamic_config import load_dynamic_config

        frequency_payload = load_dynamic_config(frequency_config_path).model_dump(mode="json")

    suite_fingerprint = _suite_fingerprint(
        suite_config, scenario_configs, seed_values, frequency_payload
    )
    output_root = Path(suite_config.output_directory)
    if resume is None:
        suite_directory = _new_suite_directory(output_root)
        config_payload = {
            "manifest": suite_config.model_dump(mode="json"),
            "manifest_path": str(manifest_path),
            "suite_fingerprint": suite_fingerprint,
            "seed_values": list(seed_values),
            "scenario_configurations": {
                name: config.model_dump(mode="json")
                for name, config in scenario_configs.items()
            },
            "scenario_config_paths": {
                name: str(scenario_paths[name]) for name in scenario_configs
            },
        }
        _write_json(suite_directory / "configuration.json", config_payload)
        _write_json(
            suite_directory / "metadata.json",
            {
                "schema_version": "gridtwin.experiment-suite.v1",
                "suite_id": suite_directory.name,
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "git_commit_sha": git_commit_sha(),
                "software_versions": {
                    "gridtwin": __version__,
                    "python": platform.python_version(),
                    "numpy": version("numpy"),
                    "scipy": version("scipy"),
                    "pandas": version("pandas"),
                    "pandapower": version("pandapower"),
                },
                "random_seeds": list(seed_values),
                "optimization_algorithm": suite_config.optimization_algorithm,
                "network_solver_settings": {
                    scenario_id: {
                        "algorithm": config.power_flow_algorithm,
                        "max_iterations": config.power_flow_max_iterations,
                        "tolerance_mva": config.power_flow_tolerance_mva,
                        "base_mva": 10.0,
                        "nominal_voltage_kv": 12.66,
                        "line_ratings_ka": [
                            list(item) for item in config.line_ratings_ka
                        ],
                    }
                    for scenario_id, config in scenario_configs.items()
                },
                "frequency_scenario_config": (
                    str(frequency_config_path)
                    if frequency_config_path is not None
                    else None
                ),
            },
        )
        state: dict[str, Any] = {
            "suite_id": suite_directory.name,
            "suite_fingerprint": suite_fingerprint,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "attempts": [],
            "frequency_attempts": [],
            "skipped_runs": [],
        }
        (suite_directory / "execution.log").write_text(
            f"suite_id={suite_directory.name}\n"
            f"started_utc={datetime.now(timezone.utc).isoformat()}\n",
            encoding="utf-8",
        )
    else:
        selected = Path(resume)
        suite_directory = (
            selected if selected.is_dir() else output_root / selected
        ).resolve()
        state_path = suite_directory / "suite_state.json"
        state = _read_state(state_path)
        if state.get("suite_fingerprint") != suite_fingerprint:
            raise ValueError(
                "cannot resume suite: manifest/scenario configuration fingerprint differs"
            )

    suite_directory.mkdir(parents=True, exist_ok=True)
    _write_progress(suite_directory, state)
    for scenario_id in sorted(selected_scenarios):
        scenario = scenario_configs[scenario_id]
        fingerprint = _scenario_fingerprint(scenario)
        for controller in selected_controllers:
            for seed in seed_values:
                run_key = f"{scenario_id}/{controller}/{seed}"
                latest = {
                    item["run_key"]: item
                    for item in state["attempts"]
                }.get(run_key)
                if latest is not None and _completed_artifact(latest):
                    state.setdefault("skipped_runs", []).append(run_key)
                    _write_progress(suite_directory, state)
                    continue
                run_root = suite_directory / "runs" / scenario_id / controller / f"seed-{seed}"
                previous = set(run_root.iterdir()) if run_root.exists() else set()
                values = scenario.model_dump(mode="python")
                values.update({"random_seed": seed, "output_directory": str(run_root)})
                if controller == "rule-based":
                    values.update(
                        {
                            "ems": "rule-based",
                            "optimization_algorithm": None,
                            "optimization_objective_mode": "economic",
                        }
                    )
                else:
                    algorithm = suite_config.optimization_algorithm
                    values.update(
                        {
                            "ems": "optimization",
                            "optimization_algorithm": algorithm,
                            "optimization_objective_mode": (
                                "multi_objective" if algorithm == "nsga2" else "economic"
                            ),
                        }
                    )
                attempt: dict[str, Any] = {
                    "run_key": run_key,
                    "scenario": scenario_id,
                    "controller": controller,
                    "strategy": (
                        "rule-based" if controller == "rule-based"
                        else suite_config.optimization_algorithm
                    ),
                    "random_seed": seed,
                    "shared_scenario_fingerprint": fingerprint,
                    "started_utc": datetime.now(timezone.utc).isoformat(),
                }
                try:
                    run_config = SimulationConfig.model_validate(values)
                    run_directory = run_simulation(
                        run_config,
                        source_config=scenario_paths[scenario_id],
                    )
                    metrics = _metrics_for_attempt(
                        run_directory,
                        scenario_id,
                        controller,
                        seed,
                        fingerprint,
                        suite_config.value_of_lost_load_per_kwh,
                    )
                    attempt.update(
                        {
                            "status": metrics["status"],
                            "run_id": run_directory.name,
                            "run_directory": str(run_directory),
                            "execution_time_seconds": metrics["execution_time_seconds"],
                            "metrics": metrics,
                        }
                    )
                except (OSError, ValueError, RuntimeError, TypeError, KeyError) as error:
                    failed_directory = _result_failure_directory(run_root, previous)
                    attempt.update(
                        {
                            "status": "failed",
                            "run_directory": (
                                str(failed_directory) if failed_directory is not None else None
                            ),
                            "error_type": type(error).__name__,
                            "error": str(error),
                        }
                    )
                attempt["completed_utc"] = datetime.now(timezone.utc).isoformat()
                state["attempts"].append(attempt)
                _write_progress(suite_directory, state)
                with (suite_directory / "execution.log").open("a", encoding="utf-8") as stream:
                    stream.write(
                        f"status={attempt['status']} scenario={scenario_id} "
                        f"controller={controller} seed={seed} "
                        f"run_directory={attempt.get('run_directory')} "
                        f"error={attempt.get('error', '')}\n"
                    )

    if suite_config.frequency_scenario_config and frequency_config_path is not None:
        _run_frequency_scenario(
            suite_directory,
            frequency_config_path,
            state,
        )

    latest_attempts = _latest_attempts(state["attempts"])
    summary = _aggregate_suite(state["attempts"])
    summary["created_utc"] = state["created_utc"]
    summary["suite_id"] = suite_directory.name
    summary["suite_fingerprint"] = suite_fingerprint
    summary["seed_values"] = list(seed_values)
    summary["skipped_run_count"] = len(set(state.get("skipped_runs", [])))
    summary["controller_inputs_matched"] = True
    summary["frequency_analysis"] = (
        state["frequency_attempts"][-1]
        if state.get("frequency_attempts")
        else {"status": "not_configured"}
    )
    if summary["frequency_analysis"].get("status") == "failed":
        summary["status"] = "completed_with_failures"
    summary["failure_details"] = [
        {
            "scenario": item["scenario"],
            "controller": item["controller"],
            "seed": item["random_seed"],
            "error_type": item.get("error_type"),
            "error": item.get("error"),
            "run_directory": item.get("run_directory"),
        }
        for item in latest_attempts
        if item["status"] == "failed"
    ]
    summary["frequency_failure"] = (
        {
            "error_type": summary["frequency_analysis"].get("error_type"),
            "error": summary["frequency_analysis"].get("error"),
        }
        if summary["frequency_analysis"].get("status") == "failed"
        else None
    )
    _write_json(suite_directory / "metrics.json", [
        item["metrics"] for item in latest_attempts if item.get("metrics")
    ])
    _write_json(suite_directory / "suite_summary.json", summary)
    _write_json(suite_directory / "summary.json", summary)
    _write_json(suite_directory / "run_manifest.json", state["attempts"])
    _write_progress(suite_directory, state)
    suite_metadata = json.loads(
        (suite_directory / "metadata.json").read_text(encoding="utf-8")
    )
    suite_metadata["validation"] = {
        "status_counts": summary["validation"]["validation_status_counts"],
        "failed_check_run_counts": summary["validation"][
            "failed_check_run_counts"
        ],
        "failed_check_run_counts_by_category": summary["validation"][
            "failed_check_run_counts_by_category"
        ],
    }
    _write_json(suite_directory / "metadata.json", suite_metadata)

    from gridtwin.reporting.experiment_suite_plots import generate_suite_plots
    from gridtwin.reporting.experiment_suite_report import generate_suite_report

    generate_suite_plots(suite_directory)
    generate_suite_report(suite_directory)
    _write_json(output_root / "suite_summary.json", summary)
    report_bytes = (suite_directory / "report.html").read_bytes()
    (output_root / "report.html").write_bytes(report_bytes)
    with (suite_directory / "execution.log").open("a", encoding="utf-8") as stream:
        stream.write(f"completed_utc={datetime.now(timezone.utc).isoformat()}\n")
    return suite_directory


def _run_frequency_scenario(
    suite_directory: Path,
    config_path: Path,
    state: dict[str, Any],
) -> None:
    """Run the distinct dynamic-frequency analysis and persist its result or failure."""
    from gridtwin.experiments.dynamic import run_dynamic_simulation
    from gridtwin.simulation.dynamic_config import load_dynamic_config

    existing = state.get("frequency_attempts", [])
    for attempt in existing:
        if attempt.get("status") == "completed" and (
            Path(attempt.get("run_directory", "")) / "summary.json"
        ).is_file():
            return
    output_root = suite_directory / "frequency"
    config = load_dynamic_config(config_path)
    values = config.model_dump(mode="python")
    values["output_directory"] = str(output_root)
    attempt: dict[str, Any] = {
        "source_config": str(config_path),
        "started_utc": datetime.now(timezone.utc).isoformat(),
    }
    try:
        config = type(config).model_validate(values)
        run_directory = run_dynamic_simulation(config, source_config=config_path)
        attempt.update(
            {
                "status": "completed",
                "run_id": run_directory.name,
                "run_directory": str(run_directory),
                "summary": json.loads(
                    (run_directory / "summary.json").read_text(encoding="utf-8")
                ),
            }
        )
    except (OSError, ValueError, RuntimeError, TypeError, KeyError) as error:
        attempt.update(
            {
                "status": "failed",
                "error_type": type(error).__name__,
                "error": str(error),
            }
        )
    attempt["completed_utc"] = datetime.now(timezone.utc).isoformat()
    state.setdefault("frequency_attempts", []).append(attempt)
    _write_progress(suite_directory, state)
