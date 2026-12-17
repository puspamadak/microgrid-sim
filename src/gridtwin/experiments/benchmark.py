"""Reproducible multi-EMS simulation benchmarks and metric aggregation."""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
import platform
from statistics import mean, median, stdev
from typing import Any, Literal
from uuid import uuid4

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from gridtwin import __version__
from gridtwin.core.config import SimulationConfig, load_config
from gridtwin.core.provenance import git_commit_sha
from gridtwin.core.random import validate_seed
from gridtwin.evaluation.validation import summarize_validation_runs
from gridtwin.experiments.simulation import run_simulation

BenchmarkStrategy = Literal["rule-based", "pso", "ga", "gwo", "fa", "nsga2"]


class BenchmarkConfig(BaseModel):
    """Serializable instructions for repeated, matched EMS comparisons."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    scenario_config: str = Field(min_length=1)
    strategies: tuple[BenchmarkStrategy, ...] = ("rule-based", "pso", "ga", "gwo", "fa")
    runs: int = Field(default=3, gt=0)
    seed_start: int | None = Field(default=None, ge=0)
    output_directory: str = "results"
    value_of_lost_load_per_kwh: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def validate_unique_strategies(self) -> "BenchmarkConfig":
        if not self.strategies:
            raise ValueError("benchmark strategies must not be empty")
        if len(set(self.strategies)) != len(self.strategies):
            raise ValueError("benchmark strategies must be unique")
        if not self.output_directory.strip():
            raise ValueError("benchmark output_directory must not be empty")
        return self


def load_benchmark_config(path: str | Path) -> BenchmarkConfig:
    """Load a validated benchmark manifest from YAML."""
    with Path(path).open("r", encoding="utf-8") as stream:
        payload = yaml.safe_load(stream)
    if not isinstance(payload, dict):
        raise ValueError("benchmark configuration root must be a YAML mapping")
    return BenchmarkConfig.model_validate(payload)


def _new_benchmark_directory(root: Path) -> Path:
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
    raise FileExistsError(f"could not allocate a unique benchmark directory under {root}")


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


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
    encoded = json.dumps(values, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _run_metrics(
    run_directory: Path,
    config: SimulationConfig,
    value_of_lost_load_per_kwh: float | None,
) -> dict[str, Any]:
    summary = _read_json(run_directory / "summary.json")
    metadata = _read_json(run_directory / "metadata.json")
    optimization_path = run_directory / "optimization.json"
    optimization_records = (
        _read_json_array(optimization_path) if optimization_path.is_file() else []
    )
    validation_path = run_directory / "validation.json"
    validation = (
        _read_json(validation_path) if validation_path.is_file() else None
    )
    optimization_steps = len(optimization_records)
    selected_objectives = [
        float(record["objectives"][0])
        for record in optimization_records
        if record.get("objectives")
    ]
    optimization_last = optimization_records[-1] if optimization_records else {}
    last_diagnostics = (
        optimization_last.get("candidate_diagnostics")
        if isinstance(optimization_last, dict)
        else {}
    ) or {}
    last_generations = last_diagnostics.get("per_generation") or []
    last_generation = last_generations[-1] if last_generations else {}
    all_generations = [
        generation
        for record in optimization_records
        if isinstance(record, dict)
        for generation in (
            (record.get("candidate_diagnostics") or {}).get("per_generation") or []
        )
    ]
    executed_iterations = [
        float(record["iterations_executed"])
        for record in optimization_records
        if isinstance(record, dict)
        and isinstance(record.get("iterations_executed"), (int, float))
    ]
    repair_fractions = [
        float(generation["repair_modified_fraction"])
        for generation in all_generations
        if isinstance(generation, dict)
        and isinstance(generation.get("repair_modified_fraction"), (int, float))
    ]
    last_feasible_details = last_diagnostics.get(
        "best_feasible_candidate_details"
    ) or {}
    power_flow = summary["power_flow"]
    energy = summary["energy_kwh"]
    priority = summary["load_priority"]
    demand_response = summary["demand_response"]
    reactive_dispatch = summary["reactive_dispatch"]
    battery = summary["battery"]
    configured_unserved_cost = summary["unserved_energy_cost"] or 0.0
    unserved_cost = (
        priority["total_unserved_energy_kwh"] * value_of_lost_load_per_kwh
        if value_of_lost_load_per_kwh is not None
        else summary["unserved_energy_cost"]
    )
    feasible = bool(
        summary["power_balance_feasible"]
        and summary["battery_soc_feasible"]
        and summary["operating_constraint_violation_count"] == 0
        and (
            not power_flow["enabled"]
            or (
                power_flow["convergence_rate"] == 1.0
                and power_flow.get("network_power_balance_feasible") is not False
                and power_flow["network_constraints_feasible_on_converged_intervals"] is True
            )
        )
    )
    total_cost = (
        summary["total_operating_cost"] - configured_unserved_cost + unserved_cost
        if value_of_lost_load_per_kwh is not None
        else summary["total_operating_cost"]
    )
    return {
        "run_directory": str(run_directory),
        "random_seed": metadata["random_seed"],
        "total_unserved_energy_kwh": priority["total_unserved_energy_kwh"],
        "weighted_unserved_energy_kwh": priority["weighted_unserved_energy_kwh"],
        "unserved_energy_cost": unserved_cost,
        "per_load": priority["per_load"],
        "load_shedding_duration_hours": sum(
            item["load_shedding_duration_hours"] for item in priority["per_load"].values()
        ),
        "interruption_count": sum(
            item["interruption_count"] for item in priority["per_load"].values()
        ),
        "maximum_interruption_duration_hours": max(
            (
                item["maximum_interruption_duration_hours"]
                for item in priority["per_load"].values()
            ),
            default=0.0,
        ),
        "restored_energy_kwh": sum(
            item["restored_energy_kwh"] for item in priority["per_load"].values()
        ),
        "demand_response": demand_response,
        "statcom_reactive_energy_kvarh": sum(
            reactive_dispatch["statcom_energy_kvarh_by_device"].values()
        ),
        "renewable_generation_kwh": energy["renewable_generation_available"],
        "renewable_utilization": energy["renewable_utilization"],
        "renewable_curtailment_kwh": energy["renewable_curtailment"],
        "grid_import_kwh": energy["grid_import"],
        "grid_import_emissions_kg_co2e": summary["grid_import_emissions_kg_co2e"],
        "carbon_cost": summary["carbon_cost"],
        "grid_export_kwh": energy["grid_export"],
        "battery_throughput_kwh": battery["throughput_kwh"],
        "battery_charging_energy_kwh": battery["charging_energy_kwh"],
        "battery_discharging_energy_kwh": battery["discharging_energy_kwh"],
        "battery_final_soc": battery["final_soc"],
        "battery_soc_minimum": battery["soc_minimum"],
        "battery_soc_mean": battery["soc_mean"],
        "battery_soc_maximum": battery["soc_maximum"],
        "battery_degradation_proxy_cost": battery["degradation_proxy_cost"],
        "total_operating_cost": summary["total_operating_cost"],
        "total_cost_including_unserved_energy": total_cost,
        "minimum_voltage_pu": power_flow["minimum_voltage_pu"],
        "maximum_voltage_pu": power_flow["maximum_voltage_pu"],
        "voltage_deviation_pu": power_flow["voltage_deviation_pu"],
        "voltage_violation_intervals": power_flow["voltage_violation_intervals"],
        "voltage_violation_duration_hours": power_flow["voltage_violation_duration_hours"],
        "active_network_losses_kwh": power_flow["active_losses_kwh"],
        "reactive_network_losses_kvarh": power_flow["reactive_losses_kvarh"],
        "maximum_line_loading_percent": power_flow["maximum_line_loading_percent"],
        "line_overload_intervals": power_flow["line_overload_intervals"],
        "line_overload_duration_hours": power_flow["line_overload_duration_hours"],
        "power_flow_convergence_rate": power_flow["convergence_rate"],
        "network_power_balance_feasible": power_flow.get(
            "network_power_balance_feasible"
        ),
        "maximum_ac_active_balance_residual_kw": power_flow.get(
            "maximum_active_balance_residual_kw"
        ),
        "maximum_ac_reactive_balance_residual_kvar": power_flow.get(
            "maximum_reactive_balance_residual_kvar"
        ),
        "topology_changes": power_flow["topology_changes"],
        "rejected_switching_operations": power_flow["rejected_switching_operations"],
        "feasible": feasible,
        "execution_time_seconds": metadata["execution_time_seconds"],
        "optimization_dispatch_steps": optimization_steps,
        "optimization_algorithm": metadata["ems"].get("algorithm"),
        "selected_objective_mean": (
            mean(selected_objectives) if selected_objectives else None
        ),
        "selected_objective_final": (
            selected_objectives[-1] if selected_objectives else None
        ),
        "optimizer_runtime_seconds": sum(
            float(record.get("runtime_seconds", 0.0))
            for record in optimization_records
        ),
        "optimizer_feasibility_rate": (
            mean(float(record.get("feasibility_rate", 0.0)) for record in optimization_records)
            if optimization_records
            else None
        ),
        "optimizer_constraint_violation_count": sum(
            len(record.get("constraint_violations", []))
            for record in optimization_records
        ),
        "optimization_diagnostics_file": (
            str(run_directory / "optimization.json")
            if optimization_records
            else None
        ),
        "optimization_termination_reason_last": (
            optimization_last.get("termination_reason")
            if optimization_records
            else None
        ),
        "optimization_termination_reasons": sorted(
            {
                str(record.get("termination_reason"))
                for record in optimization_records
                if isinstance(record, dict) and record.get("termination_reason")
            }
        ),
        "optimization_converged_step_count": sum(
            record.get("converged") is True
            for record in optimization_records
            if isinstance(record, dict)
        ),
        "optimization_iterations_executed_total": (
            int(sum(executed_iterations)) if executed_iterations else None
        ),
        "optimization_iterations_executed_mean": (
            mean(executed_iterations) if executed_iterations else None
        ),
        "optimization_best_feasible_objective_last": (
            last_feasible_details.get("objective_score")
            if last_feasible_details
            else None
        ),
        "optimization_best_feasible_objectives_last": (
            last_feasible_details.get("objectives")
            if last_feasible_details
            else None
        ),
        "optimization_best_feasible_candidate_last": (
            last_diagnostics.get("best_feasible_candidate")
            if optimization_records
            else None
        ),
        "optimization_best_feasible_dispatch_last": (
            last_feasible_details.get("dispatch")
            if last_feasible_details
            else None
        ),
        "optimization_feasible_candidate_count_last_generation": (
            last_generation.get("feasible_candidate_count")
            if last_generation
            else None
        ),
        "optimization_unique_repaired_candidates_last_generation": (
            last_generation.get("unique_repaired_candidates")
            if last_generation
            else None
        ),
        "optimization_unique_raw_candidates_last_generation": (
            last_generation.get("unique_raw_candidates")
            if last_generation
            else None
        ),
        "optimization_repair_modified_fraction_mean": (
            mean(repair_fractions) if repair_fractions else None
        ),
        "optimization_feasible_counts_by_generation_last_step": [
            generation.get("feasible_candidate_count")
            for generation in last_generations
            if isinstance(generation, dict)
        ],
        "optimization_repaired_diversity_by_generation_last_step": [
            generation.get("unique_repaired_candidates")
            for generation in last_generations
            if isinstance(generation, dict)
        ],
        "optimization_repair_modified_fraction_by_generation_last_step": [
            generation.get("repair_modified_fraction")
            for generation in last_generations
            if isinstance(generation, dict)
        ],
        "network_analysis_enabled": power_flow["enabled"],
        "thermal_assessment_available": metadata.get(
            "thermal_limit_assessment_available", False
        ),
        "network_feasibility_assessment_scope": power_flow.get(
            "constraint_assessment_scope"
        ),
        "analysis_mode": metadata["simulation_scope"],
        "seed": metadata["random_seed"],
        "timestep_hours": config.timestep_minutes / 60,
        "validation_status": (
            validation.get("status") if isinstance(validation, dict) else "missing"
        ),
        "validation_failed_checks": (
            validation.get("failed_checks", [])
            if isinstance(validation, dict)
            else []
        ),
        "validation_summary": (
            validation.get("summary") if isinstance(validation, dict) else None
        ),
    }


_HIGHER_IS_BETTER = {
    "renewable_utilization",
    "renewable_generation_kwh",
    "restored_energy_kwh",
    "power_flow_convergence_rate",
    "minimum_voltage_pu",
}


def _statistics(values: list[float], metric: str) -> dict[str, float | int | None]:
    direction = "higher" if metric in _HIGHER_IS_BETTER else "lower"
    return {
        "count": len(values),
        "best": max(values) if direction == "higher" else min(values),
        "worst": min(values) if direction == "higher" else max(values),
        "mean": mean(values),
        "median": median(values),
        "standard_deviation": stdev(values) if len(values) > 1 else None,
        "optimization_direction": direction,
    }


def _aggregate_metrics(runs: list[dict[str, Any]]) -> dict[str, Any]:
    numeric_metrics = sorted(
        {
            key
            for record in runs
            for key, value in record.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
            and key not in {"seed", "timestep_hours", "optimization_dispatch_steps"}
        }
    )
    return {
        "run_count": len(runs),
        "feasibility_rate": sum(bool(item["feasible"]) for item in runs) / len(runs),
        "metrics": {
            name: _statistics(
                [
                    float(record[name])
                    for record in runs
                    if record.get(name) is not None
                ],
                name,
            )
            for name in numeric_metrics
            if any(record.get(name) is not None for record in runs)
        },
        "per_load": {
            load_id: {
                metric: _statistics(
                    [
                        float(record["per_load"][load_id][metric])
                        for record in runs
                        if load_id in record["per_load"]
                    ],
                    metric,
                )
                for metric in (
                    "unserved_energy_kwh",
                    "weighted_unserved_energy_kwh",
                    "load_shedding_duration_hours",
                    "interruption_count",
                    "maximum_interruption_duration_hours",
                    "restored_energy_kwh",
                )
            }
            for load_id in sorted(
                {load_id for record in runs for load_id in record["per_load"]}
            )
        },
        "demand_response": {
            "totals": {
                metric: _statistics(
                    [
                        float(record["demand_response"][metric])
                        for record in runs
                    ],
                    metric,
                )
                for metric in (
                    "total_requested_reduction_energy_kwh",
                    "total_actual_reduction_energy_kwh",
                    "total_deferred_energy_kwh",
                    "total_recovered_energy_kwh",
                    "total_unrecovered_energy_kwh",
                    "total_compensation_cost",
                )
            },
            "per_load": {
                load_id: {
                    metric: _statistics(
                        [
                            float(record["demand_response"]["per_load"][load_id][metric])
                            for record in runs
                            if load_id in record["demand_response"]["per_load"]
                        ],
                        metric,
                    )
                    for metric in (
                        "requested_reduction_energy_kwh",
                        "actual_reduction_energy_kwh",
                        "deferred_energy_kwh",
                        "recovered_energy_kwh",
                        "unrecovered_energy_kwh",
                        "compensation_cost",
                    )
                }
                for load_id in sorted(
                    {
                        load_id
                        for record in runs
                        for load_id in record["demand_response"]["per_load"]
                    }
                )
            },
        },
    }


def _paired_significance_tests(
    raw_runs: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    strategies = sorted(raw_runs)
    if len(strategies) < 2:
        return []
    reference = "rule-based" if "rule-based" in raw_runs else strategies[0]
    tests: list[dict[str, Any]] = []
    for strategy in strategies:
        if strategy == reference:
            continue
        reference_by_seed = {item["seed"]: item for item in raw_runs[reference]}
        strategy_by_seed = {item["seed"]: item for item in raw_runs[strategy]}
        shared_seeds = sorted(reference_by_seed.keys() & strategy_by_seed.keys())
        for metric in ("total_cost_including_unserved_energy", "weighted_unserved_energy_kwh"):
            pairs = [
                (reference_by_seed[seed][metric], strategy_by_seed[seed][metric])
                for seed in shared_seeds
                if reference_by_seed[seed].get(metric) is not None
                and strategy_by_seed[seed].get(metric) is not None
            ]
            entry: dict[str, Any] = {
                "reference_strategy": reference,
                "comparison_strategy": strategy,
                "metric": metric,
                "paired_run_count": len(pairs),
                "test": "paired Wilcoxon signed-rank, two-sided",
                "status": "not_run",
                "reason": "at least 10 matched seed runs are required",
            }
            if len(pairs) >= 10:
                differences = [right - left for left, right in pairs]
                if all(value == 0 for value in differences):
                    entry.update(
                        {
                            "status": "identical",
                            "reason": "all paired outcomes are equal",
                            "p_value": 1.0,
                        }
                    )
                else:
                    from scipy.stats import wilcoxon

                    result = wilcoxon(differences, alternative="two-sided", method="auto")
                    entry.update(
                        {
                            "status": "tested",
                            "reason": None,
                            "statistic": float(result.statistic),
                            "p_value": float(result.pvalue),
                        }
                    )
            tests.append(entry)

    tested = [
        item for item in tests if item.get("status") in ("tested", "identical")
    ]
    ordered = sorted(tested, key=lambda item: item["p_value"])
    previous_adjusted = 0.0
    test_count = len(ordered)
    for index, item in enumerate(ordered):
        adjusted = min(1.0, (test_count - index) * item["p_value"])
        previous_adjusted = max(previous_adjusted, adjusted)
        item["holm_adjusted_p_value"] = previous_adjusted
    return tests


def run_benchmark(
    config_path: str | Path,
    *,
    runs: int | None = None,
) -> Path:
    """Run each requested EMS against identical scenario inputs for independent seeds."""
    source = Path(config_path).resolve()
    benchmark_config = load_benchmark_config(source)
    scenario_path = (source.parent / benchmark_config.scenario_config).resolve()
    scenario = load_config(scenario_path)
    run_count = runs if runs is not None else benchmark_config.runs
    if run_count <= 0:
        raise ValueError("runs must be a positive integer")
    if not benchmark_config.strategies:
        raise ValueError("at least one benchmark strategy is required")
    seed_start = (
        benchmark_config.seed_start
        if benchmark_config.seed_start is not None
        else scenario.random_seed
    )
    seed_values = tuple(range(seed_start, seed_start + run_count))
    for seed in seed_values:
        validate_seed(seed)

    output_root = Path(benchmark_config.output_directory)
    benchmark_directory = _new_benchmark_directory(output_root)
    shared_fingerprint = _scenario_fingerprint(scenario)
    config_payload = {
        "benchmark": benchmark_config.model_dump(mode="json"),
        "benchmark_config_path": str(source),
        "scenario_config_path": str(scenario_path),
        "scenario": scenario.model_dump(mode="json"),
        "run_count": run_count,
        "seed_values": list(seed_values),
        "shared_scenario_fingerprint": shared_fingerprint,
    }
    (benchmark_directory / "configuration.json").write_text(
        json.dumps(config_payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (benchmark_directory / "execution.log").write_text(
        f"benchmark_id={benchmark_directory.name}\n"
        f"started_utc={datetime.now(timezone.utc).isoformat()}\n",
        encoding="utf-8",
    )

    raw_runs: dict[str, list[dict[str, Any]]] = {
        strategy: [] for strategy in benchmark_config.strategies
    }
    run_manifest: list[dict[str, Any]] = []
    for strategy in benchmark_config.strategies:
        for seed in seed_values:
            values = scenario.model_dump(mode="python")
            values["random_seed"] = seed
            values["output_directory"] = str(benchmark_directory / "runs" / strategy)
            if strategy == "rule-based":
                values["ems"] = "rule-based"
                values["optimization_algorithm"] = None
                values["optimization_objective_mode"] = "economic"
            else:
                values["ems"] = "optimization"
                values["optimization_algorithm"] = strategy
                values["optimization_objective_mode"] = (
                    "multi_objective" if strategy == "nsga2" else "economic"
                )
            try:
                run_config = SimulationConfig.model_validate(values)
                run_directory = run_simulation(
                    run_config,
                    source_config=scenario_path,
                )
                metrics = _run_metrics(
                    run_directory,
                    run_config,
                    benchmark_config.value_of_lost_load_per_kwh,
                )
            except (OSError, RuntimeError, ValueError) as error:
                failure = {
                    "strategy": strategy,
                    "random_seed": seed,
                    "scenario_config": str(scenario_path),
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
                (benchmark_directory / "failure.json").write_text(
                    json.dumps(failure, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
                with (benchmark_directory / "execution.log").open(
                    "a", encoding="utf-8"
                ) as stream:
                    stream.write(f"failed strategy={strategy} seed={seed} error={error}\n")
                raise
            metrics["strategy"] = strategy
            metrics["shared_scenario_fingerprint"] = shared_fingerprint
            raw_runs[strategy].append(metrics)
            run_manifest.append(
                {
                    "strategy": strategy,
                    "random_seed": seed,
                    "run_directory": str(run_directory),
                    "shared_scenario_fingerprint": shared_fingerprint,
                    "feasible": metrics["feasible"],
                }
            )
            with (benchmark_directory / "execution.log").open(
                "a", encoding="utf-8"
            ) as stream:
                stream.write(
                    f"completed strategy={strategy} seed={seed} "
                    f"run_directory={run_directory} feasible={metrics['feasible']}\n"
                )

    summaries = {
        strategy: _aggregate_metrics(records)
        for strategy, records in raw_runs.items()
    }
    validation_summary = summarize_validation_runs(run_manifest)
    comparison = {
        "schema_version": "gridtwin.benchmark.v1",
        "analysis_mode": "quasi_static_ems_comparison",
        "scenario_name": scenario_path.stem,
        "run_count_per_strategy": run_count,
        "strategies": summaries,
        "paired_significance_tests": _paired_significance_tests(raw_runs),
        "validation": validation_summary,
        "limitations": [
            "Dynamic-frequency results are stored and evaluated separately.",
            "A deterministic LP/MILP reference is not available in this repository.",
            "Paired Wilcoxon tests are only run with at least 10 matched seeds; p-values are Holm-adjusted.",
        ],
    }
    (benchmark_directory / "metrics.json").write_text(
        json.dumps(raw_runs, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (benchmark_directory / "summary.json").write_text(
        json.dumps(comparison, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (benchmark_directory / "run_manifest.json").write_text(
        json.dumps(run_manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    _write_metrics_csv(raw_runs, benchmark_directory / "metrics.csv")
    metadata = {
        "schema_version": "gridtwin.benchmark.v1",
        "run_id": benchmark_directory.name,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_config": str(source),
        "scenario_config": str(scenario_path),
        "git_commit_sha": git_commit_sha(),
        "random_seeds": list(seed_values),
        "strategies": list(benchmark_config.strategies),
        "shared_scenario_fingerprint": shared_fingerprint,
        "software_versions": {
            "gridtwin": __version__,
            "python": platform.python_version(),
            "numpy": version("numpy"),
            "scipy": version("scipy"),
            "pandas": version("pandas"),
            "pandapower": version("pandapower") if scenario.environment == "ieee33" else None,
        },
        "network_benchmark": (
            {
                "name": "pandapower case33bw",
                "base_mva": 10.0,
                "nominal_voltage_kv": 12.66,
            }
            if scenario.environment == "ieee33"
            else None
        ),
        "analysis_mode": "quasi_static_ems_comparison",
        "dynamic_frequency_included": False,
        "validation": {
            "status_counts": validation_summary["validation_status_counts"],
            "failed_check_run_counts": validation_summary[
                "failed_check_run_counts"
            ],
            "failed_check_run_counts_by_category": validation_summary[
                "failed_check_run_counts_by_category"
            ],
        },
    }
    (benchmark_directory / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    from gridtwin.reporting.benchmark_plots import generate_benchmark_plots

    generate_benchmark_plots(benchmark_directory)
    with (benchmark_directory / "execution.log").open("a", encoding="utf-8") as stream:
        stream.write(f"completed_utc={datetime.now(timezone.utc).isoformat()}\n")
    return benchmark_directory


def _read_json_array(path: Path) -> list[Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, list):
        raise ValueError(f"{path} must contain a JSON array")
    return value


def _write_metrics_csv(raw_runs: dict[str, list[dict[str, Any]]], path: Path) -> None:
    rows = [record for runs in raw_runs.values() for record in runs]
    if not rows:
        raise ValueError("benchmark produced no run metrics")
    flattened = []
    for row in rows:
        flattened.append(
            {
                key: value
                if value is None or isinstance(value, (str, int, float, bool))
                else json.dumps(value, sort_keys=True, allow_nan=False)
                for key, value in row.items()
            }
        )
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(flattened[0]))
        writer.writeheader()
        writer.writerows(flattened)
