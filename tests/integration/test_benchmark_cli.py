from __future__ import annotations

import json
from pathlib import Path

import yaml

from gridtwin.cli import main
from gridtwin.components.load import DemandResponseScheduleSpec, PriorityLoadSpec
from gridtwin.core.config import BatteryRunConfig, SimulationConfig, load_config
from gridtwin.experiments.benchmark import _paired_significance_tests
from gridtwin.experiments.simulation import resolve_run
from gridtwin.simulation.dynamic_config import load_dynamic_config


def _write_benchmark_inputs(tmp_path: Path) -> Path:
    config = SimulationConfig(
        environment="standalone",
        duration_hours=0.5,
        timestep_minutes=5,
        random_seed=17,
        output_directory=str(tmp_path / "unused"),
        grid_import_limit_kw=0,
        grid_export_limit_kw=0,
        unserved_energy_cost_per_kwh=3.0,
        pv={
            "bus": 1,
            "capacity_kw": 70,
            "profile_model": "constant",
        },
        battery=BatteryRunConfig(
            bus=1,
            capacity_kwh=20,
            max_charge_power_kw=10,
            max_discharge_power_kw=10,
            charge_efficiency=0.95,
            discharge_efficiency=0.95,
            min_soc=0.1,
            max_soc=0.9,
            initial_soc=0.1,
        ),
        loads=(
            PriorityLoadSpec(
                id="hospital",
                bus=1,
                active_power_kw=50,
                priority_weight=100,
                min_served_fraction=1,
                interruptible=False,
            ),
            PriorityLoadSpec(
                id="flexible",
                bus=1,
                active_power_kw=100,
                priority_weight=1,
                min_served_fraction=0,
                interruptible=True,
                demand_response=True,
                demand_response_compensation_per_kwh=0.2,
                demand_response_actions=(
                    DemandResponseScheduleSpec(
                        action="load_shifting",
                        start_hour=0,
                        end_hour=1 / 6,
                        reduction_fraction=0.1,
                    ),
                    DemandResponseScheduleSpec(
                        action="recovery",
                        start_hour=1 / 6,
                        end_hour=0.5,
                        active_power_limit_kw=10,
                    ),
                ),
            ),
        ),
        optimization_population_size=4,
        optimization_iterations=1,
        optimization_horizon_steps=2,
    )
    scenario_path = tmp_path / "scenario.yaml"
    scenario_path.write_text(
        yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False),
        encoding="utf-8",
    )
    benchmark_path = tmp_path / "benchmark.yaml"
    benchmark_path.write_text(
        yaml.safe_dump(
            {
                "scenario_config": scenario_path.name,
                "strategies": ["rule-based", "pso"],
                "runs": 1,
                "seed_start": 40,
                "output_directory": str(tmp_path / "results"),
                "value_of_lost_load_per_kwh": 4.0,
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return benchmark_path


def test_scenario_catalog_contains_valid_quasistatic_and_dynamic_cases(
    capsys,
) -> None:
    scenario_directory = Path("configs/experiments/scenarios")
    scenarios = sorted(scenario_directory.glob("*.yaml"))
    assert len(scenarios) >= 13
    for path in scenarios:
        with path.open("r", encoding="utf-8") as stream:
            config = yaml.safe_load(stream)
        if config.get("simulation_type") == "dynamic_frequency":
            load_dynamic_config(path)
        else:
            load_config(path)

    assert main(["scenario", "list"]) == 0
    output = capsys.readouterr().out
    assert "ieee33-grid-outage-islanding" in output
    assert "dynamic-frequency-disturbance" in output


def test_benchmark_cli_writes_matched_runs_metrics_plots_and_comparison(
    tmp_path: Path,
    capsys,
) -> None:
    config_path = _write_benchmark_inputs(tmp_path)
    assert main(["benchmark", "--config", str(config_path), "--runs", "2"]) == 0
    output = capsys.readouterr().out
    assert "Benchmark " in output
    root = tmp_path / "results"
    benchmark_directory = resolve_run("latest", root)
    summary = json.loads((benchmark_directory / "summary.json").read_text(encoding="utf-8"))
    metrics = json.loads((benchmark_directory / "metrics.json").read_text(encoding="utf-8"))
    manifest = json.loads((benchmark_directory / "run_manifest.json").read_text(encoding="utf-8"))

    assert summary["analysis_mode"] == "quasi_static_ems_comparison"
    assert summary["run_count_per_strategy"] == 2
    assert set(summary["strategies"]) == {"rule-based", "pso"}
    assert len(manifest) == 4
    assert len({item["shared_scenario_fingerprint"] for item in manifest}) == 1
    assert [item["random_seed"] for item in manifest if item["strategy"] == "pso"] == [40, 41]
    assert metrics["rule-based"][0]["per_load"]["hospital"]["unserved_energy_kwh"] == 0
    assert metrics["rule-based"][0]["weighted_unserved_energy_kwh"] > 0
    assert metrics["rule-based"][0]["demand_response"]["total_deferred_energy_kwh"] > 0
    assert metrics["rule-based"][0]["demand_response"]["total_recovered_energy_kwh"] > 0
    assert metrics["rule-based"][0]["demand_response"]["total_unrecovered_energy_kwh"] == 0
    assert metrics["rule-based"][0]["demand_response"]["total_compensation_cost"] > 0
    assert all(
        item["status"] == "not_run"
        for item in summary["paired_significance_tests"]
    )
    assert (benchmark_directory / "metrics.csv").is_file()
    assert (benchmark_directory / "configuration.json").is_file()
    assert (benchmark_directory / "execution.log").is_file()
    assert (benchmark_directory / "plots" / "algorithm_comparison.png").is_file()
    assert (benchmark_directory / "plots" / "algorithm_convergence.png").is_file()
    assert all(
        (Path(item["run_directory"]) / "plots" / "per_load_unserved_energy.png").is_file()
        for item in manifest
    )
    assert main(
        [
            "results",
            "compare",
            benchmark_directory.name,
            benchmark_directory.name,
            "--results-dir",
            str(root),
        ]
    ) == 0
    assert '"difference_b_minus_a": 0.0' in capsys.readouterr().out
    assert main(
        [
            "visualize",
            "--run",
            benchmark_directory.name,
            "--results-dir",
            str(root),
        ]
    ) == 0
    assert (benchmark_directory / "plots" / "algorithm_comparison.png").is_file()


def test_paired_statistics_use_seed_matched_runs_only_above_sample_threshold() -> None:
    reference = []
    comparison = []
    for seed in range(10):
        reference.append(
            {
                "seed": seed,
                "total_cost_including_unserved_energy": 100.0,
                "weighted_unserved_energy_kwh": 20.0,
            }
        )
        comparison.append(
            {
                "seed": seed,
                "total_cost_including_unserved_energy": 90.0,
                "weighted_unserved_energy_kwh": 10.0,
            }
        )

    tests = _paired_significance_tests(
        {"rule-based": reference, "pso": comparison}
    )

    assert len(tests) == 2
    assert all(item["status"] == "tested" for item in tests)
    assert all(item["paired_run_count"] == 10 for item in tests)
    assert all("holm_adjusted_p_value" in item for item in tests)
