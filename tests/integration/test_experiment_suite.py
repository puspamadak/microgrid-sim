from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from gridtwin.cli import main
from gridtwin.core.config import load_config
from gridtwin.experiments.suite import (
    REQUIRED_SCENARIOS,
    ExperimentSuiteConfig,
    load_experiment_suite_config,
    run_experiment_suite,
)
from gridtwin.simulation.profiles import synthetic_profiles


def test_full_suite_manifest_and_scenario_physics_are_valid() -> None:
    manifest_path = Path("configs/experiments/full-suite.yaml")
    manifest = load_experiment_suite_config(manifest_path)
    assert {scenario.id for scenario in manifest.scenarios} == REQUIRED_SCENARIOS

    configurations = {
        scenario.id: load_config(manifest_path.parent / scenario.config)
        for scenario in manifest.scenarios
    }
    assert all(config.environment == "ieee33" for config in configurations.values())
    assert all(config.loads and config.battery_devices for config in configurations.values())

    excess = configurations["ieee33-excess-renewable"]
    profiles = synthetic_profiles(excess)
    assert sum(profiles["pv_kw"]) / excess.time_steps + sum(
        profiles["wind_kw"]
    ) / excess.time_steps > sum(profiles["load_kw"]) / excess.time_steps

    depletion = configurations["ieee33-battery-depletion"]
    battery = depletion.battery
    assert battery is not None
    usable_energy_kwh = (battery.initial_soc - battery.min_soc) * battery.capacity_kwh
    assert usable_energy_kwh < battery.max_discharge_power_kw * depletion.duration_hours
    assert depletion.grid_import_limit_kw == 180
    critical_load = next(load for load in depletion.loads if load.id == "hospital")
    assert critical_load.active_power_kw > depletion.grid_import_limit_kw
    assert critical_load.min_served_fraction == 1
    assert critical_load.interruptible is False

    islanding_battery = configurations[
        "ieee33-grid-outage-islanding"
    ].battery
    assert islanding_battery is not None
    assert islanding_battery.grid_forming is True
    assert islanding_battery.apparent_power_kva == 2500
    assert islanding_battery.reactive_control_mode == "volt_var"

    network_case = configurations["ieee33-network-constraints"]
    assert len(network_case.line_ratings_ka) == 37
    assert all(rating == pytest.approx(0.15) for _, rating in network_case.line_ratings_ka)
    assert len({line for line, _ in network_case.line_ratings_ka}) == 37


def test_suite_manifest_rejects_missing_required_scenario() -> None:
    with pytest.raises(ValidationError, match="missing required scenarios"):
        ExperimentSuiteConfig.model_validate(
            {
                "scenarios": [
                    {"id": "ieee33-normal", "config": "normal.yaml"},
                    {"id": "ieee33-excess-renewable", "config": "excess.yaml"},
                    {"id": "ieee33-high-demand", "config": "high.yaml"},
                    {"id": "ieee33-grid-outage-islanding", "config": "outage.yaml"},
                    {"id": "ieee33-battery-depletion", "config": "battery.yaml"},
                ]
            }
        )


def test_suite_cli_runs_matched_controllers_exports_report_and_resumes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest_source = Path("configs/experiments/full-suite.yaml")
    payload = yaml.safe_load(manifest_source.read_text(encoding="utf-8"))
    for item in payload["scenarios"]:
        scenario_path = (manifest_source.parent / item["config"]).resolve()
        if item["id"] == "ieee33-normal":
            scenario = yaml.safe_load(scenario_path.read_text(encoding="utf-8"))
            scenario["duration_hours"] = 5 / 60
            scenario_path = tmp_path / "short-normal.yaml"
            scenario_path.write_text(yaml.safe_dump(scenario), encoding="utf-8")
        item["config"] = str(scenario_path)
    payload["runs"] = 1
    payload["output_directory"] = str(tmp_path / "experiment-suite")
    payload["max_parallel_runs"] = 2
    payload["frequency_scenario_config"] = None
    config_path = tmp_path / "suite.yaml"
    config_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    assert main(
        [
            "experiment-suite",
            "--config",
            str(config_path),
            "--scenario",
            "ieee33-normal",
        ]
    ) == 0
    output = capsys.readouterr().out
    assert "Experiment suite " in output
    suite_root = tmp_path / "experiment-suite"
    suite_directory = Path(output.split("report: ", 1)[1].strip())
    suite_directory = suite_directory.parent
    summary = json.loads(
        (suite_directory / "suite_summary.json").read_text(encoding="utf-8")
    )
    manifest = json.loads((suite_directory / "run_manifest.json").read_text(encoding="utf-8"))
    assert summary["controller_inputs_matched"] is True
    assert len(manifest) == 2
    assert len({item["shared_scenario_fingerprint"] for item in manifest}) == 1
    assert {item["controller"] for item in manifest} == {"rule-based", "optimization"}
    assert all(item["random_seed"] == 1729 for item in manifest)

    required_artifacts = {
        "configuration.json",
        "metadata.json",
        "summary.json",
        "timeseries.csv",
        "source_dispatch.csv",
        "load_results.csv",
        "network_results.csv",
        "power_flow.csv",
        "bus_voltages.csv",
        "line_loadings.csv",
        "violations.csv",
        "simulation.log",
    }
    for item in manifest:
        run_directory = Path(item["run_directory"])
        assert required_artifacts <= {path.name for path in run_directory.iterdir()}
        with (run_directory / "source_dispatch.csv").open(
            encoding="utf-8", newline=""
        ) as stream:
            dispatch_rows = list(csv.DictReader(stream))
        assert len(dispatch_rows) == 1
        assert "active_network_losses_kw" in dispatch_rows[0]
        assert "ac_active_power_balance_residual_kw" in dispatch_rows[0]
        with (run_directory / "timeseries.csv").open(
            encoding="utf-8", newline=""
        ) as stream:
            time_rows = list(csv.DictReader(stream))
        assert "active_network_losses_kw" in time_rows[0]
        assert "ac_reactive_power_balance_residual_kvar" in time_rows[0]
        assert "reactive_network_losses_kvar" in dispatch_rows[0]
        active_residual = (
            float(dispatch_rows[0]["pv_used_kw"])
            + float(dispatch_rows[0]["wind_used_kw"])
            + float(dispatch_rows[0]["conventional_generation_kw"])
            + float(dispatch_rows[0]["battery_power_kw"])
            + float(dispatch_rows[0]["grid_import_kw"])
            - float(dispatch_rows[0]["grid_export_kw"])
            - float(dispatch_rows[0]["served_load_kw"])
            - float(dispatch_rows[0]["active_network_losses_kw"])
        )
        assert active_residual == pytest.approx(
            float(dispatch_rows[0]["power_balance_residual_kw"]), abs=1e-6
        )
        assert "ac_reactive_power_balance_residual_kvar" in dispatch_rows[0]
        with (run_directory / "load_results.csv").open(
            encoding="utf-8", newline=""
        ) as stream:
            load_rows = list(csv.DictReader(stream))
        assert len(load_rows) == 3
        assert {row["load_id"] for row in load_rows} == {
            "hospital", "residential", "commercial"
        }
        with (run_directory / "network_results.csv").open(
            encoding="utf-8", newline=""
        ) as stream:
            network_rows = list(csv.DictReader(stream))
        assert {"snapshot", "bus", "line"} <= {
            row["record_type"] for row in network_rows
        }
        assert "active_power_from_kw" in network_rows[0]
        assert "grid_available" in network_rows[0]
        metadata = json.loads(
            (run_directory / "metadata.json").read_text(encoding="utf-8")
        )
        assert metadata["git_commit_sha"]
        assert metadata["thermal_limit_assessment_available"] is False
        assert (run_directory / "simulation.log").read_text() == (
            run_directory / "execution.log"
        ).read_text()
        assert (run_directory / "plots" / "branch_power_flows.png").is_file()
        assert item["status"] in {"completed", "assessment_incomplete", "infeasible"}

    report_path = suite_root / "report.html"
    assert report_path.is_file()
    report = report_path.read_text(encoding="utf-8")
    assert "data:image/png;base64," in report
    assert "99999 kA" in report
    assert "Thermal loading (%)" in report
    assert "Relative current utilization is a visualization metric" in report
    assert ">N/A<" in report
    assert "https://" not in report
    assert (suite_root / "suite_summary.json").is_file()

    assert main(
        [
            "experiment-suite",
            "--config",
            str(config_path),
            "--scenario",
            "ieee33-normal",
            "--resume",
            suite_directory.name,
        ]
    ) == 0
    resumed = json.loads(
        (suite_directory / "suite_summary.json").read_text(encoding="utf-8")
    )
    resumed_manifest = json.loads(
        (suite_directory / "run_manifest.json").read_text(encoding="utf-8")
    )
    assert resumed["skipped_run_count"] == 2
    assert len(resumed_manifest) == 2


def test_suite_preserves_failures_and_retries_them_on_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest_source = Path("configs/experiments/full-suite.yaml")
    payload = yaml.safe_load(manifest_source.read_text(encoding="utf-8"))
    for item in payload["scenarios"]:
        scenario_path = (manifest_source.parent / item["config"]).resolve()
        if item["id"] == "ieee33-normal":
            scenario = yaml.safe_load(scenario_path.read_text(encoding="utf-8"))
            scenario["duration_hours"] = 5 / 60
            scenario_path = tmp_path / "short-normal.yaml"
            scenario_path.write_text(yaml.safe_dump(scenario), encoding="utf-8")
        item["config"] = str(scenario_path)
    payload["runs"] = 1
    payload["output_directory"] = str(tmp_path / "recovery-suite")
    payload["frequency_scenario_config"] = None
    config_path = tmp_path / "recovery.yaml"
    config_path.write_text(yaml.safe_dump(payload), encoding="utf-8")

    import gridtwin.experiments.suite as suite_module

    real_run_simulation = suite_module.run_simulation
    fail_once = True

    def fail_rule_once(config: object, *, source_config: str | Path | None = None) -> Path:
        nonlocal fail_once
        if getattr(config, "ems") == "rule-based" and fail_once:
            fail_once = False
            raise TypeError("intentional first-attempt failure")
        return real_run_simulation(config, source_config=source_config)

    monkeypatch.setattr(suite_module, "run_simulation", fail_rule_once)
    suite_directory = run_experiment_suite(
        config_path,
        scenarios=("ieee33-normal",),
    )
    initial = json.loads(
        (suite_directory / "suite_summary.json").read_text(encoding="utf-8")
    )
    assert initial["status"] == "completed_with_failures"
    assert initial["status_counts"]["failed"] == 1
    assert "intentional first-attempt failure" in initial["failure_details"][0]["error"]

    resumed_directory = run_experiment_suite(
        config_path,
        scenarios=("ieee33-normal",),
        resume=suite_directory.name,
    )
    assert resumed_directory == suite_directory
    recovered = json.loads(
        (suite_directory / "suite_summary.json").read_text(encoding="utf-8")
    )
    attempts = json.loads((suite_directory / "run_manifest.json").read_text(encoding="utf-8"))
    assert recovered["status_counts"]["failed"] == 0
    assert recovered["skipped_run_count"] == 1
    assert any(item.get("error") == "intentional first-attempt failure" for item in attempts)
