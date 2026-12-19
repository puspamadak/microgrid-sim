from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from gridtwin.cli import main
from gridtwin.components.battery import BatterySpec
from gridtwin.core.config import (
    FaultEventConfig,
    GridEventConfig,
    GridRunConfig,
    SimulationConfig,
    load_config,
    parse_duration,
    parse_timestep,
)
from gridtwin.core.types import MicrogridInput
from gridtwin.evaluation.validation import validate_simulation_run
from gridtwin.experiments.simulation import resolve_run, run_simulation
from gridtwin.network.ieee33 import PandapowerIEEE33Simulator, PowerFlowConvergenceError
from gridtwin.reporting.simulation_plots import generate_simulation_plots
from gridtwin.simulation.engine import TimeSeriesMicrogridSimulator
from gridtwin.simulation.operating import OperatingModeError
from gridtwin.simulation.profiles import synthetic_profiles


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_duration_and_timestep_parsing_and_interval_count() -> None:
    assert [parse_duration(value) for value in ("30m", "1h", "6h", "24h")] == [
        0.5,
        1.0,
        6.0,
        24.0,
    ]
    assert parse_timestep("5m") == 5
    assert parse_timestep("1h") == 60
    assert SimulationConfig(
        environment="ieee33", duration_hours=1, timestep_minutes=5, random_seed=7
    ).time_steps == 12
    with pytest.raises(ValueError, match="positive"):
        parse_duration("0m")
    with pytest.raises(ValueError, match="whole number"):
        parse_timestep("2.5m")
    with pytest.raises(ValueError, match="positive"):
        parse_duration("9" * 400 + "h")


def test_configuration_validates_components_and_ems_compatibility() -> None:
    smoke = load_config("examples/ieee33-smoke.yaml")
    assert smoke.environment == "ieee33"
    assert smoke.time_steps == 12
    assert smoke.load_base_kw == 3715
    assert smoke.battery is not None
    assert load_config("examples/standalone.yaml").load_base_kw == 10
    with pytest.raises(ValidationError, match="within battery SOC limits"):
        SimulationConfig.model_validate(
            {
                **smoke.model_dump(),
                "battery": {**smoke.battery.model_dump(), "initial_soc": 0.05},
            }
        )
    with pytest.raises(ValidationError, match="requires ems: optimization"):
        SimulationConfig.model_validate(
            {**smoke.model_dump(), "optimization_algorithm": "pso"}
        )
    with pytest.raises(ValidationError):
        SimulationConfig.model_validate(
            {**smoke.model_dump(), "optimization_convergence_tolerance": -0.1}
        )
    with pytest.raises(ValidationError):
        SimulationConfig.model_validate(
            {**smoke.model_dump(), "optimization_convergence_min_generations": 0}
        )
    with pytest.raises(ValidationError):
        SimulationConfig.model_validate(
            {**smoke.model_dump(), "optimization_diversity_tolerance": -1.0}
        )


def test_import_emissions_and_carbon_price_are_reported_and_used(tmp_path: Path) -> None:
    config = SimulationConfig(
        environment="standalone",
        duration_hours=1,
        timestep_minutes=60,
        random_seed=12,
        output_directory=str(tmp_path),
        load_base_kw=10,
        load_model="constant",
        grid={
            "import_price_per_kwh": 0.2,
            "import_emissions_kg_per_kwh": 0.4,
            "carbon_price_per_kg": 50.0,
        },
    )

    run_directory = run_simulation(config)
    summary = json.loads((run_directory / "summary.json").read_text())

    assert summary["grid_import_emissions_kg_co2e"] == pytest.approx(4.0)
    assert summary["carbon_cost"] == pytest.approx(200.0)
    assert summary["total_operating_cost"] == pytest.approx(202.0)


def test_standalone_result_validation_accepts_unexported_ac_fields(
    tmp_path: Path,
) -> None:
    config = SimulationConfig(
        environment="standalone",
        duration_hours=1,
        timestep_minutes=60,
        random_seed=13,
        output_directory=str(tmp_path),
        load_base_kw=10,
        load_model="constant",
    )

    run_directory = run_simulation(config)
    validation = validate_simulation_run(run_directory)

    assert validation["status"] == "pass"
    assert not validation["failed_checks"]
    checks = {item["id"]: item for item in validation["checks"]}
    assert checks["reactive_power_balance"]["status"] == "not_applicable"
    assert checks["thermal_constraints_valid_ratings_only"]["status"] == "not_applicable"


def test_islanding_results_keep_renewable_and_battery_dispatch_consistent(
    tmp_path: Path,
) -> None:
    config = load_config(
        "configs/experiments/scenarios/ieee33-grid-outage-islanding.yaml"
    ).model_copy(update={"output_directory": str(tmp_path)})

    run_directory = run_simulation(config)
    dispatch_rows = _read_rows(run_directory / "source_dispatch.csv")
    timeseries_rows = _read_rows(run_directory / "timeseries.csv")
    validation = json.loads((run_directory / "validation.json").read_text())

    for row in dispatch_rows:
        for source in ("pv", "wind"):
            available = float(row[f"{source}_available_kw"])
            used = float(row[f"{source}_used_kw"])
            curtailed = float(row[f"{source}_curtailed_kw"])
            assert 0.0 <= used <= available
            assert used + curtailed == pytest.approx(available)

    battery = config.battery_devices[0].component_spec()
    soc = battery.resolved_initial_soc()
    timestep_hours = config.timestep_minutes / 60
    for row in timeseries_rows:
        power_kw = float(row["battery_power_kw"])
        energy_kwh = battery.energy_after_self_discharge_kwh(
            soc * battery.capacity_kwh, timestep_hours
        )
        if power_kw >= 0:
            energy_kwh -= power_kw * timestep_hours / battery.discharge_efficiency
        else:
            energy_kwh += battery.charge_efficiency * abs(power_kw) * timestep_hours
        soc = energy_kwh / battery.capacity_kwh
        assert float(row["battery_soc"]) == pytest.approx(soc)

    checks = {item["id"]: item for item in validation["checks"]}
    assert checks["active_power_balance"]["status"] == "pass"
    assert checks["renewable_availability_curtailment"]["status"] == "pass"
    assert checks["battery_soc_energy_balance"]["status"] == "pass"


def test_optimizer_evaluates_dispatch_candidates_with_ieee33_ac_constraints(tmp_path: Path) -> None:
    config = SimulationConfig(
        environment="ieee33",
        duration_hours=1,
        timestep_minutes=60,
        random_seed=4,
        load_base_kw=100,
        load_model="constant",
        output_directory=str(tmp_path),
        ems="optimization",
        optimization_algorithm="pso",
        optimization_population_size=4,
        optimization_iterations=1,
        optimization_horizon_steps=1,
        optimization_ac_network_constraints=True,
        battery={
            "bus": 18,
            "capacity_kwh": 100,
            "max_charge_power_kw": 50,
            "max_discharge_power_kw": 50,
            "charge_efficiency": 0.95,
            "discharge_efficiency": 0.95,
            "min_soc": 0.1,
            "max_soc": 0.9,
            "initial_soc": 0.5,
        },
        min_voltage_pu=0.5,
        max_voltage_pu=1.5,
    )

    run_directory = run_simulation(config)
    records = json.loads((run_directory / "optimization.json").read_text())

    names = records[0]["constraint_names"]
    assert "ac_power_flow_convergence" in names
    assert "ac_thermal_overload_fraction" in names
    assert len(records[0]["constraint_values"]) == len(names)


def test_ac_reconfiguration_optimizer_selects_and_reports_switch_actions(tmp_path: Path) -> None:
    config = SimulationConfig(
        environment="ieee33",
        duration_hours=1,
        timestep_minutes=60,
        random_seed=5,
        output_directory=str(tmp_path),
        min_voltage_pu=0.8,
        max_voltage_pu=1.05,
        switching={
            "enabled": True,
            "permitted_topology": "meshed",
            "optimize_network": True,
            "candidate_switch_ids": ["tie_33", "tie_34", "tie_35", "tie_36", "tie_37"],
        },
    )

    run_directory = run_simulation(config)
    rows = _read_rows(run_directory / "power_flow.csv")

    assert rows
    assert "switch_optimizer_actions" in rows[0]
    assert any(json.loads(row["switch_optimizer_actions"]) for row in rows)


def test_rule_based_simulation_respects_soc_and_interval_energy_balance() -> None:
    battery = BatterySpec(
        capacity_kwh=10,
        max_charge_power_kw=5,
        max_discharge_power_kw=5,
        charge_efficiency=0.9,
        discharge_efficiency=0.9,
        min_soc=0.1,
        max_soc=0.9,
    )
    inputs = MicrogridInput(
        load_kw=(10.0, 10.0),
        renewable_generation_kw=(0.0, 20.0),
        timestep_hours=1.0,
        pv_generation_kw=(0.0, 20.0),
        wind_generation_kw=(0.0, 0.0),
        battery=battery,
        initial_soc=0.5,
    )

    result = TimeSeriesMicrogridSimulator().simulate(inputs)

    assert len(result.grid_import_kw) == 2
    assert all(battery.min_soc <= soc <= battery.max_soc for soc in result.battery_soc)
    assert result.battery_soc == pytest.approx((0.1, 0.55))
    for step, battery_power in enumerate(result.battery_power_kw):
        previous_soc = inputs.initial_soc if step == 0 else result.battery_soc[step - 1]
        energy_change = (
            max(0.0, -battery_power) * battery.charge_efficiency
            - max(0.0, battery_power) / battery.discharge_efficiency
        ) * inputs.timestep_hours / battery.capacity_kwh
        assert result.battery_soc[step] == pytest.approx(previous_soc + energy_change)
    assert max(abs(value) for value in result.power_balance_error_kw) < 1e-8


def test_cli_runs_overrides_and_resolves_saved_summary(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["network", "list"]) == 0
    assert "ieee33" in capsys.readouterr().out
    assert main(["network", "validate", "--case", "unknown"]) == 2
    assert "unknown network case" in capsys.readouterr().out

    assert main(
        [
            "simulate",
            "--config",
            "examples/standalone.yaml",
            "--duration",
            "30m",
            "--timestep",
            "5m",
            "--output-dir",
            str(tmp_path),
        ]
    ) == 0
    run_directory = resolve_run("latest", tmp_path)
    assert len(_read_rows(run_directory / "timeseries.csv")) == 6
    assert main(["results", "summary", "--run", "latest", "--results-dir", str(tmp_path)]) == 0
    assert "interval_count" in capsys.readouterr().out


def test_fixed_seed_rule_based_runs_are_identical(tmp_path: Path) -> None:
    base = load_config("examples/ieee33-smoke.yaml")
    first = run_simulation(base.model_copy(update={"output_directory": str(tmp_path / "first")}))
    second = run_simulation(base.model_copy(update={"output_directory": str(tmp_path / "second")}))
    assert (first / "timeseries.csv").read_bytes() == (second / "timeseries.csv").read_bytes()


def test_ieee33_smoke_persists_power_flow_and_regenerates_plots(tmp_path: Path) -> None:
    base_config = load_config("examples/ieee33-smoke.yaml")
    config = base_config.model_copy(
        update={"output_directory": str(tmp_path)}
    )
    profiles = synthetic_profiles(base_config)
    assert max(profiles["pv_kw"]) > 0
    assert max(profiles["wind_kw"]) > 0
    run_directory = run_simulation(config, source_config="examples/ieee33-smoke.yaml")

    expected_files = (
        "configuration.json",
        "metadata.json",
        "summary.json",
        "timeseries.csv",
        "source_dispatch.csv",
        "load_results.csv",
        "network_results.csv",
        "bus_voltages.csv",
        "line_loadings.csv",
        "power_flow.csv",
        "violations.csv",
        "execution.log",
        "simulation.log",
    )
    assert all((run_directory / name).is_file() for name in expected_files)
    assert len(_read_rows(run_directory / "timeseries.csv")) == 12
    assert len(_read_rows(run_directory / "bus_voltages.csv")) == 33 * 12
    assert len(_read_rows(run_directory / "line_loadings.csv")) == 37 * 12
    branch_rows = _read_rows(run_directory / "line_loadings.csv")
    assert {
        "branch_id", "current_a", "rated_current_a", "loading_unavailable_reason",
        "relative_current_utilization_percent",
    } <= set(branch_rows[0])
    assert all(float(row["current_a"]) >= 0 for row in branch_rows)
    assert all(row["loading_percent"] == "" for row in branch_rows)
    assert "current_a" in _read_rows(run_directory / "network_results.csv")[0]
    flow_rows = _read_rows(run_directory / "power_flow.csv")
    assert len(flow_rows) == 12
    assert all(row["converged"] == "True" for row in flow_rows)

    metadata = json.loads((run_directory / "metadata.json").read_text(encoding="utf-8"))
    summary = json.loads((run_directory / "summary.json").read_text(encoding="utf-8"))
    assert metadata["schema_version"] == "gridtwin.simulation.v2"
    assert metadata["random_seed"] == 1729
    assert metadata["software_versions"]["pandapower"]
    assert metadata["network_benchmark"]["base_mva"] == 10.0
    assert summary["power_flow"]["converged_intervals"] == 12
    assert summary["power_flow"]["all_intervals_assessed"] is True
    assert isinstance(summary["power_flow"]["network_constraints_feasible_on_converged_intervals"], bool)
    assert summary["power_flow"]["voltage_deviation_pu"] is not None
    assert summary["power_flow"]["active_losses_kwh"] > 0
    assert summary["power_flow"]["branches_with_valid_thermal_ratings"] == 0
    assert summary["power_flow"]["branches_without_valid_thermal_ratings"] == 37
    assert summary["power_flow"]["thermal_overload_events"] is None
    assert len(summary["power_flow"]["branch_metrics"]) == 37
    assert summary["power_flow"]["branch_metrics"][0]["loading_percent"] is None
    last_snapshot_first_line = branch_rows[-37]
    assert summary["power_flow"]["branch_metrics"][0]["current_a"] == pytest.approx(
        float(last_snapshot_first_line["current_a"])
    )
    assert summary["power_flow"]["line_overload_intervals"] is None
    assert summary["load_priority"]["total_unserved_energy_kwh"] >= 0
    assert summary["power_balance_feasible"] is True
    assert (run_directory / "plots" / "power_balance.png").is_file()

    plots = generate_simulation_plots(run_directory)
    assert len(plots) == 27
    assert all(path.is_file() and path.stat().st_size > 0 for path in plots)
    assert {path.name for path in plots} >= {
        "grid_import_export.png",
        "per_load_served_fraction.png",
        "per_load_unserved_energy.png",
        "branch_loading.png",
        "reactive_power_dispatch.png",
        "topology_changes.png",
        "demand_served.png",
        "source_generation_mix.png",
        "battery_charge_discharge.png",
        "renewable_availability_utilization.png",
        "branch_power_flows.png",
        "constraint_violations.png",
        "branch_currents.png",
        "relative_current_utilization.png",
        "network_branch_current_map.png",
        "network_branch_loading_map.png",
    }


def test_failed_power_flow_interval_is_saved_and_plotting_continues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_power_flow(self: object, inputs: object, config: object) -> None:
        raise PowerFlowConvergenceError(0, "forced test failure")

    monkeypatch.setattr(PandapowerIEEE33Simulator, "simulate", fail_power_flow)
    config = load_config("examples/ieee33-smoke.yaml").model_copy(
        update={"duration_hours": 5 / 60, "output_directory": str(tmp_path)}
    )

    run_directory = run_simulation(config)
    flow_row = _read_rows(run_directory / "power_flow.csv")[0]
    summary = json.loads((run_directory / "summary.json").read_text(encoding="utf-8"))
    assert flow_row["converged"] == "False"
    assert flow_row["constraint_feasible"] == "unknown"
    assert "forced test failure" in flow_row["failure_reason"]
    assert summary["power_flow"]["failed_intervals"] == [0]
    assert summary["power_flow"]["network_constraints_feasible_on_converged_intervals"] is None
    assert len(generate_simulation_plots(run_directory)) == 27


def test_optimizer_algorithm_override_is_executed_and_recorded(tmp_path: Path) -> None:
    assert main(
        [
            "simulate",
            "--config",
            "examples/ieee33-smoke.yaml",
            "--duration",
            "5m",
            "--timestep",
            "5m",
            "--ems",
            "optimization",
            "--algorithm",
            "pso",
            "--convergence-patience",
            "2",
            "--convergence-tolerance",
            "1e12",
            "--convergence-min-generations",
            "2",
            "--diversity-tolerance",
            "1e-6",
            "--output-dir",
            str(tmp_path),
        ]
    ) == 0
    run_directory = resolve_run("latest", tmp_path)
    metadata = json.loads((run_directory / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["ems"]["name"] == "optimization"
    assert metadata["ems"]["algorithm"] == "pso"
    assert metadata["ems"]["population_size"] == 12
    assert metadata["ems"]["horizon_steps"] == 3
    assert metadata["ems"]["convergence_patience"] == 2
    assert metadata["ems"]["convergence_tolerance"] == 1e12
    assert metadata["ems"]["convergence_min_generations"] == 2
    assert metadata["ems"]["diversity_tolerance"] == 1e-6
    assert metadata["ems"]["profile_assumption"] == "persistence"
    optimization = json.loads((run_directory / "optimization.json").read_text(encoding="utf-8"))
    assert len(optimization) == 1
    assert optimization[0]["seed"] == metadata["random_seed"]
    assert optimization[0]["runtime_seconds"] >= 0
    assert optimization[0]["optimizer_parameters"]["population_size"] == 12
    assert optimization[0]["convergence_history"]
    assert optimization[0]["feasibility_rate"] == 1.0
    assert optimization[0]["termination_reason"] == "convergence_tolerance_reached"
    assert optimization[0]["converged"] is True
    assert optimization[0]["iterations_executed"] == 2
    assert optimization[0]["stopping_generation"] == 2
    assert optimization[0]["candidate_diagnostics"]["per_generation"]


def test_islanding_without_grid_former_writes_failure_record(tmp_path: Path) -> None:
    config = SimulationConfig(
        environment="ieee33", duration_hours=5 / 60, timestep_minutes=5,
        random_seed=5, output_directory=str(tmp_path),
        grid=GridRunConfig(
            events=(GridEventConfig(time="00:00", action="disconnect"),),
        ),
    )
    with pytest.raises(OperatingModeError, match="no available grid-forming source"):
        run_simulation(config)
    failure_path = next(tmp_path.iterdir()) / "failure.json"
    failure = json.loads(failure_path.read_text(encoding="utf-8"))
    assert failure["kind"] == "operating_mode"
    assert failure["step"] == 0


def test_failed_restoration_is_visible_in_saved_topology_results(tmp_path: Path) -> None:
    config = SimulationConfig(
        environment="ieee33", duration_hours=5 / 60, timestep_minutes=5,
        random_seed=5, output_directory=str(tmp_path),
        grid=GridRunConfig(
            faults=(FaultEventConfig(time="00:00", kind="branch_outage", target_id="line_05"),),
        ),
        min_voltage_pu=0.5, max_voltage_pu=1.5,
    )
    run_directory = run_simulation(config)
    flow = _read_rows(run_directory / "power_flow.csv")[0]
    assert flow["topology_valid"] == "False"
    assert "islands" in flow["topology_errors"]
    assert json.loads(flow["connected_buses"])
    assert int(flow["island_count"]) > 1
    row = _read_rows(run_directory / "timeseries.csv")[0]
    assert "line_05" in row["fault_events"]
