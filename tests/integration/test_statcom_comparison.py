from __future__ import annotations

import csv
import json
from pathlib import Path

import pandas as pd
import pytest

from gridtwin.cli import main
from gridtwin.core.config import SimulationConfig, load_config
from gridtwin.experiments.statcom_comparison import (
    _case_data,
    _case_metrics,
    run_statcom_comparison,
)


SCENARIO = "configs/experiments/scenarios/ieee33-reactive-support.yaml"


def _case_run(case: str, experiment: Path) -> Path:
    metadata = json.loads((experiment / "metadata.json").read_text(encoding="utf-8"))
    return experiment / metadata["case_run_directories"][case]


def test_statcom_comparison_cli_exports_solved_results_and_plots(tmp_path: Path) -> None:
    assert main(
        [
            "statcom-comparison",
            "--scenario",
            "ieee33-reactive-support",
            "--duration",
            "15m",
            "--timestep",
            "15m",
            "--seed",
            "1729",
            "--output-dir",
            str(tmp_path / "comparison"),
        ]
    ) == 0
    experiment = next((tmp_path / "comparison").iterdir())
    metadata = json.loads((experiment / "metadata.json").read_text(encoding="utf-8"))
    summary = json.loads(
        (experiment / "comparison_summary.json").read_text(encoding="utf-8")
    )
    assert metadata["status"] == "completed"
    assert metadata["input_configs_match_except_statcom_and_output_directory"]
    assert metadata["random_seed"] == 1729

    off_run = _case_run("statcom_off", experiment)
    on_run = _case_run("statcom_on", experiment)
    off_flow = pd.read_csv(off_run / "power_flow.csv")
    on_flow = pd.read_csv(on_run / "power_flow.csv")
    assert off_flow["converged"].all()
    assert on_flow["converged"].all()

    q_data = pd.read_csv(experiment / "reactive_power.csv")
    off_statcom = q_data.loc[
        (q_data["case"] == "statcom_off") & (q_data["device_kind"] == "statcom")
    ]
    on_statcom = q_data.loc[
        (q_data["case"] == "statcom_on") & (q_data["device_kind"] == "statcom")
    ]
    assert not off_statcom["enabled"].astype(bool).any()
    assert off_statcom["q_kvar"].tolist() == [0.0]
    assert on_statcom["enabled"].astype(bool).all()
    assert on_statcom["q_kvar"].abs().max() > 0
    assert (on_statcom["q_kvar"] >= on_statcom["q_min_kvar"] - 1e-6).all()
    assert (on_statcom["q_kvar"] <= on_statcom["q_max_kvar"] + 1e-6).all()

    voltage_data = pd.read_csv(experiment / "bus_voltage_profiles.csv")
    raw_voltage = pd.read_csv(on_run / "bus_voltages.csv")
    exported_bus_18 = voltage_data.loc[
        (voltage_data["case"] == "statcom_on")
        & (voltage_data["step"] == 0)
        & (voltage_data["bus"] == 18),
        "voltage_pu",
    ].iloc[0]
    solved_bus_18 = raw_voltage.loc[
        (raw_voltage["step"] == 0) & (raw_voltage["bus"] == 18), "voltage_pu"
    ].iloc[0]
    assert exported_bus_18 == pytest.approx(solved_bus_18)

    for case, run in (("statcom_off", off_run), ("statcom_on", on_run)):
        flow = pd.read_csv(run / "power_flow.csv")
        lines = pd.read_csv(run / "line_loadings.csv")
        for row in flow.loc[flow["converged"]].to_dict("records"):
            line_loss = lines.loc[lines["step"] == row["step"], "reactive_loss_kvar"].sum()
            assert row["reactive_losses_kvar"] == pytest.approx(line_loss)
            source_q = q_data.loc[
                (q_data["case"] == case)
                & (q_data["step"] == row["step"])
                & (q_data["entry_type"] == "supply"),
                "q_kvar",
            ].sum()
            load_q = q_data.loc[
                (q_data["case"] == case)
                & (q_data["step"] == row["step"])
                & (q_data["entry_type"] == "demand"),
                "q_kvar",
            ].sum()
            loss_q = q_data.loc[
                (q_data["case"] == case)
                & (q_data["step"] == row["step"])
                & (q_data["entry_type"] == "loss"),
                "q_kvar",
            ].sum()
            assert source_q - load_q - loss_q == pytest.approx(
                row["reactive_power_balance_residual_kvar"], abs=1e-3
            )

    assert summary["metrics"]["statcom_on"]["power_flow_convergence_failures"] == 0
    with (experiment / "comparison_summary.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        assert {"metric", "unit", "statcom_off", "statcom_on", "on_minus_off"} <= set(
            next(csv.DictReader(stream)).keys()
        )
    assert {
        "bus_voltage_initial.png",
        "bus_voltage_peak_demand.png",
        "bus_voltage_minimum_voltage.png",
        "bus_voltage_final.png",
        "voltage_extremes_over_time.png",
        "voltage_deviation_over_time.png",
        "statcom_reactive_output.png",
        "reactive_power_balance.png",
        "reactive_power_losses.png",
    } <= {path.name for path in (experiment / "comparison_plots").glob("*.png")}
    assert (experiment / "profile_snapshots.json").is_file()


def test_zero_q_statcom_has_no_effect_and_repeated_runs_are_reproducible(
    tmp_path: Path,
) -> None:
    config = load_config(SCENARIO)
    zero_q_statcoms = tuple(
        item.model_copy(update={"mode": "fixed_q", "q_setpoint_kvar": 0.0})
        for item in config.statcoms
    )
    config = config.model_copy(
        update={
            "duration_hours": 0.25,
            "timestep_minutes": 15,
            "statcoms": zero_q_statcoms,
        }
    )
    first = run_statcom_comparison(
        config,
        output_directory=tmp_path / "first",
        source_config=SCENARIO,
    )
    second = run_statcom_comparison(
        config,
        output_directory=tmp_path / "second",
        source_config=SCENARIO,
    )
    voltage = pd.read_csv(first / "bus_voltage_profiles.csv")
    off_values = voltage.loc[voltage["case"] == "statcom_off", "voltage_pu"]
    on_values = voltage.loc[voltage["case"] == "statcom_on", "voltage_pu"]
    assert off_values.tolist() == pytest.approx(on_values.tolist())
    q_data = pd.read_csv(first / "reactive_power.csv")
    enabled_q = q_data.loc[
        (q_data["case"] == "statcom_on")
        & (q_data["device_kind"] == "statcom"),
        "q_kvar",
    ]
    assert enabled_q.tolist() == pytest.approx([0.0])

    first_off = _case_run("statcom_off", first)
    second_off = _case_run("statcom_off", second)
    first_on = _case_run("statcom_on", first)
    second_on = _case_run("statcom_on", second)
    for filename in ("timeseries.csv", "power_flow.csv", "bus_voltages.csv"):
        assert (first_off / filename).read_bytes() == (second_off / filename).read_bytes()
        assert (first_on / filename).read_bytes() == (second_on / filename).read_bytes()


def test_nonconverged_snapshots_remain_missing_and_are_counted(tmp_path: Path) -> None:
    config = SimulationConfig.model_validate(
        {
            "environment": "ieee33",
            "duration_hours": 0.5,
            "timestep_minutes": 15,
            "random_seed": 1,
            "statcoms": [
                {
                    "id": "test_statcom",
                    "bus": 18,
                    "rated_reactive_power_kvar": 100,
                    "min_reactive_power_kvar": -50,
                    "max_reactive_power_kvar": 100,
                    "mode": "fixed_q",
                    "q_setpoint_kvar": 50,
                }
            ],
        }
    )
    run = tmp_path / "fake_run"
    run.mkdir()
    pd.DataFrame(
        [
            {
                "step": 0,
                "time_hours": 0.0,
                "converged": True,
                "reactive_dispatch": json.dumps(
                    [
                        {
                            "device_id": "test_statcom",
                            "device_kind": "statcom",
                            "applied_reactive_kvar": 50.0,
                        }
                    ]
                ),
                "grid_reactive_exchange_kvar": 100.0,
                "reactive_losses_kvar": 10.0,
                "reactive_power_balance_residual_kvar": 0.0,
                "constraint_violations": json.dumps(
                    [{"kind": "grid_forming_reactive_limit"}]
                ),
            },
            {
                "step": 1,
                "time_hours": 0.25,
                "converged": False,
                "reactive_dispatch": "[]",
                "grid_reactive_exchange_kvar": None,
                "reactive_losses_kvar": None,
                "reactive_power_balance_residual_kvar": None,
                "constraint_violations": "[]",
            },
        ]
    ).to_csv(run / "power_flow.csv", index=False)
    pd.DataFrame(
        [
            {
                "step": step,
                "time_hours": step * 0.25,
                "bus": bus,
                "voltage_pu": 0.98,
                "in_service": True,
                "reactive_load_kvar": 1.0,
            }
            for step in (0,)
            for bus in range(1, 34)
        ]
    ).to_csv(run / "bus_voltages.csv", index=False)
    pd.DataFrame(
        [
            {
                "step": 0,
                "time_hours": 0.0,
                "load_kw": 100.0,
                "conventional_generator_reactive_kvar": 0.0,
            },
            {
                "step": 1,
                "time_hours": 0.25,
                "load_kw": 100.0,
                "conventional_generator_reactive_kvar": 0.0,
            },
        ]
    ).to_csv(run / "timeseries.csv", index=False)

    voltage, reactive, series = _case_data(
        run,
        case="statcom_on",
        config=config,
        configured_statcoms=config.statcoms,
    )
    metrics = _case_metrics(
        voltage,
        reactive,
        series,
        config=config,
        configured_statcoms=config.statcoms,
    )
    failed_voltage = voltage.loc[voltage["step"] == 1, "voltage_pu"]
    failed_q = reactive.loc[(reactive["step"] == 1), "q_kvar"]
    assert failed_voltage.isna().all()
    assert failed_q.isna().all()
    assert metrics["power_flow_convergence_failures"] == 1
    assert metrics["reactive_power_limit_violations"] == 1
    assert metrics["statcom_reactive_limit_violations"] == 0
