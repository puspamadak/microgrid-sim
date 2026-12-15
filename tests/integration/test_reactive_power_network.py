from __future__ import annotations

import csv
import json
from math import sqrt
from pathlib import Path

import pytest
from pydantic import ValidationError

from gridtwin.cli import main
from gridtwin.components.inverter import InverterSpec
from gridtwin.components.statcom import VoltVarCurve
from gridtwin.core.config import SimulationConfig, load_config
from gridtwin.experiments.simulation import resolve_run, run_simulation
from gridtwin.network.custom import CustomNetworkBuilder, CustomPVSpec
from gridtwin.network.custom_power_flow import CustomNetworkSimulator
from gridtwin.network.distributed_generation import PVConfig, STATCOMConfig, WindConfig
from gridtwin.network.ieee33 import IEEE33Config, NetworkInput
from gridtwin.network.power_flow import PandapowerIEEE33Simulator
from gridtwin.network.storage import BatteryConfig


def test_ieee33_voltage_response_to_reactive_injection_and_absorption() -> None:
    sim = PandapowerIEEE33Simulator()
    base = sim.simulate(NetworkInput(), IEEE33Config())
    v18_base = base.snapshots[0].buses[17].voltage_pu

    # STATCOM reactive injection raises bus 18 voltage
    injected = sim.simulate(
        NetworkInput(),
        IEEE33Config(
            statcoms=(
                STATCOMConfig(
                    bus=18,
                    q_injection_kvar=(150.0,),
                    rated_reactive_power_kvar=200.0,
                    mode="fixed_q",
                ),
            )
        ),
    )
    v18_inj = injected.snapshots[0].buses[17].voltage_pu
    assert v18_inj > v18_base
    # Controllable shunt limitation: realized Q scales with V^2 (< 150 kvar when V < 1.0)
    statcom_res = injected.snapshots[0].reactive_dispatch[0]
    assert 0.0 < statcom_res.applied_reactive_kvar < 150.0
    assert statcom_res.applied_reactive_kvar == pytest.approx(150.0 * (v18_inj**2), rel=1e-4)

    # STATCOM reactive absorption lowers bus 18 voltage
    absorbed = sim.simulate(
        NetworkInput(),
        IEEE33Config(
            statcoms=(
                STATCOMConfig(
                    bus=18,
                    q_injection_kvar=(-150.0,),
                    rated_reactive_power_kvar=200.0,
                    mode="fixed_q",
                ),
            )
        ),
    )
    v18_abs = absorbed.snapshots[0].buses[17].voltage_pu
    assert v18_abs < v18_base
    assert absorbed.snapshots[0].reactive_dispatch[0].applied_reactive_kvar < 0.0


def test_ieee33_statcom_voltage_regulation_and_volt_var_droop() -> None:
    sim = PandapowerIEEE33Simulator()

    # Voltage regulation mode targets 0.96 pu within rated Q limits
    regulated = sim.simulate(
        NetworkInput(),
        IEEE33Config(
            statcoms=(
                STATCOMConfig(
                    bus=18,
                    rated_reactive_power_kvar=1000.0,
                    mode="voltage_regulation",
                    voltage_setpoint_pu=0.96,
                ),
            )
        ),
    )
    assert regulated.snapshots[0].buses[17].voltage_pu == pytest.approx(0.96, abs=1e-4)

    # When rated Q is smaller than needed for 0.96 pu, STATCOM saturates at max Q
    saturated = sim.simulate(
        NetworkInput(),
        IEEE33Config(
            statcoms=(
                STATCOMConfig(
                    bus=18,
                    rated_reactive_power_kvar=100.0,
                    mode="voltage_regulation",
                    voltage_setpoint_pu=0.96,
                ),
            )
        ),
    )
    assert saturated.snapshots[0].buses[17].voltage_pu < 0.96
    assert saturated.snapshots[0].reactive_dispatch[0].applied_reactive_kvar == pytest.approx(100.0, rel=1e-4)

    # Volt-Var droop boosts low bus 18 voltage using PV inverter + STATCOM
    droop = sim.simulate(
        NetworkInput(),
        IEEE33Config(
            pv=(
                PVConfig(
                    bus=18,
                    generation_kw=(200.0,),
                    inverter=InverterSpec(apparent_power_kva=250.0, min_power_factor=0.8),
                    reactive_control_mode="volt_var",
                    volt_var_curve=VoltVarCurve(0.94, 0.98, 1.02, 1.06),
                ),
            ),
            batteries=(
                BatteryConfig(
                    bus=30,
                    injection_kw=(50.0,),
                    capacity_kwh=200.0,
                    inverter=InverterSpec(
                        apparent_power_kva=100.0,
                        min_power_factor=0.8,
                        allow_reactive_at_zero_active_power=True,
                    ),
                    reactive_control_mode="volt_var",
                ),
            ),
            statcoms=(
                STATCOMConfig(
                    bus=18,
                    rated_reactive_power_kvar=200.0,
                    mode="volt_var_droop",
                ),
            ),
        ),
    )
    base_v18 = sim.simulate(NetworkInput(), IEEE33Config()).snapshots[0].buses[17].voltage_pu
    assert droop.snapshots[0].buses[17].voltage_pu > base_v18
    for item in droop.snapshots[0].reactive_dispatch:
        assert item.q_min_kvar - 1e-6 <= item.applied_reactive_kvar <= item.q_max_kvar + 1e-6


def test_custom_network_enforces_inverter_capability_and_statcom_modes() -> None:
    builder = CustomNetworkBuilder(min_voltage_pu=0.85, max_voltage_pu=1.10)
    source = builder.add_bus("source", 12.66)
    feeder = builder.add_bus("feeder", 12.66)
    builder.set_external_grid(source)
    builder.add_line(
        source,
        feeder,
        length_km=2.0,
        resistance_ohm_per_km=0.5,
        reactance_ohm_per_km=0.4,
        max_current_ka=0.3,
    )
    builder.add_load(feeder, 400.0, reactive_power_kvar=200.0, name="feeder-load")
    builder.add_pv(
        feeder,
        CustomPVSpec(
            active_power_kw=90.0,
            reactive_power_kvar=80.0,
            inverter=InverterSpec(
                apparent_power_kva=100.0,
                min_power_factor=0.6,
                priority_mode="reactive_priority",
            ),
            reactive_control_mode="fixed_q",
        ),
    )
    builder.add_statcom(
        feeder,
        (0.0, 100.0),
        rated_reactive_power_kvar=120.0,
        mode="volt_var_droop",
    )

    network = builder.build()
    result = CustomNetworkSimulator().simulate(network)
    assert result.converged
    pv_dispatch = result.snapshots[0].reactive_dispatch[0]
    assert pv_dispatch.applied_reactive_kvar == pytest.approx(80.0)
    assert sqrt(pv_dispatch.active_power_kw**2 + pv_dispatch.applied_reactive_kvar**2) <= 100.0 + 1e-6
    assert pv_dispatch.curtailed_active_kw == pytest.approx(30.0)


def test_ieee33_statcom_ramp_rate_limits_step_changes() -> None:
    sim = PandapowerIEEE33Simulator()
    result = sim.simulate(
        NetworkInput(),
        IEEE33Config(
            load_scale=(1.0, 1.0, 1.0),
            timestep_hours=0.5,
            statcoms=(
                STATCOMConfig(
                    bus=18,
                    q_injection_kvar=(0.0, 100.0, 100.0),
                    rated_reactive_power_kvar=120.0,
                    mode="fixed_q",
                    max_ramp_rate_kvar_per_hour=80.0,
                ),
            ),
        ),
    )
    # Max change per 0.5h step is 80 * 0.5 = 40 kvar
    q_steps = [snap.reactive_dispatch[0].applied_reactive_kvar for snap in result.snapshots]
    assert q_steps[0] == pytest.approx(0.0)
    assert result.snapshots[1].reactive_dispatch[0].clipped
    assert 0.0 < q_steps[1] <= 40.0 + 1e-6
    assert q_steps[2] > q_steps[1]


def test_reactive_yaml_config_runs_reproducibly_via_cli(tmp_path: Path) -> None:
    assert main(["validate-config", "examples/ieee33-reactive.yaml"]) == 0
    config = load_config("examples/ieee33-reactive.yaml")
    first = run_simulation(config.model_copy(update={"output_directory": str(tmp_path / "r1")}))
    second = run_simulation(config.model_copy(update={"output_directory": str(tmp_path / "r2")}))

    assert (first / "timeseries.csv").read_bytes() == (second / "timeseries.csv").read_bytes()
    assert (first / "power_flow.csv").read_bytes() == (second / "power_flow.csv").read_bytes()

    summary = json.loads((first / "summary.json").read_text(encoding="utf-8"))
    assert summary["power_flow"]["converged_intervals"] == config.time_steps
    assert summary["battery_self_discharge_kwh"] > 0.0
    assert summary["battery_degradation_cost"] >= 0.0

    with (first / "power_flow.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == config.time_steps
    reactive_entries = json.loads(rows[0]["reactive_dispatch"])
    assert len(reactive_entries) == 4

    # Invalid YAML configuration (non-unity Q mode without apparent_power_kva) is rejected
    with pytest.raises(ValidationError):
        SimulationConfig.model_validate(
            {
                "environment": "ieee33",
                "duration_hours": 1,
                "timestep_minutes": 60,
                "random_seed": 1,
                "pv": {
                    "bus": 18,
                    "capacity_kw": 100,
                    "reactive_control_mode": "volt_var",
                },
            }
        )

    # Optimization run with STATCOM via CLI
    assert main(
        [
            "simulate",
            "--config",
            "examples/ieee33-reactive.yaml",
            "--duration",
            "30m",
            "--timestep",
            "15m",
            "--ems",
            "optimization",
            "--algorithm",
            "pso",
            "--output-dir",
            str(tmp_path / "opt"),
        ]
    ) == 0
    opt_dir = resolve_run("latest", tmp_path / "opt")
    opt_summary = json.loads((opt_dir / "summary.json").read_text(encoding="utf-8"))
    assert opt_summary["power_flow"]["converged_intervals"] == 2
