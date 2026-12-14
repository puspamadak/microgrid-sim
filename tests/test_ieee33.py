from math import isfinite

import pytest
import pandapower as pp
from pandapower.powerflow import LoadflowNotConverged

from gridtwin.networks.ieee33 import (
    IEEE33Config,
    NetworkInput,
    PowerFlowConvergenceError,
    PandapowerIEEE33Simulator,
    PVConfig,
    load_ieee33_config,
)


def test_case33bw_reference_ac_power_flow() -> None:
    config = load_ieee33_config("examples/ieee33-base.yaml")
    result = PandapowerIEEE33Simulator().simulate(NetworkInput(), config)

    assert result.converged
    assert result.feasible
    assert len(result.snapshots) == 1
    snapshot = result.snapshots[0]
    assert len(snapshot.buses) == 33
    assert len(snapshot.lines) == 37
    assert sum(line.in_service for line in snapshot.lines) == 32
    minimum_voltage = min(snapshot.buses, key=lambda bus: bus.voltage_pu)
    maximum_voltage = max(snapshot.buses, key=lambda bus: bus.voltage_pu)
    assert minimum_voltage.bus == 18
    assert minimum_voltage.voltage_pu == pytest.approx(0.913090, abs=0.002)
    assert minimum_voltage.voltage_angle_degree == pytest.approx(-0.495063, abs=0.002)
    assert maximum_voltage.bus == 1
    assert maximum_voltage.voltage_pu == pytest.approx(1.0, abs=0.001)
    assert snapshot.total_active_losses_kw == pytest.approx(202.7, rel=0.01)
    assert snapshot.total_reactive_losses_kvar == pytest.approx(135.141, rel=0.01)
    assert all(isfinite(bus.voltage_angle_degree) for bus in snapshot.buses)
    assert all(line.loading_percent is not None for line in snapshot.lines)
    assert all(line.active_loss_kw >= 0 for line in snapshot.lines)


def test_yaml_der_profiles_run_independent_ac_snapshots() -> None:
    config = load_ieee33_config("examples/ieee33-network.yaml")
    result = PandapowerIEEE33Simulator().simulate(NetworkInput(), config)

    assert len(result.snapshots) == 3
    assert [snapshot.step for snapshot in result.snapshots] == [0, 1, 2]
    assert all(len(snapshot.buses) == 33 for snapshot in result.snapshots)
    assert all(len(snapshot.lines) == 37 for snapshot in result.snapshots)
    assert len({snapshot.total_active_losses_kw for snapshot in result.snapshots}) == 3
    assert result.bus_voltage_pu == tuple(bus.voltage_pu for bus in result.snapshots[-1].buses)
    assert any(
        violation.kind == "thermal_overload"
        for snapshot in result.snapshots
        for violation in snapshot.constraint_violations
    )
    assert not result.feasible


def test_config_rejects_misaligned_profiles() -> None:
    with pytest.raises(ValueError, match="match the longest profile"):
        IEEE33Config(
            load_scale=(1.0, 0.8),
            pv=(PVConfig(bus=18, generation_kw=(0.0, 100.0, 0.0)),),
        )


def test_nonconvergent_power_flow_reports_profile_step(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_power_flow(*args: object, **kwargs: object) -> None:
        raise LoadflowNotConverged("forced test failure")

    monkeypatch.setattr(pp, "runpp", fail_power_flow)
    config = load_ieee33_config("examples/ieee33-network.yaml")
    with pytest.raises(PowerFlowConvergenceError, match="step 0"):
        PandapowerIEEE33Simulator().simulate(NetworkInput(), config)