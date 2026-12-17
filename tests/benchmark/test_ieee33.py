from math import isfinite

import pytest
import pandapower as pp
from pandapower.powerflow import LoadflowNotConverged

from gridtwin.network.ieee33 import (
    IEEE33Config,
    NetworkInput,
    PowerFlowConvergenceError,
    PandapowerIEEE33Simulator,
    PVConfig,
    load_ieee33_config,
    SwitchingConfig,
    SwitchingEvent,
    BatteryConfig,
)
from gridtwin.simulation.operating import FaultEvent, OperatingModeError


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
    assert all(line.current_a is not None for line in snapshot.lines)
    assert all(line.loading_percent is None for line in snapshot.lines)
    assert all("placeholder" in str(line.loading_unavailable_reason) for line in snapshot.lines)
    assert all(
        violation.kind != "thermal_overload"
        for violation in snapshot.constraint_violations
    )
    assert max(
        line.relative_current_utilization_percent or 0
        for line in snapshot.lines
    ) == pytest.approx(100.0)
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
    assert result.snapshots[0].lines[0].loading_percent is not None
    assert result.snapshots[0].lines[0].rated_current_a == pytest.approx(200.0)
    assert all(line.loading_percent is None for line in result.snapshots[0].lines[1:])
    assert any(
        violation.kind == "thermal_overload"
        for snapshot in result.snapshots
        for violation in snapshot.constraint_violations
    )
    assert not result.feasible


def test_explicit_ieee33_rating_uses_actual_ac_current_for_loading() -> None:
    result = PandapowerIEEE33Simulator().simulate(
        NetworkInput(),
        IEEE33Config(
            min_voltage_pu=0.9,
            max_voltage_pu=1.1,
            line_ratings_ka=((1, 0.2),),
        ),
    )
    line = result.snapshots[0].lines[0]

    assert line.current_a == pytest.approx(
        max(line.current_from_ka, line.current_to_ka) * 1000.0
    )
    assert line.rated_current_a == pytest.approx(200.0)
    assert line.loading_percent == pytest.approx(
        line.current_a / line.rated_current_a * 100.0
    )
    assert line.rating_unavailable_reason is None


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


def test_ieee33_tie_switch_changes_and_restores_power_flow_topology() -> None:
    simulator = PandapowerIEEE33Simulator()
    base = simulator.simulate(NetworkInput(), IEEE33Config())
    switched = simulator.simulate(
        NetworkInput(),
        IEEE33Config(
            load_scale=(1.0, 1.0, 1.0), timestep_hours=5 / 60,
            switching=SwitchingConfig(
                enabled=True, permitted_topology="meshed", start_time="05:55",
                events=(SwitchingEvent("06:00", "tie_33", "close"),
                        SwitchingEvent("06:05", "tie_33", "open")),
            ),
        ),
    )
    first, closed, restored = switched.snapshots
    assert not first.lines[32].in_service
    assert closed.lines[32].in_service
    assert restored.lines[32].in_service is False
    assert closed.lines[32].active_loss_kw >= 0
    assert closed.switch_states == (("sectionalizing_5_6", True), ("tie_33", True),
                                    ("tie_34", False), ("tie_35", False),
                                    ("tie_36", False), ("tie_37", False))
    assert restored.total_active_losses_kw == pytest.approx(base.total_losses_kw)
    assert [snapshot.switching_cost for snapshot in switched.snapshots] == [0, 0, 0]


def test_ieee33_base_topology_has_32_closed_and_five_open_branches() -> None:
    result = PandapowerIEEE33Simulator().simulate(NetworkInput(), IEEE33Config())
    assert sum(line.in_service for line in result.snapshots[0].lines) == 32
    assert result.snapshots[0].topology_valid
    assert result.snapshots[0].switch_states[1] == ("tie_33", False)


def test_scheduled_make_before_break_switching_sequence() -> None:
    result = PandapowerIEEE33Simulator().simulate(
        NetworkInput(),
        IEEE33Config(
            load_scale=(1.0, 1.0, 1.0), timestep_hours=5 / 60,
            switching=SwitchingConfig(
                enabled=True, permitted_topology="meshed", start_time="05:55",
                operation_cost=2.5,
                events=(SwitchingEvent("06:00", "tie_33", "close"),
                        SwitchingEvent("06:05", "sectionalizing_5_6", "open")),
            ),
        ),
    )
    initial, make_before_break, final = result.snapshots
    assert not initial.lines[32].in_service
    assert make_before_break.lines[32].in_service
    assert make_before_break.topology_valid
    assert final.lines[4].in_service is False
    assert final.lines[32].in_service
    assert final.topology_valid
    assert make_before_break.switching_cost == 2.5
    assert final.switching_cost == 2.5


def test_islanded_power_flow_uses_explicit_grid_forming_source() -> None:
    config = IEEE33Config(
        min_voltage_pu=0.5, max_voltage_pu=1.5, load_scale=(0.1,),
        pv=(PVConfig(18, (500.0,), grid_forming=True),), grid_available=(False,),
    )
    result = PandapowerIEEE33Simulator().simulate(NetworkInput(), config)
    assert result.converged
    assert result.snapshots[0].topology_valid
    assert not any(
        item.kind == "grid_forming_source_limit"
        for item in result.snapshots[0].constraint_violations
    )


def test_islanded_power_flow_rejects_implicit_utility_slack() -> None:
    with pytest.raises(OperatingModeError, match="no available grid-forming"):
        PandapowerIEEE33Simulator().simulate(
            NetworkInput(), IEEE33Config(grid_available=(False,))
        )


def test_grid_forming_battery_can_establish_island_at_idle_setpoint() -> None:
    battery = BatteryConfig(
        bus=30, injection_kw=(0.0,), capacity_kwh=1000, initial_soc=0.8,
        grid_forming=True, max_discharge_power_kw=500, max_charge_power_kw=500,
        min_soc=0.1, state_of_charge_profile=(0.8,),
    )
    result = PandapowerIEEE33Simulator().simulate(
        NetworkInput(),
        IEEE33Config(
            min_voltage_pu=0.5, max_voltage_pu=1.5, load_scale=(0.1,),
            batteries=(battery,), grid_available=(False,),
        ),
    )
    assert result.converged
    assert result.snapshots[0].topology_valid


def test_branch_fault_can_be_isolated_and_restored_through_tie() -> None:
    config = IEEE33Config(
        min_voltage_pu=0.5, max_voltage_pu=1.5, load_scale=(0.1,),
        switching=SwitchingConfig(
            enabled=True,
            permitted_topology="radial",
            events=(SwitchingEvent("00:00", "tie_33", "close"),),
        ),
        fault_events=(FaultEvent(0, "branch_outage", "line_05"),),
    )
    result = PandapowerIEEE33Simulator().simulate(NetworkInput(), config)
    snapshot = result.snapshots[0]
    assert snapshot.lines[4].in_service is False
    assert snapshot.lines[32].in_service is True
    assert snapshot.topology_valid


def test_branch_fault_without_restoration_is_reported_as_invalid() -> None:
    with pytest.raises(OperatingModeError, match="energized electrical island"):
        result = PandapowerIEEE33Simulator().simulate(
            NetworkInput(),
            IEEE33Config(
                min_voltage_pu=0.5, max_voltage_pu=1.5, load_scale=(0.1,),
                fault_events=(FaultEvent(0, "branch_outage", "line_05"),),
            ),
        )


def test_bus_fault_is_recorded_in_network_constraints() -> None:
    result = PandapowerIEEE33Simulator().simulate(
        NetworkInput(),
        IEEE33Config(
            min_voltage_pu=0.5, max_voltage_pu=1.5, load_scale=(0.1,),
            fault_events=(FaultEvent(0, "bus_outage", "33"),),
        ),
    )
    bus = result.snapshots[0].buses[32]
    assert not bus.in_service
    assert any(item.kind == "bus_outage" and item.element == 33
               for item in result.snapshots[0].constraint_violations)
