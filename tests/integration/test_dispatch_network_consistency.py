from __future__ import annotations

import json
from dataclasses import replace

import pytest

from gridtwin.components.inverter import InverterSpec
from gridtwin.components.load import DemandResponseScheduleSpec, PriorityLoadSpec
from gridtwin.components.reactive import ReactiveDispatchResult
from gridtwin.components.statcom import STATCOMSpec
from gridtwin.core.config import DERConfig, SimulationConfig
from gridtwin.core.operating import FaultEvent, OperatingModeError
from gridtwin.core.types import MicrogridInput, SimulationResult
from gridtwin.ems.load_priority import DemandResponseResult
from gridtwin.experiments.simulation import (
    _apply_ac_interventions,
    _power_flow,
    _recovery_intervention_details,
    _synchronize_simulation_from_network,
    map_dispatch_to_network_input,
)
from gridtwin.network.base import (
    ConstraintViolation,
    NetworkInput,
    NetworkLoadProfile,
    NetworkResult,
    NetworkSolveStatus,
    PowerFlowSnapshot,
    RecoveryTerminationReason,
)
from gridtwin.network.distributed_generation import PVConfig
from gridtwin.network.ieee33 import (
    IEEE33Config,
    PandapowerIEEE33Simulator,
    PowerFlowConvergenceError,
)
from gridtwin.reporting.report import build_simulation_summary
from gridtwin.simulation.engine import TimeSeriesMicrogridSimulator


def _config(
    *,
    duration_hours: float = 1.0,
    loads: tuple[PriorityLoadSpec, ...] = (),
    pv: DERConfig | None = None,
) -> SimulationConfig:
    return SimulationConfig(
        environment="ieee33",
        duration_hours=duration_hours,
        timestep_minutes=60,
        random_seed=7,
        loads=loads,
        pv=pv,
        min_voltage_pu=0.5,
        max_voltage_pu=1.5,
    )


def test_dispatch_mapper_uses_bus_served_p_after_dr_and_scales_q() -> None:
    load = PriorityLoadSpec(
        id="clinic",
        bus=18,
        active_power_kw=100.0,
        reactive_power_kvar=75.0,
        priority_weight=100.0,
    )
    config = _config(duration_hours=2.0, loads=(load,))
    profiles = {"load_kw": (100.0, 100.0), "load_profiles_kw": ((100.0, 100.0),)}
    response = DemandResponseResult(
        load_id="clinic",
        requested_reduction_kw=20.0,
        actual_reduction_kw=20.0,
        deferred_energy_kwh=20.0,
        recovered_energy_kwh=0.0,
        unrecovered_energy_kwh=20.0,
        compensation_cost=0.0,
    )
    simulation = SimulationResult(
        grid_import_kw=(40.0, 100.0),
        grid_export_kw=(0.0, 0.0),
        unserved_load_kw=(40.0, 0.0),
        load_kw=(100.0, 100.0),
        served_load_kw=(40.0, 100.0),
        load_served_fraction=((0.5,), (1.0,)),
        load_shedding_kw=((40.0,), (0.0,)),
        demand_response_by_step=((response,), ()),
    )

    network_input = map_dispatch_to_network_input(config, profiles, simulation)

    assert network_input.replace_benchmark_loads
    assert network_input.requested_grid_import_kw == (40.0, 100.0)
    assert network_input.requested_grid_export_kw == (0.0, 0.0)
    assert network_input.load_profiles == (
        NetworkLoadProfile(
            "clinic", 18, (40.0, 100.0), (30.0, 75.0)
        ),
    )


def test_demand_response_reduction_is_separate_from_unserved_load_and_balance() -> None:
    load = PriorityLoadSpec(
        id="clinic",
        bus=18,
        active_power_kw=100.0,
        priority_weight=100.0,
        demand_response_actions=(
            DemandResponseScheduleSpec(
                action="temporary_limit",
                start_hour=0.0,
                end_hour=1.0,
                active_power_limit_kw=80.0,
            ),
        ),
    )
    simulation = TimeSeriesMicrogridSimulator().simulate(
        MicrogridInput(
            load_kw=(100.0,),
            renewable_generation_kw=(0.0,),
            timestep_hours=1.0,
            grid_import_limit_kw=80.0,
            load_specs=(load,),
            load_profiles_kw=((100.0,),),
        )
    )

    assert simulation.grid_import_kw == pytest.approx((80.0,))
    assert simulation.served_load_kw == pytest.approx((80.0,))
    assert simulation.load_shedding_kw == ((0.0,),)
    assert simulation.unserved_load_kw == pytest.approx((0.0,))
    assert simulation.power_balance_error_kw == pytest.approx((0.0,))
    assert simulation.demand_response_by_step[0][0].actual_reduction_kw == pytest.approx(20.0)

    summary = build_simulation_summary(
        _config(loads=(load,)),
        simulation,
        [],
    )
    assert summary["energy_kwh"]["served_load"] == pytest.approx(80.0)
    assert summary["energy_kwh"]["involuntary_unserved"] == pytest.approx(0.0)
    assert summary["energy_kwh"]["demand_response_reduction"] == pytest.approx(20.0)


def test_ieee33_uses_configured_non_default_bus_load_and_slack_exchange() -> None:
    network_input = NetworkInput(
        load_profiles=(
            NetworkLoadProfile("clinic", 18, (100.0,), (45.0,)),
        ),
        replace_benchmark_loads=True,
    )
    result = PandapowerIEEE33Simulator().simulate(
        network_input,
        IEEE33Config(min_voltage_pu=0.5, max_voltage_pu=1.5),
    )

    snapshot = result.snapshots[0]
    bus18 = snapshot.buses[17]
    assert bus18.active_load_kw == pytest.approx(100.0)
    assert bus18.reactive_load_kvar == pytest.approx(45.0)
    assert snapshot.buses[0].active_load_kw == pytest.approx(0.0)
    assert snapshot.grid_active_exchange_kw > 100.0
    assert snapshot.grid_reactive_exchange_kvar > 45.0


def test_ac_shedding_updates_dispatch_energy_and_network_input() -> None:
    load = PriorityLoadSpec(
        id="clinic",
        bus=18,
        active_power_kw=100.0,
        reactive_power_kvar=50.0,
        priority_weight=100.0,
        min_served_fraction=0.0,
        max_interruption_duration_hours=2.0,
    )
    config = _config(loads=(load,))
    profiles = {"load_kw": (100.0,), "load_profiles_kw": ((100.0,),)}
    simulation = SimulationResult(
        grid_import_kw=(100.0,),
        grid_export_kw=(0.0,),
        unserved_load_kw=(0.0,),
        load_kw=(100.0,),
        pv_generation_kw=(0.0,),
        wind_generation_kw=(0.0,),
        battery_power_kw=(0.0,),
        served_load_kw=(100.0,),
        pv_reactive_kvar=(0.0,),
        wind_reactive_kvar=(0.0,),
        battery_reactive_kvar=(0.0,),
        load_served_fraction=((1.0,),),
        load_shedding_kw=((0.0,),),
        demand_response_by_step=((),),
        power_balance_error_kw=(0.0,),
    )
    violating = PowerFlowSnapshot(
        step=0,
        buses=(),
        lines=(),
        total_active_losses_kw=0.0,
        total_reactive_losses_kvar=0.0,
        constraint_violations=(
            ConstraintViolation("undervoltage", 18, 0.90, 0.95, 0.05),
        ),
    )

    adjusted, changed = _apply_ac_interventions(
        config, profiles, simulation, (violating,)
    )
    network_input = map_dispatch_to_network_input(config, profiles, adjusted)
    final = _synchronize_simulation_from_network(
        config,
        profiles,
        adjusted,
        (
            replace(
                violating,
                constraint_violations=(),
                grid_active_exchange_kw=95.0,
            ),
        ),
    )

    assert changed
    assert network_input.load_profiles[0].active_power_kw == pytest.approx((95.0,))
    assert adjusted.load_shedding_kw[0][0] == pytest.approx(5.0)
    assert adjusted.load_served_fraction[0][0] == pytest.approx(0.95)
    assert final.unserved_load_kw == pytest.approx((5.0,))
    assert final.served_load_kw == pytest.approx((95.0,))
    assert final.grid_import_kw == pytest.approx((95.0,))
    assert final.power_balance_error_kw == pytest.approx((0.0,))
    assert not any(
        item.kind == "maximum_interruption_duration"
        for item in final.operating_constraint_violations
    )


def test_ac_recovery_respects_maximum_interruption_duration() -> None:
    load = PriorityLoadSpec(
        id="clinic",
        bus=18,
        active_power_kw=100.0,
        priority_weight=100.0,
        min_served_fraction=0.0,
        max_interruption_duration_hours=0.5,
    )
    config = _config(loads=(load,))
    profiles = {"load_kw": (100.0,), "load_profiles_kw": ((100.0,),)}
    simulation = SimulationResult(
        grid_import_kw=(100.0,),
        grid_export_kw=(0.0,),
        unserved_load_kw=(0.0,),
        load_kw=(100.0,),
        served_load_kw=(100.0,),
        load_served_fraction=((1.0,),),
        load_shedding_kw=((0.0,),),
    )
    violating = PowerFlowSnapshot(
        step=0,
        buses=(),
        lines=(),
        total_active_losses_kw=0.0,
        total_reactive_losses_kvar=0.0,
        constraint_violations=(
            ConstraintViolation("undervoltage", 18, 0.90, 0.95, 0.05),
        ),
    )

    adjusted, changed = _apply_ac_interventions(
        config, profiles, simulation, (violating,)
    )

    assert not changed
    assert adjusted.load_served_fraction == ((1.0,),)


def test_ac_recovery_uses_available_local_pv_before_shedding_load() -> None:
    load = PriorityLoadSpec(
        id="clinic",
        bus=18,
        active_power_kw=100.0,
        priority_weight=100.0,
    )
    config = _config(
        loads=(load,),
        pv=DERConfig(bus=18, capacity_kw=100.0),
    )
    profiles = {
        "load_kw": (100.0,),
        "load_profiles_kw": ((100.0,),),
        "pv_kw": (100.0,),
        "pv_profiles_kw": ((100.0,),),
    }
    simulation = SimulationResult(
        grid_import_kw=(80.0,),
        grid_export_kw=(0.0,),
        unserved_load_kw=(0.0,),
        load_kw=(100.0,),
        pv_generation_kw=(20.0,),
        pv_curtailed_kw=(80.0,),
        pv_generation_by_device=((20.0,),),
        wind_generation_kw=(0.0,),
        battery_power_kw=(0.0,),
        pv_reactive_kvar=(0.0,),
        wind_reactive_kvar=(0.0,),
        battery_reactive_kvar=(0.0,),
        served_load_kw=(100.0,),
        load_served_fraction=((1.0,),),
        load_shedding_kw=((0.0,),),
        power_balance_error_kw=(0.0,),
    )
    violating = PowerFlowSnapshot(
        step=0,
        buses=(),
        lines=(),
        total_active_losses_kw=0.0,
        total_reactive_losses_kvar=0.0,
        constraint_violations=(
            ConstraintViolation("undervoltage", 18, 0.89, 0.9, 0.01),
        ),
    )

    adjusted, changed = _apply_ac_interventions(
        config, profiles, simulation, (violating,)
    )
    details = _recovery_intervention_details(
        config, profiles, simulation, adjusted
    )

    assert changed
    assert adjusted.pv_generation_kw == (100.0,)
    assert adjusted.pv_generation_by_device == ((100.0,),)
    assert adjusted.pv_curtailed_kw == (0.0,)
    assert adjusted.load_served_fraction == ((1.0,),)
    assert adjusted.load_shedding_kw == ((0.0,),)
    assert details[0][0]["kind"] == "renewable_redispatch"
    assert details[0][0]["increase_kw"] == pytest.approx(80.0)

    solved = replace(
        violating,
        constraint_violations=(),
        grid_active_exchange_kw=10.0,
        reactive_dispatch=(
            ReactiveDispatchResult(
                device_id="pv_1",
                device_kind="pv",
                bus=18,
                active_power_kw=90.0,
                curtailed_active_kw=10.0,
                requested_reactive_kvar=0.0,
                applied_reactive_kvar=0.0,
                q_min_kvar=0.0,
                q_max_kvar=0.0,
                clipped=True,
                reason="inverter_limit",
            ),
        ),
    )
    synchronized = _synchronize_simulation_from_network(
        config, profiles, adjusted, (solved,)
    )

    assert synchronized.pv_generation_kw == (90.0,)
    assert synchronized.pv_generation_by_device == ((90.0,),)
    assert synchronized.pv_curtailed_kw == (10.0,)
    assert synchronized.grid_import_kw == (10.0,)
    assert synchronized.power_balance_error_kw == pytest.approx((0.0,))


def test_network_result_separates_convergence_from_feasibility() -> None:
    violation = ConstraintViolation("undervoltage", 18, 0.90, 0.95, 0.05)
    infeasible_snapshot = PowerFlowSnapshot(
        step=0,
        buses=(),
        lines=(),
        total_active_losses_kw=0.0,
        total_reactive_losses_kvar=0.0,
        constraint_violations=(violation,),
    )
    feasible_snapshot = replace(infeasible_snapshot, constraint_violations=())

    feasible = NetworkResult((1.0,), 0.0, (), (feasible_snapshot,))
    infeasible = NetworkResult((0.9,), 0.0, (), (infeasible_snapshot,))
    non_converged = replace(feasible, converged=False)
    unassessed_thermal = replace(
        feasible_snapshot,
        constraint_violations=(
            ConstraintViolation("thermal_overload", 1, 120.0, 100.0, 20.0),
        ),
    )

    assert feasible.status is NetworkSolveStatus.CONVERGED_FEASIBLE
    assert infeasible.status is NetworkSolveStatus.CONVERGED_INFEASIBLE
    assert non_converged.status is NetworkSolveStatus.NON_CONVERGED
    assert not infeasible.feasible
    assert not unassessed_thermal.thermal_feasibility_evaluated
    assert NetworkResult((1.0,), 0.0, (), (unassessed_thermal,)).status is (
        NetworkSolveStatus.CONVERGED_FEASIBLE
    )


def test_ac_recovery_rechecks_voltage_and_records_final_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    load = PriorityLoadSpec(
        id="clinic",
        bus=18,
        active_power_kw=100.0,
        reactive_power_kvar=50.0,
        priority_weight=100.0,
        min_served_fraction=0.0,
        max_interruption_duration_hours=2.0,
    )
    config = _config(loads=(load,))
    profiles = {
        "load_kw": (100.0,),
        "load_profiles_kw": ((100.0,),),
        "pv_kw": (0.0,),
        "wind_kw": (0.0,),
        "pv_profiles_kw": (),
        "wind_profiles_kw": (),
    }
    simulation = TimeSeriesMicrogridSimulator().simulate(MicrogridInput(
        load_kw=(100.0,),
        renewable_generation_kw=(0.0,),
        timestep_hours=1.0,
        grid_import_limit_kw=100.0,
        load_specs=(load,),
        load_profiles_kw=((100.0,),),
    ))
    seen_loads: list[tuple[float, float]] = []

    def solve(
        _self: object, network_input: NetworkInput, _config: IEEE33Config
    ) -> NetworkResult:
        load_profile = network_input.load_profiles[0]
        active_kw = load_profile.active_power_kw[0]
        reactive_kvar = load_profile.reactive_power_kvar[0]
        seen_loads.append((active_kw, reactive_kvar))
        violations = (
            (ConstraintViolation("undervoltage", 18, 0.90, 0.95, 0.05),)
            if len(seen_loads) == 1
            else ()
        )
        snapshot = PowerFlowSnapshot(
            step=0,
            buses=(),
            lines=(),
            total_active_losses_kw=0.0,
            total_reactive_losses_kvar=0.0,
            constraint_violations=violations,
            grid_active_exchange_kw=active_kw,
            requested_grid_import_kw=100.0,
        )
        return NetworkResult((1.0,), 0.0, (), (snapshot,))

    monkeypatch.setattr(PandapowerIEEE33Simulator, "simulate", solve)

    flow_rows, _, _, _, recovered = _power_flow(config, profiles, simulation)

    row = flow_rows[0]
    assert [item[0] for item in seen_loads] == pytest.approx([100.0, 95.0])
    assert [item[1] for item in seen_loads] == pytest.approx([50.0, 47.5])
    assert row["network_solve_status"] == NetworkSolveStatus.CONVERGED_FEASIBLE.value
    assert row["recovery_attempted"]
    assert row["recovery_iterations"] == 1
    assert row["recovery_termination_reason"] == (
        RecoveryTerminationReason.CONSTRAINTS_SATISFIED.value
    )
    assert row["thermal_feasibility_evaluated"] is False
    assert row["requested_grid_import_kw"] == pytest.approx(100.0)
    assert row["grid_active_exchange_kw"] == pytest.approx(95.0)
    assert recovered.load_served_fraction[0][0] == pytest.approx(0.95)
    assert recovered.unserved_load_kw[0] == pytest.approx(5.0)
    assert recovered.load_shedding_kw[0][0] == pytest.approx(5.0)
    assert json.loads(row["recovery_interventions"])[0]["load_id"] == "clinic"


def test_ac_recovery_rolls_back_shedding_that_does_not_improve_constraints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    load = PriorityLoadSpec(
        id="clinic",
        bus=18,
        active_power_kw=100.0,
        priority_weight=100.0,
        min_served_fraction=0.0,
    )
    config = _config(loads=(load,))
    profiles = {
        "load_kw": (100.0,),
        "load_profiles_kw": ((100.0,),),
        "pv_kw": (0.0,),
        "wind_kw": (0.0,),
        "pv_profiles_kw": (),
        "wind_profiles_kw": (),
    }
    simulation = TimeSeriesMicrogridSimulator().simulate(MicrogridInput(
        load_kw=(100.0,),
        renewable_generation_kw=(0.0,),
        timestep_hours=1.0,
        grid_import_limit_kw=100.0,
        load_specs=(load,),
        load_profiles_kw=((100.0,),),
    ))

    def solve(
        _self: object, network_input: NetworkInput, _config: IEEE33Config
    ) -> NetworkResult:
        active_kw = network_input.load_profiles[0].active_power_kw[0]
        snapshot = PowerFlowSnapshot(
            step=0,
            buses=(),
            lines=(),
            total_active_losses_kw=0.0,
            total_reactive_losses_kvar=0.0,
            constraint_violations=(
                ConstraintViolation("undervoltage", 18, 0.90, 0.95, 0.05),
            ),
            grid_active_exchange_kw=active_kw,
        )
        return NetworkResult((0.9,), 0.0, (), (snapshot,))

    monkeypatch.setattr(PandapowerIEEE33Simulator, "simulate", solve)

    flow_rows, _, _, _, recovered = _power_flow(config, profiles, simulation)

    row = flow_rows[0]
    assert row["network_solve_status"] == NetworkSolveStatus.CONVERGED_INFEASIBLE.value
    assert row["recovery_termination_reason"] == (
        RecoveryTerminationReason.NO_IMPROVING_INTERVENTION.value
    )
    assert row["recovery_iterations"] == 1
    assert recovered.load_served_fraction[0][0] == pytest.approx(1.0)
    assert recovered.unserved_load_kw[0] == pytest.approx(0.0)
    assert json.loads(row["final_constraint_violations"])[0]["excess"] == pytest.approx(0.05)


def test_ac_recovery_reports_non_convergence_explicitly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    load = PriorityLoadSpec(
        id="clinic", bus=18, active_power_kw=100.0, priority_weight=100.0
    )
    config = _config(loads=(load,))
    profiles = {
        "load_kw": (100.0,),
        "load_profiles_kw": ((100.0,),),
        "pv_kw": (0.0,),
        "wind_kw": (0.0,),
        "pv_profiles_kw": (),
        "wind_profiles_kw": (),
    }
    simulation = TimeSeriesMicrogridSimulator().simulate(MicrogridInput(
        load_kw=(100.0,),
        renewable_generation_kw=(0.0,),
        timestep_hours=1.0,
        grid_import_limit_kw=100.0,
        load_specs=(load,),
        load_profiles_kw=((100.0,),),
    ))

    def fail(_self: object, _network_input: NetworkInput, _config: IEEE33Config) -> None:
        raise PowerFlowConvergenceError(0, "test non-convergence")

    monkeypatch.setattr(PandapowerIEEE33Simulator, "simulate", fail)

    flow_rows, _, _, _, _ = _power_flow(config, profiles, simulation)

    assert flow_rows[0]["network_solve_status"] == NetworkSolveStatus.NON_CONVERGED.value
    assert flow_rows[0]["recovery_termination_reason"] == (
        RecoveryTerminationReason.POWER_FLOW_NON_CONVERGENCE.value
    )


def test_ac_recovery_reports_no_sheddable_load_remaining(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    load = PriorityLoadSpec(
        id="protected",
        bus=18,
        active_power_kw=100.0,
        priority_weight=100.0,
        min_served_fraction=1.0,
        interruptible=False,
    )
    config = _config(loads=(load,))
    profiles = {
        "load_kw": (100.0,),
        "load_profiles_kw": ((100.0,),),
        "pv_kw": (0.0,),
        "wind_kw": (0.0,),
        "pv_profiles_kw": (),
        "wind_profiles_kw": (),
    }
    simulation = TimeSeriesMicrogridSimulator().simulate(MicrogridInput(
        load_kw=(100.0,),
        renewable_generation_kw=(0.0,),
        timestep_hours=1.0,
        grid_import_limit_kw=100.0,
        load_specs=(load,),
        load_profiles_kw=((100.0,),),
    ))

    def solve(
        _self: object, network_input: NetworkInput, _config: IEEE33Config
    ) -> NetworkResult:
        active_kw = network_input.load_profiles[0].active_power_kw[0]
        snapshot = PowerFlowSnapshot(
            step=0,
            buses=(),
            lines=(),
            total_active_losses_kw=0.0,
            total_reactive_losses_kvar=0.0,
            constraint_violations=(
                ConstraintViolation("undervoltage", 18, 0.90, 0.95, 0.05),
            ),
            grid_active_exchange_kw=active_kw,
        )
        return NetworkResult((0.9,), 0.0, (), (snapshot,))

    monkeypatch.setattr(PandapowerIEEE33Simulator, "simulate", solve)

    flow_rows, _, _, _, recovered = _power_flow(config, profiles, simulation)

    assert flow_rows[0]["network_solve_status"] == (
        NetworkSolveStatus.CONVERGED_INFEASIBLE.value
    )
    assert flow_rows[0]["recovery_termination_reason"] == (
        RecoveryTerminationReason.NO_SHEDDABLE_LOAD_REMAINING.value
    )
    assert flow_rows[0]["recovery_iterations"] == 0
    assert recovered.load_served_fraction[0][0] == pytest.approx(1.0)


def test_recovery_termination_reason_is_recorded_per_interval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    load = PriorityLoadSpec(
        id="protected",
        bus=18,
        active_power_kw=100.0,
        priority_weight=100.0,
        min_served_fraction=1.0,
        interruptible=False,
    )
    config = _config(duration_hours=2.0, loads=(load,))
    profiles = {
        "load_kw": (100.0, 100.0),
        "load_profiles_kw": ((100.0, 100.0),),
        "pv_kw": (0.0, 0.0),
        "wind_kw": (0.0, 0.0),
        "pv_profiles_kw": (),
        "wind_profiles_kw": (),
    }
    simulation = TimeSeriesMicrogridSimulator().simulate(MicrogridInput(
        load_kw=(100.0, 100.0),
        renewable_generation_kw=(0.0, 0.0),
        timestep_hours=1.0,
        grid_import_limit_kw=100.0,
        load_specs=(load,),
        load_profiles_kw=((100.0, 100.0),),
    ))

    def solve(
        _self: object, network_input: NetworkInput, _config: IEEE33Config
    ) -> NetworkResult:
        snapshots = tuple(
            PowerFlowSnapshot(
                step=step,
                buses=(),
                lines=(),
                total_active_losses_kw=0.0,
                total_reactive_losses_kvar=0.0,
                constraint_violations=(
                    (
                        ConstraintViolation(
                            "undervoltage", 18, 0.90, 0.95, 0.05
                        ),
                    )
                    if step == 1 else ()
                ),
                grid_active_exchange_kw=(
                    network_input.load_profiles[0].active_power_kw[step]
                ),
            )
            for step in range(2)
        )
        return NetworkResult((1.0, 1.0), 0.0, (), snapshots)

    monkeypatch.setattr(PandapowerIEEE33Simulator, "simulate", solve)

    flow_rows, _, _, _, _ = _power_flow(config, profiles, simulation)

    assert flow_rows[0]["network_solve_status"] == (
        NetworkSolveStatus.CONVERGED_FEASIBLE.value
    )
    assert flow_rows[0]["recovery_termination_reason"] == (
        RecoveryTerminationReason.CONSTRAINTS_SATISFIED.value
    )
    assert flow_rows[1]["network_solve_status"] == (
        NetworkSolveStatus.CONVERGED_INFEASIBLE.value
    )
    assert flow_rows[1]["recovery_termination_reason"] == (
        RecoveryTerminationReason.NO_SHEDDABLE_LOAD_REMAINING.value
    )


def test_ac_recovery_reports_iteration_limit_with_remaining_violations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    load = PriorityLoadSpec(
        id="interruptible",
        bus=18,
        active_power_kw=100.0,
        priority_weight=1.0,
        min_served_fraction=0.0,
    )
    config = _config(loads=(load,))
    profiles = {
        "load_kw": (100.0,),
        "load_profiles_kw": ((100.0,),),
        "pv_kw": (0.0,),
        "wind_kw": (0.0,),
        "pv_profiles_kw": (),
        "wind_profiles_kw": (),
    }
    simulation = TimeSeriesMicrogridSimulator().simulate(MicrogridInput(
        load_kw=(100.0,),
        renewable_generation_kw=(0.0,),
        timestep_hours=1.0,
        grid_import_limit_kw=100.0,
        load_specs=(load,),
        load_profiles_kw=((100.0,),),
    ))
    calls = 0

    def solve(
        _self: object, network_input: NetworkInput, _config: IEEE33Config
    ) -> NetworkResult:
        nonlocal calls
        calls += 1
        active_kw = network_input.load_profiles[0].active_power_kw[0]
        excess = 0.05 / calls
        snapshot = PowerFlowSnapshot(
            step=0,
            buses=(),
            lines=(),
            total_active_losses_kw=0.0,
            total_reactive_losses_kvar=0.0,
            constraint_violations=(
                ConstraintViolation(
                    "undervoltage", 18, 0.95 - excess, 0.95, excess
                ),
            ),
            grid_active_exchange_kw=active_kw,
        )
        return NetworkResult((0.95 - excess,), 0.0, (), (snapshot,))

    monkeypatch.setattr(PandapowerIEEE33Simulator, "simulate", solve)

    flow_rows, _, _, _, recovered = _power_flow(config, profiles, simulation)

    row = flow_rows[0]
    assert row["recovery_iterations"] == 20
    assert row["recovery_termination_reason"] == (
        RecoveryTerminationReason.ITERATION_LIMIT_REACHED.value
    )
    assert row["network_solve_status"] == NetworkSolveStatus.CONVERGED_INFEASIBLE.value
    assert json.loads(row["final_constraint_violations"])
    assert recovered.load_served_fraction[0][0] == pytest.approx(0.0)


def test_ac_intervention_sheds_lower_priority_load_first() -> None:
    high_priority = PriorityLoadSpec(
        id="hospital", bus=18, active_power_kw=100.0, priority_weight=100.0
    )
    low_priority = PriorityLoadSpec(
        id="industrial", bus=22, active_power_kw=100.0, priority_weight=1.0
    )
    config = _config(loads=(high_priority, low_priority))
    profiles = {
        "load_kw": (200.0,),
        "load_profiles_kw": ((100.0,), (100.0,)),
    }
    simulation = TimeSeriesMicrogridSimulator().simulate(MicrogridInput(
        load_kw=(200.0,),
        renewable_generation_kw=(0.0,),
        timestep_hours=1.0,
        grid_import_limit_kw=200.0,
        load_specs=(high_priority, low_priority),
        load_profiles_kw=((100.0,), (100.0,)),
    ))
    snapshot = PowerFlowSnapshot(
        step=0,
        buses=(),
        lines=(),
        total_active_losses_kw=0.0,
        total_reactive_losses_kvar=0.0,
        constraint_violations=(
            ConstraintViolation("undervoltage", 18, 0.90, 0.95, 0.05),
        ),
    )

    adjusted, changed = _apply_ac_interventions(
        config, profiles, simulation, (snapshot,)
    )

    assert changed
    assert adjusted.load_served_fraction[0] == pytest.approx((1.0, 0.95))


def test_islanded_statcom_q_is_included_before_load_shedding() -> None:
    load = PriorityLoadSpec(
        id="clinic",
        bus=18,
        active_power_kw=100.0,
        reactive_power_kvar=75.0,
        priority_weight=100.0,
    )
    result = TimeSeriesMicrogridSimulator().simulate(
        MicrogridInput(
            load_kw=(100.0,),
            renewable_generation_kw=(100.0,),
            pv_generation_kw=(100.0,),
            timestep_hours=1.0,
            load_specs=(load,),
            load_profiles_kw=((100.0,),),
            statcoms=(
                STATCOMSpec(
                    id="bus18-statcom",
                    bus=18,
                    rated_reactive_power_kvar=75.0,
                    q_setpoint_kvar=75.0,
                ),
            ),
            grid_available_at_start=False,
            grid_forming_sources=("pv",),
            grid_forming_source_buses=(("pv", 18),),
        )
    )

    assert result.load_served_fraction == ((1.0,),)
    assert result.unserved_load_kw == (0.0,)
    assert result.statcom_reactive_kvar == ((75.0,),)
    assert result.power_balance_error_kw == pytest.approx((0.0,))


def test_grid_following_and_grid_forming_inverters_respect_pf_and_s_limits() -> None:
    inverter = InverterSpec(
        apparent_power_kva=100.0,
        min_power_factor=1.0,
        allow_reactive_at_zero_active_power=True,
    )
    simulator = PandapowerIEEE33Simulator()
    following = simulator.simulate(
        NetworkInput(),
        IEEE33Config(
            min_voltage_pu=0.5,
            max_voltage_pu=1.5,
            load_scale=(0.01,),
            pv=(
                PVConfig(
                    18,
                    (50.0,),
                    reactive_power_kvar=(60.0,),
                    inverter=inverter,
                    reactive_control_mode="fixed_q",
                ),
            ),
        ),
    )
    pv_dispatch = next(
        item for item in following.snapshots[0].reactive_dispatch
        if item.device_kind == "pv"
    )
    assert pv_dispatch.applied_reactive_kvar == pytest.approx(0.0)
    assert pv_dispatch.active_power_kw**2 + pv_dispatch.applied_reactive_kvar**2 <= 100.0**2

    forming = simulator.simulate(
        NetworkInput(),
        IEEE33Config(
            min_voltage_pu=0.5,
            max_voltage_pu=1.5,
            load_scale=(0.01,),
            grid_available=(False,),
            pv=(
                PVConfig(
                    18,
                    (100.0,),
                    inverter=inverter,
                    grid_forming=True,
                    rated_power_kw=100.0,
                ),
            ),
        ),
    )
    forming_dispatch = next(
        item for item in forming.snapshots[0].reactive_dispatch
        if item.device_kind == "pv"
    )
    q_min, q_max = inverter.reactive_bounds_kvar(forming_dispatch.active_power_kw)
    if not q_min - 1e-6 <= forming_dispatch.applied_reactive_kvar <= q_max + 1e-6:
        assert not forming.snapshots[0].feasible
        assert any(
            item.kind == "grid_forming_reactive_limit"
            for item in forming.snapshots[0].constraint_violations
        )
    apparent_power = (
        forming_dispatch.active_power_kw**2
        + forming_dispatch.applied_reactive_kvar**2
    ) ** 0.5
    if apparent_power > inverter.apparent_power_kva + 1e-6:
        assert not forming.snapshots[0].feasible
        assert any(
            item.kind == "grid_forming_apparent_power"
            for item in forming.snapshots[0].constraint_violations
        )


def test_isolated_load_island_requires_and_accepts_local_reference() -> None:
    fault = (FaultEvent(0, "branch_outage", "line_05"),)
    simulator = PandapowerIEEE33Simulator()
    with pytest.raises(OperatingModeError, match="no available grid-forming reference"):
        simulator.simulate(
            NetworkInput(),
            IEEE33Config(
                min_voltage_pu=0.5,
                max_voltage_pu=1.5,
                load_scale=(0.1,),
                fault_events=fault,
            ),
        )

    result = simulator.simulate(
        NetworkInput(),
        IEEE33Config(
            min_voltage_pu=0.5,
            max_voltage_pu=1.5,
            load_scale=(0.1,),
            fault_events=fault,
            pv=(PVConfig(18, (400.0,), grid_forming=True, rated_power_kw=500.0),),
        ),
    )
    assert result.converged
    assert result.snapshots[0].topology_island_count == 2
    assert any(item.device_kind == "pv" for item in result.snapshots[0].reactive_dispatch)
