import pytest
from pydantic import ValidationError

from gridtwin.components.load import DemandResponseScheduleSpec, PriorityLoadSpec
from gridtwin.ems.coordinated_dispatch import (
    CoordinatedDispatchPipeline,
    CoordinatedDispatchRequest,
    DispatchConstraintViolation,
    LoadDispatchSetpoint,
)
from gridtwin.ems.load_priority import DemandResponseResult


def priority_loads() -> tuple[PriorityLoadSpec, ...]:
    return (
        PriorityLoadSpec(
            id="hospital",
            bus=18,
            active_power_kw=150,
            reactive_power_kvar=45,
            priority_weight=100,
            min_served_fraction=1.0,
            interruptible=False,
        ),
        PriorityLoadSpec(
            id="residential",
            bus=22,
            active_power_kw=200,
            reactive_power_kvar=70,
            priority_weight=20,
            min_served_fraction=0.2,
            interruptible=True,
            recovery_delay_hours=0.5,
        ),
        PriorityLoadSpec(
            id="industrial",
            bus=25,
            active_power_kw=300,
            reactive_power_kvar=100,
            priority_weight=5,
            min_served_fraction=0.0,
            interruptible=True,
        ),
    )


def loads() -> tuple[LoadDispatchSetpoint, ...]:
    return (
        LoadDispatchSetpoint("hospital", 150, 45),
        LoadDispatchSetpoint("residential", 200, 70),
        LoadDispatchSetpoint("industrial", 300, 100),
    )


def pipeline(
    *,
    network_validator=None,
    restoration_fraction_per_step=0.25,
):
    return CoordinatedDispatchPipeline(
        priority_loads(),
        network_validator=network_validator,
        restoration_fraction_per_step=restoration_fraction_per_step,
    )


def test_adequate_supply_is_feasible() -> None:
    request = CoordinatedDispatchRequest(
        pv_active_kw=400,
        pv_reactive_kvar=20,
        pv_available_kw=400,
        wind_active_kw=300,
        wind_reactive_kvar=10,
        wind_available_kw=300,
        statcom_reactive_kvar=185,
        loads=loads(),
    )
    result = pipeline().execute(request, timestep_hours=1.0)

    assert result.feasible
    assert result.adjusted.loads[0].served_fraction == 1.0
    assert abs(result.active_power_balance_residual_kw) < 1e-9


def test_connected_grid_balances_reactive_demand_after_der_and_statcom() -> None:
    result = pipeline().execute(
        CoordinatedDispatchRequest(
            pv_active_kw=650,
            pv_reactive_kvar=15,
            pv_available_kw=650,
            statcom_reactive_kvar=40,
            grid_reactive_available=True,
            loads=loads(),
        ),
        timestep_hours=1.0,
    )
    assert result.feasible
    assert result.adjusted.grid_reactive_kvar == pytest.approx(160.0)
    assert result.reactive_power_balance_residual_kvar == pytest.approx(0.0)
    assert all(load.served_fraction == 1.0 for load in result.adjusted.loads)


def test_moderate_shortage_sheds_lowest_priority_partially() -> None:
    request = CoordinatedDispatchRequest(
        pv_active_kw=500,
        pv_available_kw=500,
        statcom_reactive_kvar=215,
        loads=loads(),
    )
    result = pipeline().execute(request, timestep_hours=0.5)
    by_id = {load.load_id: load for load in result.adjusted.loads}

    assert by_id["hospital"].served_fraction == 1.0
    assert by_id["residential"].served_fraction == 1.0
    assert by_id["industrial"].served_fraction == pytest.approx(0.5)
    assert result.unserved_active_energy_kwh == pytest.approx(75.0)


def test_severe_shortage_respects_hospital_and_residential_minimums() -> None:
    request = CoordinatedDispatchRequest(
        pv_active_kw=100,
        pv_available_kw=100,
        loads=loads(),
    )
    result = pipeline().execute(request, timestep_hours=1.0)
    by_id = {load.load_id: load for load in result.adjusted.loads}

    assert by_id["hospital"].served_fraction == 1.0
    assert by_id["residential"].served_fraction == pytest.approx(0.2)
    assert by_id["industrial"].served_fraction == 0.0
    assert not result.feasible
    assert result.constraint_violations


def test_battery_and_grid_limits_are_applied() -> None:
    request = CoordinatedDispatchRequest(
        battery_active_kw=100,
        battery_available_discharge_kw=40,
        grid_import_kw=500,
        grid_import_limit_kw=80,
        statcom_reactive_kvar=215,
        loads=loads(),
    )
    result = pipeline().execute(request, timestep_hours=1.0)

    assert result.accepted.battery_active_kw == 40
    assert result.accepted.grid_import_kw == 80
    assert abs(result.active_power_balance_residual_kw) >= 0


def test_saturated_grid_import_cap_sheds_every_load() -> None:
    result = pipeline().execute(
        CoordinatedDispatchRequest(
            grid_import_kw=500,
            grid_import_limit_kw=80,
            loads=loads(),
        ),
        timestep_hours=0.5,
    )

    assert result.accepted.grid_import_kw == 80
    assert result.adjusted.grid_import_kw == 0
    assert all(load.served_fraction == 0 for load in result.adjusted.loads)
    assert {item[0] for item in result.load_shedding_kw} == {
        "hospital",
        "residential",
        "industrial",
    }
    assert result.unserved_active_energy_kwh == pytest.approx(325.0)
    assert result.active_power_balance_residual_kw == pytest.approx(0.0)


def test_grid_import_unavailable_can_still_use_battery() -> None:
    request = CoordinatedDispatchRequest(
        battery_active_kw=200,
        battery_available_discharge_kw=200,
        grid_import_limit_kw=0,
        statcom_reactive_kvar=215,
        loads=loads(),
    )
    result = pipeline().execute(request, timestep_hours=1.0)
    by_id = {load.load_id: load for load in result.adjusted.loads}

    assert by_id["industrial"].served_fraction == 0.0
    assert by_id["residential"].served_fraction == pytest.approx(0.25)
    assert by_id["hospital"].served_fraction == 1.0


@pytest.mark.parametrize(
    "kind",
    ("voltage", "thermal"),
)
def test_network_violation_triggers_load_shedding(kind: str) -> None:
    def validator(_request):
        return (
            DispatchConstraintViolation(
                kind,
                "bus-18" if kind == "voltage" else "line-1",
                measured=0.90 if kind == "voltage" else 120.0,
                limit=0.95 if kind == "voltage" else 100.0,
                excess=0.05 if kind == "voltage" else 20.0,
            ),
        )

    result = pipeline(network_validator=validator).execute(
        CoordinatedDispatchRequest(
            pv_active_kw=650,
            pv_available_kw=650,
            loads=loads(),
        ),
        timestep_hours=1.0,
    )

    assert any(load.served_fraction < 1.0 for load in result.adjusted.loads)
    assert not result.feasible
    assert any(violation.kind == kind for violation in result.constraint_violations)


def test_reactive_shortage_is_reported_and_can_trigger_shedding() -> None:
    request = CoordinatedDispatchRequest(
        pv_active_kw=650,
        pv_available_kw=650,
        pv_reactive_kvar=0,
        wind_reactive_kvar=0,
        statcom_reactive_kvar=0,
        loads=loads(),
    )
    result = pipeline().execute(request, timestep_hours=1.0)

    assert result.reactive_power_balance_residual_kvar < 0
    assert any(
        violation.kind in ("reactive", "reactive_balance")
        for violation in result.constraint_violations
    )


def test_load_restoration_is_incremental_and_respects_priority() -> None:
    manager = pipeline(restoration_fraction_per_step=0.25)
    previous = (
        ("hospital", 1.0),
        ("residential", 0.2),
        ("industrial", 0.0),
    )

    first = manager.restore_loads(previous, elapsed_hours=0.0)
    assert dict(first)["residential"] == 0.2

    waited = dict(manager.restore_loads(dict(first).items(), elapsed_hours=0.5))
    assert waited["residential"] == 0.45
    assert waited["hospital"] == 1.0


def test_demand_response_result_tracks_unrecovered_energy_and_cost() -> None:
    result = DemandResponseResult(
        load_id="industrial",
        requested_reduction_kw=100,
        actual_reduction_kw=80,
        deferred_energy_kwh=20,
        recovered_energy_kwh=12,
        unrecovered_energy_kwh=8,
        compensation_cost=4.5,
    )

    assert result.actual_reduction_kw == 80
    assert result.unrecovered_energy_kwh == 8


def test_scheduled_demand_response_is_executed_separately_from_shedding() -> None:
    scheduled_load = PriorityLoadSpec(
        id="industrial",
        bus=25,
        active_power_kw=300,
        priority_weight=5,
        interruptible=True,
        demand_response_actions=(
            DemandResponseScheduleSpec(
                action="temporary_limit",
                start_hour=1.0,
                end_hour=3.0,
                active_power_limit_kw=180.0,
            ),
        ),
    )
    manager = CoordinatedDispatchPipeline((scheduled_load,))
    request = CoordinatedDispatchRequest(
        pv_active_kw=180,
        pv_available_kw=180,
        statcom_reactive_kvar=60,
        loads=(LoadDispatchSetpoint("industrial", 300, 100),),
    )

    result = manager.execute(
        request,
        timestep_hours=1.0,
        time_hours=1.5,
    )

    assert result.adjusted.loads[0].demand_active_kw == 180
    assert result.adjusted.loads[0].demand_reactive_kvar == 60
    assert result.demand_response
    assert result.demand_response[0].actual_reduction_kw == 120
    assert result.adjusted.loads[0].served_fraction == 1.0
    assert result.feasible


def test_maximum_interruption_duration_is_reported_across_steps() -> None:
    critical = PriorityLoadSpec(
        id="critical",
        bus=18,
        active_power_kw=100.0,
        priority_weight=100.0,
        min_served_fraction=0.0,
        interruptible=True,
        recovery_delay_hours=0.25,
        max_interruption_duration_hours=0.5,
    )
    manager = CoordinatedDispatchPipeline((critical,))
    first = manager.execute(
        CoordinatedDispatchRequest(
            loads=(LoadDispatchSetpoint("critical", 100.0, 0.0),),
        ),
        timestep_hours=0.5,
    )
    second = manager.execute(
        CoordinatedDispatchRequest(
            loads=(
                LoadDispatchSetpoint(
                    "critical",
                    100.0,
                    0.0,
                    first.adjusted.loads[0].served_fraction,
                ),
            ),
        ),
        timestep_hours=0.5,
    )

    assert first.adjusted.loads[0].served_fraction == 0.0
    violation = next(
        item
        for item in second.constraint_violations
        if item.kind == "maximum_interruption_duration"
    )
    assert violation.measured == pytest.approx(1.0)
    assert violation.limit == pytest.approx(0.5)


def test_expired_fully_shed_load_restores_when_supply_returns() -> None:
    load = PriorityLoadSpec(
        id="clinic",
        bus=18,
        active_power_kw=100.0,
        priority_weight=100.0,
        min_served_fraction=0.0,
        max_interruption_duration_hours=0.5,
    )
    manager = CoordinatedDispatchPipeline((load,))
    interrupted = manager.execute(
        CoordinatedDispatchRequest(
            loads=(LoadDispatchSetpoint("clinic", 100.0, 0.0),),
        ),
        timestep_hours=0.5,
    )
    restored = manager.execute(
        CoordinatedDispatchRequest(
            pv_active_kw=100.0,
            pv_available_kw=100.0,
            loads=(
                LoadDispatchSetpoint(
                    "clinic",
                    100.0,
                    0.0,
                    interrupted.adjusted.loads[0].served_fraction,
                ),
            ),
        ),
        timestep_hours=0.5,
    )

    assert interrupted.adjusted.loads[0].served_fraction == 0.0
    assert restored.adjusted.loads[0].served_fraction == 1.0
    assert restored.active_power_balance_residual_kw == pytest.approx(0.0)


def test_interruption_restoration_uses_continuous_duration_and_exact_boundary() -> None:
    load = PriorityLoadSpec(
        id="clinic",
        bus=18,
        active_power_kw=100.0,
        priority_weight=100.0,
        min_served_fraction=0.0,
        max_interruption_duration_hours=0.5,
    )
    manager = CoordinatedDispatchPipeline((load,))
    first = manager.execute(
        CoordinatedDispatchRequest(
            loads=(LoadDispatchSetpoint("clinic", 100.0, 0.0),),
        ),
        timestep_hours=0.25,
    )
    before_boundary = manager.execute(
        CoordinatedDispatchRequest(
            pv_active_kw=100.0,
            pv_available_kw=100.0,
            loads=(LoadDispatchSetpoint("clinic", 100.0, 0.0, 0.0),),
        ),
        timestep_hours=0.25,
    )

    assert first.adjusted.loads[0].served_fraction == 0.0
    assert before_boundary.adjusted.loads[0].served_fraction == 0.0
    assert dict(manager.interruption_duration_hours_by_load)["clinic"] == pytest.approx(0.5)

    at_boundary = manager.execute(
        CoordinatedDispatchRequest(
            pv_active_kw=100.0,
            pv_available_kw=100.0,
            loads=(LoadDispatchSetpoint("clinic", 100.0, 0.0, 0.0),),
        ),
        timestep_hours=0.25,
    )
    assert at_boundary.adjusted.loads[0].served_fraction == 1.0
    assert manager.interruption_duration_hours_by_load == ()


def test_unset_maximum_interruption_has_no_forced_restoration_limit() -> None:
    load = PriorityLoadSpec(
        id="clinic",
        bus=18,
        active_power_kw=100.0,
        priority_weight=100.0,
        min_served_fraction=0.0,
    )
    manager = CoordinatedDispatchPipeline((load,))
    manager.execute(
        CoordinatedDispatchRequest(
            loads=(LoadDispatchSetpoint("clinic", 100.0, 0.0),),
        ),
        timestep_hours=1.0,
    )
    available = manager.execute(
        CoordinatedDispatchRequest(
            pv_active_kw=100.0,
            pv_available_kw=100.0,
            loads=(LoadDispatchSetpoint("clinic", 100.0, 0.0, 0.0),),
        ),
        timestep_hours=1.0,
    )

    assert available.adjusted.loads[0].served_fraction == 0.0
    assert not any(
        item.kind == "maximum_interruption_duration"
        for item in available.constraint_violations
    )


def test_zero_maximum_interruption_duration_remains_invalid() -> None:
    with pytest.raises(ValidationError):
        PriorityLoadSpec(
            id="clinic",
            bus=18,
            active_power_kw=100.0,
            priority_weight=100.0,
            max_interruption_duration_hours=0.0,
        )


def test_expired_partially_shed_load_restores_to_full_service() -> None:
    load = PriorityLoadSpec(
        id="clinic",
        bus=18,
        active_power_kw=100.0,
        priority_weight=100.0,
        min_served_fraction=0.0,
        max_interruption_duration_hours=0.5,
    )
    manager = CoordinatedDispatchPipeline((load,))
    interrupted = manager.execute(
        CoordinatedDispatchRequest(
            pv_active_kw=50.0,
            pv_available_kw=50.0,
            loads=(LoadDispatchSetpoint("clinic", 100.0, 0.0),),
        ),
        timestep_hours=0.5,
    )
    restored = manager.execute(
        CoordinatedDispatchRequest(
            pv_active_kw=100.0,
            pv_available_kw=100.0,
            loads=(
                LoadDispatchSetpoint(
                    "clinic",
                    100.0,
                    0.0,
                    interrupted.adjusted.loads[0].served_fraction,
                ),
            ),
        ),
        timestep_hours=0.5,
    )

    assert interrupted.adjusted.loads[0].served_fraction == pytest.approx(0.5)
    assert restored.adjusted.loads[0].served_fraction == 1.0
    assert restored.active_power_balance_residual_kw == pytest.approx(0.0)


def test_expired_load_gets_maximum_feasible_restoration_under_shortage() -> None:
    load = PriorityLoadSpec(
        id="clinic",
        bus=18,
        active_power_kw=100.0,
        priority_weight=100.0,
        min_served_fraction=0.0,
        max_interruption_duration_hours=0.5,
    )
    manager = CoordinatedDispatchPipeline((load,))
    interrupted = manager.execute(
        CoordinatedDispatchRequest(
            loads=(LoadDispatchSetpoint("clinic", 100.0, 0.0),),
        ),
        timestep_hours=0.5,
    )
    restored = manager.execute(
        CoordinatedDispatchRequest(
            pv_active_kw=40.0,
            pv_available_kw=40.0,
            loads=(
                LoadDispatchSetpoint(
                    "clinic",
                    100.0,
                    0.0,
                    interrupted.adjusted.loads[0].served_fraction,
                ),
            ),
        ),
        timestep_hours=0.5,
    )
    violations = [
        item for item in restored.constraint_violations
        if item.kind == "maximum_interruption_duration"
    ]

    assert restored.adjusted.loads[0].served_fraction == pytest.approx(0.4)
    assert restored.active_power_balance_residual_kw == pytest.approx(0.0)
    assert violations


def test_expired_load_is_shed_only_as_needed_for_network_feasibility() -> None:
    load = PriorityLoadSpec(
        id="clinic",
        bus=18,
        active_power_kw=100.0,
        priority_weight=100.0,
        min_served_fraction=0.0,
        max_interruption_duration_hours=0.5,
    )

    def network_validator(request):
        served_kw = sum(
            item.demand_active_kw * item.served_fraction for item in request.loads
        )
        if served_kw > 60.0 + 1e-9:
            return (DispatchConstraintViolation("voltage", "bus-18", served_kw, 60.0, served_kw - 60.0),)
        return ()

    manager = CoordinatedDispatchPipeline((load,), network_validator=network_validator)
    interrupted = manager.execute(
        CoordinatedDispatchRequest(
            loads=(LoadDispatchSetpoint("clinic", 100.0, 0.0),),
        ),
        timestep_hours=0.5,
    )
    restored = manager.execute(
        CoordinatedDispatchRequest(
            pv_active_kw=100.0,
            pv_available_kw=100.0,
            loads=(
                LoadDispatchSetpoint(
                    "clinic",
                    100.0,
                    0.0,
                    interrupted.adjusted.loads[0].served_fraction,
                ),
            ),
        ),
        timestep_hours=0.5,
    )

    assert restored.adjusted.loads[0].served_fraction == pytest.approx(0.6)
    assert restored.active_power_balance_residual_kw == pytest.approx(0.0)
    assert any(item.kind == "maximum_interruption_duration" for item in restored.constraint_violations)
