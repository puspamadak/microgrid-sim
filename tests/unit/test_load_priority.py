import pytest

from gridtwin.components.load import DemandResponseScheduleSpec, PriorityLoadSpec
from gridtwin.core.objectives import weighted_unserved_energy_kwh
from gridtwin.ems.load_priority import (
    DemandResponseAction,
    DemandResponseManager,
    LoadPriorityManager,
)


def loads() -> tuple[PriorityLoadSpec, ...]:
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


def test_lower_priority_load_is_partially_shed_first() -> None:
    recommendations = LoadPriorityManager().recommend_shedding(
        loads(),
        (150.0, 200.0, 300.0),
        100.0,
    )

    by_id = {item.load_id: item for item in recommendations}
    assert by_id["hospital"].shed_active_kw == 0.0
    assert by_id["residential"].shed_active_kw == 0.0
    assert by_id["industrial"].shed_active_kw == pytest.approx(100.0)
    assert by_id["industrial"].served_fraction == pytest.approx(2 / 3)


def test_minimum_fraction_and_non_interruptible_limits_are_respected() -> None:
    recommendations = LoadPriorityManager().recommend_shedding(
        loads(),
        (150.0, 200.0, 300.0),
        600.0,
    )
    by_id = {item.load_id: item for item in recommendations}

    assert by_id["hospital"].served_fraction == 1.0
    assert by_id["residential"].served_fraction == pytest.approx(0.2)
    assert by_id["industrial"].served_fraction == 0.0


def test_active_and_reactive_demands_scale_consistently() -> None:
    recommendations = LoadPriorityManager().recommend_shedding(
        loads(),
        (150.0, 200.0, 300.0),
        300.0,
    )
    industrial = recommendations[2]

    assert industrial.shed_active_kw == pytest.approx(300.0)
    assert industrial.shed_reactive_kvar == pytest.approx(100.0)
    assert industrial.shed_active_kw + industrial.served_active_kw == pytest.approx(
        industrial.demand_active_kw
    )
    assert industrial.shed_reactive_kvar + industrial.served_reactive_kvar == pytest.approx(
        industrial.demand_reactive_kvar
    )


def test_equal_weight_loads_shed_deterministically_by_id() -> None:
    equal = (
        PriorityLoadSpec(id="z-load", bus=1, active_power_kw=100, priority_weight=10),
        PriorityLoadSpec(id="a-load", bus=2, active_power_kw=100, priority_weight=10),
    )
    recommendations = LoadPriorityManager().recommend_shedding(equal, (100.0, 100.0), 50.0)

    assert recommendations[0].served_fraction == 1.0
    assert recommendations[1].served_fraction == 0.5


def test_weighted_unserved_energy_is_in_kwh() -> None:
    energy = weighted_unserved_energy_kwh(
        demand_kw=((100.0, 100.0), (200.0, 200.0)),
        served_fractions=((0.5, 0.5), (1.0, 0.75)),
        priority_weights=(10.0, 2.0),
        timestep_hours=0.25,
    )

    assert energy == pytest.approx(275.0)


def test_demand_response_shift_tracks_recovery_and_cancellation() -> None:
    manager = DemandResponseManager()
    shift = manager.apply_shift(
        DemandResponseAction(
            load_id="industrial",
            action="load_shifting",
            deferred_energy_kwh=12.0,
        )
    )
    recovered = manager.recover_shift("industrial", 7.0)
    cancelled = manager.cancel_shift("industrial", 5.0)

    assert shift.deferred_energy_kwh == 12.0
    assert recovered.recovered_energy_kwh == 7.0
    assert cancelled.cancelled_energy_kwh == 5.0
    assert cancelled.unreported_energy_kwh == 0.0


def test_demand_response_reduction_and_temporary_limit() -> None:
    manager = DemandResponseManager()
    limit = DemandResponseAction(
        load_id="residential",
        action="temporary_limit",
        active_power_limit_kw=80.0,
        duration_hours=2.0,
    )

    assert manager.apply_reduction(limit, 100.0) == 80.0


def test_scheduled_recovery_restores_deferred_energy_within_power_limit() -> None:
    manager = DemandResponseManager()
    _, shifted = manager.execute_schedule(
        "industrial",
        10.0,
        DemandResponseScheduleSpec(
            action="load_shifting",
            start_hour=0,
            end_hour=1,
            reduction_fraction=0.1,
        ),
        time_hours=0,
        timestep_hours=0.5,
    )
    recovered_demand, recovered = manager.execute_schedule(
        "industrial",
        10.0,
        DemandResponseScheduleSpec(
            action="recovery",
            start_hour=0.5,
            end_hour=1,
            active_power_limit_kw=1.0,
        ),
        time_hours=0.5,
        timestep_hours=0.5,
    )

    assert shifted.deferred_energy_kwh == pytest.approx(0.5)
    assert recovered_demand == pytest.approx(11)
    assert recovered.recovered_energy_kwh == pytest.approx(0.5)
    assert recovered.unrecovered_energy_kwh == pytest.approx(0)


def test_scheduled_shift_recovery_respects_each_batch_delay() -> None:
    manager = DemandResponseManager()
    shifting = DemandResponseScheduleSpec(
        action="load_shifting",
        start_hour=0,
        end_hour=1,
        reduction_fraction=0.5,
        shifted_recovery_delay_hours=1.0,
    )
    manager.execute_schedule(
        "industrial", 10.0, shifting, time_hours=0.0, timestep_hours=0.5
    )
    manager.execute_schedule(
        "industrial", 10.0, shifting, time_hours=0.5, timestep_hours=0.5
    )
    recovery = DemandResponseScheduleSpec(
        action="recovery",
        start_hour=1.0,
        end_hour=2.0,
        active_power_limit_kw=5.0,
    )

    demand_at_one, first = manager.execute_schedule(
        "industrial", 10.0, recovery, time_hours=1.0, timestep_hours=0.5
    )
    demand_at_one_half, second = manager.execute_schedule(
        "industrial", 10.0, recovery, time_hours=1.5, timestep_hours=0.5
    )

    assert demand_at_one == pytest.approx(15.0)
    assert first.recovered_energy_kwh == pytest.approx(2.5)
    assert demand_at_one_half == pytest.approx(15.0)
    assert second.recovered_energy_kwh == pytest.approx(5.0)
    assert second.unrecovered_energy_kwh == pytest.approx(0.0)


def test_scheduled_shift_cancellation_accounts_for_actual_deferred_energy() -> None:
    manager = DemandResponseManager()
    shift = DemandResponseScheduleSpec(
        action="load_shifting",
        start_hour=0,
        end_hour=3,
        reduction_fraction=0.25,
    )
    for time in (0.0, 1.0):
        manager.execute_schedule(
            "industrial", 10.0, shift, time_hours=time, timestep_hours=1.0
        )
    cancelled_schedule = shift.model_copy(update={"cancelled": True})

    _, cancelled = manager.execute_schedule(
        "industrial", 10.0, cancelled_schedule, time_hours=2.0, timestep_hours=1.0
    )

    assert cancelled.deferred_energy_kwh == pytest.approx(7.5)
    assert cancelled.cancelled_energy_kwh == pytest.approx(7.5)
    assert cancelled.unrecovered_energy_kwh == pytest.approx(0.0)


def test_partial_shift_cancellation_and_recovery_cannot_exceed_deferred_energy() -> None:
    manager = DemandResponseManager()
    manager.apply_shift(
        DemandResponseAction(
            load_id="industrial",
            action="load_shifting",
            deferred_energy_kwh=5.0,
        )
    )
    cancelled = manager.cancel_shift("industrial", 2.0)
    recovered = manager.recover_shift("industrial", 1.0)

    assert cancelled.cancelled_energy_kwh == pytest.approx(2.0)
    assert recovered.recovered_energy_kwh == pytest.approx(1.0)
    assert recovered.unreported_energy_kwh == pytest.approx(2.0)
    with pytest.raises(ValueError, match="exceeds deferred energy"):
        manager.cancel_shift("industrial", 3.0)
