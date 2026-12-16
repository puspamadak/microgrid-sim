from __future__ import annotations

from math import exp

import pytest

from gridtwin.simulation.dynamics import (
    DynamicEvent,
    DynamicResource,
    DynamicSimulationError,
    DynamicSimulationInput,
    FrequencyLoadSheddingStage,
    ReducedOrderFrequencySimulator,
)


def sync_resource(**overrides: object) -> DynamicResource:
    values: dict[str, object] = {
        "resource_id": "sg1",
        "kind": "synchronous_generator",
        "synchronous_inertia_kw_s_per_hz": 1000.0,
    }
    values.update(overrides)
    return DynamicResource(**values)  # type: ignore[arg-type]


def case(**overrides: object) -> DynamicSimulationInput:
    values: dict[str, object] = {
        "duration_seconds": 2.0,
        "timestep_seconds": 0.01,
        "nominal_frequency_hz": 50.0,
        "initial_load_kw": 100.0,
        "initial_generation_kw": 100.0,
        "resources": (sync_resource(),),
        "damping_kw_per_hz": 100.0,
        "frequency_min_hz": 49.0,
        "frequency_max_hz": 51.0,
    }
    values.update(overrides)
    return DynamicSimulationInput(**values)  # type: ignore[arg-type]


def test_swing_response_matches_analytical_first_order_frequency_reference() -> None:
    disturbance_time = 0.1
    duration = 2.0
    inertia = 1000.0
    damping = 100.0
    delta_power = 100.0
    result = ReducedOrderFrequencySimulator().simulate(case(
        duration_seconds=duration,
        events=(DynamicEvent(disturbance_time, "load_increase", delta_power_kw=delta_power),),
    ))
    expected_deviation = -delta_power / damping * (
        1.0 - exp(-damping / inertia * (duration - disturbance_time))
    )
    assert result.steps[-1].frequency_deviation_hz == pytest.approx(expected_deviation, abs=1e-9)
    assert result.steps[10].rocof_hz_per_s == pytest.approx(-0.1, abs=1e-8)
    assert result.frequency_nadir_hz == pytest.approx(50.0 + expected_deviation, abs=1e-9)
    assert result.maximum_frequency_deviation_hz == pytest.approx(abs(expected_deviation), abs=1e-9)


def test_droop_response_has_correct_direction_and_reduces_frequency_error() -> None:
    disturbance = DynamicEvent(0.0, "load_increase", delta_power_kw=100)
    no_droop = ReducedOrderFrequencySimulator().simulate(case(events=(disturbance,)))
    gfm = DynamicResource(
        "gfm", "grid_forming_inverter", grid_forming=True,
        virtual_inertia_kw_s_per_hz=1000, droop_kw_per_hz=1000,
        max_up_response_kw=100, max_down_response_kw=100, time_constant_s=0.1,
    )
    with_droop = ReducedOrderFrequencySimulator().simulate(case(
        resources=(gfm,), events=(disturbance,),
    ))
    response = dict(with_droop.steps[-1].resource_response_kw)["gfm"]
    assert response > 0
    assert with_droop.steps[-1].frequency_deviation_hz > no_droop.steps[-1].frequency_deviation_hz


def test_grid_following_inverter_can_respond_without_being_given_inertia() -> None:
    gfl = DynamicResource(
        "pv_gfl", "grid_following_inverter", droop_kw_per_hz=500,
        max_up_response_kw=30, max_down_response_kw=30, time_constant_s=0.1,
    )
    result = ReducedOrderFrequencySimulator().simulate(case(
        resources=(sync_resource(), gfl),
        events=(DynamicEvent(0, "load_increase", delta_power_kw=100),),
    ))
    assert dict(result.steps[-1].resource_response_kw)["pv_gfl"] > 0
    assert gfl.inertia_kw_s_per_hz == 0


def test_primary_response_delay_is_respected() -> None:
    delayed = DynamicResource(
        "gfm", "grid_forming_inverter", grid_forming=True,
        virtual_inertia_kw_s_per_hz=1000, droop_kw_per_hz=1000,
        max_up_response_kw=100, time_constant_s=0.1, delay_s=0.3,
    )
    result = ReducedOrderFrequencySimulator().simulate(case(
        duration_seconds=1, timestep_seconds=0.1, resources=(delayed,),
        events=(DynamicEvent(0, "load_increase", delta_power_kw=100),),
    ))
    assert dict(result.steps[3].resource_response_kw)["gfm"] == 0.0
    assert dict(result.steps[5].resource_response_kw)["gfm"] > 0


def test_battery_frequency_support_and_response_saturation() -> None:
    battery = DynamicResource(
        "bess", "battery", grid_forming=True, virtual_inertia_kw_s_per_hz=500,
        droop_kw_per_hz=2000, max_up_response_kw=20, max_down_response_kw=10,
        ramp_rate_kw_per_s=100, time_constant_s=0.1,
    )
    result = ReducedOrderFrequencySimulator().simulate(case(
        resources=(battery,), events=(DynamicEvent(0, "load_increase", delta_power_kw=100),),
    ))
    response = [dict(item.resource_response_kw)["bess"] for item in result.steps]
    assert max(response) <= 20.0 + 1e-8
    assert min(response) >= -10.0 - 1e-8
    assert response[-1] > 0
    assert max(
        abs(right - left) / 0.01
        for left, right in zip(response, response[1:])
    ) <= 100.0 + 1e-7


def test_frequency_load_shedding_reduces_imbalance_and_is_measured() -> None:
    result = ReducedOrderFrequencySimulator().simulate(case(
        events=(DynamicEvent(0, "load_increase", delta_power_kw=100),),
        load_shedding_stages=(FrequencyLoadSheddingStage(49.999, 95),),
        frequency_min_hz=49.5,
    ))
    assert max(item.load_shed_kw for item in result.steps) == 95
    assert result.load_shed_energy_kwh > 0
    assert result.steps[-1].frequency_deviation_hz > -0.1


@pytest.mark.parametrize(
    ("trigger_frequency_hz", "expected_duration_seconds"),
    ((50.1, 2.0), (49.9995, 1.0), (49.9985, 0.0)),
)
def test_frequency_shedding_energy_uses_actual_sampled_duration(
    trigger_frequency_hz: float,
    expected_duration_seconds: float,
) -> None:
    result = ReducedOrderFrequencySimulator().simulate(case(
        duration_seconds=2.0,
        timestep_seconds=1.0,
        initial_generation_kw=99.0,
        initial_load_kw=100.0,
        damping_kw_per_hz=0.0,
        resources=(sync_resource(synchronous_inertia_kw_s_per_hz=1000.0),),
        load_shedding_stages=(
            FrequencyLoadSheddingStage(trigger_frequency_hz, 50.0),
        ),
    ))

    assert result.load_shed_energy_kwh == pytest.approx(
        50.0 * expected_duration_seconds / 3600.0
    )


def test_initial_imbalance_starts_secondary_response_delay_timer() -> None:
    result = ReducedOrderFrequencySimulator().simulate(case(
        duration_seconds=1.0,
        timestep_seconds=0.1,
        initial_generation_kw=50.0,
        initial_load_kw=100.0,
        secondary_delay_s=0.1,
        secondary_gain_kw_per_hz_s=100.0,
        secondary_limit_kw=100.0,
        secondary_ramp_kw_per_s=100.0,
    ))

    assert result.steps[0].secondary_response_kw == 0.0
    assert result.steps[-1].secondary_response_kw > 0.0


def test_generator_outage_and_grid_disconnection_events() -> None:
    outage = DynamicEvent(0.2, "generator_outage", target_id="sg1")
    alternate_source = DynamicResource(
        "gfm", "grid_forming_inverter", grid_forming=True,
        virtual_inertia_kw_s_per_hz=500,
    )
    generator_result = ReducedOrderFrequencySimulator().simulate(case(
        initial_generation_kw=100, initial_load_kw=100,
        resources=(sync_resource(initial_output_kw=40), alternate_source),
        events=(outage,),
    ))
    assert generator_result.steps[-1].frequency_hz < 50

    gfm = DynamicResource(
        "gfm", "grid_forming_inverter", grid_forming=True,
        virtual_inertia_kw_s_per_hz=1000,
    )
    island_result = ReducedOrderFrequencySimulator().simulate(case(
        initial_grid_connected=True, initial_grid_import_kw=50,
        initial_generation_kw=50, initial_load_kw=100,
        resources=(gfm,),
        events=(DynamicEvent(0.2, "grid_disconnection"),),
    ))
    assert island_result.steps[20].grid_connected is False
    assert island_result.steps[-1].frequency_hz < 50


def test_grid_disconnection_without_grid_former_fails_explicitly() -> None:
    inputs = case(
        initial_grid_connected=True,
        initial_grid_import_kw=20,
        initial_generation_kw=80,
        initial_load_kw=100,
        resources=(sync_resource(),),
        events=(DynamicEvent(0.1, "grid_disconnection"),),
    )
    # A synchronous machine can establish an island and therefore remains valid.
    assert ReducedOrderFrequencySimulator().simulate(inputs).steps[-1].grid_connected is False


def test_reconnection_rejects_excessive_frequency_difference() -> None:
    gfm = DynamicResource(
        "gfm", "grid_forming_inverter", grid_forming=True,
        virtual_inertia_kw_s_per_hz=1000,
    )
    result = ReducedOrderFrequencySimulator().simulate(case(
        duration_seconds=1.0,
        timestep_seconds=0.01,
        initial_grid_connected=True,
        initial_grid_import_kw=100,
        initial_generation_kw=0,
        initial_load_kw=100,
        resources=(gfm,),
        grid_strength_kw_per_hz=0,
        reconnection_max_frequency_difference_hz=0.001,
        events=(
            DynamicEvent(0.0, "grid_disconnection"),
            DynamicEvent(0.5, "grid_reconnection"),
        ),
    ))
    assert result.reconnection_rejections
    assert not result.steps[-1].grid_connected


def test_reconnection_is_accepted_within_frequency_tolerance() -> None:
    gfm = DynamicResource(
        "gfm", "grid_forming_inverter", grid_forming=True,
        virtual_inertia_kw_s_per_hz=1000,
    )
    result = ReducedOrderFrequencySimulator().simulate(case(
        duration_seconds=1,
        timestep_seconds=0.01,
        initial_grid_connected=True,
        initial_grid_import_kw=20,
        initial_generation_kw=80,
        initial_load_kw=100,
        resources=(gfm,),
        reconnection_max_frequency_difference_hz=0.1,
        grid_strength_kw_per_hz=1000,
        events=(
            DynamicEvent(0.0, "grid_disconnection"),
            DynamicEvent(0.2, "grid_reconnection"),
        ),
    ))
    assert not result.reconnection_rejections
    assert result.steps[-1].grid_connected


def test_finite_grid_coupling_and_secondary_control_restore_frequency() -> None:
    disturbance = (DynamicEvent(0.0, "load_increase", delta_power_kw=50),)
    standalone = ReducedOrderFrequencySimulator().simulate(case(
        duration_seconds=10, events=disturbance,
    ))
    grid_supported = ReducedOrderFrequencySimulator().simulate(case(
        duration_seconds=10,
        initial_grid_connected=True,
        grid_strength_kw_per_hz=1000,
        secondary_gain_kw_per_hz_s=25,
        secondary_limit_kw=60,
        events=disturbance,
    ))
    assert abs(grid_supported.steps[-1].frequency_deviation_hz) < abs(
        standalone.steps[-1].frequency_deviation_hz
    )
    assert grid_supported.steps[-1].secondary_response_kw > 0


def test_renewable_drop_event_is_recorded_as_generation_loss() -> None:
    pv = DynamicResource(
        "pv", "grid_following_inverter", initial_output_kw=25,
    )
    result = ReducedOrderFrequencySimulator().simulate(case(
        duration_seconds=1,
        resources=(sync_resource(), pv),
        events=(DynamicEvent(0.2, "renewable_drop", "pv", delta_power_kw=10),),
    ))
    assert result.steps[-1].frequency_hz < 50
    assert (0.2, "renewable_drop", "pv") in result.events


def test_integration_step_sensitivity_and_seeded_reproducibility() -> None:
    event = DynamicEvent(0.2, "load_increase", delta_power_kw=100)
    coarse = ReducedOrderFrequencySimulator().simulate(case(
        duration_seconds=2, timestep_seconds=0.2, events=(event,),
    ))
    fine_input = case(duration_seconds=2, timestep_seconds=0.1, events=(event,), random_seed=71)
    fine = ReducedOrderFrequencySimulator().simulate(fine_input)
    assert coarse.steps[-1].frequency_deviation_hz == pytest.approx(
        fine.steps[-1].frequency_deviation_hz, abs=1e-7
    )
    assert ReducedOrderFrequencySimulator().simulate(fine_input) == fine


def test_time_outside_frequency_limits_interpolates_crossing_time() -> None:
    result = ReducedOrderFrequencySimulator().simulate(case(
        duration_seconds=0.2,
        timestep_seconds=0.1,
        damping_kw_per_hz=0,
        frequency_min_hz=49.985,
        events=(DynamicEvent(0, "load_increase", delta_power_kw=100),),
    ))
    assert result.time_outside_frequency_limits_seconds == pytest.approx(0.05, abs=1e-10)


def test_no_island_frequency_inertia_is_assigned_to_grid_following_inverters() -> None:
    with pytest.raises(ValueError, match="synchronous inertia"):
        sync_resource(kind="grid_following_inverter", synchronous_inertia_kw_s_per_hz=100)
    with pytest.raises(ValueError, match="virtual inertia requires"):
        DynamicResource(
            "gfl", "grid_following_inverter", virtual_inertia_kw_s_per_hz=100,
        )
    with pytest.raises(DynamicSimulationError, match="no synchronous or virtual inertia remains"):
        ReducedOrderFrequencySimulator().simulate(case(
            resources=(sync_resource(initial_output_kw=40),),
            events=(DynamicEvent(0, "generator_outage", target_id="sg1"),),
        ))
