import pytest

from gridtwin.core.types import MicrogridInput, ScheduledEnergyDispatch
from gridtwin.components.battery import BatterySpec
from gridtwin.components.inverter import InverterSpec
from gridtwin.components.load import PriorityLoadSpec
from gridtwin.components.solar import SolarPVSpec
from gridtwin.simulation.engine import TimeSeriesMicrogridSimulator
from gridtwin.simulation.operating import (
    FaultEvent,
    GridModeEvent,
    OperatingMode,
    OperatingModeError,
    ReconnectionLimits,
    validate_reconnection,
)


def test_grid_connected_mode_imports_from_utility() -> None:
    result = TimeSeriesMicrogridSimulator().simulate(
        MicrogridInput(load_kw=(100.0,), renewable_generation_kw=(0.0,), timestep_hours=1.0)
    )
    assert result.operating_mode == (OperatingMode.GRID_CONNECTED,)
    assert result.grid_available == (True,)
    assert result.grid_import_kw == (100.0,)


def test_grid_disconnect_island_reconnect_transition_and_grid_zero() -> None:
    dispatch = ScheduledEnergyDispatch(
        pv_generation_kw=(0.0, 0.0, 0.0), wind_generation_kw=(0.0, 0.0, 0.0),
        battery_power_kw=(0.0, 0.0, 0.0), battery_soc=(0.8, 0.8, 0.8),
        grid_import_kw=(100.0, 0.0, 100.0), grid_export_kw=(0.0, 0.0, 0.0),
        unserved_load_kw=(0.0, 0.0, 0.0),
    )
    result = TimeSeriesMicrogridSimulator().simulate(
        MicrogridInput(
            load_kw=(100.0, 100.0, 100.0), renewable_generation_kw=(0.0,) * 3,
            timestep_hours=1.0, scheduled_dispatch=dispatch,
            battery=BatterySpec(
                capacity_kwh=200, max_charge_power_kw=100, max_discharge_power_kw=100,
                charge_efficiency=1, discharge_efficiency=1, min_soc=0.1, max_soc=0.9,
                initial_soc=0.8,
            ), initial_soc=0.8, grid_forming_sources=("battery",),
            grid_mode_events=(
                GridModeEvent(1, "disconnect"),
                GridModeEvent(
                    2, "reconnect", voltage_difference_pu=0.01,
                    phase_angle_difference_degree=2.0, frequency_difference_hz=0.02,
                ),
            ),
        )
    )
    assert result.operating_mode == (
        OperatingMode.GRID_CONNECTED, OperatingMode.ISLANDED, OperatingMode.GRID_CONNECTED
    )
    assert result.grid_import_kw == (100.0, 0.0, 100.0)


def test_islanding_without_grid_forming_source_fails() -> None:
    inputs = MicrogridInput(
        load_kw=(10.0,), renewable_generation_kw=(10.0,), pv_generation_kw=(10.0,), timestep_hours=1.0,
        pv_spec=SolarPVSpec(
            capacity_kw=10, latitude_deg=0, day_of_year=1, panel_efficiency=1,
            inverter=InverterSpec(apparent_power_kva=10),
        ),
        grid_mode_events=(GridModeEvent(0, "disconnect"),),
    )
    with pytest.raises(OperatingModeError, match="no available grid-forming source"):
        TimeSeriesMicrogridSimulator().simulate(inputs)


def test_grid_forming_pv_islands_and_shortage_is_reported() -> None:
    result = TimeSeriesMicrogridSimulator().simulate(
        MicrogridInput(
            load_kw=(100.0,), renewable_generation_kw=(30.0,), pv_generation_kw=(30.0,),
            timestep_hours=1.0, grid_mode_events=(GridModeEvent(0, "disconnect"),),
            grid_forming_sources=("pv",),
            load_specs=(
                PriorityLoadSpec(id="critical", bus=1, active_power_kw=100, priority_weight=100,
                                 min_served_fraction=1.0, interruptible=False),
                PriorityLoadSpec(id="flexible", bus=2, active_power_kw=100, priority_weight=1),
            ),
            load_profiles_kw=((100.0,), (100.0,)),
        )
    )
    assert result.grid_import_kw == (0.0,)
    assert result.operating_mode == (OperatingMode.ISLANDED,)
    assert result.unserved_load_kw == pytest.approx((170.0,))
    assert result.load_shedding_kw[0][0] == 0.0
    assert result.load_shedding_kw[0][1] > 0.0
    assert result.power_balance_error_kw == pytest.approx((0.0,))


def test_generator_fault_can_remove_islands_only_forming_source() -> None:
    inputs = MicrogridInput(
        load_kw=(10.0, 10.0), renewable_generation_kw=(10.0, 10.0),
        pv_generation_kw=(10.0, 10.0), timestep_hours=1.0,
        grid_mode_events=(GridModeEvent(0, "disconnect"),),
        fault_events=(FaultEvent(1, "generator_outage", "pv"),),
        grid_forming_sources=("pv",),
    )
    with pytest.raises(OperatingModeError, match="lost its grid-forming source"):
        TimeSeriesMicrogridSimulator().simulate(inputs)


def test_outage_of_utility_bus_also_islands_the_energy_balance() -> None:
    result = TimeSeriesMicrogridSimulator().simulate(
        MicrogridInput(
            load_kw=(50.0,), renewable_generation_kw=(50.0,), pv_generation_kw=(50.0,),
            timestep_hours=1.0, fault_events=(FaultEvent(0, "bus_outage", "1"),),
            grid_forming_sources=("pv",), grid_forming_source_buses=(("pv", 18),),
        )
    )
    assert result.operating_mode == (OperatingMode.ISLANDED,)
    assert result.grid_import_kw == (0.0,)


def test_reconnection_compatibility_limits_are_explicit() -> None:
    limits = ReconnectionLimits()
    compatible = GridModeEvent(
        0, "reconnect", voltage_difference_pu=0.01,
        phase_angle_difference_degree=1.0, frequency_difference_hz=0.01,
    )
    incompatible = GridModeEvent(
        0, "reconnect", voltage_difference_pu=0.2,
        phase_angle_difference_degree=1.0, frequency_difference_hz=0.01,
    )
    assert validate_reconnection(compatible, limits).accepted
    assert not validate_reconnection(incompatible, limits).accepted
    assert "voltage magnitude difference" in validate_reconnection(incompatible, limits).errors[0]


def test_grid_import_ramp_is_enforced_and_violations_are_retained() -> None:
    result = TimeSeriesMicrogridSimulator().simulate(
        MicrogridInput(
            load_kw=(100.0, 100.0, 0.0), renewable_generation_kw=(0.0, 0.0, 0.0),
            timestep_hours=1.0, grid_import_limit_kw=100.0,
            max_grid_import_ramp_kw_per_hour=25.0,
        )
    )
    assert result.grid_import_kw[:2] == (25.0, 50.0)
    assert result.grid_import_kw[2] == 0.0
    assert any(
        violation.kind == "grid_import_ramp"
        for violation in result.operating_constraint_violations
    )
