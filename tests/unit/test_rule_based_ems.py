from dataclasses import replace

import pytest

from gridtwin.components.battery import BatterySpec, aggregate_battery_spec
from gridtwin.components.generator import ConventionalGeneratorSpec
from gridtwin.components.inverter import InverterSpec
from gridtwin.components.load import PriorityLoadSpec
from gridtwin.components.statcom import STATCOMSpec
from gridtwin.core.operating import FaultEvent, GridModeEvent, OperatingMode
from gridtwin.core.types import MicrogridInput
from gridtwin.ems.base import EMSContext, EMSNetworkMeasurements
from gridtwin.ems.coordinated_dispatch import (
    CoordinatedDispatchRequest,
    DispatchConstraintViolation,
    LoadDispatchSetpoint,
)
from gridtwin.ems.rule_based_controller import RuleBasedEMS, RuleBasedEMSConfig
from gridtwin.simulation.engine import TimeSeriesMicrogridSimulator


def battery() -> BatterySpec:
    return BatterySpec(
        capacity_kwh=100,
        max_charge_power_kw=50,
        max_discharge_power_kw=100,
        charge_efficiency=1,
        discharge_efficiency=1,
        min_soc=0.1,
        max_soc=0.9,
        initial_soc=0.8,
    )


def context(
    *,
    policy="renewable_first",
    grid_available=True,
    soc=0.8,
    price=0.3,
    pv=0.0,
    network=EMSNetworkMeasurements(),
    loads=(LoadDispatchSetpoint("flexible", 100, 30),),
    statcoms=(),
):
    load_specs = (
        PriorityLoadSpec(
            id="flexible",
            bus=5,
            active_power_kw=100,
            reactive_power_kvar=30,
            priority_weight=1,
            min_served_fraction=0.2,
            interruptible=True,
        ),
    ) if loads else ()
    return EMSContext(
        time_hours=0,
        timestep_hours=1,
        operating_mode=(
            OperatingMode.GRID_CONNECTED if grid_available else OperatingMode.ISLANDED
        ),
        loads=loads,
        load_specs=load_specs,
        pv_available_kw=pv,
        pv_available_reactive_kvar=0,
        wind_available_kw=0,
        wind_available_reactive_kvar=0,
        battery=battery(),
        battery_soc=soc,
        battery_requested_reactive_kvar=0,
        grid_available=grid_available,
        grid_import_limit_kw=100,
        grid_export_limit_kw=100,
        grid_import_price_per_kwh=price,
        grid_export_price_per_kwh=0.05,
        network=network,
        statcoms=statcoms,
    )


def expired_load_context(
    demand_kw: float,
    *,
    grid_available: bool = True,
    grid_import_limit_kw: float = 0.0,
    battery_spec: BatterySpec | None = None,
    battery_soc: float | None = None,
    generator: ConventionalGeneratorSpec | None = None,
    generator_available_kw: float = 0.0,
) -> EMSContext:
    load = LoadDispatchSetpoint("clinic", demand_kw, 0.0, 0.0)
    spec = PriorityLoadSpec(
        id="clinic",
        bus=5,
        active_power_kw=demand_kw,
        priority_weight=100.0,
        min_served_fraction=0.0,
        max_interruption_duration_hours=0.5,
    )
    previous = CoordinatedDispatchRequest(loads=(load,))
    return EMSContext(
        time_hours=0.5,
        timestep_hours=0.5,
        operating_mode=(
            OperatingMode.GRID_CONNECTED if grid_available else OperatingMode.ISLANDED
        ),
        loads=(load,),
        load_specs=(spec,),
        pv_available_kw=0.0,
        pv_available_reactive_kvar=0.0,
        wind_available_kw=0.0,
        wind_available_reactive_kvar=0.0,
        battery=battery_spec,
        battery_soc=battery_soc,
        battery_requested_reactive_kvar=0.0,
        grid_available=grid_available,
        grid_import_limit_kw=grid_import_limit_kw,
        grid_export_limit_kw=0.0,
        grid_import_price_per_kwh=0.3,
        grid_export_price_per_kwh=0.0,
        previous_dispatch=previous,
        conventional_generator=generator,
        generator_available_kw=generator_available_kw,
        interruption_duration_hours_by_load=(("clinic", 0.5),),
    )


def test_renewable_first_uses_battery_before_grid_but_keeps_reserve() -> None:
    decision = RuleBasedEMS(
        RuleBasedEMSConfig(policy="renewable_first", battery_reserve_soc=0.5)
    ).dispatch(context())

    assert decision.dispatch.battery_active_kw == pytest.approx(30)
    assert decision.dispatch.grid_import_kw == pytest.approx(70)
    assert "storage: discharge to cover deficit subject to reserve policy" in decision.rules_applied


def test_battery_reserve_first_imports_before_discharging() -> None:
    decision = RuleBasedEMS(
        RuleBasedEMSConfig(policy="battery_reserve_first")
    ).dispatch(context())

    assert decision.dispatch.battery_active_kw == 0
    assert decision.dispatch.grid_import_kw == 100


def test_expired_load_restoration_uses_available_battery_discharge() -> None:
    store = battery()
    decision = RuleBasedEMS().dispatch(
        expired_load_context(
            50.0,
            battery_spec=store,
            battery_soc=0.8,
        )
    ).dispatch

    assert decision.loads[0].served_fraction == 1.0
    assert decision.battery_active_kw == pytest.approx(50.0)
    assert decision.grid_import_kw == 0.0
    assert decision.battery_active_kw <= store.feasible_power_bounds_kw(
        soc=0.8,
        timestep_hours=0.5,
    )[1]


def test_expired_load_restoration_uses_available_conventional_generator() -> None:
    generator = ConventionalGeneratorSpec(
        capacity_kw=50.0,
        marginal_cost_per_kwh=0.0,
    )
    decision = RuleBasedEMS().dispatch(
        expired_load_context(
            50.0,
            grid_import_limit_kw=50.0,
            generator=generator,
            generator_available_kw=50.0,
        )
    ).dispatch

    assert decision.loads[0].served_fraction == 1.0
    assert decision.conventional_generator_kw == pytest.approx(50.0)
    assert decision.grid_import_kw == 0.0


def test_expired_load_restoration_uses_available_grid_import() -> None:
    decision = RuleBasedEMS().dispatch(
        expired_load_context(
            50.0,
            grid_import_limit_kw=50.0,
        )
    ).dispatch

    assert decision.loads[0].served_fraction == 1.0
    assert decision.grid_import_kw == pytest.approx(50.0)


def test_default_rule_dispatch_uses_battery_down_to_component_minimum_soc() -> None:
    first = RuleBasedEMS().dispatch(context(soc=0.2))
    second = RuleBasedEMS().dispatch(context(soc=0.2))

    assert first == second
    assert first.dispatch.battery_active_kw == pytest.approx(10)
    assert first.dispatch.grid_import_kw == pytest.approx(90)


def test_rule_dispatch_avoids_grid_import_when_renewables_and_battery_cover_load() -> None:
    decision = RuleBasedEMS().dispatch(context(pv=40.0))

    assert decision.dispatch.pv_active_kw == pytest.approx(40.0)
    assert decision.dispatch.battery_active_kw == pytest.approx(60.0)
    assert decision.dispatch.grid_import_kw == 0.0


def test_grid_import_covers_fleet_shortfall_after_battery_outage() -> None:
    first_battery = battery()
    second_battery = battery()
    aggregate = aggregate_battery_spec((first_battery, second_battery))
    assert aggregate is not None
    load = PriorityLoadSpec(
        id="clinic",
        bus=5,
        active_power_kw=200.0,
        priority_weight=100.0,
        min_served_fraction=0.0,
        interruptible=True,
    )
    result = TimeSeriesMicrogridSimulator(
        ems_controller=RuleBasedEMS()
    ).simulate(
        MicrogridInput(
            load_kw=(200.0,),
            renewable_generation_kw=(100.0,),
            pv_generation_kw=(100.0,),
            timestep_hours=1.0,
            battery=aggregate,
            batteries=(first_battery, second_battery),
            battery_ids=("battery-west", "battery-east"),
            initial_soc=0.8,
            grid_import_limit_kw=100.0,
            load_specs=(load,),
            load_profiles_kw=((200.0,),),
            fault_events=(
                FaultEvent(
                    step=0,
                    kind="generator_outage",
                    target_id="battery-west",
                ),
            ),
        )
    )

    assert result.battery_power_by_device[0] == pytest.approx((0.0,))
    assert result.battery_power_by_device[1] == pytest.approx((70.0,))
    assert result.grid_import_kw == pytest.approx((30.0,))
    assert result.served_load_kw == pytest.approx((200.0,))
    assert result.unserved_load_kw == pytest.approx((0.0,))
    assert result.power_balance_error_kw == pytest.approx((0.0,))


def test_cost_aware_policy_uses_tariff_against_battery_wear() -> None:
    controller = RuleBasedEMS(
        RuleBasedEMSConfig(policy="cost_aware_grid", battery_wear_cost_per_kwh=0.2)
    )
    cheap = controller.dispatch(context(price=0.1)).dispatch
    expensive = controller.dispatch(context(price=0.4)).dispatch

    assert cheap.battery_active_kw == 0
    assert cheap.grid_import_kw == 100
    assert expensive.battery_active_kw > 0


def test_islanded_emergency_dispatch_never_uses_grid() -> None:
    decision = RuleBasedEMS(
        RuleBasedEMSConfig(policy="islanded_emergency", battery_reserve_soc=0.7)
    ).dispatch(context(grid_available=False, soc=0.5))

    assert decision.dispatch.grid_import_kw == 0
    assert decision.dispatch.grid_export_kw == 0
    assert decision.dispatch.battery_active_kw > 0


def test_renewable_surplus_charges_battery_within_soc_limit() -> None:
    decision = RuleBasedEMS().dispatch(context(pv=150))

    assert decision.dispatch.battery_active_kw == pytest.approx(-10)
    assert decision.dispatch.battery_available_charge_kw == 10


def test_restoration_is_incremental_and_preserves_priority_order() -> None:
    specs = (
        PriorityLoadSpec(
            id="critical",
            bus=1,
            active_power_kw=50,
            priority_weight=100,
            min_served_fraction=1,
            interruptible=False,
        ),
        PriorityLoadSpec(
            id="flexible",
            bus=2,
            active_power_kw=100,
            priority_weight=1,
            min_served_fraction=0,
            interruptible=True,
        ),
    )
    previous = CoordinatedDispatchRequest(
        loads=(
            LoadDispatchSetpoint("critical", 50, 0, 1),
            LoadDispatchSetpoint("flexible", 100, 0, 0.2),
        )
    )
    restore_context = EMSContext(
        time_hours=1,
        timestep_hours=1,
        operating_mode=OperatingMode.GRID_CONNECTED,
        loads=previous.loads,
        load_specs=specs,
        pv_available_kw=0,
        pv_available_reactive_kvar=0,
        wind_available_kw=0,
        wind_available_reactive_kvar=0,
        battery=None,
        battery_soc=None,
        battery_requested_reactive_kvar=0,
        grid_available=True,
        grid_import_limit_kw=100,
        grid_export_limit_kw=100,
        grid_import_price_per_kwh=0.2,
        grid_export_price_per_kwh=0.05,
        previous_dispatch=previous,
    )

    decision = RuleBasedEMS(
        RuleBasedEMSConfig(restoration_fraction_per_step=0.25)
    ).dispatch(restore_context)

    assert decision.dispatch.loads[0].served_fraction == 1
    assert decision.dispatch.loads[1].served_fraction == pytest.approx(0.45)


def test_rule_ems_restoration_waits_for_configured_delay() -> None:
    spec = PriorityLoadSpec(
        id="flexible",
        bus=5,
        active_power_kw=100.0,
        priority_weight=1.0,
        min_served_fraction=0.0,
        recovery_delay_hours=1.0,
    )
    previous = CoordinatedDispatchRequest(
        loads=(LoadDispatchSetpoint("flexible", 100.0, 30.0, 0.2),)
    )
    controller = RuleBasedEMS(
        RuleBasedEMSConfig(restoration_fraction_per_step=0.25)
    )
    first_context = replace(
        context(loads=previous.loads),
        timestep_hours=0.5,
        load_specs=(spec,),
        previous_dispatch=previous,
        interruption_duration_hours_by_load=(("flexible", 0.5),),
    )
    first = controller.dispatch(first_context)
    assert first.dispatch.loads[0].served_fraction == pytest.approx(0.2)

    second_context = replace(
        first_context,
        time_hours=0.5,
        loads=first.dispatch.loads,
        previous_dispatch=first.dispatch,
        interruption_duration_hours_by_load=(("flexible", 1.0),),
    )
    second = controller.dispatch(second_context)
    assert second.dispatch.loads[0].served_fraction == pytest.approx(0.45)


def test_rule_ems_prioritizes_load_reaching_maximum_interruption() -> None:
    specs = (
        PriorityLoadSpec(
            id="standard",
            bus=5,
            active_power_kw=100.0,
            priority_weight=100.0,
            min_served_fraction=0.0,
        ),
        PriorityLoadSpec(
            id="urgent",
            bus=6,
            active_power_kw=100.0,
            priority_weight=1.0,
            min_served_fraction=0.0,
            recovery_delay_hours=0.5,
            max_interruption_duration_hours=0.5,
        ),
    )
    previous = CoordinatedDispatchRequest(
        loads=(
            LoadDispatchSetpoint("standard", 100.0, 0.0, 0.2),
            LoadDispatchSetpoint("urgent", 100.0, 0.0, 0.2),
        )
    )
    base = replace(
        context(loads=()),
        loads=previous.loads,
        timestep_hours=0.5,
        load_specs=specs,
        previous_dispatch=previous,
        interruption_duration_hours_by_load=(("urgent", 0.5),),
    )

    decision = RuleBasedEMS(
        RuleBasedEMSConfig(restoration_fraction_per_step=0.25)
    ).dispatch(base)
    fractions = {
        load.load_id: load.served_fraction for load in decision.dispatch.loads
    }

    assert fractions["urgent"] == pytest.approx(1.0)
    assert fractions["standard"] == pytest.approx(0.2)


def test_network_measurements_trigger_load_and_voltage_support_response() -> None:
    statcom = STATCOMSpec(
        id="support",
        bus=5,
        rated_reactive_power_kvar=50,
    )
    network = EMSNetworkMeasurements(
        bus_voltages_pu=((5, 0.90),),
        line_loading_percent=((2, 120.0),),
        constraint_violations=(
            DispatchConstraintViolation("thermal", "line-2", 120, 100, 20),
        ),
    )
    decision = RuleBasedEMS(
        RuleBasedEMSConfig(voltage_support_low_pu=0.95, line_loading_limit_percent=100)
    ).dispatch(context(network=network, statcoms=(statcom,)))

    assert decision.dispatch.loads[0].served_fraction < 1.0
    assert decision.dispatch.statcom_reactive_kvar == pytest.approx(50)
    assert any("network:" in rule for rule in decision.rules_applied)


def test_controller_integrates_with_full_simulation_and_records_trace() -> None:
    load = PriorityLoadSpec(
        id="flexible",
        bus=5,
        active_power_kw=100,
        priority_weight=1,
        interruptible=True,
    )
    simulator = TimeSeriesMicrogridSimulator(
        ems_controller=RuleBasedEMS(RuleBasedEMSConfig(policy="renewable_first"))
    )
    result = simulator.simulate(
        MicrogridInput(
            load_kw=(100,),
            renewable_generation_kw=(30,),
            pv_generation_kw=(30,),
            timestep_hours=1,
            load_specs=(load,),
            load_profiles_kw=((100,),),
        )
    )

    assert result.grid_import_kw == pytest.approx((70,))
    assert result.power_balance_error_kw == pytest.approx((0,))
    assert result.ems_decision_trace
    assert result.ems_decision_trace[0][0] == 0


def test_rule_controller_restores_load_at_interruption_limit_in_simulation() -> None:
    load = PriorityLoadSpec(
        id="clinic",
        bus=5,
        active_power_kw=100.0,
        priority_weight=100.0,
        min_served_fraction=0.0,
        max_interruption_duration_hours=0.5,
    )
    result = TimeSeriesMicrogridSimulator(
        ems_controller=RuleBasedEMS()
    ).simulate(
        MicrogridInput(
            load_kw=(100.0, 100.0),
            renewable_generation_kw=(0.0, 100.0),
            pv_generation_kw=(0.0, 100.0),
            timestep_hours=0.5,
            grid_import_limit_kw=0.0,
            load_specs=(load,),
            load_profiles_kw=((100.0, 100.0),),
        )
    )

    assert result.load_served_fraction[0][0] == 0.0
    assert result.load_served_fraction[1][0] == 1.0
    assert result.unserved_load_kw[1] == pytest.approx(0.0)


def test_islanded_expired_load_restores_with_grid_forming_battery_limits() -> None:
    store = BatterySpec(
        capacity_kwh=100.0,
        max_charge_power_kw=50.0,
        max_discharge_power_kw=50.0,
        charge_efficiency=1.0,
        discharge_efficiency=1.0,
        min_soc=0.1,
        max_soc=0.9,
        initial_soc=0.8,
        inverter=InverterSpec(
            apparent_power_kva=50.0,
            min_power_factor=0.8,
        ),
    )
    load = PriorityLoadSpec(
        id="clinic",
        bus=5,
        active_power_kw=100.0,
        active_power_profile_kw=(100.0, 50.0),
        priority_weight=100.0,
        min_served_fraction=0.0,
        max_interruption_duration_hours=0.25,
    )
    result = TimeSeriesMicrogridSimulator(
        ems_controller=RuleBasedEMS(
            RuleBasedEMSConfig(policy="islanded_emergency")
        )
    ).simulate(
        MicrogridInput(
            load_kw=(100.0, 50.0),
            renewable_generation_kw=(0.0, 0.0),
            timestep_hours=0.25,
            battery=store,
            initial_soc=0.8,
            grid_available_at_start=False,
            grid_forming_sources=("battery",),
            grid_import_limit_kw=0.0,
            load_specs=(load,),
            load_profiles_kw=((100.0, 50.0),),
        )
    )

    assert result.operating_mode == (OperatingMode.ISLANDED, OperatingMode.ISLANDED)
    assert result.load_served_fraction == ((0.5,), (1.0,))
    assert result.grid_import_kw == (0.0, 0.0)
    assert all(store.min_soc <= soc <= store.max_soc for soc in result.battery_soc)
    assert all(
        power**2 + reactive**2 <= store.inverter.apparent_power_kva**2 + 1e-9
        for power, reactive in zip(
            result.battery_power_kw,
            result.battery_reactive_kvar,
        )
    )


def test_islanded_simulation_with_controller_disables_grid() -> None:
    store = battery()
    load = PriorityLoadSpec(
        id="flexible",
        bus=5,
        active_power_kw=100,
        priority_weight=1,
        interruptible=True,
    )
    result = TimeSeriesMicrogridSimulator(
        ems_controller=RuleBasedEMS(
            RuleBasedEMSConfig(policy="islanded_emergency", battery_reserve_soc=0.5)
        )
    ).simulate(
        MicrogridInput(
            load_kw=(100,),
            renewable_generation_kw=(0,),
            timestep_hours=1,
            battery=store,
            initial_soc=0.8,
            grid_mode_events=(GridModeEvent(0, "disconnect"),),
            grid_forming_sources=("battery",),
            load_specs=(load,),
            load_profiles_kw=((100,),),
            grid_import_limit_kw=100,
        )
    )

    assert result.operating_mode == (OperatingMode.ISLANDED,)
    assert result.grid_import_kw == (0,)
    assert result.battery_power_kw[0] > 0
    assert "mode: islanded; utility import/export disabled" in result.ems_decision_trace[0][1]


def test_full_simulation_passes_and_reports_network_violations() -> None:
    load = PriorityLoadSpec(
        id="flexible",
        bus=5,
        active_power_kw=100,
        priority_weight=1,
        interruptible=True,
    )
    violation = DispatchConstraintViolation("thermal", "line-2", 120, 100, 20)
    result = TimeSeriesMicrogridSimulator(
        ems_controller=RuleBasedEMS()
    ).simulate(
        MicrogridInput(
            load_kw=(100,),
            renewable_generation_kw=(0,),
            timestep_hours=1,
            load_specs=(load,),
            load_profiles_kw=((100,),),
            grid_import_limit_kw=100,
            network_measurements=(
                EMSNetworkMeasurements(
                    line_loading_percent=((2, 120),),
                    constraint_violations=(violation,),
                ),
            ),
        )
    )

    assert result.load_served_fraction[0][0] < 1
    assert any(item.kind == "thermal" for item in result.operating_constraint_violations)
    assert any("thermal overload" in rule for _, rules in result.ems_decision_trace for rule in rules)


def test_simulation_config_accepts_rule_policy_and_thresholds() -> None:
    from gridtwin.core.config import SimulationConfig

    config = SimulationConfig(
        environment="standalone",
        duration_hours=1,
        timestep_minutes=60,
        random_seed=7,
        rule_based_ems={
            "policy": "cost_aware_grid",
            "battery_reserve_soc": 0.3,
            "battery_wear_cost_per_kwh": 0.12,
        },
    )

    assert config.rule_based_ems.policy == "cost_aware_grid"
    assert config.rule_based_ems.battery_reserve_soc == 0.3
