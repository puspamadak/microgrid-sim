from __future__ import annotations

import pytest

from gridtwin.components.battery import BatterySpec
from gridtwin.components.generator import ConventionalGeneratorSpec
from gridtwin.core.operating import FaultEvent, OperatingModeError, OperatingMode
from gridtwin.core.types import MicrogridInput
from gridtwin.ems.base import EMSContext, LoadDispatchSetpoint
from gridtwin.ems.optimization_controller import OptimizationEMSController
from gridtwin.ems.rule_based_controller import RuleBasedEMS, RuleBasedEMSConfig
from gridtwin.network.base import NetworkInput, NetworkLoadProfile
from gridtwin.network.distributed_generation import ConventionalGeneratorConfig
from gridtwin.network.ieee33 import IEEE33Config
from gridtwin.network.power_flow import PandapowerIEEE33Simulator
from gridtwin.simulation.engine import TimeSeriesMicrogridSimulator


def _generator(**updates: object) -> ConventionalGeneratorSpec:
    values: dict[str, object] = {
        "id": "diesel-1",
        "bus": 18,
        "capacity_kw": 80.0,
        "marginal_cost_per_kwh": 0.1,
        "emissions_kg_per_kwh": 0.5,
    }
    values.update(updates)
    return ConventionalGeneratorSpec(**values)


def _inputs(
    generator: ConventionalGeneratorSpec,
    *,
    fault_events: tuple[FaultEvent, ...] = (),
) -> MicrogridInput:
    return MicrogridInput(
        load_kw=(100.0,),
        renewable_generation_kw=(0.0,),
        timestep_hours=1.0,
        conventional_generator=generator,
        conventional_generator_available_kw=(generator.capacity_kw,),
        grid_import_limit_kw=50.0,
        grid_import_price_per_kwh=0.5,
        fault_events=fault_events,
    )


def test_rule_based_dispatch_uses_conventional_generation_with_cost_and_balance() -> None:
    result = TimeSeriesMicrogridSimulator(
        ems_controller=RuleBasedEMS(RuleBasedEMSConfig(policy="renewable_first"))
    ).simulate(_inputs(_generator()))

    assert result.conventional_generation_kw == pytest.approx((80.0,))
    assert result.grid_import_kw == pytest.approx((20.0,))
    assert result.unserved_load_kw == pytest.approx((0.0,))
    assert result.power_balance_error_kw == pytest.approx((0.0,))


def test_generator_outage_is_applied_by_configured_device_id() -> None:
    result = TimeSeriesMicrogridSimulator(
        ems_controller=RuleBasedEMS()
    ).simulate(
        _inputs(
            _generator(),
            fault_events=(FaultEvent(0, "generator_outage", "diesel-1"),),
        )
    )

    assert result.conventional_generation_kw == pytest.approx((0.0,))
    assert result.grid_import_kw == pytest.approx((50.0,))
    assert result.unserved_load_kw == pytest.approx((50.0,))


def test_optimization_ems_includes_dispatchable_generator_in_balance() -> None:
    generator = _generator()
    controller = OptimizationEMSController(
        algorithm="pso",
        random_seed=11,
        population_size=4,
        iterations=1,
        horizon_steps=1,
    )
    decision = controller.dispatch(
        EMSContext(
            time_hours=0.0,
            timestep_hours=1.0,
            operating_mode=OperatingMode.GRID_CONNECTED,
            loads=(LoadDispatchSetpoint("site", 100.0, 0.0),),
            pv_available_kw=0.0,
            pv_available_reactive_kvar=0.0,
            wind_available_kw=0.0,
            wind_available_reactive_kvar=0.0,
            battery=BatterySpec(
                capacity_kwh=100.0,
                max_charge_power_kw=20.0,
                max_discharge_power_kw=20.0,
                charge_efficiency=0.95,
                discharge_efficiency=0.95,
                min_soc=0.1,
                max_soc=0.9,
                initial_soc=0.5,
            ),
            battery_soc=0.5,
            battery_requested_reactive_kvar=0.0,
            grid_available=True,
            grid_import_limit_kw=50.0,
            grid_export_limit_kw=0.0,
            grid_import_price_per_kwh=0.5,
            grid_export_price_per_kwh=0.0,
            conventional_generator=generator,
            generator_available_kw=generator.capacity_kw,
        )
    )

    assert 0.0 < decision.dispatch.conventional_generator_kw <= generator.capacity_kw
    served_kw = sum(
        load.demand_active_kw * load.served_fraction for load in decision.dispatch.loads
    )
    assert (
        decision.dispatch.conventional_generator_kw
        + decision.dispatch.grid_import_kw
        + decision.dispatch.battery_active_kw
    ) == pytest.approx(served_kw)


def test_network_ac_model_maps_conventional_generation_and_named_outage() -> None:
    network_input = NetworkInput(
        load_profiles=(NetworkLoadProfile("hospital", 18, (100.0,), (35.0,)),),
        replace_benchmark_loads=True,
    )
    base = PandapowerIEEE33Simulator().simulate(
        network_input,
        IEEE33Config(min_voltage_pu=0.5, max_voltage_pu=1.5),
    )
    generator = ConventionalGeneratorConfig(
        bus=18,
        generation_kw=(50.0,),
        reactive_power_kvar=(10.0,),
        capacity_kw=80.0,
        min_reactive_power_kvar=-20.0,
        max_reactive_power_kvar=20.0,
        id="diesel-1",
    )
    generated = PandapowerIEEE33Simulator().simulate(
        network_input,
        IEEE33Config(
            min_voltage_pu=0.5,
            max_voltage_pu=1.5,
            generators=(generator,),
        ),
    )
    outaged = PandapowerIEEE33Simulator().simulate(
        network_input,
        IEEE33Config(
            min_voltage_pu=0.5,
            max_voltage_pu=1.5,
            generators=(generator,),
            fault_events=(FaultEvent(0, "generator_outage", "diesel-1"),),
        ),
    )

    assert generated.snapshots[0].grid_active_exchange_kw < base.snapshots[0].grid_active_exchange_kw
    assert outaged.snapshots[0].grid_active_exchange_kw == pytest.approx(
        base.snapshots[0].grid_active_exchange_kw
    )


def test_grid_forming_conventional_generator_can_reference_an_island() -> None:
    result = PandapowerIEEE33Simulator().simulate(
        NetworkInput(
            load_profiles=(NetworkLoadProfile("hospital", 18, (50.0,), (10.0,)),),
            replace_benchmark_loads=True,
        ),
        IEEE33Config(
            min_voltage_pu=0.5,
            max_voltage_pu=1.5,
            grid_available=(False,),
            generators=(
                ConventionalGeneratorConfig(
                    bus=18,
                    generation_kw=(50.0,),
                    capacity_kw=80.0,
                    id="diesel-1",
                    grid_forming=True,
                ),
            ),
        ),
    )

    assert result.converged

    with pytest.raises(OperatingModeError, match="no available grid-forming reference"):
        PandapowerIEEE33Simulator().simulate(
            NetworkInput(
                load_profiles=(NetworkLoadProfile("hospital", 18, (50.0,), (10.0,)),),
                replace_benchmark_loads=True,
            ),
            IEEE33Config(
                min_voltage_pu=0.5,
                max_voltage_pu=1.5,
                grid_available=(False,),
                generators=(
                    ConventionalGeneratorConfig(
                        bus=18,
                        generation_kw=(50.0,),
                        capacity_kw=80.0,
                        id="diesel-1",
                        grid_forming=False,
                    ),
                ),
            ),
        )
