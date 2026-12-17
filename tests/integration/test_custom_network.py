import pytest

from gridtwin.network import (
    CustomNetworkBuilder,
    CustomNetworkSimulator,
    CustomPVSpec,
    CustomWindSpec,
)


def test_code_built_network_runs_time_varying_power_flow() -> None:
    builder = CustomNetworkBuilder(min_voltage_pu=0.8, max_voltage_pu=1.1)
    source = builder.add_bus("source", 12.66)
    feeder = builder.add_bus("feeder", 12.66)
    builder.set_external_grid(source)
    builder.add_line(
        source,
        feeder,
        length_km=1.0,
        resistance_ohm_per_km=0.4,
        reactance_ohm_per_km=0.3,
        max_current_ka=0.2,
    )
    builder.add_load(feeder, (100.0, 150.0), reactive_power_kvar=40.0, name="homes")
    builder.add_pv(feeder, (20.0, 30.0), name="rooftop-pv")
    builder.add_wind(source, 10.0, name="wind-turbine")
    builder.add_battery(
        feeder,
        (-5.0, 10.0),
        capacity_kwh=50.0,
        initial_soc=0.6,
        name="community-battery",
    )
    builder.add_statcom(feeder, (0.0, 10.0), name="reactive-support")

    network = builder.build()
    result = CustomNetworkSimulator().simulate(network)

    assert len(result.snapshots) == 2
    assert [len(snapshot.buses) for snapshot in result.snapshots] == [2, 2]
    assert [len(snapshot.lines) for snapshot in result.snapshots] == [1, 1]
    assert result.snapshots[0].total_active_losses_kw != result.snapshots[1].total_active_losses_kw
    assert all(snapshot.lines[0].from_bus == source for snapshot in result.snapshots)
    line = result.snapshots[0].lines[0]
    assert line.current_a is not None and line.current_a > 0
    assert line.rated_current_a == pytest.approx(200.0)
    assert line.loading_percent == pytest.approx(
        line.current_a / line.rated_current_a * 100.0
    )
    assert line.relative_current_utilization_percent == pytest.approx(100.0)
    assert result.converged


def test_builder_requires_external_grid_and_aligned_component_profiles() -> None:
    builder = CustomNetworkBuilder()
    bus = builder.add_bus("bus", 11.0)
    builder.add_load(bus, (100.0, 150.0))

    with pytest.raises(ValueError, match="external grid"):
        builder.build()

    builder.set_external_grid(bus)
    builder.add_pv(bus, (10.0, 20.0, 30.0))
    with pytest.raises(ValueError, match="profiles must have length"):
        builder.build()


def test_builder_rejects_nonexistent_bus_component() -> None:
    builder = CustomNetworkBuilder()
    with pytest.raises(ValueError, match="existing 1-based bus"):
        builder.add_load(1, 10.0)


def test_named_pv_wind_specs_support_switching_and_time_profiles() -> None:
    builder = CustomNetworkBuilder()
    source = builder.add_bus("source", 12.66)
    feeder = builder.add_bus("feeder", 12.66)
    builder.set_external_grid(source)
    builder.add_line(
        source, feeder, length_km=1.0,
        resistance_ohm_per_km=0.4, reactance_ohm_per_km=0.3,
        max_current_ka=0.2,
    )
    builder.add_load(feeder, (100.0, 100.0), switching_profile=(True, False))
    builder.add_pv(
        feeder,
        CustomPVSpec(
            active_power_kw=(30.0, 50.0),
            reactive_power_kvar=(0.0, 5.0),
            name="roof-pv",
            switching_profile=(True, False),
        ),
    )
    builder.add_wind(
        source,
        CustomWindSpec(
            active_power_kw=(20.0, 40.0),
            name="north-wind",
            switching_profile=(False, True),
        ),
    )

    network = builder.build()
    result = CustomNetworkSimulator().simulate(network)

    assert network.time_steps == 2
    assert len(result.snapshots) == 2
    assert result.snapshots[0].buses
    assert result.converged


@pytest.mark.parametrize("load_type", ("R", "RL", "RLC"))
def test_r_rl_rlc_load_types_accept_switching_profiles(load_type: str) -> None:
    builder = CustomNetworkBuilder()
    source = builder.add_bus("source", 12.66)
    load_bus = builder.add_bus("load", 12.66)
    builder.set_external_grid(source)
    builder.add_line(
        source, load_bus, length_km=1.0,
        resistance_ohm_per_km=0.4, reactance_ohm_per_km=0.3,
        max_current_ka=0.2,
    )
    kwargs = {"rated_voltage_kv": 12.66, "resistance_ohm": 100.0}
    if load_type in ("RL", "RLC"):
        kwargs["inductance_h"] = 0.1
    if load_type == "RLC":
        kwargs["capacitance_f"] = 100e-6

    builder.add_load(
        load_bus,
        0.0,
        name=f"{load_type}-house",
        load_type=load_type,
        switching_profile=(True, False),
        **kwargs,
    )

    network = builder.build()
    result = CustomNetworkSimulator().simulate(network)

    assert network.time_steps == 2
    assert len(result.snapshots) == 2
    assert result.converged
