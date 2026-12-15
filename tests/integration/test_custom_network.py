import pytest

from gridtwin.network import CustomNetworkBuilder, CustomNetworkSimulator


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
