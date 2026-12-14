"""Run-level and distribution-network performance metrics."""

from dataclasses import dataclass
from math import isfinite
from typing import Sequence, TYPE_CHECKING

if TYPE_CHECKING:
    from gridtwin.networks.ieee33 import NetworkResult


@dataclass(frozen=True)
class PerformanceMetrics:
    energy_cost: float | None = None
    renewable_fraction: float | None = None
    unserved_energy_kwh: float | None = None
    runtime_seconds: float | None = None


@dataclass(frozen=True)
class NetworkPerformanceMetrics:
    active_power_losses_kwh: float
    reactive_power_losses_kvarh: float
    minimum_voltage_pu: float
    maximum_voltage_pu: float
    voltage_deviation_pu: float
    maximum_line_loading_percent: float | None
    renewable_penetration: float | None


def summarize_network_result(
    result: "NetworkResult | dict[str, object]",
    timestep_hours: float,
    *,
    load_kw: Sequence[float] | None = None,
    renewable_generation_kw: Sequence[float] | None = None,
) -> NetworkPerformanceMetrics:
    """Aggregate IEEE-33 snapshots; renewable penetration requires both profiles.

    Voltage deviation is the mean absolute deviation of all bus voltages from
    1.0 pu across all snapshots. Renewable penetration is renewable energy
    divided by load energy and is not inferred from power-flow results.
    """
    def field(value: object, name: str, default: object = None) -> object:
        if isinstance(value, dict):
            return value.get(name, default)
        return getattr(value, name, default)

    snapshots = field(result, "snapshots", ())
    if not snapshots:
        raise ValueError("network result must contain at least one power-flow snapshot")
    if not isfinite(timestep_hours) or timestep_hours <= 0:
        raise ValueError("timestep_hours must be finite and positive")
    if (load_kw is None) != (renewable_generation_kw is None):
        raise ValueError("load_kw and renewable_generation_kw must be supplied together")
    if load_kw is not None and renewable_generation_kw is not None:
        if len(load_kw) != len(snapshots) or len(renewable_generation_kw) != len(snapshots):
            raise ValueError("profile lengths must match the network snapshot count")
        if any(not isfinite(value) or value < 0 for value in (*load_kw, *renewable_generation_kw)):
            raise ValueError("load and renewable generation profiles must be finite and nonnegative")

    buses = [
        field(bus, "voltage_pu")
        for snapshot in snapshots
        for bus in field(snapshot, "buses", ())
    ]
    if not buses:
        raise ValueError("network snapshots must contain bus voltage results")
    line_loading = [
        field(line, "loading_percent")
        for snapshot in snapshots
        for line in field(snapshot, "lines", ())
        if field(line, "loading_percent") is not None
    ]
    renewable_penetration = None
    if load_kw is not None and renewable_generation_kw is not None:
        load_energy = sum(load_kw) * timestep_hours
        renewable_energy = sum(renewable_generation_kw) * timestep_hours
        renewable_penetration = renewable_energy / load_energy if load_energy else None

    return NetworkPerformanceMetrics(
        active_power_losses_kwh=sum(field(snapshot, "total_active_losses_kw") for snapshot in snapshots)
        * timestep_hours,
        reactive_power_losses_kvarh=sum(field(snapshot, "total_reactive_losses_kvar") for snapshot in snapshots)
        * timestep_hours,
        minimum_voltage_pu=min(buses),
        maximum_voltage_pu=max(buses),
        voltage_deviation_pu=sum(abs(voltage - 1.0) for voltage in buses) / len(buses),
        maximum_line_loading_percent=max(line_loading) if line_loading else None,
        renewable_penetration=renewable_penetration,
    )
