"""Shared records and protocols for distribution network simulations."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import Protocol, TYPE_CHECKING

from gridtwin.components.reactive import ReactiveDispatchResult
from gridtwin.network.validation import _validate_bus

if TYPE_CHECKING:
    from gridtwin.network.ieee33 import IEEE33Config


@dataclass(frozen=True)
class NetworkInput:
    """Optional constant additions to benchmark loads and active DER injections."""

    bus_load_kw: tuple[tuple[int, float], ...] = ()
    der_generation_kw: tuple[tuple[int, float], ...] = ()

    def __post_init__(self) -> None:
        for entries, label in ((self.bus_load_kw, "load"), (self.der_generation_kw, "DER")):
            buses = [bus for bus, _ in entries]
            if len(buses) != len(set(buses)):
                raise ValueError(f"{label} bus entries must be unique; aggregate same-bus devices")
            for bus in buses:
                _validate_bus(bus)
            if any(power_kw < 0 or not isfinite(power_kw) for _, power_kw in entries):
                raise ValueError(f"{label} powers must be finite and nonnegative kW")


@dataclass(frozen=True)
class BusResult:
    bus: int
    voltage_pu: float
    voltage_angle_degree: float
    in_service: bool = True


@dataclass(frozen=True)
class LineResult:
    line: int
    from_bus: int
    to_bus: int
    in_service: bool
    active_loss_kw: float
    reactive_loss_kvar: float
    loading_percent: float | None


@dataclass(frozen=True)
class ConstraintViolation:
    kind: str
    element: int
    measured: float
    limit: float
    excess: float


@dataclass(frozen=True)
class PowerFlowSnapshot:
    step: int
    buses: tuple[BusResult, ...]
    lines: tuple[LineResult, ...]
    total_active_losses_kw: float
    total_reactive_losses_kvar: float
    constraint_violations: tuple[ConstraintViolation, ...]
    topology_valid: bool = True
    topology_errors: tuple[str, ...] = ()
    topology_connected_buses: tuple[int, ...] = ()
    topology_isolated_buses: tuple[int, ...] = ()
    topology_island_count: int = 1
    topology_radial: bool = True
    switch_states: tuple[tuple[str, bool], ...] = ()
    switching_cost: float = 0.0
    reactive_dispatch: tuple[ReactiveDispatchResult, ...] = ()

    @property
    def feasible(self) -> bool:
        return self.topology_valid and not self.constraint_violations


@dataclass(frozen=True)
class NetworkResult:
    """Time-series results; legacy summary fields describe the final snapshot."""

    bus_voltage_pu: tuple[float, ...]
    total_losses_kw: float
    constraint_violations: tuple[float, ...]
    snapshots: tuple[PowerFlowSnapshot, ...] = field(default_factory=tuple)
    converged: bool = True

    @property
    def feasible(self) -> bool:
        return self.converged and all(snapshot.feasible for snapshot in self.snapshots)


class PowerFlowConvergenceError(RuntimeError):
    """Raised with the failing profile step when an AC power flow does not converge."""

    def __init__(self, step: int, message: str, snapshots: tuple[PowerFlowSnapshot, ...] = ()) -> None:
        self.step = step
        self.snapshots = snapshots
        super().__init__(f"AC power flow did not converge at step {step}: {message}")



class DistributionNetworkSimulator(Protocol):
    def simulate(self, inputs: NetworkInput, config: IEEE33Config) -> NetworkResult:
        """Run the configured steady-state AC power-flow snapshots."""
