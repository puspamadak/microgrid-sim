"""Shared records and protocols for distribution network simulations."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from math import isfinite
from typing import TYPE_CHECKING, Protocol

from gridtwin.components.reactive import ReactiveDispatchResult
from gridtwin.network.validation import _validate_bus

if TYPE_CHECKING:
    from gridtwin.network.ieee33 import IEEE33Config


class NetworkSolveStatus(str, Enum):
    """Distinguish numerical power-flow convergence from constraint feasibility."""

    CONVERGED_FEASIBLE = "CONVERGED_FEASIBLE"
    CONVERGED_INFEASIBLE = "CONVERGED_INFEASIBLE"
    NON_CONVERGED = "NON_CONVERGED"


class RecoveryTerminationReason(str, Enum):
    """Explicit outcome for AC-driven dispatch recovery."""

    CONSTRAINTS_SATISFIED = "constraints_satisfied"
    ITERATION_LIMIT_REACHED = "iteration_limit_reached"
    NO_IMPROVING_INTERVENTION = "no_improving_intervention"
    NO_SHEDDABLE_LOAD_REMAINING = "no_sheddable_load_remaining"
    POWER_FLOW_NON_CONVERGENCE = "power_flow_non_convergence"
    INTERVENTION_FAILED = "intervention_failed"


def _finite_measurement(value: float | None, scale: float = 1.0) -> float | None:
    if value is None:
        return None
    numeric = float(value)
    return numeric * scale if isfinite(numeric) else None


@dataclass(frozen=True)
class NetworkLoadProfile:
    """One configured load's served P/Q profile at a 1-based network bus."""

    load_id: str
    bus: int
    active_power_kw: tuple[float, ...]
    reactive_power_kvar: tuple[float, ...]

    def __post_init__(self) -> None:
        if not self.load_id:
            raise ValueError("network load id must not be empty")
        _validate_bus(self.bus)
        if not self.active_power_kw or len(self.active_power_kw) != len(self.reactive_power_kvar):
            raise ValueError("network load P/Q profiles must have equal, nonzero length")
        if any(not isfinite(value) or value < 0 for value in self.active_power_kw):
            raise ValueError("network load active power must be finite and nonnegative kW")
        if any(not isfinite(value) for value in self.reactive_power_kvar):
            raise ValueError("network load reactive power must be finite kvar")


@dataclass(frozen=True)
class NetworkInput:
    """Explicit served-load profiles and optional additions to benchmark inputs.

    Grid exchange is measured at the AC slack; limits use kW and do not prescribe
    the slack setpoint because network losses are solved by the AC power flow.
    """

    bus_load_kw: tuple[tuple[int, float], ...] = ()
    der_generation_kw: tuple[tuple[int, float], ...] = ()
    load_profiles: tuple[NetworkLoadProfile, ...] = ()
    replace_benchmark_loads: bool = False
    requested_grid_import_kw: tuple[float, ...] = ()
    requested_grid_export_kw: tuple[float, ...] = ()
    grid_import_limit_kw: float = float("inf")
    grid_export_limit_kw: float = float("inf")

    def __post_init__(self) -> None:
        for entries, label in ((self.bus_load_kw, "load"), (self.der_generation_kw, "DER")):
            buses = [bus for bus, _ in entries]
            if len(buses) != len(set(buses)):
                raise ValueError(f"{label} bus entries must be unique; aggregate same-bus devices")
            for bus in buses:
                _validate_bus(bus)
            if any(power_kw < 0 or not isfinite(power_kw) for _, power_kw in entries):
                raise ValueError(f"{label} powers must be finite and nonnegative kW")
        load_ids = [item.load_id for item in self.load_profiles]
        if len(load_ids) != len(set(load_ids)):
            raise ValueError("network load profile ids must be unique")
        lengths = {len(item.active_power_kw) for item in self.load_profiles}
        for label, profile in (
            ("requested_grid_import_kw", self.requested_grid_import_kw),
            ("requested_grid_export_kw", self.requested_grid_export_kw),
        ):
            if any(not isfinite(value) or value < 0 for value in profile):
                raise ValueError(f"{label} must contain finite nonnegative kW values")
        profile_lengths = lengths | {
            len(profile)
            for profile in (
                self.requested_grid_import_kw,
                self.requested_grid_export_kw,
            )
            if profile
        }
        horizon = max(profile_lengths, default=1)
        if any(length not in (1, horizon) for length in profile_lengths):
            raise ValueError(
                "network load and grid dispatch profiles must have length 1 or match the longest profile"
            )
        for label, limit in (
            ("grid_import_limit_kw", self.grid_import_limit_kw),
            ("grid_export_limit_kw", self.grid_export_limit_kw),
        ):
            if limit < 0 or limit != limit:
                raise ValueError(f"{label} must be nonnegative and not NaN")


@dataclass(frozen=True)
class BusResult:
    bus: int
    voltage_pu: float
    voltage_angle_degree: float
    in_service: bool = True
    active_load_kw: float = 0.0
    reactive_load_kvar: float = 0.0


@dataclass(frozen=True)
class LineResult:
    line: int
    from_bus: int
    to_bus: int
    in_service: bool
    active_loss_kw: float
    reactive_loss_kvar: float
    loading_percent: float | None
    active_power_from_kw: float | None = None
    reactive_power_from_kvar: float | None = None
    current_from_ka: float | None = None
    active_power_to_kw: float | None = None
    reactive_power_to_kvar: float | None = None
    current_to_ka: float | None = None
    current_a: float | None = None
    rated_current_a: float | None = None
    rating_unavailable_reason: str | None = None
    loading_unavailable_reason: str | None = None
    relative_current_utilization_percent: float | None = None

    @property
    def branch_id(self) -> str:
        return f"line_{self.line:02d}"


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
    grid_active_exchange_kw: float = 0.0
    grid_reactive_exchange_kvar: float = 0.0
    requested_grid_import_kw: float | None = None
    requested_grid_export_kw: float | None = None

    @property
    def thermal_feasibility_evaluated(self) -> bool:
        return any(line.rated_current_a is not None for line in self.lines)

    @property
    def feasible(self) -> bool:
        enforced_violations = (
            self.constraint_violations
            if self.thermal_feasibility_evaluated
            else tuple(
                item
                for item in self.constraint_violations
                if item.kind != "thermal_overload"
            )
        )
        return self.topology_valid and not enforced_violations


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

    @property
    def status(self) -> NetworkSolveStatus:
        if not self.converged:
            return NetworkSolveStatus.NON_CONVERGED
        return (
            NetworkSolveStatus.CONVERGED_FEASIBLE
            if self.feasible
            else NetworkSolveStatus.CONVERGED_INFEASIBLE
        )


class PowerFlowConvergenceError(RuntimeError):
    """Raised with the failing profile step when an AC power flow does not converge."""

    def __init__(self, step: int, message: str, snapshots: tuple[PowerFlowSnapshot, ...] = ()) -> None:
        self.step = step
        self.snapshots = snapshots
        super().__init__(f"AC power flow did not converge at step {step}: {message}")



class DistributionNetworkSimulator(Protocol):
    def simulate(self, inputs: NetworkInput, config: IEEE33Config) -> NetworkResult:
        """Run the configured steady-state AC power-flow snapshots."""
