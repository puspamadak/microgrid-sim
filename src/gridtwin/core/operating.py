"""Grid operating mode, fault records, and simplified reconnection checks.

These records model quasi-static availability changes. They do not model transients,
protection action, or synchronisation dynamics.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite
from typing import Literal


class OperatingMode(StrEnum):
    GRID_CONNECTED = "grid_connected"
    ISLANDED = "islanded"


@dataclass(frozen=True)
class GridModeEvent:
    step: int
    action: Literal["disconnect", "reconnect"]
    voltage_difference_pu: float | None = None
    phase_angle_difference_degree: float | None = None
    frequency_difference_hz: float | None = None

    def __post_init__(self) -> None:
        if isinstance(self.step, bool) or not isinstance(self.step, int) or self.step < 0:
            raise ValueError("grid event step must be a nonnegative integer")
        if self.action not in ("disconnect", "reconnect"):
            raise ValueError("grid event action must be disconnect or reconnect")
        for label, value in (
            ("voltage_difference_pu", self.voltage_difference_pu),
            ("phase_angle_difference_degree", self.phase_angle_difference_degree),
            ("frequency_difference_hz", self.frequency_difference_hz),
        ):
            if value is not None and (not isfinite(value) or value < 0):
                raise ValueError(f"{label} must be finite and nonnegative")


@dataclass(frozen=True)
class ReconnectionLimits:
    max_voltage_difference_pu: float = 0.05
    max_phase_angle_difference_degree: float = 10.0
    max_frequency_difference_hz: float = 0.1
    require_measurements: bool = True

    def __post_init__(self) -> None:
        if any(
            not isfinite(value) or value <= 0
            for value in (
                self.max_voltage_difference_pu,
                self.max_phase_angle_difference_degree,
                self.max_frequency_difference_hz,
            )
        ):
            raise ValueError("reconnection compatibility limits must be finite and positive")


@dataclass(frozen=True)
class ReconnectionValidation:
    accepted: bool
    assessed: bool
    errors: tuple[str, ...] = ()


@dataclass(frozen=True)
class ReconnectionCheck:
    step: int
    accepted: bool
    assessed: bool
    errors: tuple[str, ...] = ()


@dataclass(frozen=True)
class OperatingConstraintViolation:
    step: int
    kind: str
    measured: float
    limit: float
    excess: float


class OperatingModeError(RuntimeError):
    """A requested grid transition cannot be made safely with configured resources."""

    def __init__(
        self,
        step: int,
        message: str,
        snapshots: tuple = (),
        topology_errors: tuple[str, ...] = (),
        topology_connected_buses: tuple[int, ...] = (),
        topology_isolated_buses: tuple[int, ...] = (),
        topology_island_count: int | None = None,
        topology_radial: bool | None = None,
    ) -> None:
        self.step = step
        self.snapshots = snapshots
        self.topology_errors = topology_errors
        self.topology_connected_buses = topology_connected_buses
        self.topology_isolated_buses = topology_isolated_buses
        self.topology_island_count = topology_island_count
        self.topology_radial = topology_radial
        super().__init__(f"operating-mode transition failed at step {step}: {message}")


def validate_reconnection(
    event: GridModeEvent, limits: ReconnectionLimits
) -> ReconnectionValidation:
    """Compare supplied steady-state compatibility measurements with configured limits."""

    measurements = (
        ("voltage magnitude difference", event.voltage_difference_pu,
         limits.max_voltage_difference_pu, "pu"),
        ("phase angle difference", event.phase_angle_difference_degree,
         limits.max_phase_angle_difference_degree, "degrees"),
        ("frequency difference", event.frequency_difference_hz,
         limits.max_frequency_difference_hz, "Hz"),
    )
    missing = [name for name, value, _, _ in measurements if value is None]
    if missing and limits.require_measurements:
        return ReconnectionValidation(
            False, bool(len(missing) < len(measurements)),
            tuple(f"missing {name} measurement" for name in missing),
        )
    errors = tuple(
        f"{name} {value:g} {unit} exceeds {limit:g} {unit}"
        for name, value, limit, unit in measurements
        if value is not None and value > limit
    )
    assessed = any(value is not None for _, value, _, _ in measurements)
    return ReconnectionValidation(not errors, assessed, errors)


class OperatingStateMachine:
    """Small deterministic grid/island state machine used by the time-series engine."""

    def __init__(
        self,
        *,
        grid_available: bool,
        reconnection_limits: ReconnectionLimits = ReconnectionLimits(),
    ) -> None:
        self.mode = OperatingMode.GRID_CONNECTED if grid_available else OperatingMode.ISLANDED
        self.reconnection_limits = reconnection_limits

    def apply(
        self,
        event: GridModeEvent,
        *,
        grid_forming_source_available: bool,
    ) -> ReconnectionValidation | None:
        if event.action == "disconnect":
            if self.mode == OperatingMode.ISLANDED:
                raise OperatingModeError(event.step, "utility grid is already disconnected")
            if not grid_forming_source_available:
                raise OperatingModeError(
                    event.step,
                    "no available grid-forming source; grid-following inverters cannot establish an island",
                )
            self.mode = OperatingMode.ISLANDED
            return None
        if self.mode == OperatingMode.GRID_CONNECTED:
            raise OperatingModeError(event.step, "utility grid is already connected")
        validation = validate_reconnection(event, self.reconnection_limits)
        if not validation.accepted:
            raise OperatingModeError(event.step, "; ".join(validation.errors))
        self.mode = OperatingMode.GRID_CONNECTED
        return validation


FaultKind = Literal["branch_outage", "generator_outage", "grid_outage", "bus_outage"]


@dataclass(frozen=True)
class FaultEvent:
    step: int
    kind: FaultKind
    target_id: str

    def __post_init__(self) -> None:
        if isinstance(self.step, bool) or not isinstance(self.step, int) or self.step < 0:
            raise ValueError("fault event step must be a nonnegative integer")
        if self.kind not in ("branch_outage", "generator_outage", "grid_outage", "bus_outage"):
            raise ValueError("unsupported fault kind")
        if self.kind == "grid_outage" and self.target_id not in ("grid", "utility"):
            raise ValueError("grid_outage target_id must be 'grid' or 'utility'")
        if self.kind != "grid_outage" and not self.target_id:
            raise ValueError("fault target_id must not be empty")
