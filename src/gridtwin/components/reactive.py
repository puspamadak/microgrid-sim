"""Common reactive power interface across PV, wind, battery inverters, and STATCOMs."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import acos, isfinite, tan
from typing import Literal, Protocol

from gridtwin.components.inverter import InverterSpec, solve_inverter_operating_point
from gridtwin.components.statcom import STATCOMSpec, VoltVarCurve

ReactiveDeviceKind = Literal["pv", "wind", "battery", "statcom"]
ReactiveControlMode = Literal["unity", "fixed_q", "constant_pf", "volt_var", "voltage_regulation"]


@dataclass(frozen=True)
class ReactiveDispatchResult:
    """Resolved active/reactive dispatch for one reactive-capable device."""

    device_id: str
    device_kind: ReactiveDeviceKind
    bus: int
    active_power_kw: float
    curtailed_active_kw: float
    requested_reactive_kvar: float
    applied_reactive_kvar: float
    q_min_kvar: float
    q_max_kvar: float
    clipped: bool
    reason: str = ""


class ReactivePowerDevice(Protocol):
    """Uniform reactive-power control contract for DER inverters and STATCOMs."""

    @property
    def device_id(self) -> str:
        """Unique identifier for logging and reporting."""

    @property
    def device_kind(self) -> ReactiveDeviceKind:
        """Technology category: pv, wind, battery, or statcom."""

    @property
    def bus(self) -> int:
        """1-based electrical bus index."""

    @property
    def control_mode(self) -> ReactiveControlMode:
        """Active reactive control mode."""

    @property
    def supports_reactive_power(self) -> bool:
        """Whether the device can inject or absorb nonzero reactive power."""

    def reactive_bounds_kvar(
        self,
        active_power_kw: float = 0.0,
        *,
        previous_q_kvar: float | None = None,
        timestep_hours: float = 1.0,
    ) -> tuple[float, float]:
        """Return feasible ``(q_min_kvar, q_max_kvar)`` without treating Q as unlimited."""

    def dispatch_reactive(
        self,
        *,
        active_power_kw: float = 0.0,
        requested_q_kvar: float | None = None,
        bus_voltage_pu: float | None = None,
        previous_q_kvar: float | None = None,
        timestep_hours: float = 1.0,
    ) -> ReactiveDispatchResult:
        """Resolve bounded active/reactive dispatch for one timestep."""


@dataclass(frozen=True)
class InverterReactiveDevice:
    """Adapter exposing a PV, wind, or battery inverter through ``ReactivePowerDevice``."""

    device_id: str
    device_kind: Literal["pv", "wind", "battery"]
    bus: int
    inverter: InverterSpec | None = None
    control_mode: Literal["unity", "fixed_q", "constant_pf", "volt_var"] = "unity"
    q_setpoint_kvar: float = 0.0
    target_power_factor: float = 1.0
    reactive_injection_sign: int = 1
    volt_var_curve: VoltVarCurve = field(default_factory=VoltVarCurve)
    allow_negative_active: bool = False

    def __post_init__(self) -> None:
        if self.device_kind not in ("pv", "wind", "battery"):
            raise ValueError("InverterReactiveDevice device_kind must be pv, wind, or battery")
        if self.bus < 1:
            raise ValueError("bus must be >= 1")
        if not isfinite(self.q_setpoint_kvar):
            raise ValueError("q_setpoint_kvar must be finite")
        if not isfinite(self.target_power_factor) or not 0 < self.target_power_factor <= 1:
            raise ValueError("target_power_factor must be in (0, 1]")
        if self.reactive_injection_sign not in (-1, 1):
            raise ValueError("reactive_injection_sign must be -1 or 1")
        if self.inverter is None and self.control_mode != "unity":
            raise ValueError("non-unity reactive control requires an InverterSpec")

    @property
    def supports_reactive_power(self) -> bool:
        return self.inverter is not None and (
            self.inverter.min_power_factor < 1.0 or self.inverter.allow_reactive_at_zero_active_power
        )

    def reactive_bounds_kvar(
        self,
        active_power_kw: float = 0.0,
        *,
        previous_q_kvar: float | None = None,
        timestep_hours: float = 1.0,
    ) -> tuple[float, float]:
        if self.inverter is None:
            return 0.0, 0.0
        return self.inverter.reactive_bounds_kvar(active_power_kw)

    def dispatch_reactive(
        self,
        *,
        active_power_kw: float = 0.0,
        requested_q_kvar: float | None = None,
        bus_voltage_pu: float | None = None,
        previous_q_kvar: float | None = None,
        timestep_hours: float = 1.0,
    ) -> ReactiveDispatchResult:
        if self.inverter is None:
            q_req = 0.0 if requested_q_kvar is None else requested_q_kvar
            clipped = abs(q_req) > 1e-9
            return ReactiveDispatchResult(
                device_id=self.device_id,
                device_kind=self.device_kind,
                bus=self.bus,
                active_power_kw=active_power_kw,
                curtailed_active_kw=0.0,
                requested_reactive_kvar=q_req,
                applied_reactive_kvar=0.0,
                q_min_kvar=0.0,
                q_max_kvar=0.0,
                clipped=clipped,
                reason="unity power factor; inverter reactive capability not configured" if clipped else "",
            )

        if requested_q_kvar is not None:
            q_req = requested_q_kvar
        elif self.control_mode == "unity":
            q_req = 0.0
        elif self.control_mode == "fixed_q":
            q_req = self.q_setpoint_kvar
        elif self.control_mode == "constant_pf":
            q_mag = abs(active_power_kw) * tan(acos(self.target_power_factor))
            q_req = self.reactive_injection_sign * q_mag
        elif self.control_mode == "volt_var":
            if bus_voltage_pu is None:
                q_req = 0.0
            else:
                q_min_v, q_max_v = (
                    self.inverter.reactive_bounds_kvar(active_power_kw)
                    if self.inverter.priority_mode == "active_priority"
                    else (
                        -self.inverter.apparent_power_kva
                        if self.inverter.min_reactive_power_kvar is None
                        else self.inverter.min_reactive_power_kvar,
                        self.inverter.apparent_power_kva
                        if self.inverter.max_reactive_power_kvar is None
                        else self.inverter.max_reactive_power_kvar,
                    )
                )
                q_req = self.volt_var_curve.target_reactive_kvar(
                    bus_voltage_pu,
                    q_min_kvar=q_min_v,
                    q_max_kvar=q_max_v,
                )
        else:
            q_req = 0.0

        outcome = solve_inverter_operating_point(
            self.inverter,
            available_active_kw=active_power_kw,
            requested_reactive_kvar=q_req,
            allow_negative_active=self.allow_negative_active,
        )
        q_min, q_max = self.inverter.reactive_bounds_kvar(outcome.active_power_kw)
        return ReactiveDispatchResult(
            device_id=self.device_id,
            device_kind=self.device_kind,
            bus=self.bus,
            active_power_kw=outcome.active_power_kw,
            curtailed_active_kw=outcome.curtailed_active_kw,
            requested_reactive_kvar=q_req,
            applied_reactive_kvar=outcome.reactive_power_kvar,
            q_min_kvar=q_min,
            q_max_kvar=q_max,
            clipped=outcome.clipped_active or outcome.clipped_reactive,
            reason=outcome.reason,
        )


@dataclass(frozen=True)
class STATCOMReactiveDevice:
    """Adapter exposing a ``STATCOMSpec`` through ``ReactivePowerDevice``."""

    spec: STATCOMSpec

    @property
    def device_id(self) -> str:
        return self.spec.id

    @property
    def device_kind(self) -> ReactiveDeviceKind:
        return "statcom"

    @property
    def bus(self) -> int:
        return self.spec.bus

    @property
    def control_mode(self) -> ReactiveControlMode:
        return self.spec.mode

    @property
    def supports_reactive_power(self) -> bool:
        return True

    def reactive_bounds_kvar(
        self,
        active_power_kw: float = 0.0,
        *,
        previous_q_kvar: float | None = None,
        timestep_hours: float = 1.0,
    ) -> tuple[float, float]:
        return self.spec.feasible_q_bounds_kvar(
            previous_q_kvar=previous_q_kvar,
            timestep_hours=timestep_hours,
        )

    def dispatch_reactive(
        self,
        *,
        active_power_kw: float = 0.0,
        requested_q_kvar: float | None = None,
        bus_voltage_pu: float | None = None,
        previous_q_kvar: float | None = None,
        timestep_hours: float = 1.0,
    ) -> ReactiveDispatchResult:
        q_min, q_max = self.reactive_bounds_kvar(
            previous_q_kvar=previous_q_kvar,
            timestep_hours=timestep_hours,
        )
        step = self.spec.resolve_setpoint(
            requested_q_kvar=requested_q_kvar,
            bus_voltage_pu=bus_voltage_pu,
            previous_q_kvar=previous_q_kvar,
            timestep_hours=timestep_hours,
        )
        return ReactiveDispatchResult(
            device_id=self.spec.id,
            device_kind="statcom",
            bus=self.spec.bus,
            active_power_kw=0.0,
            curtailed_active_kw=0.0,
            requested_reactive_kvar=step.requested_q_kvar,
            applied_reactive_kvar=step.applied_q_kvar,
            q_min_kvar=q_min,
            q_max_kvar=q_max,
            clipped=step.clipped,
            reason=step.reason,
        )
