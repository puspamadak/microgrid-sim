"""Distributed renewable generation and reactive support inputs."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import Literal

from gridtwin.components.inverter import InverterSpec
from gridtwin.components.statcom import STATCOMMode, STATCOMSpec, VoltVarCurve
from gridtwin.network.validation import _validate_bus, _validate_profile

GeneratorReactiveMode = Literal["unity", "fixed_q", "constant_pf", "volt_var"]


def _validate_generator_reactive(
    *,
    label: str,
    reactive_power_kvar: tuple[float, ...],
    inverter: InverterSpec | None,
    reactive_control_mode: GeneratorReactiveMode,
    target_power_factor: float,
    reactive_injection_sign: int,
) -> None:
    _validate_profile(reactive_power_kvar, f"{label} reactive_power_kvar")
    if reactive_control_mode not in ("unity", "fixed_q", "constant_pf", "volt_var"):
        raise ValueError(f"{label} reactive_control_mode must be unity, fixed_q, constant_pf, or volt_var")
    if not isfinite(target_power_factor) or not 0 < target_power_factor <= 1:
        raise ValueError(f"{label} target_power_factor must be in (0, 1]")
    if reactive_injection_sign not in (-1, 1):
        raise ValueError(f"{label} reactive_injection_sign must be -1 or 1")
    if inverter is None:
        if reactive_control_mode != "unity":
            raise ValueError(f"{label} reactive_control_mode '{reactive_control_mode}' requires an inverter")
        if any(abs(value) > 1e-9 for value in reactive_power_kvar):
            raise ValueError(f"{label} nonzero reactive_power_kvar requires an inverter")


@dataclass(frozen=True)
class PVConfig:
    bus: int
    generation_kw: tuple[float, ...]
    reactive_power_kvar: tuple[float, ...] = (0.0,)
    inverter: InverterSpec | None = None
    reactive_control_mode: GeneratorReactiveMode = "unity"
    target_power_factor: float = 1.0
    reactive_injection_sign: int = 1
    volt_var_curve: VoltVarCurve = field(default_factory=VoltVarCurve)
    id: str = "pv"
    grid_forming: bool = False
    rated_power_kw: float | None = None

    def __post_init__(self) -> None:
        _validate_bus(self.bus)
        if self.rated_power_kw is not None and (
            not isfinite(self.rated_power_kw) or self.rated_power_kw <= 0
        ):
            raise ValueError("PV rated_power_kw must be finite and positive")
        _validate_profile(self.generation_kw, "PV generation_kw", nonnegative=True)
        _validate_generator_reactive(
            label="PV",
            reactive_power_kvar=self.reactive_power_kvar,
            inverter=self.inverter,
            reactive_control_mode=self.reactive_control_mode,
            target_power_factor=self.target_power_factor,
            reactive_injection_sign=self.reactive_injection_sign,
        )


@dataclass(frozen=True)
class WindConfig:
    bus: int
    generation_kw: tuple[float, ...]
    reactive_power_kvar: tuple[float, ...] = (0.0,)
    inverter: InverterSpec | None = None
    reactive_control_mode: GeneratorReactiveMode = "unity"
    target_power_factor: float = 1.0
    reactive_injection_sign: int = 1
    volt_var_curve: VoltVarCurve = field(default_factory=VoltVarCurve)
    id: str = "wind"
    grid_forming: bool = False
    rated_power_kw: float | None = None

    def __post_init__(self) -> None:
        _validate_bus(self.bus)
        if self.rated_power_kw is not None and (
            not isfinite(self.rated_power_kw) or self.rated_power_kw <= 0
        ):
            raise ValueError("wind rated_power_kw must be finite and positive")
        _validate_profile(self.generation_kw, "wind generation_kw", nonnegative=True)
        _validate_generator_reactive(
            label="wind",
            reactive_power_kvar=self.reactive_power_kvar,
            inverter=self.inverter,
            reactive_control_mode=self.reactive_control_mode,
            target_power_factor=self.target_power_factor,
            reactive_injection_sign=self.reactive_injection_sign,
        )


@dataclass(frozen=True)
class ConventionalGeneratorConfig:
    """Dispatchable synchronous-generation injection for one AC snapshot."""

    bus: int
    generation_kw: tuple[float, ...]
    reactive_power_kvar: tuple[float, ...] = (0.0,)
    capacity_kw: float = 1.0
    min_reactive_power_kvar: float | None = None
    max_reactive_power_kvar: float | None = None
    id: str = "conventional"
    grid_forming: bool = False

    def __post_init__(self) -> None:
        _validate_bus(self.bus)
        if not self.id.strip():
            raise ValueError("conventional generator id must not be empty")
        if not isfinite(self.capacity_kw) or self.capacity_kw <= 0:
            raise ValueError("conventional generator capacity must be finite and positive")
        _validate_profile(
            self.generation_kw, "conventional generator generation_kw", nonnegative=True
        )
        _validate_profile(
            self.reactive_power_kvar, "conventional generator reactive_power_kvar"
        )
        q_min = (
            -self.capacity_kw
            if self.min_reactive_power_kvar is None
            else self.min_reactive_power_kvar
        )
        q_max = (
            self.capacity_kw
            if self.max_reactive_power_kvar is None
            else self.max_reactive_power_kvar
        )
        if q_min > q_max:
            raise ValueError("conventional generator reactive limits must satisfy min <= max")
        if any(value < q_min - 1e-9 or value > q_max + 1e-9 for value in self.reactive_power_kvar):
            raise ValueError("conventional generator reactive profile exceeds its limits")
        if any(value > self.capacity_kw + 1e-9 for value in self.generation_kw):
            raise ValueError("conventional generator output exceeds its capacity")


@dataclass(frozen=True)
class STATCOMConfig:
    bus: int
    q_injection_kvar: tuple[float, ...] = (0.0,)
    rated_reactive_power_kvar: float | None = None
    min_reactive_power_kvar: float | None = None
    max_reactive_power_kvar: float | None = None
    mode: STATCOMMode = "fixed_q"
    voltage_setpoint_pu: float = 1.0
    max_ramp_rate_kvar_per_hour: float | None = None
    volt_var_curve: VoltVarCurve = field(default_factory=VoltVarCurve)
    id: str = "statcom"

    def __post_init__(self) -> None:
        _validate_bus(self.bus)
        _validate_profile(self.q_injection_kvar, "STATCOM q_injection_kvar")
        spec = self.to_spec()
        if self.mode == "fixed_q":
            q_min = spec.effective_min_q_kvar
            q_max = spec.effective_max_q_kvar
            if any(q < q_min - 1e-9 or q > q_max + 1e-9 for q in self.q_injection_kvar):
                raise ValueError(
                    f"STATCOM q_injection_kvar must lie within [{q_min}, {q_max}] kvar"
                )

    def to_spec(self) -> STATCOMSpec:
        """Build a validated ``STATCOMSpec`` for this network asset."""

        if self.rated_reactive_power_kvar is not None:
            rated = self.rated_reactive_power_kvar
        else:
            candidates = [abs(value) for value in self.q_injection_kvar]
            if self.min_reactive_power_kvar is not None:
                candidates.append(abs(self.min_reactive_power_kvar))
            if self.max_reactive_power_kvar is not None:
                candidates.append(abs(self.max_reactive_power_kvar))
            rated = max(candidates, default=1.0)
            if rated <= 0.0:
                rated = 1.0
        q_min_est = -rated if self.min_reactive_power_kvar is None else self.min_reactive_power_kvar
        q_max_est = rated if self.max_reactive_power_kvar is None else self.max_reactive_power_kvar
        initial_q = self.q_injection_kvar[0]
        if self.mode != "fixed_q" and not q_min_est <= initial_q <= q_max_est:
            initial_q = min(q_max_est, max(q_min_est, initial_q))
        return STATCOMSpec(
            id=self.id,
            bus=self.bus,
            rated_reactive_power_kvar=rated,
            min_reactive_power_kvar=self.min_reactive_power_kvar,
            max_reactive_power_kvar=self.max_reactive_power_kvar,
            mode=self.mode,
            q_setpoint_kvar=initial_q,
            voltage_setpoint_pu=self.voltage_setpoint_pu,
            max_ramp_rate_kvar_per_hour=self.max_ramp_rate_kvar_per_hour,
            volt_var_curve=self.volt_var_curve,
        )
