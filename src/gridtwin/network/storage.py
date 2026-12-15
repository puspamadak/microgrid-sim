"""Network-connected battery storage inputs."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import Literal

from gridtwin.components.inverter import InverterSpec
from gridtwin.components.statcom import VoltVarCurve
from gridtwin.network.validation import _validate_bus, _validate_profile

BatteryReactiveMode = Literal["unity", "fixed_q", "volt_var"]


@dataclass(frozen=True)
class BatteryConfig:
    bus: int
    injection_kw: tuple[float, ...]
    capacity_kwh: float
    initial_soc: float = 0.5
    reactive_power_kvar: tuple[float, ...] = (0.0,)
    inverter: InverterSpec | None = None
    reactive_control_mode: BatteryReactiveMode = "unity"
    volt_var_curve: VoltVarCurve = field(default_factory=VoltVarCurve)
    id: str = "battery"

    def __post_init__(self) -> None:
        _validate_bus(self.bus)
        _validate_profile(self.injection_kw, "battery injection_kw")
        _validate_profile(self.reactive_power_kvar, "battery reactive_power_kvar")
        if not isfinite(self.capacity_kwh) or self.capacity_kwh <= 0:
            raise ValueError("battery capacity_kwh must be finite and positive")
        if not 0 <= self.initial_soc <= 1:
            raise ValueError("battery initial_soc must be between 0 and 1")
        if self.reactive_control_mode not in ("unity", "fixed_q", "volt_var"):
            raise ValueError("battery reactive_control_mode must be unity, fixed_q, or volt_var")
        if self.inverter is None:
            if self.reactive_control_mode != "unity":
                raise ValueError("battery non-unity reactive_control_mode requires an inverter")
            if any(abs(value) > 1e-9 for value in self.reactive_power_kvar):
                raise ValueError("battery nonzero reactive_power_kvar requires an inverter")
