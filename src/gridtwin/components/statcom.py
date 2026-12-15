"""STATCOM reactive power compensator specification and step control."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

STATCOMMode = Literal["fixed_q", "voltage_regulation", "volt_var_droop"]


@dataclass(frozen=True)
class VoltVarCurve:
    """Piecewise-linear Volt-Var reactive power droop characteristic.

    Sign convention (generator convention):
    - Positive reactive power injects reactive support (raises voltage) for low V.
    - Negative reactive power absorbs reactive power (lowers voltage) for high V.
    """

    v_min_pu: float = 0.94
    v_deadband_low_pu: float = 0.98
    v_deadband_high_pu: float = 1.02
    v_max_pu: float = 1.06

    def __post_init__(self) -> None:
        values = (self.v_min_pu, self.v_deadband_low_pu, self.v_deadband_high_pu, self.v_max_pu)
        if any(not isfinite(value) or value <= 0 for value in values):
            raise ValueError("Volt-Var voltage thresholds must be finite and positive")
        if not (self.v_min_pu < self.v_deadband_low_pu <= self.v_deadband_high_pu < self.v_max_pu):
            raise ValueError(
                "Volt-Var thresholds must satisfy v_min_pu < v_deadband_low_pu <= v_deadband_high_pu < v_max_pu"
            )

    def target_reactive_kvar(
        self,
        voltage_pu: float,
        *,
        q_min_kvar: float,
        q_max_kvar: float,
    ) -> float:
        """Compute target reactive power in kvar within ``[q_min_kvar, q_max_kvar]``."""

        if not isfinite(voltage_pu) or voltage_pu <= 0:
            raise ValueError("voltage_pu must be finite and positive")
        if q_min_kvar > q_max_kvar:
            raise ValueError("q_min_kvar must be <= q_max_kvar")
        if voltage_pu <= self.v_min_pu:
            return q_max_kvar
        if voltage_pu < self.v_deadband_low_pu:
            fraction = (self.v_deadband_low_pu - voltage_pu) / (self.v_deadband_low_pu - self.v_min_pu)
            return max(0.0, q_max_kvar) * fraction
        if voltage_pu <= self.v_deadband_high_pu:
            return 0.0
        if voltage_pu < self.v_max_pu:
            fraction = (voltage_pu - self.v_deadband_high_pu) / (self.v_max_pu - self.v_deadband_high_pu)
            return min(0.0, q_min_kvar) * fraction
        return q_min_kvar


@dataclass(frozen=True)
class STATCOMStepResult:
    """Resolved STATCOM reactive setpoint after bounds and ramp-rate enforcement."""

    requested_q_kvar: float
    applied_q_kvar: float
    clipped: bool
    reason: str = ""


class STATCOMSpec(BaseModel):
    """STATCOM reactive compensator parameters and operating constraints.

    Sign convention:
    - Positive reactive power (``q > 0``) injects reactive power into the bus.
    - Negative reactive power (``q < 0``) absorbs reactive power from the bus.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    bus: int = Field(ge=1)
    rated_reactive_power_kvar: float = Field(gt=0)
    min_reactive_power_kvar: float | None = None
    max_reactive_power_kvar: float | None = None
    mode: STATCOMMode = "fixed_q"
    q_setpoint_kvar: float = 0.0
    voltage_setpoint_pu: float = Field(default=1.0, gt=0)
    max_ramp_rate_kvar_per_hour: float | None = Field(default=None, gt=0)
    volt_var_curve: VoltVarCurve = Field(default_factory=VoltVarCurve)
    id: str = "statcom"

    @model_validator(mode="after")
    def validate_statcom(self) -> "STATCOMSpec":
        if not self.id.strip():
            raise ValueError("STATCOM id must not be empty")
        q_min = self.effective_min_q_kvar
        q_max = self.effective_max_q_kvar
        if q_min > q_max:
            raise ValueError("min_reactive_power_kvar must be <= max_reactive_power_kvar")
        if abs(q_min) > self.rated_reactive_power_kvar or abs(q_max) > self.rated_reactive_power_kvar:
            raise ValueError("STATCOM reactive power bounds cannot exceed rated_reactive_power_kvar")
        if not q_min <= self.q_setpoint_kvar <= q_max:
            raise ValueError("STATCOM q_setpoint_kvar must lie within [min_reactive_power_kvar, max_reactive_power_kvar]")
        return self

    @property
    def effective_min_q_kvar(self) -> float:
        return (
            -self.rated_reactive_power_kvar
            if self.min_reactive_power_kvar is None
            else self.min_reactive_power_kvar
        )

    @property
    def effective_max_q_kvar(self) -> float:
        return (
            self.rated_reactive_power_kvar
            if self.max_reactive_power_kvar is None
            else self.max_reactive_power_kvar
        )

    def feasible_q_bounds_kvar(
        self,
        *,
        previous_q_kvar: float | None = None,
        timestep_hours: float = 1.0,
    ) -> tuple[float, float]:
        """Return ``(q_min_kvar, q_max_kvar)`` including optional ramp-rate bounds."""

        if not isfinite(timestep_hours) or timestep_hours <= 0:
            raise ValueError("timestep_hours must be finite and positive")
        q_lower = self.effective_min_q_kvar
        q_upper = self.effective_max_q_kvar
        if previous_q_kvar is not None and self.max_ramp_rate_kvar_per_hour is not None:
            if not isfinite(previous_q_kvar):
                raise ValueError("previous_q_kvar must be finite")
            max_delta = self.max_ramp_rate_kvar_per_hour * timestep_hours
            q_lower = max(q_lower, previous_q_kvar - max_delta)
            q_upper = min(q_upper, previous_q_kvar + max_delta)
        if q_lower > q_upper:
            clamped = min(self.effective_max_q_kvar, max(self.effective_min_q_kvar, q_lower))
            return clamped, clamped
        return q_lower, q_upper

    def resolve_setpoint(
        self,
        *,
        requested_q_kvar: float | None = None,
        bus_voltage_pu: float | None = None,
        previous_q_kvar: float | None = None,
        timestep_hours: float = 1.0,
    ) -> STATCOMStepResult:
        """Compute bounded reactive output for the STATCOM's configured operating mode."""

        q_lower, q_upper = self.feasible_q_bounds_kvar(
            previous_q_kvar=previous_q_kvar,
            timestep_hours=timestep_hours,
        )
        if self.mode == "volt_var_droop":
            if bus_voltage_pu is None:
                raw_q = self.q_setpoint_kvar if requested_q_kvar is None else requested_q_kvar
            else:
                raw_q = self.volt_var_curve.target_reactive_kvar(
                    bus_voltage_pu,
                    q_min_kvar=self.effective_min_q_kvar,
                    q_max_kvar=self.effective_max_q_kvar,
                )
        else:
            raw_q = self.q_setpoint_kvar if requested_q_kvar is None else requested_q_kvar

        if not isfinite(raw_q):
            raise ValueError("requested STATCOM reactive setpoint must be finite")
        applied_q = min(q_upper, max(q_lower, raw_q))
        clipped = abs(applied_q - raw_q) > 1e-9
        reason = "clipped to STATCOM reactive/ramp bounds" if clipped else ""
        return STATCOMStepResult(
            requested_q_kvar=raw_q,
            applied_q_kvar=applied_q,
            clipped=clipped,
            reason=reason,
        )
