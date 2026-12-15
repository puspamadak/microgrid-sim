"""Inverter capability curves, power-factor limits, and P/Q priority dispatch."""

from __future__ import annotations

from dataclasses import dataclass
from math import acos, isfinite, sqrt, tan
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

InverterPriorityMode = Literal["active_priority", "reactive_priority"]


class InverterSpec(BaseModel):
    """Four-quadrant or PF-limited inverter ratings in kVA, kW, and kvar.

    Equations and conventions:
    - Apparent power limit: ``P^2 + Q^2 <= S_rated^2`` where ``P >= 0`` (or signed
      for bidirectional battery inverters) and ``S_rated = apparent_power_kva``.
    - Positive ``Q`` injects reactive power into the bus; negative ``Q`` absorbs
      reactive power.
    - Power factor limit ``min_power_factor`` enforces ``|Q| <= |P| * tan(acos(pf_min))``
      when ``allow_reactive_at_zero_active_power`` is False (or when ``|P| > 0`` if
      zero-active reactive support is disabled).
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    apparent_power_kva: float = Field(gt=0)
    min_power_factor: float = Field(default=1.0, gt=0, le=1)
    max_reactive_power_kvar: float | None = Field(default=None, ge=0)
    min_reactive_power_kvar: float | None = Field(default=None, le=0)
    priority_mode: InverterPriorityMode = "active_priority"
    allow_reactive_at_zero_active_power: bool = False

    @model_validator(mode="after")
    def validate_limits(self) -> "InverterSpec":
        s_rated = self.apparent_power_kva
        if self.max_reactive_power_kvar is not None and self.max_reactive_power_kvar > s_rated:
            raise ValueError("max_reactive_power_kvar cannot exceed apparent_power_kva")
        if self.min_reactive_power_kvar is not None and abs(self.min_reactive_power_kvar) > s_rated:
            raise ValueError("abs(min_reactive_power_kvar) cannot exceed apparent_power_kva")
        if (
            self.min_reactive_power_kvar is not None
            and self.max_reactive_power_kvar is not None
            and self.min_reactive_power_kvar > self.max_reactive_power_kvar
        ):
            raise ValueError("min_reactive_power_kvar must be <= max_reactive_power_kvar")
        return self

    def reactive_bounds_kvar(self, active_power_kw: float) -> tuple[float, float]:
        """Return feasible ``(q_min_kvar, q_max_kvar)`` for a given active power ``P``."""

        if not isfinite(active_power_kw):
            raise ValueError("active_power_kw must be finite")
        p_abs = abs(active_power_kw)
        if p_abs > self.apparent_power_kva + 1e-12:
            return 0.0, 0.0
        s_sq = self.apparent_power_kva * self.apparent_power_kva
        q_s_max = sqrt(max(0.0, s_sq - p_abs * p_abs))
        q_upper = q_s_max
        q_lower = -q_s_max

        if self.min_power_factor < 1.0:
            if p_abs > 0.0 or not self.allow_reactive_at_zero_active_power:
                q_pf_limit = p_abs * tan(acos(self.min_power_factor))
                q_upper = min(q_upper, q_pf_limit)
                q_lower = max(q_lower, -q_pf_limit)
        elif not self.allow_reactive_at_zero_active_power:
            return 0.0, 0.0

        if self.max_reactive_power_kvar is not None:
            q_upper = min(q_upper, self.max_reactive_power_kvar)
        if self.min_reactive_power_kvar is not None:
            q_lower = max(q_lower, self.min_reactive_power_kvar)
        if q_lower > q_upper:
            return 0.0, 0.0
        return q_lower, q_upper


@dataclass(frozen=True)
class InverterDispatch:
    """Feasible inverter operating point and curtailment/intervention details."""

    active_power_kw: float
    reactive_power_kvar: float
    curtailed_active_kw: float
    apparent_power_kva: float
    clipped_active: bool
    clipped_reactive: bool
    reason: str = ""


def solve_inverter_operating_point(
    spec: InverterSpec,
    *,
    available_active_kw: float,
    requested_reactive_kvar: float = 0.0,
    allow_negative_active: bool = False,
) -> InverterDispatch:
    """Resolve ``(P, Q)`` within inverter apparent power, PF, and priority limits."""

    if not isfinite(available_active_kw) or not isfinite(requested_reactive_kvar):
        raise ValueError("active and reactive power inputs must be finite")
    if not allow_negative_active and available_active_kw < 0:
        raise ValueError("available_active_kw must be nonnegative for generator inverters")

    s_rated = spec.apparent_power_kva
    p_req = available_active_kw
    q_req = requested_reactive_kvar
    reasons: list[str] = []

    if spec.priority_mode == "active_priority":
        if abs(p_req) > s_rated:
            p_actual = s_rated if p_req >= 0 else -s_rated
            reasons.append("active power clipped to apparent power rating")
        else:
            p_actual = p_req
        q_min, q_max = spec.reactive_bounds_kvar(p_actual)
        q_actual = min(q_max, max(q_min, q_req))
        if abs(q_actual - q_req) > 1e-12:
            reasons.append("reactive power clipped to inverter limits")
    else:
        q_cap_upper = s_rated if spec.max_reactive_power_kvar is None else min(s_rated, spec.max_reactive_power_kvar)
        q_cap_lower = -s_rated if spec.min_reactive_power_kvar is None else max(-s_rated, spec.min_reactive_power_kvar)
        if spec.min_power_factor == 1.0 and not spec.allow_reactive_at_zero_active_power:
            q_cap_upper = 0.0
            q_cap_lower = 0.0
        q_actual = min(q_cap_upper, max(q_cap_lower, q_req))
        if abs(q_actual - q_req) > 1e-12:
            reasons.append("reactive power clipped to inverter rating")

        p_s_max = sqrt(max(0.0, s_rated * s_rated - q_actual * q_actual))
        if abs(p_req) > p_s_max:
            p_actual = p_s_max if p_req >= 0 else -p_s_max
            reasons.append("active power curtailed under reactive priority")
        else:
            p_actual = p_req

        # Enforce power factor constraint if min_power_factor < 1 restricts Q at p_actual
        q_min, q_max = spec.reactive_bounds_kvar(p_actual)
        if q_actual < q_min - 1e-12 or q_actual > q_max + 1e-12:
            q_actual = min(q_max, max(q_min, q_actual))
            reasons.append("reactive power clipped to power factor limit")

    # Numerical safety check on S^2
    s_actual = sqrt(p_actual * p_actual + q_actual * q_actual)
    curtailed = max(0.0, available_active_kw - p_actual) if available_active_kw >= 0 else max(0.0, abs(available_active_kw) - abs(p_actual))
    return InverterDispatch(
        active_power_kw=p_actual,
        reactive_power_kvar=q_actual,
        curtailed_active_kw=curtailed,
        apparent_power_kva=s_actual,
        clipped_active=abs(p_actual - p_req) > 1e-9,
        clipped_reactive=abs(q_actual - q_req) > 1e-9,
        reason="; ".join(dict.fromkeys(reasons)),
    )


def resolve_generator_operating_point(
    *,
    rated_active_kw: float,
    inverter: InverterSpec | None,
    available_active_kw: float,
    requested_reactive_kvar: float = 0.0,
) -> InverterDispatch:
    """Resolve active/reactive operating point for a PV or wind generator."""

    if not isfinite(rated_active_kw) or rated_active_kw <= 0:
        raise ValueError("rated_active_kw must be finite and positive")
    if not isfinite(available_active_kw) or available_active_kw < 0:
        raise ValueError("available_active_kw must be finite and nonnegative")
    if not isfinite(requested_reactive_kvar):
        raise ValueError("requested_reactive_kvar must be finite")

    capped_available = min(available_active_kw, rated_active_kw)
    if inverter is None:
        clipped_active = available_active_kw > rated_active_kw + 1e-9
        clipped_reactive = abs(requested_reactive_kvar) > 1e-9
        reasons: list[str] = []
        if clipped_active:
            reasons.append("active power capped at rated capacity")
        if clipped_reactive:
            reasons.append("reactive power clipped to 0 (unity PF; no inverter capability configured)")
        return InverterDispatch(
            active_power_kw=capped_available,
            reactive_power_kvar=0.0,
            curtailed_active_kw=max(0.0, available_active_kw - capped_available),
            apparent_power_kva=capped_available,
            clipped_active=clipped_active,
            clipped_reactive=clipped_reactive,
            reason="; ".join(reasons),
        )

    dispatch = solve_inverter_operating_point(
        inverter,
        available_active_kw=capped_available,
        requested_reactive_kvar=requested_reactive_kvar,
        allow_negative_active=False,
    )
    total_curtailed = max(0.0, available_active_kw - dispatch.active_power_kw)
    return InverterDispatch(
        active_power_kw=dispatch.active_power_kw,
        reactive_power_kvar=dispatch.reactive_power_kvar,
        curtailed_active_kw=total_curtailed,
        apparent_power_kva=dispatch.apparent_power_kva,
        clipped_active=abs(dispatch.active_power_kw - available_active_kw) > 1e-9,
        clipped_reactive=dispatch.clipped_reactive,
        reason=dispatch.reason,
    )
