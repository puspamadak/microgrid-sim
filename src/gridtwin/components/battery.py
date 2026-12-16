"""Electrical battery storage model, energy update, and dispatch enforcement."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Literal, Sequence

from pydantic import BaseModel, ConfigDict, Field, model_validator

from gridtwin.components.inverter import InverterSpec

BatteryDispatchPolicy = Literal["clip", "reject"]


class BatteryDispatchError(ValueError):
    """Raised when a battery dispatch violates limits under the 'reject' policy."""


@dataclass(frozen=True)
class BatteryIntervention:
    """Explicit record of a battery dispatch adjustment or constraint intervention."""

    step: int
    requested_power_kw: float
    applied_power_kw: float
    soc_before: float
    soc_after: float
    reason: str


@dataclass(frozen=True)
class BatteryStepOutcome:
    """Result of advancing battery energy state for one interval."""

    applied_power_kw: float
    charge_power_kw: float
    discharge_power_kw: float
    energy_before_kwh: float
    energy_after_kwh: float
    soc_before: float
    soc_after: float
    self_discharge_loss_kwh: float
    degradation_cost: float
    intervention: BatteryIntervention | None = None


class BatterySpec(BaseModel):
    """Battery ratings; power is kW, energy is kWh, efficiency and SOC are fractions.

    Power sign convention:
    - Positive power (``P_t > 0``): discharging into the microgrid/network.
    - Negative power (``P_t < 0``): charging from the microgrid/network.

    Energy update over interval ``delta_t`` (hours), with optional fractional
    hourly self-discharge rate ``r_sd in [0, 1)``. The minimum-SOC reserve is
    protected from self-discharge:
    - After self-discharge: ``E_sd = E_min + (E_t - E_min) * (1 - r_sd) ** delta_t``
    - Discharging (``P_t >= 0``): ``E_{t+1} = E_sd - (P_t * delta_t) / eta_d``
    - Charging (``P_t < 0``): ``E_{t+1} = E_sd + eta_c * |P_t| * delta_t``
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    capacity_kwh: float = Field(gt=0)
    max_charge_power_kw: float = Field(gt=0)
    max_discharge_power_kw: float = Field(gt=0)
    charge_efficiency: float = Field(gt=0, le=1)
    discharge_efficiency: float = Field(gt=0, le=1)
    min_soc: float = Field(ge=0, lt=1)
    max_soc: float = Field(gt=0, le=1)
    initial_soc: float | None = Field(default=None, ge=0, le=1)
    self_discharge_rate_per_hour: float = Field(default=0.0, ge=0, lt=1)
    degradation_cost_per_kwh: float = Field(default=0.0, ge=0)
    max_charge_ramp_kw_per_hour: float | None = Field(default=None, gt=0)
    max_discharge_ramp_kw_per_hour: float | None = Field(default=None, gt=0)
    inverter: InverterSpec | None = None

    @model_validator(mode="after")
    def validate_soc_range(self) -> "BatterySpec":
        if self.min_soc >= self.max_soc:
            raise ValueError("min_soc must be less than max_soc")
        if self.initial_soc is not None and not self.min_soc <= self.initial_soc <= self.max_soc:
            raise ValueError("initial_soc must be within battery SOC limits")
        return self

    def resolved_initial_soc(self, override_soc: float | None = None) -> float:
        """Return validated initial SOC using override, spec initial_soc, or clamped 0.5."""

        candidate = override_soc if override_soc is not None else self.initial_soc
        if candidate is None:
            candidate = min(self.max_soc, max(self.min_soc, 0.5))
        if not isfinite(candidate) or not self.min_soc <= candidate <= self.max_soc:
            raise ValueError("initial_soc must be within battery SOC limits")
        return float(candidate)

    def energy_after_self_discharge_kwh(
        self,
        energy_kwh: float,
        timestep_hours: float,
    ) -> float:
        """Return self-discharged energy without clamping an invalid optimizer state."""
        if not isfinite(energy_kwh):
            raise ValueError("energy_kwh must be finite")
        if not isfinite(timestep_hours) or timestep_hours <= 0:
            raise ValueError("timestep_hours must be finite and positive")
        retention = (1.0 - self.self_discharge_rate_per_hour) ** timestep_hours
        minimum_energy_kwh = self.min_soc * self.capacity_kwh
        if energy_kwh < minimum_energy_kwh:
            return energy_kwh * retention
        return minimum_energy_kwh + (energy_kwh - minimum_energy_kwh) * retention

    def feasible_power_bounds_kw(
        self,
        *,
        soc: float,
        timestep_hours: float,
        previous_power_kw: float | None = None,
    ) -> tuple[float, float]:
        """Return ``(min_power_kw, max_power_kw)`` respecting power, SOC, and ramp limits."""

        if not isfinite(soc) or not 0.0 <= soc <= 1.0:
            raise ValueError("soc must be between 0 and 1")
        if not isfinite(timestep_hours) or timestep_hours <= 0:
            raise ValueError("timestep_hours must be finite and positive")

        energy_kwh = soc * self.capacity_kwh
        energy_after_sd_kwh = self.energy_after_self_discharge_kwh(
            energy_kwh, timestep_hours
        )
        min_energy_kwh = self.min_soc * self.capacity_kwh
        max_energy_kwh = self.max_soc * self.capacity_kwh

        # Discharging upper bound (positive power)
        max_discharge_from_soc = max(
            0.0,
            (energy_after_sd_kwh - min_energy_kwh) * self.discharge_efficiency / timestep_hours,
        )
        max_power = min(self.max_discharge_power_kw, max_discharge_from_soc)

        # Charging lower bound (negative power)
        max_charge_from_soc = max(
            0.0,
            (max_energy_kwh - energy_after_sd_kwh) / (self.charge_efficiency * timestep_hours),
        )
        min_power = -min(self.max_charge_power_kw, max_charge_from_soc)

        if previous_power_kw is not None:
            if not isfinite(previous_power_kw):
                raise ValueError("previous_power_kw must be finite")
            if self.max_discharge_ramp_kw_per_hour is not None:
                max_delta_up = self.max_discharge_ramp_kw_per_hour * timestep_hours
                max_power = min(max_power, previous_power_kw + max_delta_up)
            if self.max_charge_ramp_kw_per_hour is not None:
                max_delta_down = self.max_charge_ramp_kw_per_hour * timestep_hours
                min_power = max(min_power, previous_power_kw - max_delta_down)

        # If SOC after self-discharge is below min_soc, keep bounds consistent
        if min_power > max_power:
            # Allow recharging toward min_soc if possible without violating ramp
            if max_power < 0 and min_power <= 0:
                max_power = min_power
            else:
                min_power = min(min_power, max_power)
        return min_power, max_power


def step_battery(
    spec: BatterySpec,
    *,
    soc: float,
    requested_power_kw: float,
    timestep_hours: float,
    step: int = 0,
    previous_power_kw: float | None = None,
    policy: BatteryDispatchPolicy = "clip",
) -> BatteryStepOutcome:
    """Advance battery energy state by one interval, enforcing limits per policy."""

    if not isfinite(requested_power_kw):
        raise ValueError("requested_power_kw must be finite")
    if policy not in ("clip", "reject"):
        raise ValueError("battery dispatch policy must be 'clip' or 'reject'")

    energy_before_kwh = soc * spec.capacity_kwh
    energy_after_sd_kwh = spec.energy_after_self_discharge_kwh(
        energy_before_kwh, timestep_hours
    )
    self_discharge_loss_kwh = energy_before_kwh - energy_after_sd_kwh
    min_energy_kwh = spec.min_soc * spec.capacity_kwh
    max_energy_kwh = spec.max_soc * spec.capacity_kwh

    min_power_kw, max_power_kw = spec.feasible_power_bounds_kw(
        soc=soc,
        timestep_hours=timestep_hours,
        previous_power_kw=previous_power_kw,
    )

    reasons: list[str] = []
    tolerance = 1e-9
    if requested_power_kw > spec.max_discharge_power_kw + tolerance:
        reasons.append("exceeded max_discharge_power_kw")
    if requested_power_kw < -spec.max_charge_power_kw - tolerance:
        reasons.append("exceeded max_charge_power_kw")
    if previous_power_kw is not None:
        if (
            spec.max_discharge_ramp_kw_per_hour is not None
            and requested_power_kw - previous_power_kw
            > spec.max_discharge_ramp_kw_per_hour * timestep_hours + tolerance
        ):
            reasons.append("exceeded discharge ramp rate")
        if (
            spec.max_charge_ramp_kw_per_hour is not None
            and previous_power_kw - requested_power_kw
            > spec.max_charge_ramp_kw_per_hour * timestep_hours + tolerance
        ):
            reasons.append("exceeded charge ramp rate")
    if requested_power_kw > max_power_kw + tolerance and "exceeded max_discharge_power_kw" not in reasons and "exceeded discharge ramp rate" not in reasons:
        reasons.append("would violate min_soc")
    if requested_power_kw < min_power_kw - tolerance and "exceeded max_charge_power_kw" not in reasons and "exceeded charge ramp rate" not in reasons:
        reasons.append("would violate max_soc")

    applied_power_kw = requested_power_kw
    intervention: BatteryIntervention | None = None
    if requested_power_kw > max_power_kw + tolerance or requested_power_kw < min_power_kw - tolerance:
        applied_power_kw = min(max_power_kw, max(min_power_kw, requested_power_kw))
        reason_text = "; ".join(reasons) if reasons else "exceeded battery operating limits"
        if policy == "reject":
            raise BatteryDispatchError(
                f"step {step}: battery dispatch {requested_power_kw:.4f} kW rejected "
                f"(allowed [{min_power_kw:.4f}, {max_power_kw:.4f}] kW): {reason_text}"
            )
    else:
        reason_text = ""

    if applied_power_kw >= 0.0:
        energy_after_kwh = energy_after_sd_kwh - applied_power_kw * timestep_hours / spec.discharge_efficiency
    else:
        energy_after_kwh = energy_after_sd_kwh + spec.charge_efficiency * abs(applied_power_kw) * timestep_hours

    # Guard only floating-point roundoff; physical self-discharge never crosses
    # the protected minimum-SOC reserve.
    if energy_after_kwh < min_energy_kwh and energy_after_kwh >= min_energy_kwh - 1e-9:
        energy_after_kwh = min_energy_kwh
    elif energy_after_kwh > max_energy_kwh and energy_after_kwh <= max_energy_kwh + 1e-9:
        energy_after_kwh = max_energy_kwh
    elif energy_after_kwh < min_energy_kwh or energy_after_kwh > max_energy_kwh:
        if policy == "reject":
            raise BatteryDispatchError(
                f"step {step}: resulting energy {energy_after_kwh:.4f} kWh violates SOC bounds "
                f"[{min_energy_kwh:.4f}, {max_energy_kwh:.4f}] kWh"
            )
        raise BatteryDispatchError(
            f"step {step}: clipped dispatch produced energy {energy_after_kwh:.4f} kWh "
            f"outside SOC bounds [{min_energy_kwh:.4f}, {max_energy_kwh:.4f}] kWh"
        )

    soc_after = energy_after_kwh / spec.capacity_kwh
    if abs(applied_power_kw - requested_power_kw) > tolerance or reason_text:
        intervention = BatteryIntervention(
            step=step,
            requested_power_kw=requested_power_kw,
            applied_power_kw=applied_power_kw,
            soc_before=soc,
            soc_after=soc_after,
            reason=reason_text,
        )

    charge_power_kw = max(0.0, -applied_power_kw)
    discharge_power_kw = max(0.0, applied_power_kw)
    degradation_cost = abs(applied_power_kw) * timestep_hours * spec.degradation_cost_per_kwh
    return BatteryStepOutcome(
        applied_power_kw=applied_power_kw,
        charge_power_kw=charge_power_kw,
        discharge_power_kw=discharge_power_kw,
        energy_before_kwh=energy_before_kwh,
        energy_after_kwh=energy_after_kwh,
        soc_before=soc,
        soc_after=soc_after,
        self_discharge_loss_kwh=self_discharge_loss_kwh,
        degradation_cost=degradation_cost,
        intervention=intervention,
    )


def aggregate_battery_spec(specs: Sequence[BatterySpec]) -> BatterySpec | None:
    """Return an equivalent aggregate storage spec for a multi-device fleet.

    The EMS makes one aggregate power decision; the engine allocates it across
    devices and tracks each device's SOC independently. This equivalent spec
    therefore describes aggregate energy and power bounds, not a new physical
    device. Efficiency and SOC limits are capacity-weighted so aggregate energy
    accounting matches the fleet.
    """

    if not specs:
        return None
    if len(specs) == 1:
        return specs[0]
    total_capacity = sum(spec.capacity_kwh for spec in specs)
    if total_capacity <= 0:
        raise ValueError("aggregate battery capacity must be positive")
    inverters = [spec.inverter for spec in specs if spec.inverter is not None]
    inverter = (
        InverterSpec(
            apparent_power_kva=sum(item.apparent_power_kva for item in inverters),
            min_power_factor=min(item.min_power_factor for item in inverters),
            priority_mode=inverters[0].priority_mode,
            allow_reactive_at_zero_active_power=all(
                item.allow_reactive_at_zero_active_power for item in inverters
            ),
        )
        if inverters
        else None
    )
    charge_ramps = [spec.max_charge_ramp_kw_per_hour for spec in specs]
    discharge_ramps = [spec.max_discharge_ramp_kw_per_hour for spec in specs]
    return BatterySpec(
        capacity_kwh=total_capacity,
        max_charge_power_kw=sum(spec.max_charge_power_kw for spec in specs),
        max_discharge_power_kw=sum(spec.max_discharge_power_kw for spec in specs),
        charge_efficiency=total_capacity
        / sum(spec.capacity_kwh / spec.charge_efficiency for spec in specs),
        discharge_efficiency=sum(
            spec.capacity_kwh * spec.discharge_efficiency for spec in specs
        )
        / total_capacity,
        min_soc=sum(spec.capacity_kwh * spec.min_soc for spec in specs) / total_capacity,
        max_soc=sum(spec.capacity_kwh * spec.max_soc for spec in specs) / total_capacity,
        initial_soc=sum(
            spec.capacity_kwh * spec.resolved_initial_soc() for spec in specs
        )
        / total_capacity,
        self_discharge_rate_per_hour=sum(
            spec.capacity_kwh * spec.self_discharge_rate_per_hour for spec in specs
        )
        / total_capacity,
        degradation_cost_per_kwh=sum(
            spec.capacity_kwh * spec.degradation_cost_per_kwh for spec in specs
        )
        / total_capacity,
        max_charge_ramp_kw_per_hour=(
            sum(item for item in charge_ramps if item is not None)
            if all(item is not None for item in charge_ramps)
            else None
        ),
        max_discharge_ramp_kw_per_hour=(
            sum(item for item in discharge_ramps if item is not None)
            if all(item is not None for item in discharge_ramps)
            else None
        ),
        inverter=inverter,
    )
