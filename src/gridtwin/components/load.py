"""Household load classifications and deterministic aggregate profiles."""

from __future__ import annotations

from math import acos, exp, isfinite, tan
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from pydantic import model_validator


HouseholdLoadModel = Literal[
    "constant",
    "residential",
    "commercial",
    "industrial",
    "agricultural",
]


class DemandResponseScheduleSpec(BaseModel):
    """A time-bounded demand-response action in simulation hours.

    Shifted energy becomes eligible for recovery after
    ``shifted_recovery_delay_hours``. A cancelled shifting schedule marks all
    still-deferred energy as unrecoverable rather than inventing a fixed
    cancellation quantity.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    action: Literal["load_reduction", "load_shifting", "temporary_limit", "recovery"] = "load_reduction"
    start_hour: float = Field(ge=0)
    end_hour: float = Field(gt=0)
    active_power_limit_kw: float | None = Field(default=None, ge=0)
    reduction_fraction: float = Field(default=0.0, ge=0, le=1)
    shifted_recovery_delay_hours: float = Field(default=0.0, ge=0)
    cancelled: bool = False

    @model_validator(mode="after")
    def validate_schedule(self) -> "DemandResponseScheduleSpec":
        if self.end_hour <= self.start_hour:
            raise ValueError("end_hour must be greater than start_hour")
        if self.action in ("load_reduction", "temporary_limit") and (
            self.active_power_limit_kw is None and self.reduction_fraction <= 0
        ):
            raise ValueError("load reduction requires active_power_limit_kw or reduction_fraction")
        return self


class HouseholdLoadSpec(BaseModel):
    """Aggregate household demand model in kW."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    base_kw: float = Field(gt=0)
    household_count: int = Field(default=1, ge=1)
    model: HouseholdLoadModel = "residential"


def _gaussian(hour: float, center: float, width: float) -> float:
    distance = hour - center
    return exp(-(distance * distance) / (2 * width * width))


def household_load_profile(
    spec: HouseholdLoadSpec,
    hours: tuple[float, ...],
) -> tuple[float, ...]:
    """Return aggregate kW demand for a selected household load model."""

    raw = []
    for hour in hours:
        hour = hour % 24
        if spec.model == "constant":
            factor = 1.0
        elif spec.model == "residential":
            factor = (
                0.55
                + 0.25 * _gaussian(hour, 7.0, 1.5)
                + 0.55 * _gaussian(hour, 19.0, 2.5)
                + 0.10 * _gaussian(hour, 13.0, 3.0)
            )
        elif spec.model == "commercial":
            factor = 0.25 + 0.75 / (1.0 + exp(-(hour - 8.0) * 1.5)) * (
                1.0 - 1.0 / (1.0 + exp(-(hour - 18.0) * 1.5))
            )
        elif spec.model == "industrial":
            factor = 0.78 + 0.12 * (1.0 + (hour % 8) / 8)
            factor += 0.05 * _gaussian(hour, 12.0, 1.0)
        else:
            factor = (
                0.45
                + 0.50 * _gaussian(hour, 6.0, 1.5)
                + 0.35 * _gaussian(hour, 18.0, 2.0)
            )
        raw.append(factor)

    if spec.model == "constant":
        mean_factor = 1.0
    else:
        mean_factor = sum(raw) / len(raw)
    aggregate_base_kw = spec.base_kw * spec.household_count
    return tuple(
        aggregate_base_kw * factor / mean_factor
        for factor in raw
    )


class PriorityLoadSpec(BaseModel):
    """A controllable load with shedding priority and continuous interruption limits.

    Interruption duration resets once ``max_served_fraction`` is restored;
    ``None`` disables the maximum-duration constraint.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    id: str = Field(min_length=1)
    bus: int = Field(ge=1)
    active_power_kw: float = Field(gt=0)
    active_power_profile_kw: tuple[float, ...] = ()
    availability_profile: tuple[bool, ...] = ()
    reactive_power_kvar: float | None = Field(default=None, ge=0)
    power_factor: float = Field(default=1.0, gt=0, le=1)
    category: str | None = None
    priority_weight: float = Field(default=1.0, ge=0)
    min_served_fraction: float = Field(default=0.0, ge=0, le=1)
    max_served_fraction: float = Field(default=1.0, ge=0, le=1)
    interruptible: bool = True
    demand_response: bool = False
    max_interruption_duration_hours: float | None = Field(default=None, gt=0)
    recovery_delay_hours: float | None = Field(default=None, ge=0)
    demand_response_compensation_per_kwh: float = Field(default=0.0, ge=0)
    demand_response_actions: tuple[DemandResponseScheduleSpec, ...] = ()

    @model_validator(mode="after")
    def validate_active_profile(self) -> "PriorityLoadSpec":
        if any(not isfinite(value) or value < 0 for value in self.active_power_profile_kw):
            raise ValueError("active_power_profile_kw must contain finite nonnegative kW values")
        if any(not isinstance(value, bool) for value in self.availability_profile):
            raise ValueError("availability_profile must contain booleans")
        return self

    @model_validator(mode="after")
    def validate_served_limits(self) -> "PriorityLoadSpec":
        if not isfinite(self.priority_weight):
            raise ValueError("priority_weight must be finite")
        if self.min_served_fraction > self.max_served_fraction:
            raise ValueError("min_served_fraction must not exceed max_served_fraction")
        if not self.interruptible and self.min_served_fraction < 1.0:
            raise ValueError("non-interruptible loads must have min_served_fraction equal to 1.0")
        if not self.interruptible and self.max_served_fraction != 1.0:
            raise ValueError("non-interruptible loads must have max_served_fraction equal to 1.0")
        if (
            self.max_interruption_duration_hours is not None
            and self.recovery_delay_hours is not None
            and self.max_interruption_duration_hours < self.recovery_delay_hours
        ):
            raise ValueError(
                "max_interruption_duration_hours must be at least recovery_delay_hours"
            )
        return self

    @property
    def nominal_reactive_power_kvar(self) -> float:
        if self.reactive_power_kvar is not None:
            return self.reactive_power_kvar
        angle = acos(self.power_factor)
        return self.active_power_kw * tan(angle)


@dataclass(frozen=True)
class LoadSheddingRecommendation:
    """Partial or complete shedding setpoint for one load."""

    load_id: str
    served_fraction: float
    shed_fraction: float
    demand_active_kw: float
    demand_reactive_kvar: float
    served_active_kw: float
    served_reactive_kvar: float
    shed_active_kw: float
    shed_reactive_kvar: float


@dataclass(frozen=True)
class LoadShiftState:
    """Deferred demand whose recovery or cancellation is explicitly tracked."""

    load_id: str
    deferred_energy_kwh: float
    recovered_energy_kwh: float = 0.0
    cancelled_energy_kwh: float = 0.0

    @property
    def unreported_energy_kwh(self) -> float:
        return max(
            0.0,
            self.deferred_energy_kwh - self.recovered_energy_kwh - self.cancelled_energy_kwh,
        )
