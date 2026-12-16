"""Dispatchable conventional generation component limits and costs."""

from __future__ import annotations

from math import isfinite

from pydantic import BaseModel, ConfigDict, Field, StrictBool, model_validator


class ConventionalGeneratorSpec(BaseModel):
    """Linear-cost conventional unit with static operating bounds.

    Active generation is dispatched continuously from zero to ``capacity_kw``.
    Commitment, start-up fuel, minimum up/down time, fuel inventory, and
    thermodynamic ramp transients are not modeled.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    id: str = "conventional"
    bus: int = Field(default=1, ge=1, le=33)
    capacity_kw: float = Field(gt=0)
    initial_power_kw: float = Field(default=0.0, ge=0)
    reactive_power_kvar: float = 0.0
    min_reactive_power_kvar: float | None = None
    max_reactive_power_kvar: float | None = None
    ramp_up_kw_per_hour: float | None = Field(default=None, ge=0)
    ramp_down_kw_per_hour: float | None = Field(default=None, ge=0)
    marginal_cost_per_kwh: float = Field(default=0.0, ge=0)
    emissions_kg_per_kwh: float = Field(default=0.0, ge=0)
    grid_forming: bool = False
    availability_profile: tuple[StrictBool, ...] = ()

    @model_validator(mode="after")
    def validate_generator(self) -> "ConventionalGeneratorSpec":
        if not self.id.strip():
            raise ValueError("conventional generator id must not be empty")
        if self.initial_power_kw > self.capacity_kw:
            raise ValueError("initial_power_kw must not exceed capacity_kw")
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
            raise ValueError("generator reactive limits must satisfy min <= max")
        if not q_min <= self.reactive_power_kvar <= q_max:
            raise ValueError("reactive_power_kvar must lie within generator reactive limits")
        if any(not isinstance(value, bool) for value in self.availability_profile):
            raise ValueError("availability_profile must contain booleans")
        if any(
            value is not None and (not isfinite(value) or value < 0)
            for value in (self.ramp_up_kw_per_hour, self.ramp_down_kw_per_hour)
        ):
            raise ValueError("generator ramp rates must be finite and nonnegative")
        return self

    @property
    def effective_min_reactive_power_kvar(self) -> float:
        return (
            -self.capacity_kw
            if self.min_reactive_power_kvar is None
            else self.min_reactive_power_kvar
        )

    @property
    def effective_max_reactive_power_kvar(self) -> float:
        return (
            self.capacity_kw
            if self.max_reactive_power_kvar is None
            else self.max_reactive_power_kvar
        )
