"""Household load classifications and deterministic aggregate profiles."""

from __future__ import annotations

from math import exp
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


HouseholdLoadModel = Literal[
    "constant",
    "residential",
    "commercial",
    "industrial",
    "agricultural",
]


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
