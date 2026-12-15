"""PV source parameters and deterministic clear-sky generation profiles."""

from __future__ import annotations

from math import cos, pi, sin

from pydantic import BaseModel, ConfigDict, Field

from gridtwin.components.inverter import (
    InverterDispatch,
    InverterSpec,
    resolve_generator_operating_point,
)


class SolarPVSpec(BaseModel):
    """PV nameplate, inverter capability, and deterministic clear-sky model parameters."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    capacity_kw: float = Field(gt=0)
    latitude_deg: float = Field(default=22.0, ge=-90, le=90)
    day_of_year: int = Field(default=172, ge=1, le=366)
    panel_efficiency: float = Field(default=0.85, gt=0, le=1)
    inverter: InverterSpec | None = None

    def resolve_operating_point(
        self,
        available_active_kw: float,
        requested_reactive_kvar: float = 0.0,
    ) -> InverterDispatch:
        """Enforce PV nameplate, curtailment, and inverter P/Q capability limits."""

        return resolve_generator_operating_point(
            rated_active_kw=self.capacity_kw,
            inverter=self.inverter,
            available_active_kw=available_active_kw,
            requested_reactive_kvar=requested_reactive_kvar,
        )


def solar_generation_profile(
    spec: SolarPVSpec,
    hours: tuple[float, ...],
) -> tuple[float, ...]:
    """Return PV active power in kW using a clear-sky solar elevation model."""

    latitude = spec.latitude_deg * pi / 180
    declination = -23.44 * pi / 180 * cos(
        2 * pi * (spec.day_of_year + 10) / 365
    )
    output = []
    for hour in hours:
        hour_angle = (hour - 12) * pi / 12
        elevation_sin = (
            sin(latitude) * sin(declination)
            + cos(latitude) * cos(declination) * cos(hour_angle)
        )
        elevation_sin = max(0.0, elevation_sin)
        elevation_sin = min(1.0, elevation_sin)
        output.append(spec.capacity_kw * elevation_sin * spec.panel_efficiency)
    return tuple(output)
