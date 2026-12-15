"""Wind turbine source parameters and deterministic power-curve profiles."""

from __future__ import annotations

from math import pi, sin

from pydantic import BaseModel, ConfigDict, Field, model_validator

from gridtwin.components.inverter import (
    InverterDispatch,
    InverterSpec,
    resolve_generator_operating_point,
)


class WindSourceSpec(BaseModel):
    """Wind turbine rating, inverter capability, and power-curve operating limits."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    capacity_kw: float = Field(gt=0)
    mean_wind_speed_mps: float = Field(default=8.0, gt=0)
    cut_in_speed_mps: float = Field(default=3.0, ge=0)
    rated_speed_mps: float = Field(default=12.0, gt=0)
    cut_out_speed_mps: float = Field(default=25.0, gt=0)
    efficiency: float = Field(default=0.95, gt=0, le=1)
    inverter: InverterSpec | None = None

    @model_validator(mode="after")
    def validate_speeds(self) -> "WindSourceSpec":
        if not self.cut_in_speed_mps < self.rated_speed_mps < self.cut_out_speed_mps:
            raise ValueError("wind speeds must satisfy cut-in < rated < cut-out")
        return self

    def resolve_operating_point(
        self,
        available_active_kw: float,
        requested_reactive_kvar: float = 0.0,
    ) -> InverterDispatch:
        """Enforce wind nameplate, curtailment, and inverter P/Q capability limits."""

        return resolve_generator_operating_point(
            rated_active_kw=self.capacity_kw,
            inverter=self.inverter,
            available_active_kw=available_active_kw,
            requested_reactive_kvar=requested_reactive_kvar,
        )


def wind_generation_profile(
    spec: WindSourceSpec,
    hours: tuple[float, ...],
    *,
    model: str = "rated_power_curve",
) -> tuple[float, ...]:
    """Return wind active power in kW using a synthetic speed and turbine curve."""

    output = []
    for hour in hours:
        diurnal = 0.75 + 0.20 * sin(2 * pi * (hour - 6) / 24)
        gust = 0.05 * sin(4 * pi * hour / 24)
        speed = spec.mean_wind_speed_mps * max(0.0, diurnal + gust)
        if model == "constant":
            power_fraction = 1.0
        elif model == "weibull":
            normalized = (speed / spec.rated_speed_mps) ** 1.5
            power_fraction = normalized / (1.0 + normalized)
        else:
            if speed < spec.cut_in_speed_mps or speed >= spec.cut_out_speed_mps:
                power_fraction = 0.0
            elif speed >= spec.rated_speed_mps:
                power_fraction = 1.0
            else:
                fraction = (speed - spec.cut_in_speed_mps) / (
                    spec.rated_speed_mps - spec.cut_in_speed_mps
                )
                power_fraction = fraction**3
        output.append(spec.capacity_kw * power_fraction * spec.efficiency)
    return tuple(output)
