"""Energy-management policy contract."""

from dataclasses import dataclass
from math import isfinite
from typing import Protocol

from gridtwin.components.battery import BatterySpec


@dataclass(frozen=True)
class EnergyManagementInput:
    """Forecast data and initial storage state for one dispatch horizon."""

    load_forecast_kw: tuple[float, ...]
    renewable_forecast_kw: tuple[float, ...]
    import_price_per_kwh: tuple[float, ...]
    export_price_per_kwh: tuple[float, ...]
    timestep_hours: float
    initial_soc: float
    battery: BatterySpec

    def __post_init__(self) -> None:
        profiles = (
            self.load_forecast_kw,
            self.renewable_forecast_kw,
            self.import_price_per_kwh,
            self.export_price_per_kwh,
        )
        if not profiles[0] or any(len(profile) != len(profiles[0]) for profile in profiles[1:]):
            raise ValueError("forecast profiles must have equal, nonzero length")
        if self.timestep_hours <= 0 or not isfinite(self.timestep_hours):
            raise ValueError("timestep_hours must be finite and positive")
        if not self.battery.min_soc <= self.initial_soc <= self.battery.max_soc:
            raise ValueError("initial_soc must be within battery SOC limits")
        if any(not isfinite(value) for profile in profiles for value in profile):
            raise ValueError("forecast values must be finite")
        if any(value < 0 for profile in profiles[:2] for value in profile):
            raise ValueError("load and renewable forecasts must be nonnegative")


@dataclass(frozen=True)
class Dispatch:
    """Storage dispatch setpoints; positive charge/discharge magnitudes are kW."""

    charge_power_kw: tuple[float, ...]
    discharge_power_kw: tuple[float, ...]

    def validate_for(self, inputs: EnergyManagementInput) -> "Dispatch":
        if len(self.charge_power_kw) != len(inputs.load_forecast_kw) or len(self.discharge_power_kw) != len(inputs.load_forecast_kw):
            raise ValueError("dispatch profiles must match the forecast horizon")
        if any(value < 0 for value in self.charge_power_kw + self.discharge_power_kw):
            raise ValueError("charge and discharge powers must be nonnegative")
        if any(value > inputs.battery.max_charge_power_kw for value in self.charge_power_kw):
            raise ValueError("charge power exceeds battery rating")
        if any(value > inputs.battery.max_discharge_power_kw for value in self.discharge_power_kw):
            raise ValueError("discharge power exceeds battery rating")
        if any(charge > 0 and discharge > 0 for charge, discharge in zip(self.charge_power_kw, self.discharge_power_kw)):
            raise ValueError("battery cannot charge and discharge in the same time step")
        return self


class EnergyManager(Protocol):
    """Map forecasts and component limits to an immutable dispatch schedule."""

    def dispatch(self, inputs: EnergyManagementInput) -> Dispatch:
        """Produce a dispatch schedule without owning simulator state."""
