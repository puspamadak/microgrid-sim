"""Input and output records shared by time-series simulators."""

from dataclasses import dataclass
from math import isfinite, isnan

from gridtwin.components.battery import (
    BatteryDispatchPolicy,
    BatteryIntervention,
    BatterySpec,
)
from gridtwin.components.load import PriorityLoadSpec
from gridtwin.components.reactive import ReactiveDispatchResult
from gridtwin.components.solar import SolarPVSpec
from gridtwin.components.statcom import STATCOMSpec
from gridtwin.components.wind import WindSourceSpec


@dataclass(frozen=True)
class ScheduledEnergyDispatch:
    """Full interval dispatch from an optimizer; powers use kW/kvar and SOC is fractional."""

    pv_generation_kw: tuple[float, ...]
    wind_generation_kw: tuple[float, ...]
    battery_power_kw: tuple[float, ...]
    battery_soc: tuple[float, ...]
    grid_import_kw: tuple[float, ...]
    grid_export_kw: tuple[float, ...]
    unserved_load_kw: tuple[float, ...]
    pv_reactive_kvar: tuple[float, ...] = ()
    wind_reactive_kvar: tuple[float, ...] = ()
    battery_reactive_kvar: tuple[float, ...] = ()
    statcom_reactive_kvar: tuple[tuple[float, ...], ...] = ()


@dataclass(frozen=True)
class MicrogridInput:
    """Aligned load and renewable availability profiles, with power in kW."""

    load_kw: tuple[float, ...]
    renewable_generation_kw: tuple[float, ...]
    timestep_hours: float
    pv_generation_kw: tuple[float, ...] = ()
    wind_generation_kw: tuple[float, ...] = ()
    battery: BatterySpec | None = None
    initial_soc: float = 0.5
    grid_import_limit_kw: float = float("inf")
    grid_export_limit_kw: float = float("inf")
    scheduled_dispatch: ScheduledEnergyDispatch | None = None
    load_specs: tuple[PriorityLoadSpec, ...] = ()
    load_profiles_kw: tuple[tuple[float, ...], ...] = ()
    battery_dispatch_policy: BatteryDispatchPolicy = "clip"
    pv_spec: SolarPVSpec | None = None
    wind_spec: WindSourceSpec | None = None
    statcoms: tuple[STATCOMSpec, ...] = ()
    pv_requested_reactive_kvar: tuple[float, ...] = ()
    wind_requested_reactive_kvar: tuple[float, ...] = ()
    battery_requested_reactive_kvar: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if not self.load_kw or len(self.load_kw) != len(self.renewable_generation_kw):
            raise ValueError("load and renewable profiles must have equal, nonzero length")
        steps = len(self.load_kw)
        if not isfinite(self.timestep_hours) or self.timestep_hours <= 0:
            raise ValueError("timestep_hours must be finite and positive")
        for label, profile in (
            ("PV", self.pv_generation_kw),
            ("wind", self.wind_generation_kw),
        ):
            if profile and len(profile) != steps:
                raise ValueError(f"{label} profile must match the load profile length")
        values = self.load_kw + self.renewable_generation_kw + self.pv_generation_kw + self.wind_generation_kw
        if any(not isfinite(value) or value < 0 for value in values):
            raise ValueError("load and renewable generation must be finite and nonnegative")
        if self.pv_generation_kw or self.wind_generation_kw:
            pv = self.pv_generation_kw or (0.0,) * steps
            wind = self.wind_generation_kw or (0.0,) * steps
            if any(
                abs(total - pv_value - wind_value) > 1e-7
                for total, pv_value, wind_value in zip(self.renewable_generation_kw, pv, wind)
            ):
                raise ValueError("renewable_generation_kw must equal PV plus wind generation")
        if not isfinite(self.initial_soc) or not 0 <= self.initial_soc <= 1:
            raise ValueError("initial_soc must be between 0 and 1")
        if self.load_specs:
            if len(self.load_specs) != len(self.load_profiles_kw):
                raise ValueError("one load profile is required per configured load")
            if any(len(profile) != steps for profile in self.load_profiles_kw):
                raise ValueError("configured load profiles must match the simulation horizon")
            if any(not isfinite(value) or value < 0 for profile in self.load_profiles_kw for value in profile):
                raise ValueError("configured load profiles must be finite and nonnegative")
        for label, limit in (
            ("grid_import_limit_kw", self.grid_import_limit_kw),
            ("grid_export_limit_kw", self.grid_export_limit_kw),
        ):
            if isnan(limit) or limit < 0:
                raise ValueError(f"{label} must be nonnegative")
        if self.battery is not None and not self.battery.min_soc <= self.initial_soc <= self.battery.max_soc:
            raise ValueError("initial_soc must be within battery SOC limits")
        if self.battery_dispatch_policy not in ("clip", "reject"):
            raise ValueError("battery_dispatch_policy must be 'clip' or 'reject'")
        for label, profile in (
            ("pv_requested_reactive_kvar", self.pv_requested_reactive_kvar),
            ("wind_requested_reactive_kvar", self.wind_requested_reactive_kvar),
            ("battery_requested_reactive_kvar", self.battery_requested_reactive_kvar),
        ):
            if profile and len(profile) != steps:
                raise ValueError(f"{label} must match the load profile length")
            if any(not isfinite(value) for value in profile):
                raise ValueError(f"{label} values must be finite")
        if self.scheduled_dispatch is not None:
            schedule = self.scheduled_dispatch
            profiles = (
                schedule.pv_generation_kw,
                schedule.wind_generation_kw,
                schedule.battery_power_kw,
                schedule.battery_soc,
                schedule.grid_import_kw,
                schedule.grid_export_kw,
                schedule.unserved_load_kw,
            )
            if any(len(profile) != steps for profile in profiles):
                raise ValueError("scheduled dispatch profiles must match the load profile length")
            if any(not isfinite(value) for profile in profiles for value in profile):
                raise ValueError("scheduled dispatch values must be finite")
            if any(
                value < 0
                for profile in (
                    schedule.pv_generation_kw,
                    schedule.wind_generation_kw,
                    schedule.grid_import_kw,
                    schedule.grid_export_kw,
                    schedule.unserved_load_kw,
                )
                for value in profile
            ):
                raise ValueError("scheduled generation and grid flows must be nonnegative")


@dataclass(frozen=True)
class SimulationResult:
    """Simulator output; power is kW/kvar and SOC is a fraction."""

    grid_import_kw: tuple[float, ...]
    grid_export_kw: tuple[float, ...]
    unserved_load_kw: tuple[float, ...]
    load_kw: tuple[float, ...] = ()
    pv_generation_kw: tuple[float, ...] = ()
    wind_generation_kw: tuple[float, ...] = ()
    battery_power_kw: tuple[float, ...] = ()
    battery_soc: tuple[float, ...] = ()
    pv_curtailed_kw: tuple[float, ...] = ()
    wind_curtailed_kw: tuple[float, ...] = ()
    power_balance_error_kw: tuple[float, ...] = ()
    load_shedding_kw: tuple[tuple[float, ...], ...] = ()
    load_served_fraction: tuple[tuple[float, ...], ...] = ()
    battery_interventions: tuple[BatteryIntervention, ...] = ()
    battery_self_discharge_kwh: tuple[float, ...] = ()
    battery_degradation_cost: tuple[float, ...] = ()
    pv_reactive_kvar: tuple[float, ...] = ()
    wind_reactive_kvar: tuple[float, ...] = ()
    battery_reactive_kvar: tuple[float, ...] = ()
    statcom_reactive_kvar: tuple[tuple[float, ...], ...] = ()
    reactive_interventions: tuple[ReactiveDispatchResult, ...] = ()
