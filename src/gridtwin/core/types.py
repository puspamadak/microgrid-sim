"""Input and output records shared by time-series simulators."""

from dataclasses import dataclass
from math import isfinite, isnan
from typing import Callable

from gridtwin.components.battery import (
    BatteryDispatchPolicy,
    BatteryIntervention,
    BatterySpec,
)
from gridtwin.components.generator import ConventionalGeneratorSpec
from gridtwin.components.load import PriorityLoadSpec
from gridtwin.components.reactive import ReactiveDispatchResult
from gridtwin.components.solar import SolarPVSpec
from gridtwin.components.statcom import STATCOMSpec
from gridtwin.components.wind import WindSourceSpec
from gridtwin.core.operating import (
    FaultEvent,
    GridModeEvent,
    OperatingMode,
    OperatingConstraintViolation,
    ReconnectionLimits,
    ReconnectionCheck,
)
from gridtwin.ems.base import EMSNetworkMeasurements
from gridtwin.ems.coordinated_dispatch import CoordinatedDispatchRequest
from gridtwin.ems.load_priority import DemandResponseResult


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
    conventional_generation_kw: tuple[float, ...] = ()


@dataclass(frozen=True)
class MicrogridInput:
    """Aligned load and renewable availability profiles, with power in kW."""

    load_kw: tuple[float, ...]
    renewable_generation_kw: tuple[float, ...]
    timestep_hours: float
    pv_generation_kw: tuple[float, ...] = ()
    wind_generation_kw: tuple[float, ...] = ()
    pv_profiles_kw: tuple[tuple[float, ...], ...] = ()
    wind_profiles_kw: tuple[tuple[float, ...], ...] = ()
    pv_device_ids: tuple[str, ...] = ()
    wind_device_ids: tuple[str, ...] = ()
    battery: BatterySpec | None = None
    batteries: tuple[BatterySpec, ...] = ()
    battery_ids: tuple[str, ...] = ()
    conventional_generator: ConventionalGeneratorSpec | None = None
    conventional_generator_available_kw: tuple[float, ...] = ()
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
    grid_available_at_start: bool = True
    grid_mode_events: tuple[GridModeEvent, ...] = ()
    fault_events: tuple[FaultEvent, ...] = ()
    grid_forming_sources: tuple[str, ...] = ()
    grid_forming_source_buses: tuple[tuple[str, int], ...] = ()
    grid_import_price_per_kwh: float = 0.2
    grid_export_price_per_kwh: float = 0.05
    carbon_price_per_kg: float = 0.0
    max_grid_import_ramp_kw_per_hour: float | None = None
    max_grid_export_ramp_kw_per_hour: float | None = None
    reconnection_limits: ReconnectionLimits = ReconnectionLimits()
    network_measurements: tuple[EMSNetworkMeasurements, ...] = ()
    network_candidate_evaluator: Callable[
        [int, CoordinatedDispatchRequest, float | None], tuple[float, ...]
    ] | None = None

    def __post_init__(self) -> None:
        if not self.load_kw or len(self.load_kw) != len(self.renewable_generation_kw):
            raise ValueError("load and renewable profiles must have equal, nonzero length")
        steps = len(self.load_kw)
        if self.network_measurements and len(self.network_measurements) != steps:
            raise ValueError("network_measurements must match the simulation horizon")
        if not isfinite(self.timestep_hours) or self.timestep_hours <= 0:
            raise ValueError("timestep_hours must be finite and positive")
        for label, profile in (
            ("PV", self.pv_generation_kw),
            ("wind", self.wind_generation_kw),
            ("conventional generator availability", self.conventional_generator_available_kw),
        ):
            if profile and len(profile) != steps:
                raise ValueError(f"{label} profile must match the load profile length")
        for label, profiles, ids, aggregate in (
            ("PV", self.pv_profiles_kw, self.pv_device_ids, self.pv_generation_kw),
            ("wind", self.wind_profiles_kw, self.wind_device_ids, self.wind_generation_kw),
        ):
            if not profiles:
                continue
            if any(len(profile) != steps for profile in profiles):
                raise ValueError(f"{label} device profiles must match the simulation horizon")
            if any(
                not isfinite(value) or value < 0
                for profile in profiles
                for value in profile
            ):
                raise ValueError(f"{label} device profiles must be finite and nonnegative")
            if ids and len(ids) != len(profiles):
                raise ValueError(f"{label} device ids must match device profiles")
            if ids and len(ids) != len(set(ids)):
                raise ValueError(f"{label} device ids must be unique")
            if aggregate and any(
                abs(sum(profile[step] for profile in profiles) - aggregate[step]) > 1e-7
                for step in range(steps)
            ):
                raise ValueError(
                    f"{label} device profiles must sum to the aggregate generation profile"
                )
        if self.batteries:
            if self.battery_ids and len(self.battery_ids) != len(self.batteries):
                raise ValueError("battery ids must match batteries")
            if self.battery_ids and len(self.battery_ids) != len(set(self.battery_ids)):
                raise ValueError("battery ids must be unique")
        if self.conventional_generator_available_kw:
            if self.conventional_generator is None:
                raise ValueError(
                    "conventional generator availability requires a configured generator"
                )
            if any(
                not isfinite(value)
                or value < 0
                or value > self.conventional_generator.capacity_kw + 1e-9
                for value in self.conventional_generator_available_kw
            ):
                raise ValueError(
                    "conventional generator availability must be within its capacity"
                )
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
        if any(event.step >= steps for event in self.grid_mode_events + self.fault_events):
            raise ValueError("grid and fault events must occur within the simulation horizon")
        if len({event.step for event in self.grid_mode_events}) != len(self.grid_mode_events):
            raise ValueError("only one grid mode event is allowed per time step")
        if (
            len(set(self.grid_forming_sources)) != len(self.grid_forming_sources)
            or any(not name.strip() for name in self.grid_forming_sources)
        ):
            raise ValueError("grid_forming_sources must have unique nonempty IDs")
        if any(name not in self.grid_forming_sources or not 1 <= bus <= 33
               for name, bus in self.grid_forming_source_buses):
            raise ValueError("grid-forming source buses must reference configured sources and IEEE-33 buses")
        for label, value in (
            ("grid_import_price_per_kwh", self.grid_import_price_per_kwh),
            ("grid_export_price_per_kwh", self.grid_export_price_per_kwh),
            ("carbon_price_per_kg", self.carbon_price_per_kg),
        ):
            if not isfinite(value) or value < 0:
                raise ValueError(f"{label} must be finite and nonnegative")
        for label, value in (
            ("max_grid_import_ramp_kw_per_hour", self.max_grid_import_ramp_kw_per_hour),
            ("max_grid_export_ramp_kw_per_hour", self.max_grid_export_ramp_kw_per_hour),
        ):
            if value is not None and (not isfinite(value) or value <= 0):
                raise ValueError(f"{label} must be finite and positive")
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
            if (
                schedule.conventional_generation_kw
                and len(schedule.conventional_generation_kw) != steps
            ):
                raise ValueError(
                    "scheduled conventional generation must match the simulation horizon"
                )
            if any(
                not isfinite(value) or value < 0
                for value in schedule.conventional_generation_kw
            ):
                raise ValueError(
                    "scheduled conventional generation must be finite and nonnegative"
                )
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
    pv_generation_by_device: tuple[tuple[float, ...], ...] = ()
    wind_generation_by_device: tuple[tuple[float, ...], ...] = ()
    battery_power_by_device: tuple[tuple[float, ...], ...] = ()
    battery_soc_by_device: tuple[tuple[float, ...], ...] = ()
    battery_reactive_by_device: tuple[tuple[float, ...], ...] = ()
    conventional_generation_kw: tuple[float, ...] = ()
    conventional_generator_reactive_kvar: tuple[float, ...] = ()
    conventional_generator_requested_kw: tuple[float, ...] = ()
    pv_curtailed_kw: tuple[float, ...] = ()
    wind_curtailed_kw: tuple[float, ...] = ()
    power_balance_error_kw: tuple[float, ...] = ()
    load_shedding_kw: tuple[tuple[float, ...], ...] = ()
    load_served_fraction: tuple[tuple[float, ...], ...] = ()
    demand_response_by_step: tuple[tuple[DemandResponseResult, ...], ...] = ()
    battery_interventions: tuple[BatteryIntervention, ...] = ()
    battery_self_discharge_kwh: tuple[float, ...] = ()
    battery_degradation_cost: tuple[float, ...] = ()
    pv_reactive_kvar: tuple[float, ...] = ()
    wind_reactive_kvar: tuple[float, ...] = ()
    battery_reactive_kvar: tuple[float, ...] = ()
    statcom_reactive_kvar: tuple[tuple[float, ...], ...] = ()
    reactive_interventions: tuple[ReactiveDispatchResult, ...] = ()
    operating_mode: tuple[OperatingMode, ...] = ()
    grid_available: tuple[bool, ...] = ()
    fault_events: tuple[FaultEvent, ...] = ()
    operating_constraint_violations: tuple[OperatingConstraintViolation, ...] = ()
    reconnection_checks: tuple[ReconnectionCheck, ...] = ()
    ems_decision_trace: tuple[tuple[int, tuple[str, ...]], ...] = ()
    served_load_kw: tuple[float, ...] = ()
