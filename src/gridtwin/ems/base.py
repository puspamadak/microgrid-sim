"""Energy-management policy contract."""

from dataclasses import dataclass
from math import isfinite, isnan
from typing import Callable, Protocol, TYPE_CHECKING

from gridtwin.components.battery import BatterySpec
from gridtwin.components.generator import ConventionalGeneratorSpec
from gridtwin.components.load import PriorityLoadSpec
from gridtwin.core.operating import OperatingMode
from gridtwin.ems.coordinated_dispatch import (
    CoordinatedDispatchRequest,
    DispatchConstraintViolation,
    LoadDispatchSetpoint,
)

if TYPE_CHECKING:
    from gridtwin.components.statcom import STATCOMSpec


@dataclass(frozen=True)
class EMSNetworkMeasurements:
    """Immutable steady-state measurements passed into an EMS at a time step."""

    bus_voltages_pu: tuple[tuple[int, float], ...] = ()
    line_loading_percent: tuple[tuple[int, float], ...] = ()
    constraint_violations: tuple[DispatchConstraintViolation, ...] = ()

    def __post_init__(self) -> None:
        if any(
            isinstance(bus, bool) or bus < 1 or not isfinite(voltage) or voltage <= 0
            for bus, voltage in self.bus_voltages_pu
        ):
            raise ValueError("bus voltage measurements require positive bus IDs and finite positive pu")
        if any(
            isinstance(line, bool) or line < 1 or not isfinite(loading) or loading < 0
            for line, loading in self.line_loading_percent
        ):
            raise ValueError("line loading measurements require positive IDs and finite nonnegative percent")


@dataclass(frozen=True)
class EMSContext:
    """Current operating point and history visible to any EMS implementation."""

    time_hours: float
    timestep_hours: float
    operating_mode: OperatingMode
    loads: tuple[LoadDispatchSetpoint, ...]
    pv_available_kw: float
    pv_available_reactive_kvar: float
    wind_available_kw: float
    wind_available_reactive_kvar: float
    battery: BatterySpec | None
    battery_soc: float | None
    battery_requested_reactive_kvar: float
    grid_available: bool
    grid_import_limit_kw: float
    grid_export_limit_kw: float
    grid_import_price_per_kwh: float
    grid_export_price_per_kwh: float
    load_specs: tuple[PriorityLoadSpec, ...] = ()
    network: EMSNetworkMeasurements = EMSNetworkMeasurements()
    previous_dispatch: CoordinatedDispatchRequest | None = None
    dispatch_history: tuple[CoordinatedDispatchRequest, ...] = ()
    statcoms: tuple["STATCOMSpec", ...] = ()
    battery_reserve_soc: float = 0.2
    voltage_support_low_pu: float = 0.95
    voltage_support_high_pu: float = 1.05
    line_loading_limit_percent: float = 100.0
    restoration_fraction_per_step: float = 0.25
    network_constraint_evaluator: Callable[
        [CoordinatedDispatchRequest], tuple[float, ...]
    ] | None = None
    conventional_generator: ConventionalGeneratorSpec | None = None
    generator_available_kw: float = 0.0
    carbon_price_per_kg: float = 0.0
    interruption_duration_hours_by_load: tuple[tuple[str, float], ...] = ()

    def __post_init__(self) -> None:
        if self.time_hours < 0 or not isfinite(self.time_hours):
            raise ValueError("time_hours must be finite and nonnegative")
        if self.timestep_hours <= 0 or not isfinite(self.timestep_hours):
            raise ValueError("timestep_hours must be finite and positive")
        if self.battery_soc is not None and not 0 <= self.battery_soc <= 1:
            raise ValueError("battery_soc must be between 0 and 1")
        if self.grid_available != (self.operating_mode == OperatingMode.GRID_CONNECTED):
            raise ValueError("grid_available must agree with operating_mode")
        for label, value in (
            ("pv_available_kw", self.pv_available_kw),
            ("wind_available_kw", self.wind_available_kw),
            ("generator_available_kw", self.generator_available_kw),
            ("carbon_price_per_kg", self.carbon_price_per_kg),
            ("grid_import_price_per_kwh", self.grid_import_price_per_kwh),
            ("grid_export_price_per_kwh", self.grid_export_price_per_kwh),
            ("line_loading_limit_percent", self.line_loading_limit_percent),
        ):
            if not isfinite(value) or value < 0:
                raise ValueError(f"{label} must be finite and nonnegative")
        for label, value in (
            ("pv_available_reactive_kvar", self.pv_available_reactive_kvar),
            ("wind_available_reactive_kvar", self.wind_available_reactive_kvar),
            ("battery_requested_reactive_kvar", self.battery_requested_reactive_kvar),
        ):
            if not isfinite(value):
                raise ValueError(f"{label} must be finite")
        for label, value in (
            ("grid_import_limit_kw", self.grid_import_limit_kw),
            ("grid_export_limit_kw", self.grid_export_limit_kw),
        ):
            if isnan(value) or value < 0:
                raise ValueError(f"{label} must be nonnegative and not NaN")
        if not 0 <= self.battery_reserve_soc <= 1:
            raise ValueError("battery_reserve_soc must be in [0, 1]")
        if not 0 < self.voltage_support_low_pu < self.voltage_support_high_pu:
            raise ValueError("voltage support limits must be positive and ordered")
        if not 0 < self.restoration_fraction_per_step <= 1:
            raise ValueError("restoration_fraction_per_step must be in (0, 1]")
        duration_ids = [load_id for load_id, _ in self.interruption_duration_hours_by_load]
        if len(duration_ids) != len(set(duration_ids)) or any(
            not load_id or not isfinite(duration) or duration < 0
            for load_id, duration in self.interruption_duration_hours_by_load
        ):
            raise ValueError("interruption durations require unique ids and finite nonnegative hours")
        if self.load_specs:
            spec_ids = [spec.id for spec in self.load_specs]
            dispatch_ids = [load.load_id for load in self.loads]
            if len(spec_ids) != len(set(spec_ids)) or set(spec_ids) != set(dispatch_ids):
                raise ValueError("load_specs must match the dispatch load ids uniquely")
            if not set(duration_ids).issubset(spec_ids):
                raise ValueError("interruption durations must reference configured loads")


@dataclass(frozen=True)
class EMSDecision:
    """A dispatch request and an auditable record of rules applied."""

    dispatch: CoordinatedDispatchRequest
    rules_applied: tuple[str, ...]


class EMSController(Protocol):
    """Common EMS contract; implementations return setpoints, never simulator state."""

    def dispatch(self, context: EMSContext) -> EMSDecision:
        """Return an immutable dispatch request and decision trace."""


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
