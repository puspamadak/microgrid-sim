"""Validated, serializable configuration for GridTwin experiments."""

from __future__ import annotations

import re
from math import isfinite
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from gridtwin.components.battery import BatterySpec
from gridtwin.components.load import PriorityLoadSpec


class DERConfig(BaseModel):
    """One active-power DER's network connection and synthetic-profile rating."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    bus: int = Field(ge=1, le=33)
    capacity_kw: float = Field(gt=0)
    profile_model: Literal["constant", "clear_sky", "rated_power_curve", "weibull"] | None = None
    latitude_deg: float = Field(default=22.0, ge=-90, le=90)
    day_of_year: int = Field(default=172, ge=1, le=366)
    panel_efficiency: float = Field(default=0.85, gt=0, le=1)
    wind_speed_mean_mps: float = Field(default=8.0, gt=0)
    cut_in_speed_mps: float = Field(default=3.0, ge=0)
    rated_speed_mps: float = Field(default=12.0, gt=0)
    cut_out_speed_mps: float = Field(default=25.0, gt=0)
    wind_efficiency: float = Field(default=0.95, gt=0, le=1)

    @model_validator(mode="after")
    def validate_profile_limits(self) -> "DERConfig":
        if self.cut_in_speed_mps >= self.rated_speed_mps:
            raise ValueError("cut_in_speed_mps must be less than rated_speed_mps")
        if self.rated_speed_mps >= self.cut_out_speed_mps:
            raise ValueError("rated_speed_mps must be less than cut_out_speed_mps")
        if self.profile_model in ("rated_power_curve", "weibull") and self.cut_out_speed_mps <= 0:
            raise ValueError("cut_out_speed_mps must be positive")
        return self


class BatteryRunConfig(BaseModel):
    """Battery ratings and initial state used by an experiment run."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    bus: int = Field(ge=1, le=33)
    capacity_kwh: float = Field(gt=0)
    max_charge_power_kw: float = Field(gt=0)
    max_discharge_power_kw: float = Field(gt=0)
    charge_efficiency: float = Field(gt=0, le=1)
    discharge_efficiency: float = Field(gt=0, le=1)
    min_soc: float = Field(ge=0, lt=1)
    max_soc: float = Field(gt=0, le=1)
    initial_soc: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def validate_limits(self) -> BatteryRunConfig:
        BatterySpec(
            capacity_kwh=self.capacity_kwh,
            max_charge_power_kw=self.max_charge_power_kw,
            max_discharge_power_kw=self.max_discharge_power_kw,
            charge_efficiency=self.charge_efficiency,
            discharge_efficiency=self.discharge_efficiency,
            min_soc=self.min_soc,
            max_soc=self.max_soc,
        )
        if not self.min_soc <= self.initial_soc <= self.max_soc:
            raise ValueError("initial_soc must be within battery SOC limits")
        return self

    def component_spec(self) -> BatterySpec:
        return BatterySpec(
            capacity_kwh=self.capacity_kwh,
            max_charge_power_kw=self.max_charge_power_kw,
            max_discharge_power_kw=self.max_discharge_power_kw,
            charge_efficiency=self.charge_efficiency,
            discharge_efficiency=self.discharge_efficiency,
            min_soc=self.min_soc,
            max_soc=self.max_soc,
        )


class SwitchingEventConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    time: str
    switch_id: str
    action: Literal["open", "close"]


class SwitchingRunConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    enabled: bool = False
    initial_topology: Literal["base_radial"] = "base_radial"
    permitted_topology: Literal["radial", "meshed", "any"] = "radial"
    require_connected: bool = True
    switching_policy: Literal["reject_invalid", "allow_invalid"] = "reject_invalid"
    operation_cost: float = Field(default=0.0, ge=0)
    start_time: str = "00:00"
    events: tuple[SwitchingEventConfig, ...] = ()

    @model_validator(mode="after")
    def validate_switch_times(self) -> "SwitchingRunConfig":
        for value in (self.start_time, *(event.time for event in self.events)):
            if re.fullmatch(r"\d{2}:\d{2}", value) is None:
                raise ValueError("switching times must use HH:MM")
            try:
                hour, minute = (int(part) for part in value.split(":"))
            except (ValueError, AttributeError) as error:
                raise ValueError("switching times must use HH:MM") from error
            if len(value.split(":")) != 2 or not 0 <= hour <= 23 or not 0 <= minute <= 59:
                raise ValueError("switching times must use valid 24-hour HH:MM values")
        switch_ids = {"tie_33", "tie_34", "tie_35", "tie_36", "tie_37", "sectionalizing_5_6"}
        unknown = sorted({event.switch_id for event in self.events} - switch_ids)
        if unknown:
            raise ValueError(f"unknown switch ID(s): {', '.join(unknown)}")
        if self.events and not self.enabled:
            raise ValueError("switching events require switching.enabled: true")
        return self
class SimulationConfig(BaseModel):
    """Validated, serializable settings for one reproducible simulation run."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    environment: Literal["standalone", "ieee33"]
    duration_hours: float = Field(gt=0)
    timestep_minutes: int = Field(gt=0)
    random_seed: int = Field(ge=0)
    profile: Literal["synthetic"] = "synthetic"
    profile_start_hour: float = Field(default=12.0, ge=0, lt=24)
    load_base_kw: float | None = Field(default=None, gt=0)
    load_model: Literal["constant", "residential", "commercial", "industrial", "agricultural"] = "residential"
    household_count: int = Field(default=1, ge=1)
    pv: DERConfig | None = None
    wind: DERConfig | None = None
    battery: BatteryRunConfig | None = None
    loads: tuple[PriorityLoadSpec, ...] = ()
    ems: Literal["rule-based", "optimization"] = "rule-based"
    optimization_algorithm: Literal["pso", "ga", "gwo", "fa", "smo-fa"] | None = None
    grid_import_limit_kw: float = Field(default=10000.0, ge=0)
    grid_export_limit_kw: float = Field(default=10000.0, ge=0)
    min_voltage_pu: float = Field(default=0.95, gt=0)
    max_voltage_pu: float = Field(default=1.05, gt=0)
    max_line_loading_pct: float = Field(default=100.0, gt=0)
    switching: SwitchingRunConfig = Field(default_factory=SwitchingRunConfig)
    power_flow_algorithm: str = "nr"
    power_flow_max_iterations: int = Field(default=20, gt=0)
    power_flow_tolerance_mva: float = Field(default=1e-8, gt=0)
    output_directory: str = "results"

    @model_validator(mode="after")
    def validate_time_grid(self) -> SimulationConfig:
        steps = self.duration_hours * 60 / self.timestep_minutes
        if abs(steps - round(steps)) > 1e-9:
            raise ValueError("duration_hours must be an integer number of time steps")
        if self.min_voltage_pu >= self.max_voltage_pu:
            raise ValueError("voltage limits must satisfy 0 < min_voltage_pu < max_voltage_pu")
        if self.environment != "ieee33" and self.switching.enabled:
            raise ValueError("network switching is supported only for the ieee33 environment")
        if not self.power_flow_algorithm.strip():
            raise ValueError("power_flow_algorithm must not be empty")
        if not self.output_directory.strip():
            raise ValueError("output_directory must not be empty")
        if self.ems == "rule-based" and self.optimization_algorithm is not None:
            raise ValueError("optimization_algorithm requires ems: optimization")
        if self.ems == "optimization" and self.optimization_algorithm is None:
            raise ValueError("optimization EMS requires optimization_algorithm")
        if self.ems == "optimization" and self.battery is None:
            raise ValueError("optimization EMS requires a configured battery")
        if len({load.id for load in self.loads}) != len(self.loads):
            raise ValueError("load ids must be unique")
        if any(load.bus > 33 for load in self.loads):
            raise ValueError("configured load bus must be between 1 and 33")
        if self.load_base_kw is None:
            object.__setattr__(
                self,
                "load_base_kw",
                3715.0 if self.environment == "ieee33" else 10.0,
            )
        return self

    @property
    def time_steps(self) -> int:
        return round(self.duration_hours * 60 / self.timestep_minutes)


_DURATION_PATTERN = re.compile(r"^(\d+(?:\.\d+)?)(m|h)$", re.IGNORECASE)


def parse_duration(value: str) -> float:
    """Convert a positive duration such as ``30m`` or ``1h`` to hours."""

    match = _DURATION_PATTERN.fullmatch(value.strip())
    if match is None:
        raise ValueError("duration must use a positive value followed by 'm' or 'h' (for example 30m, 1h)")
    magnitude = float(match.group(1))
    hours = magnitude / 60 if match.group(2).lower() == "m" else magnitude
    if not isfinite(hours) or hours <= 0:
        raise ValueError("duration must be positive")
    return hours


def parse_timestep(value: str) -> int:
    """Convert a time step such as ``5m`` or ``1h`` to whole minutes."""

    match = _DURATION_PATTERN.fullmatch(value.strip())
    if match is None:
        raise ValueError("time step must use a positive value followed by 'm' or 'h' (for example 5m, 1h)")
    magnitude = float(match.group(1))
    minutes = magnitude if match.group(2).lower() == "m" else magnitude * 60
    if not isfinite(minutes) or minutes <= 0 or not minutes.is_integer():
        raise ValueError("time step must resolve to a positive whole number of minutes")
    return int(minutes)


def load_config(path: str | Path) -> SimulationConfig:
    """Load and validate a YAML simulation configuration."""

    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as stream:
        payload = yaml.safe_load(stream)
    if not isinstance(payload, dict):
        raise ValueError("configuration root must be a YAML mapping")
    return SimulationConfig.model_validate(payload)
