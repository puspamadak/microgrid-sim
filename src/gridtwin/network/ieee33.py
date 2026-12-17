"""Configuration and YAML loading for pandapower case33bw."""

from __future__ import annotations

import re
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import yaml

from gridtwin.components.inverter import InverterSpec
from gridtwin.components.statcom import VoltVarCurve
from gridtwin.network.base import (
    BusResult,
    ConstraintViolation,
    DistributionNetworkSimulator,
    LineResult,
    NetworkInput,
    NetworkLoadProfile,
    NetworkResult,
    PowerFlowConvergenceError,
    PowerFlowSnapshot,
)
from gridtwin.network.distributed_generation import (
    ConventionalGeneratorConfig,
    PVConfig,
    STATCOMConfig,
    WindConfig,
)
from gridtwin.network.power_flow import PandapowerIEEE33Simulator
from gridtwin.network.storage import BatteryConfig
from gridtwin.network.validation import _validate_profile, _validate_profile_lengths
from gridtwin.network.topology import SwitchAction, SwitchingController, ieee33_topology
from gridtwin.core.operating import FaultEvent


@dataclass(frozen=True)
class SwitchingEvent:
    time: str
    switch_id: str
    action: str

    def __post_init__(self) -> None:
        if re.fullmatch(r"\d{2}:\d{2}", self.time) is None:
            raise ValueError("switch event time must use HH:MM")
        parts = self.time.split(":")
        hour, minute = map(int, parts)
        if hour > 23 or minute > 59:
            raise ValueError("switch event time must be a valid 24-hour time")
        if self.action not in ("open", "close"):
            raise ValueError("switch action must be open or close")
        if not self.switch_id:
            raise ValueError("switch_id must not be empty")

    @property
    def minute_of_day(self) -> int:
        hour, minute = map(int, self.time.split(":"))
        return hour * 60 + minute


@dataclass(frozen=True)
class SwitchingConfig:
    enabled: bool = False
    initial_topology: str = "base_radial"
    permitted_topology: str = "radial"
    require_connected: bool = True
    switching_policy: str = "reject_invalid"
    operation_cost: float = 0.0
    start_time: str = "00:00"
    events: tuple[SwitchingEvent, ...] = ()

    def __post_init__(self) -> None:
        if self.initial_topology != "base_radial":
            raise ValueError("initial_topology must be base_radial for IEEE-33")
        if self.permitted_topology not in ("radial", "meshed", "any"):
            raise ValueError("permitted_topology must be radial, meshed, or any")
        if self.switching_policy not in ("reject_invalid", "allow_invalid"):
            raise ValueError("switching_policy must be reject_invalid or allow_invalid")
        if not isfinite(self.operation_cost) or self.operation_cost < 0:
            raise ValueError("operation_cost must be finite and nonnegative")
        if self.events and not self.enabled:
            raise ValueError("switching events require switching.enabled: true")
        if re.fullmatch(r"\d{2}:\d{2}", self.start_time) is None:
            raise ValueError("start_time must use HH:MM")
        hour, minute = map(int, self.start_time.split(":"))
        if hour > 23 or minute > 59:
            raise ValueError("start_time must be a valid 24-hour time")


@dataclass(frozen=True)
class IEEE33Config:
    """Power-flow settings and profiles; line identifiers are 1-based."""

    min_voltage_pu: float = 0.95
    max_voltage_pu: float = 1.05
    max_line_loading_pct: float = 100.0
    line_ratings_ka: tuple[tuple[int, float], ...] = ()
    load_scale: tuple[float, ...] = (1.0,)
    pv: tuple[PVConfig, ...] = ()
    wind: tuple[WindConfig, ...] = ()
    batteries: tuple[BatteryConfig, ...] = ()
    generators: tuple[ConventionalGeneratorConfig, ...] = ()
    statcoms: tuple[STATCOMConfig, ...] = ()
    timestep_hours: float = 1.0
    algorithm: str = "nr"
    max_iterations: int = 20
    tolerance_mva: float = 1e-8
    switching: SwitchingConfig = SwitchingConfig()
    grid_available: tuple[bool, ...] = (True,)
    fault_events: tuple[FaultEvent, ...] = ()

    def __post_init__(self) -> None:
        if not 0 < self.min_voltage_pu < self.max_voltage_pu:
            raise ValueError("voltage limits must satisfy 0 < min < max")
        if not isfinite(self.max_line_loading_pct) or self.max_line_loading_pct <= 0:
            raise ValueError("max_line_loading_pct must be finite and positive")
        rating_lines = [line for line, _ in self.line_ratings_ka]
        if len(rating_lines) != len(set(rating_lines)):
            raise ValueError("line rating overrides must use unique line indices")
        if any(
            isinstance(line, bool) or not isinstance(line, int) or not 1 <= line <= 37
            for line in rating_lines
        ):
            raise ValueError("line rating identifiers must be between 1 and 37")
        if any(
            isinstance(rating, bool) or not isfinite(rating) or rating <= 0
            for _, rating in self.line_ratings_ka
        ):
            raise ValueError("line ratings must be finite and positive kA")
        _validate_profile(self.load_scale, "load_scale", nonnegative=True)
        if not self.grid_available:
            raise ValueError("grid_available profile must not be empty")
        if any(not isinstance(value, bool) for value in self.grid_available):
            raise ValueError("grid_available profile values must be booleans")
        if not isfinite(self.timestep_hours) or self.timestep_hours <= 0:
            raise ValueError("timestep_hours must be finite and positive")
        if self.max_iterations <= 0 or not isfinite(self.tolerance_mva) or self.tolerance_mva <= 0:
            raise ValueError("solver iteration and tolerance settings must be positive")
        profiles = (self.load_scale, self.grid_available) + tuple(
            profile
            for asset in self.pv + self.wind
            for profile in (asset.generation_kw, asset.reactive_power_kvar)
        ) + tuple(
            profile
            for asset in self.batteries
            for profile in (
                asset.injection_kw,
                asset.reactive_power_kvar,
                *((asset.state_of_charge_profile,) if asset.state_of_charge_profile else ()),
            )
        ) + tuple(
            profile
            for asset in self.generators
            for profile in (asset.generation_kw, asset.reactive_power_kvar)
        ) + tuple(
            asset.q_injection_kvar for asset in self.statcoms
        )
        _validate_profile_lengths(profiles)
        if any(event.step >= self.time_steps for event in self.fault_events):
            raise ValueError("network fault event step must be within the profile horizon")
        switch_ids = {"tie_33", "tie_34", "tie_35", "tie_36", "tie_37", "sectionalizing_5_6"}
        for event in self.switching.events:
            if event.switch_id not in switch_ids:
                raise ValueError(f"unknown switch ID: {event.switch_id}")
            start_minute = int(self.switching.start_time[:2]) * 60 + int(self.switching.start_time[3:])
            event_step = ((event.minute_of_day - start_minute) % 1440) / (self.timestep_hours * 60)
            if abs(event_step - round(event_step)) > 1e-9:
                raise ValueError("switch event time must align with timestep_hours")

    @property
    def time_steps(self) -> int:
        return max(
            len(profile)
            for profile in (
                self.load_scale,
                *(asset.generation_kw for asset in self.pv),
                *(asset.reactive_power_kvar for asset in self.pv),
                *(asset.generation_kw for asset in self.wind),
                *(asset.reactive_power_kvar for asset in self.wind),
                *(asset.injection_kw for asset in self.batteries),
                *(asset.reactive_power_kvar for asset in self.batteries),
                *(asset.state_of_charge_profile for asset in self.batteries if asset.state_of_charge_profile),
                *(asset.generation_kw for asset in self.generators),
                *(asset.reactive_power_kvar for asset in self.generators),
                *(asset.q_injection_kvar for asset in self.statcoms),
                self.grid_available,
            )
        )


def load_ieee33_config(path: str | Path) -> IEEE33Config:
    """Load a network configuration from an external YAML mapping."""

    with Path(path).open("r", encoding="utf-8") as stream:
        payload = yaml.safe_load(stream)
    if not isinstance(payload, dict):
        raise ValueError("IEEE-33 configuration root must be a YAML mapping")
    values = dict(payload)
    switching = dict(values.get("switching", {}))
    switching["events"] = tuple(SwitchingEvent(**event) for event in switching.get("events", ()))
    values["switching"] = SwitchingConfig(**switching)
    values["grid_available"] = tuple(values.get("grid_available", (True,)))
    values["fault_events"] = tuple(
        FaultEvent(**event) for event in values.get("fault_events", ())
    )
    values["load_scale"] = tuple(values.get("load_scale", (1.0,)))
    values["line_ratings_ka"] = tuple(
        (line, rating) for line, rating in values.get("line_ratings_ka", ())
    )
    for key, record_type, profile_key in (
        ("pv", PVConfig, "generation_kw"),
        ("wind", WindConfig, "generation_kw"),
        ("batteries", BatteryConfig, "injection_kw"),
        ("generators", ConventionalGeneratorConfig, "generation_kw"),
        ("statcoms", STATCOMConfig, "q_injection_kvar"),
    ):
        records = []
        for record in values.get(key, ()):
            item = dict(record)
            if profile_key in item:
                item[profile_key] = tuple(item[profile_key])
            if "reactive_power_kvar" in item:
                item["reactive_power_kvar"] = tuple(item["reactive_power_kvar"])
            if "inverter" in item and isinstance(item["inverter"], dict):
                item["inverter"] = InverterSpec(**item["inverter"])
            if "volt_var_curve" in item and isinstance(item["volt_var_curve"], dict):
                item["volt_var_curve"] = VoltVarCurve(**item["volt_var_curve"])
            records.append(record_type(**item))
        values[key] = tuple(records)
    return IEEE33Config(**values)
