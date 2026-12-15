"""Configuration and YAML loading for pandapower case33bw."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import yaml

from gridtwin.network.base import (
    BusResult,
    ConstraintViolation,
    DistributionNetworkSimulator,
    LineResult,
    NetworkInput,
    NetworkResult,
    PowerFlowConvergenceError,
    PowerFlowSnapshot,
)
from gridtwin.network.distributed_generation import PVConfig, STATCOMConfig, WindConfig
from gridtwin.network.power_flow import PandapowerIEEE33Simulator
from gridtwin.network.storage import BatteryConfig
from gridtwin.network.validation import _validate_profile, _validate_profile_lengths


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
    statcoms: tuple[STATCOMConfig, ...] = ()
    timestep_hours: float = 1.0
    algorithm: str = "nr"
    max_iterations: int = 20
    tolerance_mva: float = 1e-8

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
        if any(not isfinite(rating) or rating <= 0 for _, rating in self.line_ratings_ka):
            raise ValueError("line ratings must be finite and positive kA")
        _validate_profile(self.load_scale, "load_scale", nonnegative=True)
        if not isfinite(self.timestep_hours) or self.timestep_hours <= 0:
            raise ValueError("timestep_hours must be finite and positive")
        if self.max_iterations <= 0 or not isfinite(self.tolerance_mva) or self.tolerance_mva <= 0:
            raise ValueError("solver iteration and tolerance settings must be positive")
        profiles = (self.load_scale,) + tuple(
            profile
            for asset in self.pv + self.wind
            for profile in (asset.generation_kw,)
        ) + tuple(asset.injection_kw for asset in self.batteries) + tuple(
            asset.q_injection_kvar for asset in self.statcoms
        )
        _validate_profile_lengths(profiles)

    @property
    def time_steps(self) -> int:
        return max(
            len(profile)
            for profile in (
                self.load_scale,
                *(asset.generation_kw for asset in self.pv),
                *(asset.generation_kw for asset in self.wind),
                *(asset.injection_kw for asset in self.batteries),
                *(asset.q_injection_kvar for asset in self.statcoms),
            )
        )


def load_ieee33_config(path: str | Path) -> IEEE33Config:
    """Load a network configuration from an external YAML mapping."""

    with Path(path).open("r", encoding="utf-8") as stream:
        payload = yaml.safe_load(stream)
    if not isinstance(payload, dict):
        raise ValueError("IEEE-33 configuration root must be a YAML mapping")
    values = dict(payload)
    values["load_scale"] = tuple(values.get("load_scale", (1.0,)))
    values["line_ratings_ka"] = tuple(
        (line, rating) for line, rating in values.get("line_ratings_ka", ())
    )
    for key, record_type, profile_key in (
        ("pv", PVConfig, "generation_kw"),
        ("wind", WindConfig, "generation_kw"),
        ("batteries", BatteryConfig, "injection_kw"),
        ("statcoms", STATCOMConfig, "q_injection_kvar"),
    ):
        records = []
        for record in values.get(key, ()):
            item = dict(record)
            item[profile_key] = tuple(item[profile_key])
            records.append(record_type(**item))
        values[key] = tuple(records)
    return IEEE33Config(**values)
