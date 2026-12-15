"""Serializable YAML configuration for separate dynamic-frequency runs."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from gridtwin.simulation.dynamics import (
    DynamicEvent,
    DynamicEventKind,
    DynamicResource,
    DynamicResourceKind,
    DynamicSimulationInput,
    FrequencyLoadSheddingStage,
)


class DynamicResourceConfig(BaseModel):
    """YAML form of an aggregated synchronous or inverter resource."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    resource_id: str = Field(min_length=1)
    kind: DynamicResourceKind
    initial_output_kw: float = Field(default=0.0, ge=0)
    droop_kw_per_hz: float = Field(default=0.0, ge=0)
    max_up_response_kw: float = Field(default=0.0, ge=0)
    max_down_response_kw: float = Field(default=0.0, ge=0)
    ramp_rate_kw_per_s: float = Field(default=1e9, gt=0)
    time_constant_s: float = Field(default=0.1, gt=0)
    delay_s: float = Field(default=0.0, ge=0)
    synchronous_inertia_kw_s_per_hz: float = Field(default=0.0, ge=0)
    virtual_inertia_kw_s_per_hz: float = Field(default=0.0, ge=0)
    grid_forming: bool = False

    def to_resource(self) -> DynamicResource:
        return DynamicResource(**self.model_dump())


class DynamicEventConfig(BaseModel):
    """One disturbance with an elapsed time and engineering-unit magnitude."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    time_seconds: float = Field(ge=0)
    kind: DynamicEventKind
    target_id: str = ""
    delta_power_kw: float = Field(default=0.0, ge=0)

    def to_event(self) -> DynamicEvent:
        return DynamicEvent(**self.model_dump())


class FrequencyLoadSheddingConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    trigger_frequency_hz: float = Field(gt=0)
    shed_power_kw: float = Field(gt=0)

    def to_stage(self) -> FrequencyLoadSheddingStage:
        return FrequencyLoadSheddingStage(**self.model_dump())


class DynamicSimulationConfig(BaseModel):
    """Independent frequency simulation; it is not a power-flow configuration."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    simulation_type: Literal["dynamic_frequency"] = "dynamic_frequency"
    duration_seconds: float = Field(gt=0)
    timestep_seconds: float = Field(gt=0)
    integration_substeps: int = Field(default=1, ge=1)
    nominal_frequency_hz: float = Field(default=50.0, gt=0)
    initial_load_kw: float = Field(ge=0)
    initial_generation_kw: float = Field(ge=0)
    initial_grid_connected: bool = False
    initial_grid_import_kw: float = Field(default=0.0, ge=0)
    damping_kw_per_hz: float = Field(default=0.0, ge=0)
    frequency_sensitive_load_kw_per_hz: float = Field(default=0.0, ge=0)
    grid_strength_kw_per_hz: float = Field(default=0.0, ge=0)
    grid_response_time_constant_s: float = Field(default=0.05, gt=0)
    secondary_gain_kw_per_hz_s: float = Field(default=0.0, ge=0)
    secondary_limit_kw: float = Field(default=0.0, ge=0)
    secondary_ramp_kw_per_s: float = Field(default=1e9, gt=0)
    secondary_delay_s: float = Field(default=1.0, ge=0)
    frequency_min_hz: float = Field(default=49.0, gt=0)
    frequency_max_hz: float = Field(default=51.0, gt=0)
    settling_band_hz: float = Field(default=0.02, gt=0)
    reconnection_max_frequency_difference_hz: float = Field(default=0.1, gt=0)
    resources: tuple[DynamicResourceConfig, ...]
    events: tuple[DynamicEventConfig, ...] = ()
    load_shedding_stages: tuple[FrequencyLoadSheddingConfig, ...] = ()
    random_seed: int = Field(default=0, ge=0)
    output_directory: str = "results/dynamic"

    @model_validator(mode="after")
    def validate_configuration(self) -> "DynamicSimulationConfig":
        if not self.output_directory.strip():
            raise ValueError("output_directory must not be empty")
        self.to_input()
        return self

    def to_input(self) -> DynamicSimulationInput:
        return DynamicSimulationInput(
            duration_seconds=self.duration_seconds,
            timestep_seconds=self.timestep_seconds,
            integration_substeps=self.integration_substeps,
            nominal_frequency_hz=self.nominal_frequency_hz,
            initial_load_kw=self.initial_load_kw,
            initial_generation_kw=self.initial_generation_kw,
            initial_grid_connected=self.initial_grid_connected,
            initial_grid_import_kw=self.initial_grid_import_kw,
            damping_kw_per_hz=self.damping_kw_per_hz,
            frequency_sensitive_load_kw_per_hz=self.frequency_sensitive_load_kw_per_hz,
            grid_strength_kw_per_hz=self.grid_strength_kw_per_hz,
            grid_response_time_constant_s=self.grid_response_time_constant_s,
            secondary_gain_kw_per_hz_s=self.secondary_gain_kw_per_hz_s,
            secondary_limit_kw=self.secondary_limit_kw,
            secondary_ramp_kw_per_s=self.secondary_ramp_kw_per_s,
            secondary_delay_s=self.secondary_delay_s,
            frequency_min_hz=self.frequency_min_hz,
            frequency_max_hz=self.frequency_max_hz,
            settling_band_hz=self.settling_band_hz,
            reconnection_max_frequency_difference_hz=self.reconnection_max_frequency_difference_hz,
            resources=tuple(item.to_resource() for item in self.resources),
            events=tuple(item.to_event() for item in self.events),
            load_shedding_stages=tuple(item.to_stage() for item in self.load_shedding_stages),
            random_seed=self.random_seed,
        )


def load_dynamic_config(path: str | Path) -> DynamicSimulationConfig:
    """Load and validate a dynamic-frequency YAML scenario."""
    with Path(path).open("r", encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError("dynamic YAML configuration must be a mapping")
    return DynamicSimulationConfig.model_validate(value)
