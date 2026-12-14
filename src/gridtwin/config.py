"""Validated, serializable configuration for GridTwin experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class SimulationConfig(BaseModel):
    """Shared run settings; durations use hours and time steps use minutes."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    environment: Literal["standalone", "ieee33"]
    duration_hours: float = Field(gt=0)
    timestep_minutes: int = Field(gt=0)
    random_seed: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_time_grid(self) -> SimulationConfig:
        steps = self.duration_hours * 60 / self.timestep_minutes
        if abs(steps - round(steps)) > 1e-9:
            raise ValueError("duration_hours must be an integer number of time steps")
        return self


def load_config(path: str | Path) -> SimulationConfig:
    """Load and validate a YAML simulation configuration."""

    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as stream:
        payload = yaml.safe_load(stream)
    if not isinstance(payload, dict):
        raise ValueError("configuration root must be a YAML mapping")
    return SimulationConfig.model_validate(payload)
