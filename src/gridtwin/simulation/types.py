"""Input and output records shared by time-series simulators."""

from dataclasses import dataclass


@dataclass(frozen=True)
class MicrogridInput:
    """Aligned load and renewable profiles; powers are nonnegative kW."""

    load_kw: tuple[float, ...]
    renewable_generation_kw: tuple[float, ...]
    timestep_hours: float

    def __post_init__(self) -> None:
        if not self.load_kw or len(self.load_kw) != len(self.renewable_generation_kw):
            raise ValueError("load and renewable profiles must have equal, nonzero length")
        if self.timestep_hours <= 0:
            raise ValueError("timestep_hours must be positive")
        if any(value < 0 for value in self.load_kw + self.renewable_generation_kw):
            raise ValueError("load and renewable generation must be nonnegative")


@dataclass(frozen=True)
class SimulationResult:
    """Simulator output; time-series power fields use kW."""

    grid_import_kw: tuple[float, ...]
    grid_export_kw: tuple[float, ...]
    unserved_load_kw: tuple[float, ...]
