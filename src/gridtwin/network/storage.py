"""Network-connected battery storage inputs."""

from dataclasses import dataclass
from math import isfinite

from gridtwin.network.validation import _validate_bus, _validate_profile


@dataclass(frozen=True)
class BatteryConfig:
    bus: int
    injection_kw: tuple[float, ...]
    capacity_kwh: float
    initial_soc: float = 0.5

    def __post_init__(self) -> None:
        _validate_bus(self.bus)
        _validate_profile(self.injection_kw, "battery injection_kw")
        if not isfinite(self.capacity_kwh) or self.capacity_kwh <= 0:
            raise ValueError("battery capacity_kwh must be finite and positive")
        if not 0 <= self.initial_soc <= 1:
            raise ValueError("battery initial_soc must be between 0 and 1")
