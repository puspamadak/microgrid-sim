"""Energy and operating-cost metrics for simulation runs."""

from dataclasses import dataclass


@dataclass(frozen=True)
class PerformanceMetrics:
    energy_cost: float | None = None
    renewable_fraction: float | None = None
    unserved_energy_kwh: float | None = None
    runtime_seconds: float | None = None
