"""Deterministic synthetic profile generation for CLI simulation runs."""

from math import pi, sin

from gridtwin.core.config import SimulationConfig


def synthetic_profiles(config: SimulationConfig) -> dict[str, tuple[float, ...]]:
    """Generate aligned load, PV, and wind power profiles in kW."""

    steps = config.time_steps
    timestep_hours = config.timestep_minutes / 60
    load_base_kw = config.load_base_kw or (3715.0 if config.environment == "ieee33" else 10.0)
    load = []
    pv = []
    wind = []
    for step in range(steps):
        hour = (config.profile_start_hour + (step + 0.5) * timestep_hours) % 24
        daily_phase = 2 * pi * hour / 24
        load.append(load_base_kw * (0.85 + 0.15 * sin(daily_phase - pi / 2)))
        daylight = max(0.0, sin(pi * (hour - 6) / 12))
        pv.append((config.pv.capacity_kw if config.pv else 0.0) * daylight)
        wind_factor = 0.5 + 0.25 * sin(daily_phase + pi / 3)
        wind.append((config.wind.capacity_kw if config.wind else 0.0) * wind_factor)
    return {"load_kw": tuple(load), "pv_kw": tuple(pv), "wind_kw": tuple(wind)}
