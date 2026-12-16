"""Deterministic synthetic profile generation for CLI simulation runs."""

from gridtwin.core.config import SimulationConfig
from gridtwin.components.load import HouseholdLoadSpec, household_load_profile
from gridtwin.components.solar import SolarPVSpec, solar_generation_profile
from gridtwin.components.wind import WindSourceSpec, wind_generation_profile


def synthetic_profiles(config: SimulationConfig) -> dict[str, tuple[float, ...]]:
    """Generate aligned load, PV, and wind power profiles in kW."""

    steps = config.time_steps
    timestep_hours = config.timestep_minutes / 60
    load_base_kw = config.load_base_kw or (3715.0 if config.environment == "ieee33" else 10.0)
    hours = tuple(
        (config.profile_start_hour + (step + 0.5) * timestep_hours) % 24
        for step in range(steps)
    )
    load_spec = HouseholdLoadSpec(
        base_kw=load_base_kw / config.household_count,
        household_count=config.household_count,
        model=config.load_model,
    )
    load = household_load_profile(load_spec, hours)
    if config.loads:
        availability_profiles = tuple(
            (
                load_spec.availability_profile
                if len(load_spec.availability_profile) == steps
                else (load_spec.availability_profile[0],) * steps
                if load_spec.availability_profile
                else (True,) * steps
            )
            for load_spec in config.loads
        )
        load_profiles = tuple(
            (
                tuple(load_spec.active_power_profile_kw)
                if len(load_spec.active_power_profile_kw) == steps
                else (load_spec.active_power_profile_kw[0],) * steps
                if load_spec.active_power_profile_kw
                else (load_spec.active_power_kw,) * steps
            )
            for load_spec in config.loads
        )
        load_profiles = tuple(
            tuple(power if available else 0.0 for power, available in zip(profile, availability))
            for profile, availability in zip(load_profiles, availability_profiles)
        )
        load = tuple(sum(values) for values in zip(*load_profiles))
    else:
        load_profiles = ()
        availability_profiles = ()

    if config.pv:
        pv_spec = SolarPVSpec(
            capacity_kw=config.pv.capacity_kw,
            latitude_deg=config.pv.latitude_deg,
            day_of_year=config.pv.day_of_year,
            panel_efficiency=config.pv.panel_efficiency,
        )
        pv_model = config.pv.profile_model or "clear_sky"
        if config.pv.generation_profile_kw:
            pv = (
                config.pv.generation_profile_kw
                if len(config.pv.generation_profile_kw) == steps
                else (config.pv.generation_profile_kw[0],) * steps
            )
        elif pv_model == "constant":
            pv = tuple(pv_spec.capacity_kw for _ in hours)
        else:
            pv = solar_generation_profile(pv_spec, hours)
    else:
        pv = (0.0,) * steps

    if config.wind:
        wind_spec = WindSourceSpec(
            capacity_kw=config.wind.capacity_kw,
            mean_wind_speed_mps=config.wind.wind_speed_mean_mps,
            cut_in_speed_mps=config.wind.cut_in_speed_mps,
            rated_speed_mps=config.wind.rated_speed_mps,
            cut_out_speed_mps=config.wind.cut_out_speed_mps,
            efficiency=config.wind.wind_efficiency,
        )
        wind_model = config.wind.profile_model or "rated_power_curve"
        if wind_model not in ("rated_power_curve", "weibull", "constant"):
            wind_model = "rated_power_curve"
        wind = (
            config.wind.generation_profile_kw
            if len(config.wind.generation_profile_kw) == steps
            else (config.wind.generation_profile_kw[0],) * steps
            if config.wind.generation_profile_kw
            else wind_generation_profile(wind_spec, hours, model=wind_model)
        )
    else:
        wind = (0.0,) * steps
    return {
        "load_kw": tuple(load),
        "load_profiles_kw": load_profiles,
        "load_availability_profiles": availability_profiles,
        "pv_kw": tuple(pv),
        "wind_kw": tuple(wind),
    }
