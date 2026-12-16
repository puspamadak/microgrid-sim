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

    pv_profiles: list[tuple[float, ...]] = []
    for pv_config in config.pv_devices:
        pv_spec = SolarPVSpec(
            capacity_kw=pv_config.capacity_kw,
            latitude_deg=pv_config.latitude_deg,
            day_of_year=pv_config.day_of_year,
            panel_efficiency=pv_config.panel_efficiency,
        )
        pv_model = pv_config.profile_model or "clear_sky"
        if pv_config.generation_profile_kw:
            profile = (
                pv_config.generation_profile_kw
                if len(pv_config.generation_profile_kw) == steps
                else (pv_config.generation_profile_kw[0],) * steps
            )
        elif pv_model == "constant":
            profile = tuple(pv_spec.capacity_kw for _ in hours)
        else:
            profile = solar_generation_profile(pv_spec, hours)
        availability = (
            pv_config.availability_profile
            if len(pv_config.availability_profile) == steps
            else (pv_config.availability_profile[0],) * steps
            if pv_config.availability_profile
            else (True,) * steps
        )
        pv_profiles.append(
            tuple(power if available else 0.0 for power, available in zip(profile, availability))
        )
    pv = tuple(sum(values) for values in zip(*pv_profiles)) if pv_profiles else (0.0,) * steps

    wind_profiles: list[tuple[float, ...]] = []
    for wind_config in config.wind_devices:
        wind_spec = WindSourceSpec(
            capacity_kw=wind_config.capacity_kw,
            mean_wind_speed_mps=wind_config.wind_speed_mean_mps,
            cut_in_speed_mps=wind_config.cut_in_speed_mps,
            rated_speed_mps=wind_config.rated_speed_mps,
            cut_out_speed_mps=wind_config.cut_out_speed_mps,
            efficiency=wind_config.wind_efficiency,
        )
        wind_model = wind_config.profile_model or "rated_power_curve"
        if wind_model not in ("rated_power_curve", "weibull", "constant"):
            wind_model = "rated_power_curve"
        if wind_config.generation_profile_kw:
            profile = (
                wind_config.generation_profile_kw
                if len(wind_config.generation_profile_kw) == steps
                else (wind_config.generation_profile_kw[0],) * steps
            )
        else:
            profile = wind_generation_profile(wind_spec, hours, model=wind_model)
        availability = (
            wind_config.availability_profile
            if len(wind_config.availability_profile) == steps
            else (wind_config.availability_profile[0],) * steps
            if wind_config.availability_profile
            else (True,) * steps
        )
        wind_profiles.append(
            tuple(power if available else 0.0 for power, available in zip(profile, availability))
        )
    wind = (
        tuple(sum(values) for values in zip(*wind_profiles))
        if wind_profiles
        else (0.0,) * steps
    )
    generator_available = (0.0,) * steps
    if config.conventional_generator is not None:
        generator = config.conventional_generator
        availability = (
            generator.availability_profile
            if len(generator.availability_profile) == steps
            else (generator.availability_profile[0],) * steps
            if generator.availability_profile
            else (True,) * steps
        )
        generator_available = tuple(
            generator.capacity_kw if available else 0.0
            for available in availability
        )
    return {
        "load_kw": tuple(load),
        "load_profiles_kw": load_profiles,
        "load_availability_profiles": availability_profiles,
        "pv_kw": tuple(pv),
        "pv_profiles_kw": tuple(pv_profiles),
        "wind_kw": tuple(wind),
        "wind_profiles_kw": tuple(wind_profiles),
        "conventional_generator_available_kw": generator_available,
    }
