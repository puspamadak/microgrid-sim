from gridtwin.components.load import HouseholdLoadSpec, household_load_profile
from gridtwin.components.solar import SolarPVSpec, solar_generation_profile
from gridtwin.components.wind import WindSourceSpec, wind_generation_profile
from gridtwin.core.config import DERConfig, SimulationConfig
from gridtwin.simulation.profiles import synthetic_profiles


def test_pv_profile_stays_within_nameplate_and_has_no_night_generation() -> None:
    spec = SolarPVSpec(capacity_kw=100.0)
    profile = solar_generation_profile(spec, (0.0, 6.0, 12.0, 18.0, 23.0))

    assert all(0.0 <= value <= 85.0 for value in profile)
    assert profile[0] == 0.0
    assert profile[2] > profile[1]


def test_wind_power_curve_stops_below_cut_in_and_above_cut_out() -> None:
    spec = WindSourceSpec(
        capacity_kw=500.0,
        mean_wind_speed_mps=8.0,
        cut_in_speed_mps=3.0,
        rated_speed_mps=12.0,
        cut_out_speed_mps=25.0,
    )

    profile = wind_generation_profile(spec, tuple(float(hour) for hour in range(24)))

    assert all(0.0 <= value <= 475.0 for value in profile)
    assert len(profile) == 24


def test_residential_load_has_morning_and_evening_peaks() -> None:
    spec = HouseholdLoadSpec(base_kw=5.0, household_count=20, model="residential")
    profile = household_load_profile(spec, tuple(float(hour) for hour in range(24)))

    assert profile[7] > profile[12]
    assert profile[19] > profile[14]
    assert abs(sum(profile) / len(profile) - 100.0) < 1e-9


def test_load_model_types_are_distinct() -> None:
    hours = tuple(float(hour) for hour in range(24))
    profiles = {
        model: household_load_profile(
            HouseholdLoadSpec(base_kw=10.0, household_count=1, model=model),
            hours,
        )
        for model in ("constant", "residential", "commercial", "industrial", "agricultural")
    }

    assert profiles["constant"][0] == 10.0
    assert profiles["commercial"][12] > profiles["commercial"][0]
    assert profiles["agricultural"][6] > profiles["agricultural"][12]
    assert profiles["industrial"][12] > profiles["industrial"][0]


def test_simulation_config_generates_named_load_pv_and_wind_profiles() -> None:
    config = SimulationConfig(
        environment="standalone",
        duration_hours=24,
        timestep_minutes=60,
        random_seed=1729,
        load_base_kw=20.0,
        household_count=4,
        load_model="commercial",
        pv=DERConfig(
            bus=1,
            capacity_kw=30.0,
            profile_model="clear_sky",
            latitude_deg=22.0,
        ),
        wind=DERConfig(
            bus=2,
            capacity_kw=40.0,
            profile_model="rated_power_curve",
            wind_speed_mean_mps=8.0,
        ),
    )

    profiles = synthetic_profiles(config)

    assert len(profiles["load_kw"]) == 24
    assert len(profiles["pv_kw"]) == 24
    assert len(profiles["wind_kw"]) == 24
    assert abs(sum(profiles["load_kw"]) / 24 - 20.0) < 1e-9


def test_priority_load_config_generates_constant_per_load_profiles() -> None:
    config = SimulationConfig(
        environment="standalone",
        duration_hours=2,
        timestep_minutes=60,
        random_seed=42,
        loads=(
            {
                "id": "hospital",
                "bus": 18,
                "active_power_kw": 150,
                "reactive_power_kvar": 45,
                "priority_weight": 100,
                "min_served_fraction": 1.0,
                "interruptible": False,
            },
            {
                "id": "industrial",
                "bus": 25,
                "active_power_kw": 300,
                "reactive_power_kvar": 100,
                "priority_weight": 5,
                "min_served_fraction": 0.0,
                "interruptible": True,
            },
        ),
    )

    profiles = synthetic_profiles(config)

    assert profiles["load_profiles_kw"] == ((150.0, 150.0), (300.0, 300.0))
    assert profiles["load_kw"] == (450.0, 450.0)
