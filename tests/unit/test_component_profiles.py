import pytest

from gridtwin.components.load import HouseholdLoadSpec, household_load_profile
from gridtwin.components.solar import SolarPVSpec, solar_generation_profile
from gridtwin.components.wind import WindSourceSpec, wind_generation_profile
from gridtwin.core.config import DERConfig, SimulationConfig, load_config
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


def test_custom_per_interval_load_pv_and_wind_profiles_are_used() -> None:
    config = SimulationConfig(
        environment="standalone",
        duration_hours=3,
        timestep_minutes=60,
        random_seed=2,
        loads=(
            {
                "id": "flexible",
                "bus": 2,
                "active_power_kw": 20,
                "active_power_profile_kw": [10, 20, 15],
            },
        ),
        pv=DERConfig(bus=18, capacity_kw=50, generation_profile_kw=(0, 25, 50)),
        wind=DERConfig(bus=25, capacity_kw=30, generation_profile_kw=(5, 10, 20)),
    )

    profiles = synthetic_profiles(config)

    assert profiles["load_profiles_kw"] == ((10.0, 20.0, 15.0),)
    assert profiles["load_kw"] == (10.0, 20.0, 15.0)
    assert profiles["pv_kw"] == (0.0, 25.0, 50.0)
    assert profiles["wind_kw"] == (5.0, 10.0, 20.0)


def test_multiple_renewable_devices_apply_per_device_availability() -> None:
    config = SimulationConfig(
        environment="ieee33", duration_hours=3, timestep_minutes=60, random_seed=9,
        pvs=(
            DERConfig(
                id="roof", bus=18, capacity_kw=100,
                generation_profile_kw=(10, 20, 30),
                availability_profile=(True, False, True),
            ),
            DERConfig(
                id="field", bus=22, capacity_kw=200,
                generation_profile_kw=(40, 50, 60),
            ),
        ),
        winds=(
            DERConfig(
                id="north", bus=25, capacity_kw=75,
                generation_profile_kw=(5, 10, 15),
                availability_profile=(False, True, True),
            ),
            DERConfig(
                id="south", bus=32, capacity_kw=50,
                generation_profile_kw=(25, 25, 25),
            ),
        ),
    )

    profiles = synthetic_profiles(config)

    assert config.pv_device_ids == ("roof", "field")
    assert config.wind_device_ids == ("north", "south")
    assert profiles["pv_profiles_kw"] == (
        (10.0, 0.0, 30.0),
        (40.0, 50.0, 60.0),
    )
    assert profiles["pv_kw"] == (50.0, 50.0, 90.0)
    assert profiles["wind_profiles_kw"] == (
        (0.0, 10.0, 15.0),
        (25.0, 25.0, 25.0),
    )
    assert profiles["wind_kw"] == (25.0, 35.0, 40.0)


def test_singular_aliases_combine_with_plural_device_lists() -> None:
    config = SimulationConfig(
        environment="ieee33", duration_hours=2, timestep_minutes=60, random_seed=4,
        pv=DERConfig(bus=18, capacity_kw=50, generation_profile_kw=(10, 20)),
        pvs=(DERConfig(bus=22, capacity_kw=50, generation_profile_kw=(30, 40)),),
        battery={
            "bus": 30, "capacity_kwh": 100, "max_charge_power_kw": 20,
            "max_discharge_power_kw": 20, "charge_efficiency": 0.9,
            "discharge_efficiency": 0.9, "min_soc": 0.1, "max_soc": 0.9,
            "initial_soc": 0.5,
        },
        batteries=(
            {
                "id": "second", "bus": 24, "capacity_kwh": 50,
                "max_charge_power_kw": 10, "max_discharge_power_kw": 10,
                "charge_efficiency": 0.9, "discharge_efficiency": 0.9,
                "min_soc": 0.1, "max_soc": 0.9, "initial_soc": 0.5,
            },
        ),
    )

    assert config.pv_device_ids == ("pv_1", "pv_2")
    assert config.battery_device_ids == ("battery_1", "second")
    assert synthetic_profiles(config)["pv_kw"] == (40.0, 60.0)


def test_yaml_supports_multiple_der_and_battery_devices_on_distinct_buses(tmp_path) -> None:
    config_path = tmp_path / "multiple-devices.yaml"
    config_path.write_text(
        """
environment: ieee33
duration_hours: 1
timestep_minutes: 60
random_seed: 3
pvs:
  - id: roof
    bus: 18
    capacity_kw: 100
    generation_profile_kw: [60]
  - id: field
    bus: 22
    capacity_kw: 80
    generation_profile_kw: [40]
winds:
  - id: north
    bus: 25
    capacity_kw: 50
    generation_profile_kw: [20]
  - id: south
    bus: 32
    capacity_kw: 50
    generation_profile_kw: [30]
batteries:
  - id: storage-west
    bus: 24
    capacity_kwh: 100
    max_charge_power_kw: 25
    max_discharge_power_kw: 25
    charge_efficiency: 0.95
    discharge_efficiency: 0.95
    min_soc: 0.1
    max_soc: 0.9
    initial_soc: 0.5
  - id: storage-east
    bus: 30
    capacity_kwh: 100
    max_charge_power_kw: 25
    max_discharge_power_kw: 25
    charge_efficiency: 0.95
    discharge_efficiency: 0.95
    min_soc: 0.1
    max_soc: 0.9
    initial_soc: 0.5
""",
        encoding="utf-8",
    )

    config = load_config(config_path)
    profiles = synthetic_profiles(config)

    assert tuple(device.bus for device in config.pv_devices) == (18, 22)
    assert tuple(device.bus for device in config.wind_devices) == (25, 32)
    assert tuple(device.bus for device in config.battery_devices) == (24, 30)
    assert profiles["pv_kw"] == (100.0,)
    assert profiles["wind_kw"] == (50.0,)


def test_multiple_grid_sources_aggregate_limits_and_prices() -> None:
    config = SimulationConfig(
        environment="ieee33", duration_hours=1, timestep_minutes=60, random_seed=3,
        grid={
            "sources": (
                {
                    "id": "main", "bus": 1, "import_price_per_kwh": 0.2,
                    "export_price_per_kwh": 0.05, "max_import_kw": 6000,
                    "max_export_kw": 4000,
                },
                {
                    "id": "backup", "bus": 1, "import_price_per_kwh": 0.4,
                    "export_price_per_kwh": 0.01, "max_import_kw": 2000,
                    "max_export_kw": 1000,
                },
            ),
        },
    )

    assert config.effective_grid_import_limit_kw == pytest.approx(8000)
    assert config.effective_grid_export_limit_kw == pytest.approx(5000)
    assert config.effective_grid_import_price_per_kwh == pytest.approx(
        (0.2 * 6000 + 0.4 * 2000) / 8000
    )
    assert config.effective_grid_export_price_per_kwh == pytest.approx(
        (0.05 * 4000 + 0.01 * 1000) / 5000
    )
    assert config.effective_grid_available_at_start is True


def test_unavailable_grid_sources_mark_grid_unavailable() -> None:
    config = SimulationConfig(
        environment="ieee33", duration_hours=1, timestep_minutes=60, random_seed=3,
        grid={
            "sources": (
                {"id": "a", "bus": 1, "available_at_start": False},
                {"id": "b", "bus": 1, "available_at_start": False},
            ),
        },
    )

    assert config.effective_grid_available_at_start is False


def test_duplicate_device_ids_and_bad_availability_are_rejected() -> None:
    with pytest.raises(ValueError, match="duplicate|unique"):
        SimulationConfig(
            environment="ieee33", duration_hours=1, timestep_minutes=60,
            random_seed=1,
            pvs=(
                DERConfig(id="same", bus=18, capacity_kw=10),
                DERConfig(id="same", bus=22, capacity_kw=10),
            ),
        )
    with pytest.raises(ValueError, match="availability_profile"):
        DERConfig(bus=1, capacity_kw=10, availability_profile=(True, 1))
    with pytest.raises(ValueError, match="availability profile"):
        SimulationConfig(
            environment="ieee33", duration_hours=1, timestep_minutes=60,
            random_seed=1,
            pvs=(DERConfig(bus=18, capacity_kw=10, availability_profile=(True, False)),),
        )


def test_custom_profiles_reject_wrong_lengths_and_nameplate_excess() -> None:
    with pytest.raises(ValueError, match="match the simulation time steps"):
        SimulationConfig(
            environment="standalone", duration_hours=2, timestep_minutes=60,
            random_seed=1, pv={"bus": 1, "capacity_kw": 10, "generation_profile_kw": [1, 2, 3]},
        )
    with pytest.raises(ValueError, match=r"within \[0, capacity_kw\]"):
        DERConfig(bus=1, capacity_kw=10, generation_profile_kw=(11,))


def test_custom_load_availability_profile_switches_load_by_interval() -> None:
    config = SimulationConfig(
        environment="ieee33", duration_hours=3, timestep_minutes=60, random_seed=8,
        loads=(
            {
                "id": "dispatchable_load",
                "bus": 18,
                "active_power_kw": 50,
                "availability_profile": [True, False, True],
            },
        ),
    )

    profiles = synthetic_profiles(config)

    assert profiles["load_profiles_kw"] == ((50.0, 0.0, 50.0),)
    assert profiles["load_availability_profiles"] == ((True, False, True),)
