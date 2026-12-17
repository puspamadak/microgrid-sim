from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
import yaml

from gridtwin.core.config import load_config
from gridtwin.experiments import randomized_study
from gridtwin.experiments.randomized_study import (
    DEFAULT_SCENARIOS,
    generate_randomized_scenarios,
    load_randomized_study_config,
)

ROOT = Path(__file__).resolve().parents[2]
RANDOMIZED_CONFIG = ROOT / "configs/experiments/randomized-six-scenario.yaml"
SOURCE_STUDY = ROOT / "configs/experiments/research-study.yaml"


def _generate(destination: Path, seed: int) -> dict:
    settings = load_randomized_study_config(RANDOMIZED_CONFIG)
    return generate_randomized_scenarios(
        SOURCE_STUDY,
        destination,
        scenario_ids=DEFAULT_SCENARIOS,
        seed=seed,
        duration_minutes=30,
        timestep_minutes=5,
        settings=settings,
    )


def test_randomized_inputs_are_reproducible_and_persist_load_switches(
    tmp_path: Path,
) -> None:
    first = _generate(tmp_path / "first", seed=2026)
    second = _generate(tmp_path / "second", seed=2026)
    assert first["scenarios"] == second["scenarios"]

    switching_path = tmp_path / "first" / "load_switching.csv"
    with switching_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len(DEFAULT_SCENARIOS) * 8 * 6
    assert {row["available"] for row in rows} <= {"true", "false"}
    assert (
        json.loads((tmp_path / "first" / "randomization.json").read_text(encoding="utf-8"))["seed"]
        == 2026
    )


def test_randomized_inputs_split_resources_and_preserve_zero_generation(
    tmp_path: Path,
) -> None:
    generated = _generate(tmp_path / "generated", seed=1729)
    original_manifest = yaml.safe_load(SOURCE_STUDY.read_text(encoding="utf-8"))
    source_paths = {
        item["id"]: SOURCE_STUDY.parent / item["config"] for item in original_manifest["scenarios"]
    }
    for scenario_id in DEFAULT_SCENARIOS:
        path = tmp_path / "generated" / "scenarios" / f"{scenario_id}.yaml"
        config = load_config(path)
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        original = yaml.safe_load(source_paths[scenario_id].read_text(encoding="utf-8"))
        assert len(config.pvs) == 2
        assert len(config.winds) == 2
        assert len(config.batteries) == 2
        assert len(config.loads) == 8
        assert len(config.statcoms) == 1
        assert len({device.bus for device in config.pvs}) == 2
        assert len({device.bus for device in config.winds}) == 2
        assert len({device.bus for device in config.batteries}) == 2
        assert sum(load.active_power_kw for load in config.loads) == pytest.approx(
            raw["load_base_kw"]
        )
        for source_key, plural_key, capacity_key in (
            ("pv", "pvs", "capacity_kw"),
            ("wind", "winds", "capacity_kw"),
            ("battery", "batteries", "capacity_kwh"),
        ):
            original_source = original.get(source_key)
            if original_source is not None:
                assert sum(device[capacity_key] for device in raw[plural_key]) == pytest.approx(
                    original_source[capacity_key]
                )
        assert all(0.4 <= battery["initial_soc"] <= 0.85 for battery in raw["batteries"])
        assert len(generated["scenarios"][scenario_id]["load_availability"]) == 8

    for scenario_id in (
        "ieee33-grid-outage-islanding",
        "ieee33-battery-depletion",
    ):
        raw = yaml.safe_load(
            (tmp_path / "generated" / "scenarios" / f"{scenario_id}.yaml").read_text(
                encoding="utf-8"
            )
        )
        assert all(
            generation == 0
            for device in (*raw["pvs"], *raw["winds"])
            for generation in device["generation_profile_kw"]
        )


def test_randomized_profiles_change_with_seed(tmp_path: Path) -> None:
    first = _generate(tmp_path / "first", seed=31)
    second = _generate(tmp_path / "second", seed=32)
    assert first["scenarios"] != second["scenarios"]


def test_study_manifest_references_persisted_seeded_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_run(manifest_path: Path, **kwargs: object) -> Path:
        manifest_path = Path(manifest_path)
        manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
        scenario_config = (manifest_path.parent / manifest["scenarios"][0]["config"]).resolve()
        study_directory = Path(kwargs["output_directory"]) / "run"
        study_directory.mkdir(parents=True)
        (study_directory / "run_manifest.json").write_text(
            json.dumps([{"scenario_config": str(scenario_config)}]),
            encoding="utf-8",
        )
        return study_directory

    monkeypatch.setattr(randomized_study, "run_research_study", fake_run)
    study_directory = randomized_study.run_randomized_study(
        RANDOMIZED_CONFIG,
        scenarios=("ieee33-normal",),
        controllers=("rule-based",),
        algorithms=("pso",),
        seed=17,
        duration_minutes=5,
        timestep_minutes=5,
        output_directory=tmp_path / "outputs",
        include_frequency=False,
    )

    inputs_directory = study_directory / "study_inputs"
    saved_config = inputs_directory / "scenarios" / "ieee33-normal.yaml"
    manifest = json.loads((study_directory / "run_manifest.json").read_text(encoding="utf-8"))
    randomization = json.loads((study_directory / "randomization.json").read_text(encoding="utf-8"))
    assert Path(manifest[0]["scenario_config"]) == saved_config.resolve()
    assert saved_config.is_file()
    assert (study_directory / randomization["scenarios"]["ieee33-normal"]["config"]).is_file()
    assert not list((tmp_path / "outputs").glob(".inputs-*"))
