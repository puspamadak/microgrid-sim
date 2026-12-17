from __future__ import annotations

import json
from pathlib import Path

import pytest

from gridtwin.cli import main
from gridtwin.experiments import research_study
from gridtwin.experiments.research_study import load_research_study_config
from gridtwin.simulation.dynamic_config import DynamicSimulationConfig

ROOT = Path(__file__).resolve().parents[2]
STUDY_CONFIG = ROOT / "configs/experiments/research-study.yaml"


def _fake_simulation(config, *, source_config, generate_plots):
    assert generate_plots is False
    run_directory = Path(config.output_directory) / "raw-run"
    run_directory.mkdir(parents=True)
    (run_directory / "timeseries.csv").write_text("step,value\n0,1\n", encoding="utf-8")
    return run_directory


def _fake_frequency(config, *, source_config, generate_plots):
    assert generate_plots is False
    run_directory = Path(config.output_directory) / f"seed-{config.random_seed}"
    run_directory.mkdir(parents=True)
    (run_directory / "frequency.csv").write_text(
        "time_seconds,frequency_hz\n0,50\n", encoding="utf-8"
    )
    return run_directory


def test_research_cli_collects_raw_statcom_cases_without_aggregation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen = []

    def fake_run(config, *, source_config, generate_plots):
        seen.append(config)
        return _fake_simulation(
            config,
            source_config=source_config,
            generate_plots=generate_plots,
        )

    monkeypatch.setattr(research_study, "run_simulation", fake_run)
    assert main(
        [
            "research-run",
            "--config",
            str(STUDY_CONFIG),
            "--scenario",
            "ieee33-reactive-support",
            "--controller",
            "rule-based",
            "--algorithm",
            "pso",
            "--statcom-mode",
            "both",
            "--duration",
            "15m",
            "--timestep",
            "15m",
            "--runs",
            "1",
            "--skip-frequency",
            "--output-dir",
            str(tmp_path / "study"),
        ]
    ) == 0
    output = capsys.readouterr().out
    assert "[1/2] Running: ieee33-reactive-support/rule-based/none/off/seed-1729" in output
    assert "[1/2] Completed: ieee33-reactive-support/rule-based/none/off/seed-1729" in output
    assert "[2/2] Completed: ieee33-reactive-support/rule-based/none/on/seed-1729" in output
    study_directory = Path(output.split("Raw research outputs: ", 1)[1].splitlines()[0])
    manifest = json.loads(
        (study_directory / "run_manifest.json").read_text(encoding="utf-8")
    )
    assert len(manifest) == 2
    assert {item["statcom_mode"] for item in manifest} == {"off", "on"}
    assert {item["status"] for item in manifest} == {"completed"}
    assert all(item["artifacts"] == ["timeseries.csv"] for item in manifest)
    assert len(seen) == 2
    assert all(config.duration_hours == pytest.approx(0.25) for config in seen)
    assert all(config.timestep_minutes == 15 for config in seen)
    assert [len(config.statcoms) for config in seen] == [0, 1]
    assert (study_directory / "configuration.json").is_file()
    metadata = json.loads(
        (study_directory / "metadata.json").read_text(encoding="utf-8")
    )
    assert metadata["cross_run_comparisons_performed"] is False
    assert metadata["statistical_inference_performed"] is False
    assert metadata["visualizations_generated"] is False
    assert not (study_directory / "summary.json").exists()
    assert not (study_directory / "metrics.csv").exists()
    assert not (study_directory / "plots").exists()


def test_research_cli_frequency_only_applies_frequency_time_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: list[DynamicSimulationConfig] = []

    def fake_run(config, *, source_config, generate_plots):
        seen.append(config)
        return _fake_frequency(
            config,
            source_config=source_config,
            generate_plots=generate_plots,
        )

    monkeypatch.setattr(research_study, "run_dynamic_simulation", fake_run)
    assert main(
        [
            "research-run",
            "--config",
            str(STUDY_CONFIG),
            "--frequency-only",
            "--frequency-duration",
            "5s",
            "--frequency-timestep",
            "50ms",
            "--runs",
            "1",
            "--output-dir",
            str(tmp_path / "frequency-study"),
        ]
    ) == 0
    output = capsys.readouterr().out
    assert "[1/1] Running: frequency/dynamic-frequency-disturbance/seed-1729" in output
    assert "[1/1] Completed: frequency/dynamic-frequency-disturbance/seed-1729" in output
    study_directory = Path(output.split("Raw research outputs: ", 1)[1].splitlines()[0])
    manifest = json.loads(
        (study_directory / "run_manifest.json").read_text(encoding="utf-8")
    )
    assert len(manifest) == 1
    assert manifest[0]["analysis_mode"] == "dynamic_frequency_reduced_order"
    assert manifest[0]["artifacts"] == ["frequency.csv"]
    assert len(seen) == 1
    assert seen[0].duration_seconds == pytest.approx(5)
    assert seen[0].timestep_seconds == pytest.approx(0.05)


def test_optimizer_cases_without_batteries_are_explicitly_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def unexpected_simulation(*args, **kwargs):
        pytest.fail("battery-less optimizer case must not launch a simulation")

    monkeypatch.setattr(research_study, "run_simulation", unexpected_simulation)
    assert main(
        [
            "research-run",
            "--config",
            str(STUDY_CONFIG),
            "--scenario",
            "ieee33-voltage-violations",
            "--controller",
            "optimization",
            "--algorithm",
            "pso",
            "--runs",
            "1",
            "--skip-frequency",
            "--output-dir",
            str(tmp_path / "unsupported"),
        ]
    ) == 0
    output = capsys.readouterr().out
    assert "[1/1] Skipped: ieee33-voltage-violations/optimization/pso/configured/seed-1729" in output
    study_directory = Path(output.split("Raw research outputs: ", 1)[1].splitlines()[0])
    manifest = json.loads(
        (study_directory / "run_manifest.json").read_text(encoding="utf-8")
    )
    assert len(manifest) == 1
    assert manifest[0]["status"] == "skipped"
    assert "requires a configured battery" in manifest[0]["skip_reason"]


def test_bundled_manifest_covers_all_algorithms_and_scenario_families() -> None:
    config = load_research_study_config(STUDY_CONFIG)
    assert config.algorithms == research_study.ALL_ALGORITHMS
    assert len(config.scenarios) == 15
    assert config.frequency_scenario_config == "scenarios/dynamic-frequency-disturbance.yaml"
    assert all(
        scenario.statcom_modes == ("off", "on")
        for scenario in config.scenarios
        if scenario.id.startswith("ieee33-reactive-support")
    )


@pytest.mark.parametrize(
    ("value", "expected"),
    [("50ms", 0.05), ("2s", 2.0), ("1.5m", 90.0)],
)
def test_parse_frequency_seconds(value: str, expected: float) -> None:
    assert research_study.parse_frequency_seconds(value) == pytest.approx(expected)


def test_parse_frequency_seconds_rejects_invalid_values() -> None:
    with pytest.raises(ValueError, match="frequency time"):
        research_study.parse_frequency_seconds("0s")
    with pytest.raises(ValueError, match="frequency time"):
        research_study.parse_frequency_seconds("1d")
