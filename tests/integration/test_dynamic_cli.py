from __future__ import annotations

import json
from pathlib import Path

import yaml
import pytest

from gridtwin.cli import main
from gridtwin.experiments.dynamic import run_dynamic_simulation
from gridtwin.simulation.dynamic_config import (
    DynamicEventConfig,
    DynamicResourceConfig,
    DynamicSimulationConfig,
    load_dynamic_config,
)
from gridtwin.simulation.dynamics import DynamicSimulationError


def test_dynamic_frequency_example_writes_metrics_and_model_scope(tmp_path: Path) -> None:
    config = load_dynamic_config("examples/dynamic-frequency-islanding.yaml")
    run_directory = run_dynamic_simulation(
        config.model_copy(update={"output_directory": str(tmp_path)}),
        source_config="examples/dynamic-frequency-islanding.yaml",
    )
    rows = (run_directory / "frequency.csv").read_text(encoding="utf-8").splitlines()
    summary = json.loads((run_directory / "summary.json").read_text(encoding="utf-8"))
    metadata = json.loads((run_directory / "metadata.json").read_text(encoding="utf-8"))

    assert len(rows) == round(config.duration_seconds / config.timestep_seconds) + 2
    assert summary["analysis_mode"] == "dynamic_frequency_reduced_order"
    assert "maximum_absolute_rocof_hz_per_s" in summary
    assert "frequency_nadir_hz" in summary
    assert summary["stability_claim"] is False
    assert metadata["integration_method"] == "classical_RK4"
    assert metadata["schema_version"] == "gridtwin.dynamic-frequency.v1"
    assert metadata["software_versions"]["numpy"]
    assert (run_directory / "execution.log").is_file()
    assert any("phase synchronization" in item for item in metadata["assumptions"])
    assert (run_directory / "plots" / "frequency_response.png").is_file()


def test_dynamic_simulate_cli_loads_its_own_configuration_path(tmp_path: Path) -> None:
    config = load_dynamic_config("examples/dynamic-frequency-islanding.yaml")
    values = config.model_dump(mode="json")
    values["output_directory"] = str(tmp_path / "runs")
    config_path = tmp_path / "scenario.yaml"
    config_path.write_text(yaml.safe_dump(values, sort_keys=False), encoding="utf-8")

    assert main(["dynamic-simulate", "--config", str(config_path)]) == 0
    run_directory = next((tmp_path / "runs").iterdir())
    assert (run_directory / "frequency.csv").is_file()
    assert main(
        [
            "visualize",
            "--run",
            "latest",
            "--results-dir",
            str(tmp_path / "runs"),
        ]
    ) == 0
    assert (run_directory / "plots" / "frequency_response.png").is_file()


def test_dynamic_failure_writes_reproducible_failure_details(tmp_path: Path) -> None:
    config = load_dynamic_config("examples/dynamic-frequency-islanding.yaml")
    values = config.model_dump(mode="python")
    values.update({
        "duration_seconds": 1.0,
        "timestep_seconds": 0.1,
        "output_directory": str(tmp_path),
        "resources": (
            DynamicResourceConfig(
                resource_id="only_sg", kind="synchronous_generator", initial_output_kw=20,
                synchronous_inertia_kw_s_per_hz=100,
            ),
        ),
        "events": (DynamicEventConfig(
            time_seconds=0, kind="generator_outage", target_id="only_sg"
        ),),
        "load_shedding_stages": (),
    })
    failing = DynamicSimulationConfig.model_validate(values)
    with pytest.raises(DynamicSimulationError):
        run_dynamic_simulation(failing)
    failure = json.loads((next(tmp_path.iterdir()) / "failure.json").read_text(encoding="utf-8"))
    assert failure["kind"] == "dynamic_simulation"
    assert failure["time_seconds"] == 0
    assert "inertia" in failure["reason"]
