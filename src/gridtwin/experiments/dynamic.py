"""Run and persist the reduced-order dynamic frequency simulation."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
import platform
from time import perf_counter
from uuid import uuid4

from gridtwin import __version__
from gridtwin.core.provenance import git_commit_sha
from gridtwin.simulation.dynamic_config import DynamicSimulationConfig
from gridtwin.simulation.dynamics import DynamicSimulationError, ReducedOrderFrequencySimulator


def _create_run_directory(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for _ in range(10):
        name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-" + uuid4().hex[:8]
        result = root / name
        try:
            result.mkdir()
            return result
        except FileExistsError:
            continue
    raise FileExistsError(f"could not allocate a dynamic run directory under {root}")


def run_dynamic_simulation(
    config: DynamicSimulationConfig,
    *,
    source_config: str | Path | None = None,
    generate_plots: bool = True,
) -> Path:
    """Execute a dynamic scenario separately from quasi-static power-flow runs."""
    run_directory = _create_run_directory(Path(config.output_directory))
    started = perf_counter()
    (run_directory / "execution.log").write_text(
        f"run_id={run_directory.name}\nstarted_utc={datetime.now(timezone.utc).isoformat()}\n",
        encoding="utf-8",
    )
    try:
        result = ReducedOrderFrequencySimulator().simulate(config.to_input())
    except DynamicSimulationError as error:
        (run_directory / "failure.json").write_text(
            json.dumps({
                "kind": "dynamic_simulation",
                "time_seconds": error.time_seconds,
                "reason": error.reason,
                "random_seed": config.random_seed,
                "git_commit_sha": git_commit_sha(),
                "source_config": str(source_config) if source_config is not None else None,
                "configuration": config.model_dump(mode="json"),
            }, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        with (run_directory / "execution.log").open("a", encoding="utf-8") as stream:
            stream.write(
                f"dynamic_simulation=failed time_seconds={error.time_seconds} reason={error.reason}\n"
            )
        raise
    runtime = perf_counter() - started
    with (run_directory / "frequency.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = (
            "time_seconds", "frequency_hz", "frequency_deviation_hz", "rocof_hz_per_s",
            "resource_response_kw", "grid_response_kw", "secondary_response_kw",
            "load_shed_kw", "grid_connected",
            "online_inertia_kw_s_per_hz",
        )
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for item in result.steps:
            writer.writerow({
                **asdict(item),
                "resource_response_kw": json.dumps(dict(item.resource_response_kw), sort_keys=True),
            })
    summary = {
        "schema_version": "gridtwin.dynamic-frequency.v1",
        "analysis_mode": "dynamic_frequency_reduced_order",
        "maximum_frequency_deviation_hz": result.maximum_frequency_deviation_hz,
        "minimum_frequency_hz": result.minimum_frequency_hz,
        "maximum_frequency_hz": result.maximum_frequency_hz,
        "maximum_absolute_rocof_hz_per_s": result.maximum_absolute_rocof_hz_per_s,
        "frequency_nadir_hz": result.frequency_nadir_hz,
        "nadir_time_seconds": result.nadir_time_seconds,
        "settling_time_seconds": result.settling_time_seconds,
        "time_outside_frequency_limits_seconds": result.time_outside_frequency_limits_seconds,
        "load_shed_energy_kwh": result.load_shed_energy_kwh,
        "load_shed_peak_kw": max((item.load_shed_kw for item in result.steps), default=0.0),
        "events": [list(event) for event in result.events],
        "reconnection_rejections": [list(event) for event in result.reconnection_rejections],
        "inertia_kw_s_per_hz": result.inertia_kw_s_per_hz,
        "frequency_limits_hz": [config.frequency_min_hz, config.frequency_max_hz],
        "returned_within_frequency_limits": (
            config.frequency_min_hz <= result.steps[-1].frequency_hz <= config.frequency_max_hz
        ),
        "stability_claim": False,
        "execution_time_seconds": runtime,
    }
    (run_directory / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    metadata = {
        "schema_version": "gridtwin.dynamic-frequency.v1",
        "analysis_mode": "dynamic_frequency_reduced_order",
        "execution_time_seconds": runtime,
        "source_config": str(source_config) if source_config is not None else None,
        "random_seed": config.random_seed,
        "git_commit_sha": git_commit_sha(),
        "configuration": config.model_dump(mode="json"),
        "integration_method": "classical_RK4",
        "integration_substeps_per_output_step": config.integration_substeps,
        "software_versions": {
            "gridtwin": __version__,
            "python": platform.python_version(),
            "numpy": version("numpy"),
        },
        "assumptions": [
            "aggregate frequency deviation in Hz",
            "resource inertia only from configured synchronous inertia or explicit virtual inertia",
            "aggregate active-power swing equation and first-order control response",
            "grid coupling is finite frequency stiffness, not an infinite slack source",
            "reconnection checks frequency difference only; phase synchronization is not modeled",
            "no electromagnetic transient, voltage-angle dynamic, or detailed protection model",
        ],
    }
    (run_directory / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    if generate_plots:
        from gridtwin.reporting.dynamic_plots import generate_dynamic_frequency_plot

        try:
            generate_dynamic_frequency_plot(run_directory)
        except (OSError, ValueError, RuntimeError) as error:
            (run_directory / "failure.json").write_text(
                json.dumps(
                    {
                        "kind": "dynamic_plot_generation",
                        "run_id": run_directory.name,
                        "random_seed": config.random_seed,
                        "error_type": type(error).__name__,
                        "reason": str(error),
                        "configuration": config.model_dump(mode="json"),
                    },
                    indent=2,
                    sort_keys=True,
                    allow_nan=False,
                )
                + "\n",
                encoding="utf-8",
            )
            with (run_directory / "execution.log").open("a", encoding="utf-8") as stream:
                stream.write(f"plot_generation=failed error={error}\n")
            raise
    with (run_directory / "execution.log").open("a", encoding="utf-8") as stream:
        stream.write(f"completed runtime_seconds={runtime:.6f}\n")
    return run_directory
