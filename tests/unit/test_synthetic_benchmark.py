import csv
import json
from pathlib import Path

from gridtwin.experiments.synthetic_benchmark import (
    ALGORITHMS,
    generate_synthetic_benchmark,
)
from gridtwin.reporting.synthetic_benchmark_plots import (
    generate_synthetic_benchmark_plots,
)
from gridtwin.reporting.synthetic_benchmark_report import (
    generate_synthetic_benchmark_report,
)
from scripts.visualize_synthetic_benchmark import main as visualize_synthetic_benchmark


def _read_csv(path):
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_synthetic_benchmark_generates_seeded_one_hour_matrix(tmp_path) -> None:
    stale_directory = tmp_path / "20261217T120000000000Z-12345678"
    stale_directory.mkdir()
    (stale_directory / "old.txt").write_text("old synthetic run", encoding="utf-8")

    root = generate_synthetic_benchmark(
        "configs/experiments/synthetic-ieee33-benchmark.yaml",
        seed=1234,
        duration_minutes=60,
        timestep_minutes=1,
        output_directory=tmp_path,
    )

    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    configuration = json.loads((root / "configuration.json").read_text(encoding="utf-8"))
    summary = _read_csv(root / "summary.csv")
    timeseries = _read_csv(root / "timeseries.csv")
    switching = _read_csv(root / "load_switching.csv")
    source_availability = _read_csv(root / "source_availability.csv")
    initial_socs = _read_csv(root / "battery_initial_socs.csv")
    branch_ratings = _read_csv(root / "branch_ratings.csv")

    assert root == tmp_path
    assert not list(tmp_path.glob("20*-*"))
    assert metadata["data_type"] == "fully_synthetic"
    assert metadata["physical_simulation_performed"] is False
    assert metadata["seed"] == 1234
    assert len(configuration["pv"]) == 2
    assert len(configuration["wind"]) == 2
    assert len(configuration["batteries"]) == 2
    assert len(configuration["loads"]) == 8
    assert len(summary) == len(metadata["scenarios"]) * 2 * (1 + len(ALGORITHMS))
    assert len(timeseries) == len(summary) * 60

    controllers = {row["controller"] for row in summary}
    algorithms = {row["algorithm"] for row in summary if row["algorithm"]}
    statcom_modes = {row["statcom"] for row in summary}
    assert controllers == {"rule-based", "optimization"}
    assert algorithms == set(ALGORITHMS)
    assert statcom_modes == {"off", "on"}
    assert len(switching) == len(metadata["scenarios"]) * 8 * 60
    assert len(source_availability) == len(metadata["scenarios"]) * 60
    assert len(initial_socs) == len(metadata["scenarios"]) * 2
    assert len(branch_ratings) == 37
    assert all(float(row["rated_current_ka"]) > 0 for row in branch_ratings)


def test_synthetic_benchmark_heavy_loads_stay_on_longer(tmp_path) -> None:
    root = generate_synthetic_benchmark(
        "configs/experiments/synthetic-ieee33-benchmark.yaml",
        seed=20261217,
        duration_minutes=60,
        timestep_minutes=1,
        output_directory=tmp_path,
    )
    switching = _read_csv(root / "load_switching.csv")
    normal = [row for row in switching if row["scenario"] == "normal"]
    for light_id in ("residential-1", "residential-2"):
        light_rows = [row for row in normal if row["load_id"] == light_id]
        light_available = sum(row["available"] == "True" for row in light_rows)
        for heavy_id in ("hospital-1", "hospital-2"):
            heavy_rows = [row for row in normal if row["load_id"] == heavy_id]
            heavy_available = sum(row["available"] == "True" for row in heavy_rows)
            assert heavy_available >= light_available


def test_synthetic_benchmark_plots_and_report_are_created(tmp_path) -> None:
    root = generate_synthetic_benchmark(
        "configs/experiments/synthetic-ieee33-benchmark.yaml",
        duration_minutes=30,
        timestep_minutes=5,
        output_directory=tmp_path,
    )

    manifest = json.loads((root / "run_manifest.json").read_text(encoding="utf-8"))
    assert visualize_synthetic_benchmark(
        [
            "--dataset-dir",
            str(root),
            "--case-id",
            manifest[0]["case_id"],
            "--plots",
            "power_balance",
            "network_branch_loading_map",
        ]
    ) == 0
    selected_run = Path(manifest[0]["run_directory"])
    assert {path.name for path in (root / "plots").glob("*.png")} == {
        "power_balance.png"
    }
    assert {path.name for path in (selected_run / "plots").glob("*.png")} == {
        "network_branch_loading_map.png",
        "power_balance.png",
    }
    generate_synthetic_benchmark_plots(root)
    plots = tuple((root / "plots").glob("*.png"))
    report = generate_synthetic_benchmark_report(root)

    assert len(plots) >= 25
    assert all(path.is_file() for path in plots)
    assert (root / "plots" / "ems_comparison.png").is_file()
    assert (root / "plots" / "statcom_comparison.png").is_file()
    assert (root / "plots" / "pareto_front.png").is_file()
    assert (root / "plots" / "load_switching_timeline.png").is_file()
    assert (root / "plots" / "network_topology.png").is_file()
    assert (root / "plots" / "branch_loading.png").is_file()
    assert (root / "plots" / "branch_loading_heatmap.png").is_file()
    assert (root / "plots" / "branch_currents.png").is_file()
    assert (root / "plots" / "branch_loading_comparison.png").is_file()
    branch_loading = _read_csv(root / "branch_loading.csv")
    assert branch_loading
    assert all(row["loading_percent"] != "" for row in branch_loading)
    assert any(float(row["loading_percent"]) > 100 for row in branch_loading)
    assert (root / "branch_loading_comparison.csv").is_file()
    assert (root / "algorithm_comparison.csv").is_file()
    assert (root / "statcom_comparison.csv").is_file()
    assert (root / "scenario_comparison.csv").is_file()
    assert (root / "comparisons.json").is_file()
    assert report.is_file()
    report_text = report.read_text(encoding="utf-8")
    assert "fully synthetic data" in report_text
    assert "grid-cap" not in report_text
    assert "load-restoration" not in report_text
    assert "grid-outage-islanding" in report_text
    assert "optimizer_executed = false" in report_text
    assert "Paired STATCOM change" in report_text
    first_run = Path(manifest[0]["run_directory"])
    assert (first_run / "plots" / "network_branch_loading_map.png").is_file()
    assert "<details><summary>" in report_text
    assert "network_branch_loading_map.png" in report_text


def test_synthetic_inputs_are_frozen_and_physical_feasibility_is_reported(tmp_path) -> None:
    root = generate_synthetic_benchmark(
        "configs/experiments/synthetic-ieee33-benchmark.yaml",
        seed=20261217,
        duration_minutes=60,
        timestep_minutes=1,
        output_directory=tmp_path,
    )

    feasibility = json.loads(
        (root / "physical_feasibility.json").read_text(encoding="utf-8")
    )
    source_availability = _read_csv(root / "source_availability.csv")
    switching = _read_csv(root / "load_switching.csv")

    assert feasibility["sampling_interval_minutes"] == 1
    assert feasibility["duration_minutes"] == 60
    assert feasibility["input_frozen"] is True
    assert feasibility["branch_ratings_frozen"] is True
    frozen_inputs = json.loads(
        (root / "frozen_inputs.json").read_text(encoding="utf-8")
    )
    assert frozen_inputs["frozen"] is True
    assert set(frozen_inputs["files"]) == {
        "source_availability.csv",
        "load_switching.csv",
        "battery_initial_socs.csv",
        "branch_ratings.csv",
    }
    assert any(run["passed"] for run in feasibility["runs"])
    assert source_availability
    assert switching
