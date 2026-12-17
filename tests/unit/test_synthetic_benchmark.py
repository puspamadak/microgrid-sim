import csv
import json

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


def _read_csv(path):
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_synthetic_benchmark_generates_seeded_one_hour_matrix(tmp_path) -> None:
    root = generate_synthetic_benchmark(
        "configs/experiments/synthetic-ieee33-benchmark.yaml",
        seed=1234,
        duration_minutes=60,
        timestep_minutes=5,
        output_directory=tmp_path,
    )

    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    configuration = json.loads((root / "configuration.json").read_text(encoding="utf-8"))
    summary = _read_csv(root / "summary.csv")
    timeseries = _read_csv(root / "timeseries.csv")
    switching = _read_csv(root / "load_switching.csv")

    assert metadata["data_type"] == "fully_synthetic"
    assert metadata["physical_simulation_performed"] is False
    assert metadata["seed"] == 1234
    assert len(configuration["pv"]) == 2
    assert len(configuration["wind"]) == 2
    assert len(configuration["batteries"]) == 2
    assert len(configuration["loads"]) == 8
    assert len(summary) == len(metadata["scenarios"]) * 2 * (1 + len(ALGORITHMS))
    assert len(timeseries) == len(summary) * 12

    controllers = {row["controller"] for row in summary}
    algorithms = {row["algorithm"] for row in summary if row["algorithm"]}
    statcom_modes = {row["statcom"] for row in summary}
    assert controllers == {"rule-based", "optimization"}
    assert algorithms == set(ALGORITHMS)
    assert statcom_modes == {"off", "on"}
    assert len(switching) == len(metadata["scenarios"]) * 8 * 12


def test_synthetic_benchmark_heavy_loads_stay_on_longer(tmp_path) -> None:
    root = generate_synthetic_benchmark(
        "configs/experiments/synthetic-ieee33-benchmark.yaml",
        seed=20261217,
        duration_minutes=60,
        timestep_minutes=5,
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

    plots = generate_synthetic_benchmark_plots(root)
    report = generate_synthetic_benchmark_report(root)

    assert len(plots) == 4
    assert all(path.is_file() for path in plots)
    assert report.is_file()
    report_text = report.read_text(encoding="utf-8")
    assert "fully synthetic data" in report_text
