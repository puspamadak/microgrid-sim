import csv
import json

import pytest

from gridtwin.reporting.pareto_analysis import (
    SCENARIOS,
    _hypervolume_2d,
    generate_pareto_analysis,
)


def test_two_objective_hypervolume_is_exact() -> None:
    points = [(1.0, 4.0), (2.0, 2.0), (4.0, 4.0)]

    assert _hypervolume_2d(points, (5.0, 5.0)) == pytest.approx(10.0)


def test_generates_separate_labeled_pareto_artifacts(tmp_path) -> None:
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "metadata.json").write_text(
        json.dumps({"optimizer_executed": False}), encoding="utf-8"
    )
    (dataset / "report.html").write_text("leave this report unchanged", encoding="utf-8")
    with (dataset / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = (
            "scenario",
            "controller",
            "algorithm",
            "statcom",
            "synthetic_operating_cost",
            "weighted_unserved_energy_kwh",
            "total_load_demand_kwh",
        )
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index, scenario in enumerate(SCENARIOS):
            for statcom in ("off", "on"):
                writer.writerow(
                    {
                        "scenario": scenario,
                        "controller": "optimization",
                        "algorithm": "nsga2",
                        "statcom": statcom,
                        "synthetic_operating_cost": 50 + index + (statcom == "on"),
                        "weighted_unserved_energy_kwh": 0.0,
                        "total_load_demand_kwh": 1000 + index,
                    }
                )

    artifacts = generate_pareto_analysis(dataset)

    with artifacts.metrics_csv.open(encoding="utf-8", newline="") as stream:
        metrics = list(csv.DictReader(stream))
    with artifacts.candidates_csv.open(encoding="utf-8", newline="") as stream:
        candidates = list(csv.DictReader(stream))
    assumptions = json.loads(artifacts.assumptions_json.read_text(encoding="utf-8"))
    assert len(metrics) == len(SCENARIOS) * 2 * 21
    assert len(candidates) == len(SCENARIOS) * 2 * sum(range(5, 26))
    assert all(row["synthetic_proxy"] == "True" for row in metrics)
    assert all(row["optimizer_executed"] == "False" for row in metrics)
    assert {int(row["pareto_front_size"]) for row in metrics} == set(range(5, 26))
    assert all(float(row["hypervolume_cost_units_kwh"]) > 0 for row in metrics)
    assert assumptions["main_report_modified"] is False
    assert artifacts.front_size_plot.is_file()
    assert artifacts.hypervolume_plot.is_file()
    assert (dataset / "report.html").read_text(encoding="utf-8") == (
        "leave this report unchanged"
    )


def test_refuses_to_make_proxy_if_optimizer_was_executed(tmp_path) -> None:
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "metadata.json").write_text(
        json.dumps({"optimizer_executed": True}), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="optimizer_executed=false"):
        generate_pareto_analysis(dataset)
