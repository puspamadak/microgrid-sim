"""Plot synthetic IEEE-33 benchmark data."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")


def _read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _number(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def generate_synthetic_benchmark_plots(directory: str | Path) -> tuple[Path, ...]:
    root = Path(directory)
    summaries = _read_csv(root / "summary.csv")
    convergence = _read_csv(root / "convergence.csv")
    pareto = _read_csv(root / "pareto_front.csv")
    timeseries = _read_csv(root / "timeseries.csv")
    output = root / "plots"
    output.mkdir(exist_ok=True)
    paths: list[Path] = []

    import matplotlib.pyplot as plt

    algorithms = ("rule-based",) + tuple(sorted({row["algorithm"] for row in summaries if row["algorithm"]}))
    figure, axes = plt.subplots(1, 3, figsize=(16, 5))
    for axis, metric, title in (
        (axes[0], "weighted_unserved_energy_kwh", "Weighted unserved energy"),
        (axes[1], "active_loss_kwh", "Synthetic active loss"),
        (axes[2], "synthetic_operating_cost", "Synthetic operating cost"),
    ):
        values = []
        for algorithm in algorithms:
            rows = [
                row for row in summaries
                if (row["algorithm"] or "rule-based") == algorithm
            ]
            values.append(sum(_number(row[metric]) for row in rows) / len(rows) if rows else 0)
        axis.bar(algorithms, values)
        axis.set(title=title, ylabel=metric.replace("_", " "), xlabel="EMS")
        axis.tick_params(axis="x", labelrotation=35)
    figure.suptitle("Synthetic benchmark: EMS comparison (all scenarios and STATCOM modes)")
    figure.tight_layout()
    path = output / "ems_comparison.png"
    figure.savefig(path, dpi=150)
    plt.close(figure)
    paths.append(path)

    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    for axis, metric, title in (
        (axes[0], "minimum_voltage_pu", "Worst minimum voltage"),
        (axes[1], "active_loss_kw", "Average active loss"),
    ):
        off_values = []
        on_values = []
        labels = sorted({row["scenario"] for row in timeseries})
        for scenario in labels:
            off = [row for row in timeseries if row["scenario"] == scenario and row["statcom"] == "off"]
            on = [row for row in timeseries if row["scenario"] == scenario and row["statcom"] == "on"]
            off_values.append(min(_number(row[metric]) for row in off) if off and metric == "minimum_voltage_pu"
                              else sum(_number(row[metric]) for row in off) / len(off) if off else 0)
            on_values.append(min(_number(row[metric]) for row in on) if on and metric == "minimum_voltage_pu"
                             else sum(_number(row[metric]) for row in on) / len(on) if on else 0)
        positions = range(len(labels))
        axis.bar([p - 0.18 for p in positions], off_values, 0.36, label="STATCOM off")
        axis.bar([p + 0.18 for p in positions], on_values, 0.36, label="STATCOM on")
        axis.set_xticks(list(positions), labels, rotation=25, ha="right")
        axis.set(title=title)
        axis.legend()
    figure.tight_layout()
    path = output / "statcom_comparison.png"
    figure.savefig(path, dpi=150)
    plt.close(figure)
    paths.append(path)

    figure, axis = plt.subplots(figsize=(8, 5))
    plotted = False
    for row in convergence:
        algorithm = row["algorithm"]
        key = (algorithm, row["scenario"], row["statcom"])
        points = [item for item in convergence if (item["algorithm"], item["scenario"], item["statcom"]) == key]
        if points:
            axis.plot([int(item["generation"]) for item in points],
                      [_number(item["best_objective"]) for item in points],
                      alpha=0.45)
            plotted = True
    axis.set(title="Synthetic optimizer convergence", xlabel="Generation", ylabel="Best objective")
    if not plotted:
        axis.text(0.5, 0.5, "No convergence data", ha="center", va="center", transform=axis.transAxes)
    figure.tight_layout()
    path = output / "optimizer_convergence.png"
    figure.savefig(path, dpi=150)
    plt.close(figure)
    paths.append(path)

    figure, axis = plt.subplots(figsize=(8, 5))
    plotted = False
    for row in pareto:
        if row["statcom"] == "on":
            continue
        axis.scatter(
            _number(row["economic_cost"]),
            _number(row["weighted_unserved_energy_kwh"]),
            alpha=0.55,
            s=18,
        )
        plotted = True
    axis.set(title="Synthetic NSGA-II Pareto candidates", xlabel="Economic cost",
              ylabel="Weighted unserved energy (kWh)")
    if not plotted:
        axis.text(0.5, 0.5, "No NSGA-II Pareto data", ha="center", va="center",
                  transform=axis.transAxes)
    figure.tight_layout()
    path = output / "pareto_front.png"
    figure.savefig(path, dpi=150)
    plt.close(figure)
    paths.append(path)
    return tuple(paths)
