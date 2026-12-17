"""Static comparison, convergence, and Pareto plots for benchmark runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def generate_benchmark_plots(benchmark_directory: str | Path) -> tuple[Path, ...]:
    """Generate labelled comparison figures from persisted benchmark artifacts."""
    import matplotlib.pyplot as plt

    root = Path(benchmark_directory)
    summary = _read_json(root / "summary.json")
    manifest = _read_json(root / "run_manifest.json")
    strategies = summary["strategies"]
    labels = list(strategies)
    output = root / "plots"
    output.mkdir(exist_ok=True)
    paths: list[Path] = []

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for axis, key, title, unit in (
        (
            axes[0],
            "total_cost_including_unserved_energy",
            "Operating cost",
            "Cost (configured currency units)",
        ),
        (
            axes[1],
            "weighted_unserved_energy_kwh",
            "Weighted unserved energy",
            "Weighted energy (kWh × priority weight)",
        ),
    ):
        values = [
            strategies[label]["metrics"].get(key, {}).get("mean", 0.0)
            for label in labels
        ]
        deviations = [
            strategies[label]["metrics"].get(key, {}).get("standard_deviation") or 0.0
            for label in labels
        ]
        axis.bar(labels, values, yerr=deviations, capsize=4)
        axis.set(title=title, ylabel=unit, xlabel="EMS strategy")
        axis.tick_params(axis="x", labelrotation=25)
    figure.suptitle("EMS comparison (mean ± sample standard deviation)")
    figure.tight_layout()
    path = output / "algorithm_comparison.png"
    figure.savefig(path, dpi=150)
    plt.close(figure)
    paths.append(path)

    figure, axis = plt.subplots(figsize=(8, 5))
    plotted = False
    for item in manifest:
        if item["strategy"] == "rule-based":
            continue
        optimization_file = Path(item["run_directory"]) / "optimization.json"
        if not optimization_file.is_file():
            continue
        optimization_rows = _read_json(optimization_file)
        for row in optimization_rows:
            history = row.get("convergence_history", [])
            points = [
                (record["generation"], record["best_objectives"][0])
                for record in history
                if record.get("best_objectives")
            ]
            if points:
                axis.plot(
                    [point[0] for point in points],
                    [point[1] for point in points],
                    alpha=0.55,
                    label=f"{item['strategy']} seed {item['random_seed']}",
                )
                plotted = True
    if plotted:
        axis.legend(fontsize=8)
    else:
        axis.text(0.5, 0.5, "No optimizer convergence history available",
                  ha="center", va="center", transform=axis.transAxes)
    axis.set(
        xlabel="Generation",
        ylabel="Best objective value",
        title="Optimizer convergence",
    )
    figure.tight_layout()
    path = output / "algorithm_convergence.png"
    figure.savefig(path, dpi=150)
    plt.close(figure)
    paths.append(path)

    from gridtwin.reporting.experiment_suite_plots import (
        _plot_candidate_diversity,
    )

    paths.append(
        _plot_candidate_diversity(
            manifest,
            output,
            group_key="strategy",
            filename="algorithm_candidate_diversity.png",
            title=(
                "Per-generation candidate diversity and repair diagnostics "
                "(mean across seeds; descriptive)"
            ),
        )
    )

    if "nsga2" in strategies:
        figure, axis = plt.subplots(figsize=(7, 5))
        plotted = False
        for item in manifest:
            if item["strategy"] != "nsga2":
                continue
            optimization_file = Path(item["run_directory"]) / "optimization.json"
            if not optimization_file.is_file():
                continue
            for record in _read_json(optimization_file):
                points = [
                    candidate["objectives"]
                    for candidate in record.get("candidate_objectives", [])
                    if candidate.get("feasible")
                    and len(candidate.get("objectives", [])) >= 2
                ]
                if points:
                    axis.scatter(
                        [point[0] for point in points],
                        [point[1] for point in points],
                        alpha=0.6,
                        label=f"seed {item['random_seed']} step {record['step']}",
                    )
                    plotted = True
        if not plotted:
            axis.text(0.5, 0.5, "No feasible multi-objective candidates",
                      ha="center", va="center", transform=axis.transAxes)
        axis.set(
            xlabel="Economic cost objective (scaled)",
            ylabel="Weighted unserved-energy objective (scaled)",
            title="NSGA-II Pareto candidates",
        )
        if plotted:
            axis.legend(fontsize=7)
        figure.tight_layout()
        path = output / "pareto_front.png"
        figure.savefig(path, dpi=150)
        plt.close(figure)
        paths.append(path)
    return tuple(paths)
