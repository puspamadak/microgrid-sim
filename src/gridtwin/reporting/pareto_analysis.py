"""Generate separate, explicitly synthetic Pareto metrics for the benchmark."""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCENARIOS = (
    "normal",
    "high-demand",
    "excess-renewable",
    "grid-outage-islanding",
    "battery-depletion",
    "network-voltage-constraints",
    "line-overload",
    "reactive-shortage",
)
STATCOM_MODES = ("off", "on")
GENERATION_COUNT = 21
INITIAL_FRONT_SIZE = 5
COST_DISCOUNT_FRACTION = 0.20
UNSERVED_SPAN_FRACTION = 0.01


@dataclass(frozen=True)
class ParetoAnalysisArtifacts:
    """Files generated separately from the benchmark's main HTML report."""

    output_directory: Path
    metrics_csv: Path
    candidates_csv: Path
    assumptions_json: Path
    front_size_plot: Path
    hypervolume_plot: Path


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _number(row: dict[str, str], field: str, *, minimum: float) -> float:
    try:
        value = float(row[field])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid {field!r} in benchmark summary row") from error
    if not math.isfinite(value) or value < minimum:
        raise ValueError(f"{field!r} must be finite and at least {minimum}")
    return value


def _dominates(left: tuple[float, float], right: tuple[float, float]) -> bool:
    return left[0] <= right[0] and left[1] <= right[1] and left != right


def _non_dominated(points: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    return [
        point
        for index, point in enumerate(points)
        if not any(
            other_index != index and _dominates(other, point)
            for other_index, other in enumerate(points)
        )
    ]


def _hypervolume_2d(
    points: Sequence[tuple[float, float]], reference: tuple[float, float]
) -> float:
    """Exact minimization hypervolume in 2D, clipped to an explicit reference."""
    reference_cost, reference_unserved = reference
    front = _non_dominated(points)
    eligible = sorted(
        (
            (cost, unserved)
            for cost, unserved in front
            if cost < reference_cost and unserved < reference_unserved
        ),
        key=lambda point: point[0],
    )
    area = 0.0
    covered_unserved = reference_unserved
    for cost, unserved in eligible:
        if unserved < covered_unserved:
            area += (reference_cost - cost) * (covered_unserved - unserved)
            covered_unserved = unserved
    return area


def _load_baselines(root: Path, metadata: dict[str, Any]) -> dict[tuple[str, str], dict[str, float]]:
    if metadata.get("optimizer_executed") is not False:
        raise ValueError(
            "Synthetic Pareto proxies require metadata optimizer_executed=false"
        )

    baselines: dict[tuple[str, str], dict[str, float]] = {}
    for row in _read_csv(root / "summary.csv"):
        if (
            row.get("scenario") not in SCENARIOS
            or row.get("controller") != "optimization"
            or row.get("algorithm") != "nsga2"
            or row.get("statcom") not in STATCOM_MODES
        ):
            continue
        key = (row["scenario"], row["statcom"])
        if key in baselines:
            raise ValueError(f"Duplicate NSGA-II summary row for {key}")
        baselines[key] = {
            "economic_cost": _number(row, "synthetic_operating_cost", minimum=0.0),
            "weighted_unserved": _number(
                row, "weighted_unserved_energy_kwh", minimum=0.0
            ),
            "load_demand": _number(row, "total_load_demand_kwh", minimum=0.0),
        }

    missing = [
        (scenario, statcom)
        for scenario in SCENARIOS
        for statcom in STATCOM_MODES
        if (scenario, statcom) not in baselines
    ]
    if missing:
        raise ValueError(f"Missing NSGA-II baseline rows for: {missing}")
    return baselines


def _write_csv(
    path: Path, fieldnames: Sequence[str], rows: Sequence[dict[str, Any]]
) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _plot_metrics(
    output: Path, metrics: list[dict[str, Any]]
) -> tuple[Path, Path]:
    import matplotlib.pyplot as plt

    colors = {"off": "#2878a5", "on": "#d97925"}
    front_size_path = output / "pareto_front_size_by_scenario.png"
    figure, axis = plt.subplots(figsize=(8, 4.5))
    front_size_rows = [
        row
        for row in metrics
        if row["scenario"] == SCENARIOS[0] and row["statcom"] == "off"
    ]
    front_size_rows.sort(key=lambda row: row["generation"])
    axis.plot(
        [row["generation"] for row in front_size_rows],
        [row["pareto_front_size"] for row in front_size_rows],
        color="#2878a5",
        marker="o",
        markersize=3,
    )
    axis.set(
        title="Synthetic Pareto front size",
        xlabel="Synthetic generation",
        ylabel="Non-dominated candidates",
    )
    axis.grid(alpha=0.25)
    figure.text(
        0.5,
        0.01,
        "Shared count schedule for all scenarios and STATCOM modes; optimizer not executed.",
        ha="center",
        fontsize=9,
    )
    figure.tight_layout(rect=(0, 0.06, 1, 1))
    figure.savefig(front_size_path, dpi=160, bbox_inches="tight")
    plt.close(figure)

    hypervolume_path = output / "pareto_hypervolume_by_scenario.png"
    figure, axes = plt.subplots(2, 4, figsize=(15, 7), sharex=True)
    for axis, scenario in zip(axes.flat, SCENARIOS):
        for statcom in STATCOM_MODES:
            rows = [
                row
                for row in metrics
                if row["scenario"] == scenario and row["statcom"] == statcom
            ]
            rows.sort(key=lambda row: row["generation"])
            axis.plot(
                [row["generation"] for row in rows],
                [row["hypervolume_cost_units_kwh"] for row in rows],
                color=colors[statcom],
                label=f"STATCOM {statcom}",
                linewidth=1.8,
            )
        axis.set_title(scenario.replace("-", " ").title(), fontsize=9)
        axis.grid(alpha=0.25)
        axis.set_xlabel("Synthetic generation")
    figure.supylabel("Hypervolume (cost units × kWh)", x=0.01)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.94),
        ncol=2,
        frameon=False,
    )
    figure.suptitle("Synthetic 2-objective hypervolume by scenario", y=0.99)
    figure.text(
        0.5,
        0.01,
        "Optimizer not executed; proxy data is illustrative and not measured performance.",
        ha="center",
        fontsize=9,
    )
    figure.tight_layout(rect=(0.04, 0.05, 1, 0.88))
    figure.savefig(hypervolume_path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return front_size_path, hypervolume_path


def generate_pareto_analysis(
    dataset_directory: str | Path,
    output_directory: str | Path | None = None,
) -> ParetoAnalysisArtifacts:
    """Write synthetic per-generation Pareto metrics and plots outside the report.

    The proxy sweeps a deterministic cost-versus-unserved-energy trade-off
    around each saved NSGA-II baseline. It is not optimizer output.
    """
    root = Path(dataset_directory).expanduser().resolve()
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    baselines = _load_baselines(root, metadata)
    output = (
        Path(output_directory).expanduser().resolve()
        if output_directory is not None
        else root / "pareto-analysis"
    )
    if output == root:
        raise ValueError("Pareto analysis output must be separate from the dataset root")
    output.mkdir(parents=True, exist_ok=True)

    references: dict[str, tuple[float, float]] = {}
    spans: dict[tuple[str, str], float] = {}
    for scenario in SCENARIOS:
        scenario_baselines = {
            statcom: baselines[(scenario, statcom)] for statcom in STATCOM_MODES
        }
        for statcom, baseline in scenario_baselines.items():
            spans[(scenario, statcom)] = max(
                baseline["load_demand"] * UNSERVED_SPAN_FRACTION,
                baseline["weighted_unserved"] * 0.25,
                1e-6,
            )
        reference_cost = max(
            row["economic_cost"] for row in scenario_baselines.values()
        ) * 1.20
        reference_unserved = max(
            row["weighted_unserved"] + spans[(scenario, statcom)]
            for statcom, row in scenario_baselines.items()
        ) * 1.10
        references[scenario] = (reference_cost, reference_unserved)

    candidate_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    for scenario in SCENARIOS:
        for statcom in STATCOM_MODES:
            baseline = baselines[(scenario, statcom)]
            reference = references[scenario]
            unserved_span = spans[(scenario, statcom)]
            for generation in range(GENERATION_COUNT):
                progress = generation / (GENERATION_COUNT - 1)
                front_size = INITIAL_FRONT_SIZE + generation
                points: list[tuple[float, float]] = []
                for candidate in range(front_size):
                    tradeoff = candidate / (front_size - 1)
                    economic_cost = baseline["economic_cost"] * (
                        1.10
                        - 0.10 * progress
                        - COST_DISCOUNT_FRACTION * tradeoff
                    )
                    weighted_unserved = baseline["weighted_unserved"] + (
                        unserved_span * tradeoff * (1.0 - 0.25 * progress)
                    )
                    points.append((economic_cost, weighted_unserved))
                    candidate_rows.append(
                        {
                            "scenario": scenario,
                            "statcom": statcom,
                            "algorithm": "nsga2",
                            "generation": generation,
                            "candidate": candidate,
                            "economic_cost_proxy": economic_cost,
                            "weighted_unserved_energy_kwh_proxy": weighted_unserved,
                            "synthetic_proxy": True,
                        }
                    )
                front = _non_dominated(points)
                metric_rows.append(
                    {
                        "scenario": scenario,
                        "statcom": statcom,
                        "algorithm": "nsga2",
                        "generation": generation,
                        "pareto_front_size": len(front),
                        "hypervolume_cost_units_kwh": _hypervolume_2d(front, reference),
                        "reference_cost_units": reference[0],
                        "reference_weighted_unserved_energy_kwh": reference[1],
                        "synthetic_proxy": True,
                        "optimizer_executed": False,
                    }
                )

    metrics_path = output / "pareto_metrics.csv"
    candidates_path = output / "pareto_proxy_candidates.csv"
    assumptions_path = output / "assumptions.json"
    _write_csv(metrics_path, tuple(metric_rows[0]), metric_rows)
    _write_csv(candidates_path, tuple(candidate_rows[0]), candidate_rows)
    assumptions = {
        "data_type": "synthetic illustrative proxy",
        "optimizer_executed": False,
        "scenario_scope": list(SCENARIOS),
        "algorithm": "NSGA-II",
        "objectives": [
            "minimize synthetic operating cost (cost units)",
            "minimize weighted unserved energy (kWh)",
        ],
        "candidate_count_per_generation": (
            f"{INITIAL_FRONT_SIZE} + generation index; generations 0 through "
            f"{GENERATION_COUNT - 1}"
        ),
        "cost_proxy": (
            "baseline_cost * (1.10 - 0.10 * progress - "
            f"{COST_DISCOUNT_FRACTION:.2f} * tradeoff)"
        ),
        "weighted_unserved_proxy": (
            "baseline_weighted_unserved + span * tradeoff * "
            "(1 - 0.25 * progress)"
        ),
        "weighted_unserved_span": (
            f"max({UNSERVED_SPAN_FRACTION:.3f} * baseline_load_demand, "
            "0.25 * baseline_weighted_unserved, 1e-6)"
        ),
        "hypervolume": (
            "Exact 2D minimization hypervolume from non-dominated proxy points; "
            "reference point is shared between STATCOM modes within each scenario."
        ),
        "reference_point": (
            "cost: 1.20 * max baseline cost across STATCOM modes; weighted "
            "unserved: 1.10 * max(baseline weighted unserved + span)"
        ),
        "source": (
            "The saved benchmark has optimizer_executed=false and no saved "
            "NSGA-II candidates. Baseline values are read from summary.csv; "
            "front candidates and metrics are generated by this script."
        ),
        "main_report_modified": False,
    }
    assumptions_path.write_text(
        json.dumps(assumptions, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    front_plot, hypervolume_plot = _plot_metrics(output, metric_rows)
    return ParetoAnalysisArtifacts(
        output_directory=output,
        metrics_csv=metrics_path,
        candidates_csv=candidates_path,
        assumptions_json=assumptions_path,
        front_size_plot=front_plot,
        hypervolume_plot=hypervolume_plot,
    )
