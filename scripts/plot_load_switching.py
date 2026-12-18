"""Plot load-switching timelines with a total-demand background colour map.

For each selected scenario, loads are ordered on the y axis (highest priority
first) and time in minutes on the x axis.  Each contiguous period in which a
load is available is drawn as a solid horizontal line from the first on step
through the step immediately before it switches off.  The full chart area is
shaded translucently according to the total active demand at each instant.

Demand is read from the benchmark aggregate ``timeseries.csv`` (scenario load
multipliers already applied by the benchmark) for the rule-based controller,
STATCOM off.  Switching intervals are read independently from the frozen
``load_switching.csv`` input.  All EMS variants in this benchmark have identical
physical dispatch, so the choice of reference variant does not affect demand.
"""

from __future__ import annotations

import argparse
import csv
import sys
import sysconfig
from collections import defaultdict
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
VERSION = f"python{sys.version_info.major}.{sys.version_info.minor}"
for _import_path in (
    REPOSITORY_ROOT / "src",
    REPOSITORY_ROOT / ".venv" / "lib" / VERSION / "site-packages",
    Path(sysconfig.get_paths()["purelib"]),
):
    if _import_path.is_dir() and str(_import_path) not in sys.path:
        sys.path.insert(0, str(_import_path))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

DEFAULT_SCENARIOS = (
    "normal",
    "high-demand",
    "excess-renewable",
    "grid-outage-islanding",
    "battery-depletion",
    "network-voltage-constraints",
    "line-overload",
    "reactive-shortage",
)

LOAD_ORDER = (
    "hospital-1",
    "hospital-2",
    "industrial-1",
    "industrial-2",
    "industrial-3",
    "commercial-1",
    "residential-1",
    "residential-2",
)

FALLBACK_BUS = {
    "hospital-1": 2,
    "hospital-2": 18,
    "industrial-1": 7,
    "industrial-2": 14,
    "industrial-3": 21,
    "commercial-1": 24,
    "residential-1": 29,
    "residential-2": 33,
}


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _truth(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


def _switching_rows(rows: list[dict[str, str]], scenario: str) -> list[dict[str, str]]:
    selected = [row for row in rows if row.get("scenario") == scenario]
    if not selected:
        raise ValueError(f"No load_switching rows for scenario {scenario!r}")
    return selected


def _load_intervals(
    rows: list[dict[str, str]],
    load_ids: tuple[str, ...],
) -> dict[str, list[tuple[float, float]]]:
    """Return contiguous [start, end_exclusive) on-intervals per load in steps."""
    availability: dict[str, list[tuple[int, bool]]] = defaultdict(list)
    for row in rows:
        availability[row["load_id"]].append((int(row["step"]), _truth(row["available"])))
    intervals: dict[str, list[tuple[float, float]]] = {}
    for load_id in load_ids:
        samples = sorted(availability.get(load_id, []))
        if not samples:
            intervals[load_id] = []
            continue
        runs: list[tuple[float, float]] = []
        start: int | None = None
        last_step = samples[-1][0]
        for step, is_on in samples:
            if is_on and start is None:
                start = step
            elif not is_on and start is not None:
                runs.append((float(start), float(step)))
                start = None
        if start is not None:
            runs.append((float(start), float(last_step + 1)))
        intervals[load_id] = runs
    return intervals


def _total_demand_by_scenario(
    timeseries_rows: list[dict[str, str]],
) -> dict[str, dict[int, float]]:
    """Read scenario total demand (kW) from the reference rule-based/off run."""
    demand: dict[str, dict[int, float]] = defaultdict(dict)
    for row in timeseries_rows:
        if row.get("controller") != "rule-based" or row.get("statcom") != "off":
            continue
        demand[row["scenario"]][int(row["step"])] = float(row["load_kw"])
    return demand


def _load_labels(rows: list[dict[str, str]]) -> dict[str, str]:
    bus_by_load = dict(FALLBACK_BUS)
    for row in rows:
        try:
            bus_by_load[row["load_id"]] = int(row["bus"])
        except (KeyError, TypeError, ValueError):
            continue
    return {load_id: f"{load_id} (bus {bus_by_load.get(load_id, '?')})" for load_id in LOAD_ORDER}


def _preferred_load_order(rows: list[dict[str, str]]) -> tuple[str, ...]:
    available = {row["load_id"] for row in rows}
    ordered = tuple(load_id for load_id in LOAD_ORDER if load_id in available)
    extras = tuple(sorted(available - set(ordered)))
    return ordered + extras


def _draw_switching_chart(
    axis: Any,
    scenario: str,
    intervals: dict[str, list[tuple[float, float]]],
    demand: list[float],
    load_ids: tuple[str, ...],
    labels: dict[str, str],
    cmap: Any,
    norm: Normalize,
    n_steps: int,
    *,
    show_xlabel: bool,
    show_ylabel: bool,
    line_color: str = "#16324f",
    background_alpha: float = 0.35,
) -> None:
    demand_grid = np.tile(np.asarray(demand, dtype=float), (len(load_ids), 1))
    axis.pcolormesh(
        np.arange(n_steps + 1),
        np.arange(len(load_ids) + 1) - 0.5,
        demand_grid,
        shading="flat",
        cmap=cmap,
        norm=norm,
        alpha=background_alpha,
        zorder=0,
    )
    for row_index, load_id in enumerate(load_ids):
        for start, end in intervals[load_id]:
            axis.plot(
                [start, end],
                [row_index, row_index],
                color=line_color,
                linewidth=4.0,
                solid_capstyle="butt",
                zorder=3,
            )
    axis.set_xlim(0, n_steps)
    axis.set_ylim(-0.5, len(load_ids) - 0.5)
    axis.invert_yaxis()
    axis.set_yticks(range(len(load_ids)))
    axis.set_yticklabels([labels[load_id] for load_id in load_ids], fontsize=8.5)
    if show_ylabel:
        axis.set_ylabel("Load")
    if show_xlabel:
        axis.set_xlabel("Time (minutes)")
    axis.set_title(f"{scenario} — load switching", fontsize=10)
    axis.set_axisbelow(True)
    axis.grid(axis="x", color="white", linewidth=0.6, alpha=0.7, zorder=1)
    axis.grid(axis="y", color="white", linewidth=0.4, alpha=0.5, zorder=1)
    axis.text(
        0.99,
        0.98,
        f"peak demand {max(demand):.0f} kW",
        transform=axis.transAxes,
        ha="right",
        va="top",
        fontsize=8,
        bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none", "pad": 1.5},
    )


def generate_load_switching_plots(
    dataset_dir: Path,
    output_dir: Path,
    scenarios: tuple[str, ...],
    *,
    dpi: int = 200,
) -> list[Path]:
    switching_path = dataset_dir / "load_switching.csv"
    timeseries_path = dataset_dir / "timeseries.csv"
    if not switching_path.is_file():
        raise FileNotFoundError(f"Missing {switching_path}")
    if not timeseries_path.is_file():
        raise FileNotFoundError(f"Missing {timeseries_path}")

    switching_rows = _read_csv(switching_path)
    demand_by_scenario = _total_demand_by_scenario(_read_csv(timeseries_path))
    output_dir.mkdir(parents=True, exist_ok=True)

    prepared: dict[str, dict[str, Any]] = {}
    for scenario in scenarios:
        rows = _switching_rows(switching_rows, scenario)
        load_ids = _preferred_load_order(rows)
        intervals = _load_intervals(rows, load_ids)
        by_step = demand_by_scenario.get(scenario, {})
        if not by_step:
            raise ValueError(f"No reference total demand found for {scenario!r}")
        n_steps = max(max(step for step in by_step), max(int(r["step"]) for r in rows)) + 1
        demand = [by_step.get(step, 0.0) for step in range(n_steps)]
        prepared[scenario] = {
            "intervals": intervals,
            "demand": demand,
            "load_ids": load_ids,
            "labels": _load_labels(rows),
            "n_steps": n_steps,
        }

    cmap = plt.get_cmap("YlOrRd")
    saved: list[Path] = []

    # One figure per scenario with its own demand scale.
    for scenario in scenarios:
        data = prepared[scenario]
        demand = data["demand"]
        vmin, vmax = min(demand), max(demand)
        if vmax <= vmin:
            vmax = vmin + 1.0
        norm = Normalize(vmin=vmin, vmax=vmax)
        figure, axis = plt.subplots(figsize=(11, 4.8), constrained_layout=True)
        _draw_switching_chart(
            axis,
            scenario,
            data["intervals"],
            demand,
            data["load_ids"],
            data["labels"],
            cmap,
            norm,
            data["n_steps"],
            show_xlabel=True,
            show_ylabel=True,
        )
        scalar = ScalarMappable(norm=norm, cmap=cmap)
        scalar.set_array([])
        colorbar = figure.colorbar(scalar, ax=axis, pad=0.015, fraction=0.04)
        colorbar.set_label("Total active demand at instant (kW)")
        path = output_dir / f"load_switching_{scenario}.png"
        figure.savefig(path, dpi=dpi)
        plt.close(figure)
        saved.append(path)

    # Combined overview with a shared demand scale for cross-scenario comparison.
    all_demand = [value for data in prepared.values() for value in data["demand"]]
    shared_norm = Normalize(vmin=min(all_demand), vmax=max(all_demand))
    columns = 2
    rows = (len(scenarios) + columns - 1) // columns
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(15, 3.6 * rows),
        constrained_layout=True,
        squeeze=False,
    )
    for index, scenario in enumerate(scenarios):
        row, column = divmod(index, columns)
        axis = axes[row][column]
        data = prepared[scenario]
        _draw_switching_chart(
            axis,
            scenario,
            data["intervals"],
            data["demand"],
            data["load_ids"],
            data["labels"],
            cmap,
            shared_norm,
            data["n_steps"],
            show_xlabel=(row == rows - 1),
            show_ylabel=(column == 0),
        )
    for index in range(len(scenarios), rows * columns):
        row, column = divmod(index, columns)
        axes[row][column].set_visible(False)
    scalar = ScalarMappable(norm=shared_norm, cmap=cmap)
    scalar.set_array([])
    colorbar = figure.colorbar(
        scalar,
        ax=axes,
        orientation="horizontal",
        pad=0.02,
        fraction=0.03,
        aspect=50,
    )
    colorbar.set_label("Total active demand at instant (kW); shared scale across scenarios")
    figure.suptitle(
        "Load switching timelines — solid line: load available (on to off); "
        "background colour: total demand",
        fontsize=13,
    )
    path = output_dir / "load_switching_overview.png"
    figure.savefig(path, dpi=dpi)
    plt.close(figure)
    saved.append(path)
    return saved


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Plot load switching intervals with translucent total-demand background shading."
        )
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=REPOSITORY_ROOT / "results" / "synthetic-benchmark",
        help="benchmark dataset directory containing load_switching.csv and timeseries.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="output directory (default: <dataset-dir>/plots)",
    )
    parser.add_argument(
        "--scenario",
        nargs="+",
        choices=DEFAULT_SCENARIOS,
        default=list(DEFAULT_SCENARIOS),
        help="scenario(s) to plot (default: the eight report scenarios)",
    )
    parser.add_argument("--dpi", type=int, default=200)
    args = parser.parse_args(argv)

    dataset_dir = args.dataset_dir.expanduser().resolve()
    output_dir = (
        args.output_dir.expanduser().resolve() if args.output_dir else dataset_dir / "plots"
    )
    # Preserve order and remove duplicates.
    scenarios = tuple(dict.fromkeys(args.scenario))
    try:
        saved = generate_load_switching_plots(dataset_dir, output_dir, scenarios, dpi=args.dpi)
    except (OSError, ValueError, KeyError) as error:
        print(f"Could not plot load switching: {error}", file=sys.stderr)
        return 2
    for path in saved:
        print(path)
    print(f"Plots: {len(saved)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
