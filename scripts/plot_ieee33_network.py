"""Draw the IEEE-33 benchmark network with constant load and source data.

The diagram shows the 33 buses, the 32 radial branches, the five normally-open
tie branches, and the constant device ratings at each bus.  Scenario-dependent
quantities (load multipliers, initial battery SOC, renewable/grid availability,
outage timing, grid import caps, and STATCOM on/off state) are deliberately
omitted.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import sysconfig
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
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

# Fixed schematic layout (schematic coordinates, not geographic).
BUS_POSITIONS: dict[int, tuple[float, float]] = {}
for _bus in range(1, 19):
    BUS_POSITIONS[_bus] = (2.0 + 1.25 * (_bus - 1), 0.0)
BUS_POSITIONS.update(
    {
        19: (3.25, -2.0),
        20: (1.90, -3.3),
        21: (0.55, -3.3),
        22: (-0.80, -3.3),
        23: (4.50, -2.0),
        24: (5.80, -3.3),
        25: (7.10, -3.3),
        26: (8.25, -2.0),
        27: (9.55, -3.3),
        28: (10.85, -3.3),
        29: (12.15, -3.3),
        30: (13.45, -3.3),
        31: (14.75, -3.3),
        32: (16.05, -3.3),
        33: (17.35, -3.3),
    }
)

LOAD_BOX_POSITIONS = {
    "hospital-1": (3.25, 1.85),
    "industrial-1": (9.85, 1.85),
    "industrial-2": (18.55, 1.85),
    "hospital-2": (23.45, 1.85),
    "industrial-3": (0.25, -5.0),
    "commercial-1": (4.30, -5.0),
    "residential-1": (12.15, -5.0),
    "residential-2": (17.35, -5.0),
}

SOURCE_BOX_POSITIONS = {
    "grid": (0.8, 0.95),
    "pv-1": (6.35, 1.85),
    "pv-2": (15.15, 1.85),
    "wind-1": (8.35, -5.0),
    "wind-2": (16.75, -2.0),
    "battery-1": (6.25, -6.45),
    "battery-2": (14.15, -1.75),
    "statcom": (23.45, -1.95),
}

TIE_CURVATURE = {
    frozenset((8, 21)): -0.18,
    frozenset((9, 15)): 0.45,
    frozenset((12, 22)): -0.08,
    frozenset((18, 33)): 0.16,
    frozenset((25, 29)): -0.35,
}

# Multiply every text size by this factor (2.0 doubles all diagram fonts).
FONT_SCALE = 2.0

STYLES = {
    "load": {"facecolor": "#fdecea", "edgecolor": "#a93226"},
    "pv": {"facecolor": "#fff8dc", "edgecolor": "#a67c00"},
    "wind": {"facecolor": "#e6f7fb", "edgecolor": "#1f7a8c"},
    "battery": {"facecolor": "#e8f5e9", "edgecolor": "#2e7d32"},
    "grid": {"facecolor": "#eceff1", "edgecolor": "#263238"},
    "statcom": {"facecolor": "#f3e5f5", "edgecolor": "#6a1b9a"},
}


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _classify_branches(
    branch_rows: list[dict[str, str]],
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Use union-find to separate the radial tree from normally-open tie lines."""
    parent = {bus: bus for bus in range(1, 34)}

    def find(bus: int) -> int:
        while parent[bus] != bus:
            parent[bus] = parent[parent[bus]]
            bus = parent[bus]
        return bus

    radial: list[dict[str, str]] = []
    ties: list[dict[str, str]] = []
    for row in sorted(branch_rows, key=lambda item: int(item["branch_id"].split("_")[1])):
        left, right = int(row["from_bus"]), int(row["to_bus"])
        root_left, root_right = find(left), find(right)
        if root_left == root_right:
            ties.append(row)
        else:
            parent[root_left] = root_right
            radial.append(row)
    return radial, ties


def _add_box(
    axis: Any,
    text: str,
    target: tuple[float, float],
    box_position: tuple[float, float],
    style: dict[str, str],
    *,
    fontsize: float = 7.0 * FONT_SCALE,
) -> None:
    axis.annotate(
        text,
        xy=target,
        xytext=box_position,
        ha="center",
        va="center",
        fontsize=fontsize,
        linespacing=1.15,
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": style["facecolor"],
            "edgecolor": style["edgecolor"],
            "linewidth": 1.25,
            "alpha": 0.97,
        },
        arrowprops={
            "arrowstyle": "-",
            "color": "#5b6770",
            "linewidth": 0.85,
            "shrinkA": 3,
            "shrinkB": 4,
        },
        zorder=6,
    )


def generate_network_diagram(
    dataset_dir: Path,
    output_path: Path,
    *,
    dpi: int = 220,
) -> Path:
    configuration = json.loads((dataset_dir / "configuration.json").read_text(encoding="utf-8"))
    branch_rows = _read_csv(dataset_dir / "branch_ratings.csv")
    if not branch_rows:
        raise ValueError("branch_ratings.csv contains no branches")
    radial_branches, tie_branches = _classify_branches(branch_rows)

    figure, axis = plt.subplots(figsize=(42, 23))

    # Normally-open tie branches.
    for branch in tie_branches:
        left, right = int(branch["from_bus"]), int(branch["to_bus"])
        curvature = TIE_CURVATURE.get(frozenset((left, right)), 0.0)
        arc = FancyArrowPatch(
            BUS_POSITIONS[left],
            BUS_POSITIONS[right],
            arrowstyle="-",
            connectionstyle=f"arc3,rad={curvature}",
            linestyle=(0, (5, 3)),
            linewidth=1.35,
            color="#6f7f8f",
            alpha=0.9,
            zorder=1,
        )
        axis.add_patch(arc)

    # Radial in-service branches.
    for branch in radial_branches:
        left, right = int(branch["from_bus"]), int(branch["to_bus"])
        x_left, y_left = BUS_POSITIONS[left]
        x_right, y_right = BUS_POSITIONS[right]
        axis.plot(
            [x_left, x_right],
            [y_left, y_right],
            color="#254b6d",
            linewidth=2.2,
            solid_capstyle="round",
            zorder=2,
        )

    # Bus dots and bus numbers.
    for bus, (x_pos, y_pos) in BUS_POSITIONS.items():
        axis.scatter(
            [x_pos],
            [y_pos],
            s=95,
            facecolor="white",
            edgecolor="#111111",
            linewidth=1.35,
            zorder=4,
        )
        offset_y = 0.27 if bus <= 18 else -0.34
        axis.text(
            x_pos,
            y_pos + offset_y,
            str(bus),
            fontsize=7.6 * FONT_SCALE,
            fontweight="bold",
            ha="center",
            va="center",
            color="#111111",
            zorder=5,
        )

    # Constant load data.
    for load in configuration["loads"]:
        load_id = load["id"]
        bus = int(load["bus"])
        text = f"{load_id}\n{load['kw']} kW, {load['kvar']} kvar\npriority {load['priority']}"
        _add_box(
            axis,
            text,
            BUS_POSITIONS[bus],
            LOAD_BOX_POSITIONS[load_id],
            STYLES["load"],
        )

    # Constant source data.
    grid_target = BUS_POSITIONS[1]
    _add_box(
        axis,
        "Utility grid\nslack / reference",
        grid_target,
        SOURCE_BOX_POSITIONS["grid"],
        STYLES["grid"],
    )
    for source in configuration["pv"]:
        bus = int(source["bus"])
        _add_box(
            axis,
            f"{source['id']} PV\n{source['capacity_kw']} kW",
            BUS_POSITIONS[bus],
            SOURCE_BOX_POSITIONS[source["id"]],
            STYLES["pv"],
        )
    for source in configuration["wind"]:
        bus = int(source["bus"])
        _add_box(
            axis,
            f"{source['id']} wind\n{source['capacity_kw']} kW",
            BUS_POSITIONS[bus],
            SOURCE_BOX_POSITIONS[source["id"]],
            STYLES["wind"],
        )
    for battery in configuration["batteries"]:
        bus = int(battery["bus"])
        battery_id = battery["id"]
        discharge_limit = 180 if battery_id == "battery-1" else 150
        _add_box(
            axis,
            f"{battery_id} battery\n"
            f"{battery['capacity_kwh']} kWh\n"
            f"{discharge_limit} kW max discharge\n"
            "SOC 0.20–0.90",
            BUS_POSITIONS[bus],
            SOURCE_BOX_POSITIONS[battery_id],
            STYLES["battery"],
        )
    statcom = configuration["statcom"]
    statcom_bus = int(statcom["bus"])
    statcom_kvar = float(statcom["rated_reactive_power_kvar"])
    _add_box(
        axis,
        f"STATCOM\n{statcom_kvar:.0f} kvar",
        BUS_POSITIONS[statcom_bus],
        SOURCE_BOX_POSITIONS["statcom"],
        STYLES["statcom"],
    )

    # Legend.
    legend_handles = [
        Line2D([0], [0], color="#254b6d", linewidth=2.2, label="Radial branch (in service)"),
        Line2D(
            [0],
            [0],
            color="#6f7f8f",
            linewidth=1.35,
            linestyle=(0, (5, 3)),
            label="Normally-open tie branch",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="white",
            markeredgecolor="#111111",
            markersize=8,
            label="Bus",
        ),
        Line2D(
            [0],
            [0],
            marker="s",
            color="none",
            markerfacecolor=STYLES["load"]["facecolor"],
            markeredgecolor=STYLES["load"]["edgecolor"],
            markersize=10,
            label="Load (constant rating)",
        ),
        Line2D(
            [0],
            [0],
            marker="s",
            color="none",
            markerfacecolor=STYLES["pv"]["facecolor"],
            markeredgecolor=STYLES["pv"]["edgecolor"],
            markersize=10,
            label="Solar PV",
        ),
        Line2D(
            [0],
            [0],
            marker="s",
            color="none",
            markerfacecolor=STYLES["wind"]["facecolor"],
            markeredgecolor=STYLES["wind"]["edgecolor"],
            markersize=10,
            label="Wind",
        ),
        Line2D(
            [0],
            [0],
            marker="s",
            color="none",
            markerfacecolor=STYLES["battery"]["facecolor"],
            markeredgecolor=STYLES["battery"]["edgecolor"],
            markersize=10,
            label="Battery storage",
        ),
        Line2D(
            [0],
            [0],
            marker="s",
            color="none",
            markerfacecolor=STYLES["grid"]["facecolor"],
            markeredgecolor=STYLES["grid"]["edgecolor"],
            markersize=10,
            label="Utility grid",
        ),
        Line2D(
            [0],
            [0],
            marker="s",
            color="none",
            markerfacecolor=STYLES["statcom"]["facecolor"],
            markeredgecolor=STYLES["statcom"]["edgecolor"],
            markersize=10,
            label="STATCOM",
        ),
    ]
    axis.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.005),
        ncol=5,
        fontsize=8.5 * FONT_SCALE,
        frameon=True,
        facecolor="white",
        edgecolor="#cfd8dc",
    )

    axis.set_title(
        "IEEE 33-bus synthetic benchmark network — constant load and source data",
        fontsize=16 * FONT_SCALE,
        fontweight="bold",
        pad=14,
    )
    axis.text(
        0.5,
        -0.072,
        "Only constant device ratings are shown. Scenario-dependent quantities are omitted:\n"
        "load/reactive multipliers, initial battery SOC, renewable and grid availability,\n"
        "outage timing, grid import caps, and STATCOM on/off state.\n"
        "Branch ampacities are synthetic assumptions, not IEEE reference ratings. "
        "This is a schematic topology, not a geographic map.",
        transform=axis.transAxes,
        ha="center",
        va="top",
        fontsize=8.5 * FONT_SCALE,
        color="#37474f",
    )
    axis.set_xlim(-3.0, 27.0)
    axis.set_ylim(-9.2, 4.0)
    axis.set_aspect("equal", adjustable="box")
    axis.axis("off")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(figure)
    return output_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Create a schematic dot diagram of the IEEE-33 benchmark network with "
            "constant load and source details."
        )
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=REPOSITORY_ROOT / "results" / "synthetic-benchmark",
        help="benchmark dataset directory containing configuration.json and branch_ratings.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="output PNG path (default: <dataset-dir>/plots/ieee33_network_diagram.png)",
    )
    parser.add_argument("--dpi", type=int, default=220)
    args = parser.parse_args(argv)

    dataset_dir = args.dataset_dir.expanduser().resolve()
    output_path = (
        args.output.expanduser().resolve()
        if args.output
        else dataset_dir / "plots" / "ieee33_network_diagram.png"
    )
    try:
        saved = generate_network_diagram(dataset_dir, output_path, dpi=args.dpi)
    except (OSError, ValueError, KeyError) as error:
        print(f"Could not draw network diagram: {error}", file=sys.stderr)
        return 2
    print(saved)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
