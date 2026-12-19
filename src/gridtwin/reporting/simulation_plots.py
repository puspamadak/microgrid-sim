"""Static plots regenerated from a persisted simulation run."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import matplotlib
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

matplotlib.use("Agg")


def _failure_note(axis: object, power_flow: pd.DataFrame) -> None:
    if power_flow.empty or "converged" not in power_flow:
        return
    failed = power_flow.loc[
        ~power_flow["converged"].astype(str).str.lower().eq("true"), "step"
    ].dropna().astype(int).tolist()
    if failed:
        axis.text(
            0.99,
            0.98,
            f"AC power flow failed at steps: {', '.join(map(str, failed))}",
            transform=axis.transAxes,
            ha="right",
            va="top",
            color="#a12a23",
            fontsize=8,
        )


def _empty_note(axis: object, message: str) -> None:
    axis.text(0.5, 0.5, message, transform=axis.transAxes, ha="center", va="center")


def _structured(value: object, field: str, default: Any) -> Any:
    if value is None or pd.isna(value):
        return default
    text = str(value).strip()
    if not text:
        return default
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        try:
            return ast.literal_eval(text)
        except (ValueError, SyntaxError) as error:
            raise ValueError(f"Invalid serialized value in {field}") from error


def _network_positions(bus_ids: list[int], line_rows: pd.DataFrame) -> dict[int, tuple[float, float]]:
    adjacency = {bus: set() for bus in bus_ids}
    for row in line_rows.itertuples(index=False):
        left, right = int(row.from_bus), int(row.to_bus)
        if left in adjacency and right in adjacency:
            adjacency[left].add(right)
            adjacency[right].add(left)
    depths: dict[int, int] = {}
    for root in ([1] if 1 in adjacency else []) + [
        bus for bus in bus_ids if bus != 1
    ]:
        if root in depths:
            continue
        depths[root] = 0
        queue = [root]
        while queue:
            current = queue.pop(0)
            for neighbor in sorted(adjacency[current]):
                if neighbor not in depths:
                    depths[neighbor] = depths[current] + 1
                    queue.append(neighbor)
    levels: dict[int, list[int]] = {}
    for bus, depth in depths.items():
        levels.setdefault(depth, []).append(bus)
    positions: dict[int, tuple[float, float]] = {}
    for depth, level_buses in levels.items():
        ordered = sorted(level_buses)
        center = (len(ordered) - 1) / 2
        for index, bus in enumerate(ordered):
            positions[bus] = (float(depth), center - index)
    return positions


def generate_simulation_plots(
    run_directory: str | Path,
    plot_names: set[str] | None = None,
) -> tuple[Path, ...]:
    """Regenerate per-run plots, optionally filtering by PNG filename stem."""

    import matplotlib.pyplot as plt
    import numpy as np

    run_path = Path(run_directory)
    series = pd.read_csv(run_path / "timeseries.csv")
    power_flow = pd.read_csv(run_path / "power_flow.csv")
    buses = pd.read_csv(run_path / "bus_voltages.csv")
    lines = pd.read_csv(run_path / "line_loadings.csv")
    config = json.loads((run_path / "configuration.json").read_text(encoding="utf-8"))
    loads = pd.read_csv(run_path / "load_results.csv")
    voltage_limits = config.get("voltage_limits_pu", (0.95, 1.05))
    minimum_voltage_pu = config.get("min_voltage_pu", voltage_limits[0])
    maximum_voltage_pu = config.get("max_voltage_pu", voltage_limits[1])
    line_loading_limit_percent = config.get("max_line_loading_pct", 100.0)
    output = run_path / "plots"
    output.mkdir(exist_ok=True)
    times = series["time_hours"]
    saved: list[Path] = []

    figure, axis = plt.subplots(figsize=(10, 5))
    for column, label in (
        ("load_kw", "Load"),
        ("pv_generation_kw", "PV"),
        ("wind_generation_kw", "Wind"),
        ("battery_power_kw", "Battery (discharge +)"),
    ):
        axis.plot(times, series[column], label=label)
    axis.plot(
        times,
        series["grid_import_kw"] - series["grid_export_kw"],
        label="Grid (import +)",
        linestyle="--",
    )
    axis.set(xlabel="Simulation time (h)", ylabel="Power (kW)", title="Microgrid power balance")
    axis.legend(loc="best")
    figure.tight_layout()
    path = output / "power_balance.png"
    if plot_names is None or path.stem in plot_names:
        figure.savefig(path, dpi=150)
    plt.close(figure)
    saved.append(path)

    figure, axis = plt.subplots(figsize=(10, 4))
    if series["battery_soc"].notna().any():
        axis.plot(times, series["battery_soc"], color="#246b57", label="Battery SOC")
        battery = config.get("battery")
        if battery:
            axis.axhline(battery["min_soc"], color="#a12a23", linestyle="--", label="Minimum SOC")
            axis.axhline(battery["max_soc"], color="#a12a23", linestyle="--", label="Maximum SOC")
        axis.set_ylim(0, 1)
        axis.legend(loc="best")
    else:
        _empty_note(axis, "No battery SOC series in this run")
    axis.set(xlabel="Simulation time (h)", ylabel="State of charge (fraction)", title="Battery state of charge")
    figure.tight_layout()
    path = output / "battery_soc.png"
    if plot_names is None or path.stem in plot_names:
        figure.savefig(path, dpi=150)
    plt.close(figure)
    saved.append(path)

    figure, axis = plt.subplots(figsize=(10, 5))
    if not buses.empty:
        for bus, values in buses.groupby("bus", sort=True):
            axis.plot(values["time_hours"], values["voltage_pu"], linewidth=0.8, label=f"Bus {int(bus)}")
        axis.axhline(minimum_voltage_pu, color="#a12a23", linestyle="--", label="Voltage limits")
        axis.axhline(maximum_voltage_pu, color="#a12a23", linestyle="--")
        axis.legend(ncol=3, fontsize=7, loc="center left", bbox_to_anchor=(1, 0.5))
    else:
        _empty_note(axis, "No converged AC power-flow snapshots")
    _failure_note(axis, power_flow)
    axis.set(xlabel="Simulation time (h)", ylabel="Voltage magnitude (pu)", title="Bus voltage profiles")
    figure.tight_layout()
    path = output / "bus_voltage_profiles.png"
    if plot_names is None or path.stem in plot_names:
        figure.savefig(path, dpi=150)
    plt.close(figure)
    saved.append(path)

    step_count = len(series)
    bus_count = 33
    heatmap = np.full((bus_count, step_count), np.nan)
    if not buses.empty:
        for row in buses.itertuples(index=False):
            heatmap[int(row.bus) - 1, int(row.step)] = float(row.voltage_pu)
    figure, axis = plt.subplots(figsize=(10, 6))
    image = axis.imshow(
        np.ma.masked_invalid(heatmap),
        aspect="auto",
        interpolation="nearest",
        origin="lower",
        extent=(-0.5, step_count - 0.5, 0.5, bus_count + 0.5),
        vmin=minimum_voltage_pu,
        vmax=maximum_voltage_pu,
        cmap="viridis",
    )
    figure.colorbar(image, ax=axis, label="Voltage magnitude (pu)")
    axis.set(xlabel="Time step", ylabel="Bus", title="Bus voltage heatmap")
    _failure_note(axis, power_flow)
    figure.tight_layout()
    path = output / "bus_voltage_heatmap.png"
    if plot_names is None or path.stem in plot_names:
        figure.savefig(path, dpi=150)
    plt.close(figure)
    saved.append(path)

    figure, (active_axis, reactive_axis) = plt.subplots(2, 1, sharex=True, figsize=(10, 6))
    if not power_flow.empty:
        active_axis.plot(power_flow["time_hours"], power_flow["active_losses_kw"], marker=".")
        reactive_axis.plot(power_flow["time_hours"], power_flow["reactive_losses_kvar"], marker=".")
    else:
        _empty_note(active_axis, "No AC power-flow results in this run")
    active_axis.set_ylabel("Active losses (kW)")
    reactive_axis.set_ylabel("Reactive losses (kvar)")
    reactive_axis.set_xlabel("Simulation time (h)")
    active_axis.set_title("Network power-flow losses")
    _failure_note(active_axis, power_flow)
    figure.tight_layout()
    path = output / "network_losses.png"
    if plot_names is None or path.stem in plot_names:
        figure.savefig(path, dpi=150)
    plt.close(figure)
    saved.append(path)

    figure, axis = plt.subplots(figsize=(10, 4))
    if not power_flow.empty and power_flow["maximum_line_loading_percent"].notna().any():
        axis.plot(
            power_flow["time_hours"],
            power_flow["maximum_line_loading_percent"],
            marker=".",
            label="Maximum thermal loading",
        )
        axis.axhline(
            line_loading_limit_percent,
            color="#a12a23",
            linestyle="--",
            label="Configured thermal limit",
        )
        axis.legend(loc="best")
    else:
        _empty_note(axis, "Thermal loading unavailable: no valid branch current ratings")
    axis.set(
        xlabel="Simulation time (h)",
        ylabel="Thermal loading (%)",
        title="Maximum thermal loading (rated branches only)",
    )
    _failure_note(axis, power_flow)
    figure.tight_layout()
    path = output / "maximum_line_loading.png"
    if plot_names is None or path.stem in plot_names:
        figure.savefig(path, dpi=150)
    plt.close(figure)
    saved.append(path)

    figure, axis = plt.subplots(figsize=(10, 4))
    axis.plot(times, series["renewable_curtailment_kw"], label="Renewable curtailment")
    axis.plot(times, series["unserved_load_kw"], label="Unserved load")
    axis.set(xlabel="Simulation time (h)", ylabel="Power (kW)", title="Curtailment and unserved load")
    axis.legend(loc="best")
    figure.tight_layout()
    path = output / "curtailment_unserved.png"
    if plot_names is None or path.stem in plot_names:
        figure.savefig(path, dpi=150)
    plt.close(figure)
    saved.append(path)

    figure, axis = plt.subplots(figsize=(10, 4))
    axis.plot(times, series["grid_import_kw"], label="Grid import")
    axis.plot(times, series["grid_export_kw"], label="Grid export")
    axis.set(
        xlabel="Simulation time (h)",
        ylabel="Power (kW)",
        title="Grid import and export",
    )
    axis.legend(loc="best")
    figure.tight_layout()
    path = output / "grid_import_export.png"
    if plot_names is None or path.stem in plot_names:
        figure.savefig(path, dpi=150)
    plt.close(figure)
    saved.append(path)

    figure, axis = plt.subplots(figsize=(10, 5))
    served_by_load: dict[str, list[float]] = {}
    for row in series.itertuples(index=False):
        values = _structured(row.load_served_fraction, "load_served_fraction", {})
        if not isinstance(values, dict):
            raise TypeError("load_served_fraction must contain a mapping")
        for load_id in set(served_by_load) | set(values):
            served_by_load.setdefault(load_id, []).append(values.get(load_id, 1.0))
    for load_id, values in sorted(served_by_load.items()):
        axis.plot(times, values, marker=".", label=load_id)
    if not served_by_load:
        _empty_note(axis, "No per-load service fractions in this run")
    else:
        axis.legend(loc="best")
    axis.set(
        xlabel="Simulation time (h)",
        ylabel="Served fraction",
        ylim=(0, 1.05),
        title="Per-load served fraction",
    )
    figure.tight_layout()
    path = output / "per_load_served_fraction.png"
    if plot_names is None or path.stem in plot_names:
        figure.savefig(path, dpi=150)
    plt.close(figure)
    saved.append(path)

    figure, axis = plt.subplots(figsize=(10, 5))
    unserved_history: dict[str, list[float]] = {}
    if (
        not loads.empty
        and {"load_id", "step", "time_hours", "unserved_active_power_kw"} <= set(loads)
    ):
        timestep_hours = config["timestep_minutes"] / 60
        for load_id, values in loads.groupby("load_id", sort=True):
            values = values.sort_values("step")
            cumulative = (
                pd.to_numeric(values["unserved_active_power_kw"], errors="coerce")
                .fillna(0.0)
                .cumsum()
                * timestep_hours
            )
            unserved_history[str(load_id)] = cumulative.tolist()
            axis.plot(
                values["time_hours"],
                cumulative,
                marker=".",
                label=str(load_id),
            )
    else:
        cumulative_unserved: dict[str, float] = {}
        for row in series.itertuples(index=False):
            values = _structured(row.load_shedding_kw, "load_shedding_kw", {})
            if not isinstance(values, dict):
                raise TypeError("load_shedding_kw must contain a per-load mapping")
            for load_id in set(unserved_history) | set(values):
                cumulative_unserved[load_id] = (
                    cumulative_unserved.get(load_id, 0.0)
                    + values.get(load_id, 0.0) * config["timestep_minutes"] / 60
                )
                unserved_history.setdefault(load_id, []).append(cumulative_unserved[load_id])
        for load_id, values in sorted(unserved_history.items()):
            axis.plot(times, values, marker=".", label=load_id)
    if not unserved_history:
        _empty_note(axis, "No per-load shedding data in this run")
    else:
        axis.legend(loc="best")
    axis.set(
        xlabel="Simulation time (h)",
        ylabel="Cumulative unserved energy (kWh)",
        title="Per-load unserved energy",
    )
    figure.tight_layout()
    path = output / "per_load_unserved_energy.png"
    if plot_names is None or path.stem in plot_names:
        figure.savefig(path, dpi=150)
    plt.close(figure)
    saved.append(path)

    figure, axis = plt.subplots(figsize=(10, 5))
    if not lines.empty and lines["loading_percent"].notna().any():
        for line, values in lines.groupby("line", sort=True):
            values = values.loc[values["loading_percent"].notna()]
            if values.empty:
                continue
            axis.plot(
                values["time_hours"],
                values["loading_percent"],
                linewidth=0.8,
                label=f"Line {line}",
            )
        axis.axhline(
            line_loading_limit_percent,
            color="#a12a23",
            linestyle="--",
            label="Thermal limit",
        )
        axis.legend(ncol=3, fontsize=7, loc="center left", bbox_to_anchor=(1, 0.5))
    else:
        _empty_note(axis, "Thermal loading unavailable: no valid branch current ratings")
    axis.set(
        xlabel="Simulation time (h)",
        ylabel="Thermal loading (%)",
        title="Branch thermal loading (rated branches only)",
    )
    figure.tight_layout()
    path = output / "branch_loading.png"
    if plot_names is None or path.stem in plot_names:
        figure.savefig(path, dpi=150)
    plt.close(figure)
    saved.append(path)

    figure, axis = plt.subplots(figsize=(10, 5))
    if not lines.empty and "current_a" in lines and lines["current_a"].notna().any():
        monitored = (
            lines.groupby("line")["current_a"]
            .max()
            .sort_values(ascending=False)
            .head(8)
            .index
        )
        for line in monitored:
            values = lines.loc[lines["line"] == line]
            axis.plot(
                values["time_hours"],
                values["current_a"],
                linewidth=0.9,
                label=f"Branch {line}",
            )
        axis.legend(ncol=2, fontsize=7, loc="best")
    else:
        _empty_note(axis, "Branch current measurements unavailable")
    axis.set(
        xlabel="Simulation time (h)",
        ylabel="Actual branch current magnitude (A)",
        title="Branch current magnitude (top 8 observed)",
    )
    figure.tight_layout()
    path = output / "branch_currents.png"
    if plot_names is None or path.stem in plot_names:
        figure.savefig(path, dpi=150)
    plt.close(figure)
    saved.append(path)

    figure, axis = plt.subplots(figsize=(10, 5))
    if (
        not lines.empty
        and "relative_current_utilization_percent" in lines
        and lines["relative_current_utilization_percent"].notna().any()
    ):
        monitored = (
            lines.groupby("line")["current_a"]
            .max()
            .sort_values(ascending=False)
            .head(8)
            .index
        )
        for line in monitored:
            values = lines.loc[lines["line"] == line]
            axis.plot(
                values["time_hours"],
                values["relative_current_utilization_percent"],
                linewidth=0.9,
                label=f"Branch {line}",
            )
        axis.legend(ncol=2, fontsize=7, loc="best")
    else:
        _empty_note(axis, "Relative current utilization unavailable")
    axis.set(
        xlabel="Simulation time (h)",
        ylabel="Relative Current Utilization (%)",
        title="Relative Current Utilization (normalized per snapshot)",
    )
    figure.tight_layout()
    path = output / "relative_current_utilization.png"
    if plot_names is None or path.stem in plot_names:
        figure.savefig(path, dpi=150)
    plt.close(figure)
    saved.append(path)

    figure, axis = plt.subplots(figsize=(10, 4))
    reactive_columns = (
        ("pv_reactive_kvar", "PV"),
        ("wind_reactive_kvar", "Wind"),
        ("battery_reactive_kvar", "Battery"),
    )
    for column, label in reactive_columns:
        if column in series:
            axis.plot(times, series[column], label=label)
    statcom_values = [
        _structured(value, "statcom_reactive_kvar", {})
        for value in series["statcom_reactive_kvar"]
    ]
    statcom_ids = sorted({device for values in statcom_values for device in values})
    for device_id in statcom_ids:
        axis.plot(
            times,
            [values.get(device_id, 0.0) for values in statcom_values],
            label=f"STATCOM {device_id}",
        )
    if axis.lines:
        axis.legend(loc="best")
    else:
        _empty_note(axis, "No reactive setpoints in this run")
    axis.set(
        xlabel="Simulation time (h)",
        ylabel="Reactive power (kvar)",
        title="Reactive power dispatch",
    )
    figure.tight_layout()
    path = output / "reactive_power_dispatch.png"
    if plot_names is None or path.stem in plot_names:
        figure.savefig(path, dpi=150)
    plt.close(figure)
    saved.append(path)

    figure, axis = plt.subplots(figsize=(10, 8))
    if not buses.empty and not lines.empty:
        step = int(buses["step"].min())
        bus_snapshot = buses.loc[buses["step"] == step]
        line_snapshot = lines.loc[lines["step"] == step].copy()
        bus_ids = sorted(int(bus) for bus in bus_snapshot["bus"].unique())
        positions = _network_positions(bus_ids, line_snapshot)
        mapped_lines = line_snapshot.loc[
            line_snapshot["from_bus"].isin(positions)
            & line_snapshot["to_bus"].isin(positions)
        ]
        if "current_a" in mapped_lines:
            currents = pd.to_numeric(mapped_lines["current_a"], errors="coerce")
        else:
            terminal_currents = [
                pd.to_numeric(mapped_lines[column], errors="coerce").abs()
                for column in ("current_from_ka", "current_to_ka")
                if column in mapped_lines
            ]
            currents = (
                pd.concat(terminal_currents, axis=1).max(axis=1) * 1000.0
                if terminal_currents
                else pd.Series(float("nan"), index=mapped_lines.index)
            )
        finite_currents = currents.dropna()
        current_max = float(finite_currents.max()) if not finite_currents.empty else 0.0
        current_norm = Normalize(vmin=0.0, vmax=current_max or 1.0)
        voltage_values = pd.to_numeric(bus_snapshot["voltage_pu"], errors="coerce")
        voltage_min = float(voltage_values.min()) if voltage_values.notna().any() else 0.0
        voltage_max = float(voltage_values.max()) if voltage_values.notna().any() else 1.0
        voltage_norm = Normalize(
            vmin=voltage_min,
            vmax=voltage_max if voltage_max > voltage_min else voltage_min + 1e-6,
        )
        cmap = plt.get_cmap("viridis")
        highest = mapped_lines.assign(current_a=currents).sort_values(
            "current_a", ascending=False, na_position="last"
        )
        for row in mapped_lines.assign(current_a=currents).itertuples(index=False):
            left, right = int(row.from_bus), int(row.to_bus)
            if left not in positions or right not in positions:
                continue
            x1, y1 = positions[left]
            x2, y2 = positions[right]
            current = row.current_a
            active = str(getattr(row, "in_service", True)).lower() == "true"
            color = cmap(current_norm(float(current))) if pd.notna(current) else "#a0a0a0"
            axis.plot(
                [x1, x2], [y1, y2],
                color=color if active else "#a0a0a0",
                linestyle="-" if active else "--",
                linewidth=2.2 if active else 1.0,
                zorder=1,
            )
            flow = row.active_power_from_kw
            if active and flow is not None and pd.notna(flow) and abs(float(flow)) > 1e-9:
                start, end = ((x1, y1), (x2, y2)) if float(flow) > 0 else ((x2, y2), (x1, y1))
                axis.annotate(
                    "",
                    xy=end,
                    xytext=start,
                    arrowprops={"arrowstyle": "->", "color": "#273746", "lw": 0.8},
                    zorder=2,
                )
        for row in bus_snapshot.itertuples(index=False):
            bus = int(row.bus)
            if bus not in positions:
                continue
            x, y = positions[bus]
            voltage = float(row.voltage_pu)
            axis.scatter(
                [x], [y], s=120, c=[voltage], cmap="plasma",
                norm=voltage_norm, edgecolor="white", zorder=3,
            )
            axis.text(x, y, str(bus), color="white", ha="center", va="center", fontsize=7, zorder=4)
        for row in highest.head(5).itertuples(index=False):
            if pd.isna(row.current_a):
                continue
            x1, y1 = positions[int(row.from_bus)]
            x2, y2 = positions[int(row.to_bus)]
            axis.text(
                (x1 + x2) / 2,
                (y1 + y2) / 2 + 0.12,
                f"{row.line} {float(row.current_a):.1f} A",
                fontsize=6,
                ha="center",
                bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none"},
            )
        current_map = ScalarMappable(norm=current_norm, cmap="viridis")
        figure.colorbar(current_map, ax=axis, label="Actual branch current magnitude (A)")
        voltage_map = ScalarMappable(norm=voltage_norm, cmap="plasma")
        figure.colorbar(voltage_map, ax=axis, label="Bus voltage magnitude (p.u.)")
        maximum = highest.iloc[0] if not highest.empty and pd.notna(highest.iloc[0]["current_a"]) else None
        maximum_text = (
            f"Highest current: branch {maximum['line']} "
            f"({float(maximum['current_a']):.2f} A)"
            if maximum is not None else "Branch current unavailable"
        )
        axis.set_title(f"Branch current and bus voltage, step {step}\n{maximum_text}")
        axis.set_xlabel("Schematic network layout")
        axis.set_ylabel("Bus layout (schematic)")
        axis.legend(
            handles=[
                Line2D([0], [0], color="#273746", marker=">", label="Active power flow direction"),
                Line2D([0], [0], color="#a0a0a0", linestyle="--", label="Out-of-service branch"),
            ],
            loc="best",
            fontsize=8,
        )
        axis.grid(alpha=0.15)
    else:
        _empty_note(axis, "No converged bus and branch snapshot is available")
    figure.tight_layout()
    path = output / "network_branch_current_map.png"
    if plot_names is None or path.stem in plot_names:
        figure.savefig(path, dpi=150)
    plt.close(figure)
    saved.append(path)

    figure, axis = plt.subplots(figsize=(10, 8))
    if (
        not buses.empty
        and not lines.empty
        and "loading_percent" in lines
        and lines["loading_percent"].notna().any()
    ):
        step = int(buses["step"].min())
        bus_snapshot = buses.loc[buses["step"] == step]
        line_snapshot = lines.loc[lines["step"] == step].copy()
        bus_ids = sorted(int(bus) for bus in bus_snapshot["bus"].unique())
        positions = _network_positions(bus_ids, line_snapshot)
        mapped_lines = line_snapshot.loc[
            line_snapshot["from_bus"].isin(positions)
            & line_snapshot["to_bus"].isin(positions)
        ]
        loading = pd.to_numeric(mapped_lines["loading_percent"], errors="coerce")
        finite_loading = loading.dropna()
        max_loading = float(finite_loading.max()) if not finite_loading.empty else 0.0
        loading_norm = Normalize(vmin=0.0, vmax=max(max_loading, 100.0))
        voltage_values = pd.to_numeric(bus_snapshot["voltage_pu"], errors="coerce")
        voltage_min = float(voltage_values.min()) if voltage_values.notna().any() else 0.0
        voltage_max = float(voltage_values.max()) if voltage_values.notna().any() else 1.0
        voltage_norm = Normalize(
            vmin=voltage_min,
            vmax=voltage_max if voltage_max > voltage_min else voltage_min + 1e-6,
        )
        loading_cmap = plt.get_cmap("magma")
        for row, percent in zip(mapped_lines.itertuples(index=False), loading):
            left, right = int(row.from_bus), int(row.to_bus)
            if left not in positions or right not in positions:
                continue
            x1, y1 = positions[left]
            x2, y2 = positions[right]
            active = str(getattr(row, "in_service", True)).lower() == "true"
            color = loading_cmap(loading_norm(float(percent))) if pd.notna(percent) else "#a0a0a0"
            axis.plot(
                [x1, x2],
                [y1, y2],
                color=color if active else "#a0a0a0",
                linestyle="-" if active else "--",
                linewidth=2.5 if pd.notna(percent) and active else 1.0,
                zorder=1,
            )
        for row in bus_snapshot.itertuples(index=False):
            bus = int(row.bus)
            if bus not in positions:
                continue
            x, y = positions[bus]
            voltage = float(row.voltage_pu)
            axis.scatter(
                [x],
                [y],
                s=120,
                c=[voltage],
                cmap="plasma",
                norm=voltage_norm,
                edgecolor="white",
                zorder=3,
            )
            axis.text(
                x, y, str(bus), color="white", ha="center", va="center",
                fontsize=7, zorder=4,
            )
        most_loaded = mapped_lines.assign(loading_percent=loading).sort_values(
            "loading_percent", ascending=False, na_position="last"
        )
        for row in most_loaded.head(5).itertuples(index=False):
            if pd.isna(row.loading_percent):
                continue
            x1, y1 = positions[int(row.from_bus)]
            x2, y2 = positions[int(row.to_bus)]
            axis.text(
                (x1 + x2) / 2,
                (y1 + y2) / 2 + 0.12,
                f"{row.line} {float(row.loading_percent):.1f}%",
                fontsize=6,
                ha="center",
                bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none"},
            )
        loading_map = ScalarMappable(norm=loading_norm, cmap=loading_cmap)
        figure.colorbar(loading_map, ax=axis, label="Branch loading (%)")
        voltage_map = ScalarMappable(norm=voltage_norm, cmap="plasma")
        figure.colorbar(voltage_map, ax=axis, label="Bus voltage magnitude (p.u.)")
        max_row = most_loaded.iloc[0] if not most_loaded.empty else None
        max_label = (
            f"Highest rated loading: {max_row['line']} ({float(max_row['loading_percent']):.2f}%)"
            if max_row is not None and pd.notna(max_row["loading_percent"])
            else "Rated branch loading unavailable"
        )
        rating_note = " (synthetic ratings)" if config.get("synthetic") else ""
        axis.set_title(
            f"Branch thermal loading and bus voltage, step {step}{rating_note}\n{max_label}"
        )
        axis.set_xlabel("Schematic network layout")
        axis.set_ylabel("Bus layout (schematic)")
        axis.legend(
            handles=[
                Line2D([0], [0], color="#a0a0a0", linestyle="--", label="Out-of-service branch"),
            ],
            loc="best",
            fontsize=8,
        )
        axis.grid(alpha=0.15)
    else:
        _empty_note(axis, "Rated branch loading unavailable for this snapshot")
    figure.tight_layout()
    path = output / "network_branch_loading_map.png"
    if plot_names is None or path.stem in plot_names:
        figure.savefig(path, dpi=150)
    plt.close(figure)
    saved.append(path)

    figure, axis = plt.subplots(figsize=(10, 4))
    if not power_flow.empty and "switch_states" in power_flow:
        previous: dict[str, bool] = {}
        plotted_switch = False
        for row in power_flow.itertuples(index=False):
            states = _structured(row.switch_states, "switch_states", {})
            for switch_id, state in states.items():
                if switch_id in previous and previous[switch_id] != state:
                    axis.axvline(row.time_hours, alpha=0.35, linestyle="--")
                    axis.text(
                        row.time_hours,
                        0.95 if state else 0.85,
                        f"{switch_id} {'closed' if state else 'open'}",
                        rotation=90,
                        transform=axis.get_xaxis_transform(),
                        fontsize=7,
                    )
                    plotted_switch = True
            previous = states
        if not plotted_switch:
            _empty_note(axis, "No topology changes recorded")
    else:
        _empty_note(axis, "No network switching data in this run")
    axis.set(
        xlabel="Simulation time (h)",
        ylabel="Switch operations",
        yticks=[],
        title="Switching events and topology changes",
    )
    figure.tight_layout()
    path = output / "topology_changes.png"
    if plot_names is None or path.stem in plot_names:
        figure.savefig(path, dpi=150)
    plt.close(figure)
    saved.append(path)

    dispatch = pd.read_csv(run_path / "source_dispatch.csv")
    figure, axis = plt.subplots(figsize=(10, 5))
    for column, label in (
        ("requested_load_kw", "Requested demand"),
        ("served_load_kw", "Served demand"),
    ):
        axis.plot(dispatch["time_hours"], dispatch[column], label=label)
    axis.set(
        xlabel="Simulation time (h)",
        ylabel="Active power (kW)",
        title="Requested demand and served load",
    )
    axis.legend(loc="best")
    figure.tight_layout()
    path = output / "demand_served.png"
    if plot_names is None or path.stem in plot_names:
        figure.savefig(path, dpi=150)
    plt.close(figure)
    saved.append(path)

    figure, axis = plt.subplots(figsize=(10, 5))
    sources = (
        ("pv_used_kw", "PV"),
        ("wind_used_kw", "Wind"),
        ("conventional_generation_kw", "Conventional"),
        ("battery_discharge_kw", "Battery discharge"),
        ("grid_import_kw", "Grid import"),
    )
    axis.stackplot(
        dispatch["time_hours"],
        *(
            dispatch[column].fillna(0.0)
            if column in dispatch
            else np.zeros(len(dispatch))
            for column, _ in sources
        ),
        labels=[label for _, label in sources],
        alpha=0.8,
    )
    axis.set(
        xlabel="Simulation time (h)",
        ylabel="Power supplied (kW)",
        title="Source-wise generation and imports",
    )
    axis.legend(loc="best")
    figure.tight_layout()
    path = output / "source_generation_mix.png"
    if plot_names is None or path.stem in plot_names:
        figure.savefig(path, dpi=150)
    plt.close(figure)
    saved.append(path)

    figure, axis = plt.subplots(figsize=(10, 4))
    axis.plot(dispatch["time_hours"], dispatch["battery_discharge_kw"], label="Discharge")
    axis.plot(dispatch["time_hours"], dispatch["battery_charge_kw"], label="Charge")
    axis.set(
        xlabel="Simulation time (h)",
        ylabel="Battery power (kW)",
        title="Battery charge and discharge",
    )
    axis.legend(loc="best")
    figure.tight_layout()
    path = output / "battery_charge_discharge.png"
    if plot_names is None or path.stem in plot_names:
        figure.savefig(path, dpi=150)
    plt.close(figure)
    saved.append(path)

    figure, axis = plt.subplots(figsize=(10, 5))
    for column, label in (
        ("pv_available_kw", "PV available"),
        ("pv_used_kw", "PV used"),
        ("pv_curtailed_kw", "PV curtailed"),
        ("wind_available_kw", "Wind available"),
        ("wind_used_kw", "Wind used"),
        ("wind_curtailed_kw", "Wind curtailed"),
    ):
        axis.plot(dispatch["time_hours"], dispatch[column], label=label)
    axis.set(
        xlabel="Simulation time (h)",
        ylabel="Active power (kW)",
        title="Renewable availability, utilization, and curtailment",
    )
    axis.legend(ncol=2, loc="best")
    figure.tight_layout()
    path = output / "renewable_availability_utilization.png"
    if plot_names is None or path.stem in plot_names:
        figure.savefig(path, dpi=150)
    plt.close(figure)
    saved.append(path)

    figure, axis = plt.subplots(figsize=(10, 5))
    if not loads.empty:
        for load_id, values in loads.groupby("load_id", sort=True):
            axis.plot(
                values["time_hours"],
                values["unserved_active_power_kw"],
                marker=".",
                label=str(load_id),
            )
        axis.legend(loc="best")
    else:
        _empty_note(axis, "No explicitly configured per-load dispatch records")
    axis.set(
        xlabel="Simulation time (h)",
        ylabel="Unserved active power (kW)",
        title="Per-load involuntary shedding",
    )
    figure.tight_layout()
    path = output / "per_load_shedding.png"
    if plot_names is None or path.stem in plot_names:
        figure.savefig(path, dpi=150)
    plt.close(figure)
    saved.append(path)

    figure, axis = plt.subplots(figsize=(9, 5))
    if not loads.empty:
        weighted = loads.groupby("load_id")["weighted_unserved_energy_kwh"].sum()
        axis.bar(weighted.index.astype(str), weighted.values)
        axis.tick_params(axis="x", labelrotation=25)
    else:
        _empty_note(axis, "No explicitly configured per-load priority records")
    axis.set(
        xlabel="Load",
        ylabel="Weighted unserved energy (kWh × priority weight)",
        title="Priority-weighted unserved energy by load",
    )
    figure.tight_layout()
    path = output / "weighted_unserved_by_load.png"
    if plot_names is None or path.stem in plot_names:
        figure.savefig(path, dpi=150)
    plt.close(figure)
    saved.append(path)

    figure, axis = plt.subplots(figsize=(10, 5))
    reductions: list[float] = []
    deferred: list[float] = []
    recovered: list[float] = []
    for raw in series["demand_response"]:
        values = _structured(raw, "demand_response", [])
        reductions.append(sum(item["actual_reduction_kw"] for item in values))
        deferred.append(sum(item["deferred_energy_kwh"] for item in values))
        recovered.append(sum(item["recovered_energy_kwh"] for item in values))
    axis.plot(times, reductions, label="Actual reduction (kW)")
    axis.plot(times, deferred, label="Deferred energy (kWh/step)")
    axis.plot(times, recovered, label="Recovered energy (kWh/step)")
    axis.set(
        xlabel="Simulation time (h)",
        ylabel="Demand-response quantity",
        title="Demand response, deferral, and recovery",
    )
    axis.legend(loc="best")
    figure.tight_layout()
    path = output / "demand_response_recovery.png"
    if plot_names is None or path.stem in plot_names:
        figure.savefig(path, dpi=150)
    plt.close(figure)
    saved.append(path)

    figure, axis = plt.subplots(figsize=(10, 5))
    if not buses.empty:
        steps = sorted(buses["step"].unique())
        selected = sorted({steps[0], steps[len(steps) // 2], steps[-1]})
        for step in selected:
            snapshot = buses.loc[buses["step"] == step].sort_values("bus")
            axis.plot(
                snapshot["bus"],
                snapshot["voltage_pu"],
                marker=".",
                label=f"Step {int(step)} ({step * config['timestep_minutes'] / 60:g} h)",
            )
        axis.axhline(minimum_voltage_pu, color="#a12a23", linestyle="--")
        axis.axhline(maximum_voltage_pu, color="#a12a23", linestyle="--")
        axis.legend(loc="best")
    else:
        _empty_note(axis, "No converged AC power-flow snapshots")
    axis.set(
        xlabel="Bus",
        ylabel="Voltage magnitude (pu)",
        title="Voltage profile at selected snapshots",
    )
    figure.tight_layout()
    path = output / "voltage_selected_snapshots.png"
    if plot_names is None or path.stem in plot_names:
        figure.savefig(path, dpi=150)
    plt.close(figure)
    saved.append(path)

    figure, (active_axis, reactive_axis) = plt.subplots(
        2, 1, sharex=True, figsize=(10, 7)
    )
    if not lines.empty and "active_power_from_kw" in lines:
        monitored = (
            lines.groupby("line")["active_power_from_kw"]
            .apply(lambda values: values.abs().max())
            .sort_values(ascending=False)
            .head(8)
            .index
        )
        for line_id in monitored:
            values = lines.loc[lines["line"] == line_id]
            active_axis.plot(
                values["time_hours"],
                values["active_power_from_kw"],
                label=f"Branch {line_id}",
            )
            reactive_axis.plot(
                values["time_hours"],
                values["reactive_power_from_kvar"],
                label=f"Branch {line_id}",
            )
        active_axis.legend(ncol=2, fontsize=7)
        reactive_axis.legend(ncol=2, fontsize=7)
    else:
        _empty_note(active_axis, "Branch-flow measurements unavailable")
        _empty_note(reactive_axis, "Branch-flow measurements unavailable")
    active_axis.set_ylabel("Active flow from bus (kW)")
    reactive_axis.set_ylabel("Reactive flow from bus (kvar)")
    reactive_axis.set_xlabel("Simulation time (h)")
    active_axis.set_title("Branch active and reactive power flows (top 8 by |P|)")
    figure.tight_layout()
    path = output / "branch_power_flows.png"
    if plot_names is None or path.stem in plot_names:
        figure.savefig(path, dpi=150)
    plt.close(figure)
    saved.append(path)

    figure, axis = plt.subplots(figsize=(10, 4))
    try:
        violations = pd.read_csv(run_path / "violations.csv")
    except pd.errors.EmptyDataError:
        violations = pd.DataFrame()
    if not violations.empty:
        counts = violations.groupby("step").size()
        axis.bar(counts.index, counts.values, width=0.8)
    else:
        _empty_note(axis, "No recorded dispatch or network violations")
    axis.set(
        xlabel="Time step",
        ylabel="Recorded violation count",
        title="Constraint violations",
    )
    figure.tight_layout()
    path = output / "constraint_violations.png"
    if plot_names is None or path.stem in plot_names:
        figure.savefig(path, dpi=150)
    plt.close(figure)
    saved.append(path)

    optimization_path = run_path / "optimization.json"
    if optimization_path.is_file() and (
        plot_names is None
        or plot_names.intersection(
            {"optimizer_convergence", "optimizer_candidate_diversity"}
        )
    ):
        optimization_records = json.loads(
            optimization_path.read_text(encoding="utf-8")
        )
        figure, axis = plt.subplots(figsize=(10, 5))
        plotted = False
        for index, record in enumerate(optimization_records):
            if not isinstance(record, dict):
                continue
            step = record.get("step", index)
            diagnostics = record.get("candidate_diagnostics") or {}
            points: list[tuple[float, float]] = []
            for generation in diagnostics.get("per_generation") or []:
                if not isinstance(generation, dict):
                    continue
                generation_index = generation.get("generation")
                value = generation.get("global_best_feasible_objective_so_far")
                if value is None:
                    value = generation.get("best_feasible_objective_after_repair")
                if (
                    isinstance(generation_index, (int, float))
                    and not isinstance(generation_index, bool)
                    and isinstance(value, (int, float))
                    and not isinstance(value, bool)
                ):
                    points.append((float(generation_index), float(value)))
            if not points:
                for entry in record.get("convergence_history") or []:
                    if not isinstance(entry, dict):
                        continue
                    objectives = entry.get("best_feasible_objectives") or entry.get(
                        "best_objectives"
                    )
                    generation_index = entry.get("generation")
                    if (
                        objectives
                        and isinstance(generation_index, (int, float))
                        and not isinstance(generation_index, bool)
                    ):
                        points.append((float(generation_index), float(objectives[0])))
            if points:
                axis.plot(
                    [item[0] for item in points],
                    [item[1] for item in points],
                    marker=".",
                    label=f"step {step}",
                )
                plotted = True
        if plotted:
            axis.legend(fontsize=7, ncol=2)
        else:
            _empty_note(axis, "No optimizer convergence history available")
        axis.set(
            xlabel="Optimizer generation",
            ylabel="Best feasible objective (configured objective units)",
            title="Optimizer convergence (descriptive; not an optimality proof)",
        )
        figure.tight_layout()
        path = output / "optimizer_convergence.png"
        if plot_names is None or path.stem in plot_names:
            figure.savefig(path, dpi=150)
        plt.close(figure)
        saved.append(path)

        if plot_names is None or "optimizer_candidate_diversity" in plot_names:
            from gridtwin.reporting.experiment_suite_plots import (
                _plot_candidate_diversity,
            )

            saved.append(
                _plot_candidate_diversity(
                    [
                        {
                            "scenario": "this run",
                            "status": "completed",
                            "run_directory": str(run_path),
                        }
                    ],
                    output,
                    group_key="scenario",
                    filename="optimizer_candidate_diversity.png",
                    title=(
                        "Per-generation candidate diversity and repair diagnostics "
                        "(this run; descriptive)"
                    ),
                )
            )

    return tuple(
        path for path in saved if plot_names is None or path.stem in plot_names
    )