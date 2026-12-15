"""Static plots regenerated from a persisted simulation run."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import pandas as pd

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


def generate_simulation_plots(run_directory: str | Path) -> tuple[Path, ...]:
    """Regenerate the run's seven plot files from saved tables, without simulation."""

    import matplotlib.pyplot as plt
    import numpy as np

    run_path = Path(run_directory)
    series = pd.read_csv(run_path / "timeseries.csv")
    power_flow = pd.read_csv(run_path / "power_flow.csv")
    buses = pd.read_csv(run_path / "bus_voltages.csv")
    lines = pd.read_csv(run_path / "line_loadings.csv")
    config = json.loads((run_path / "configuration.json").read_text(encoding="utf-8"))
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
    figure.savefig(path, dpi=150)
    plt.close(figure)
    saved.append(path)

    figure, axis = plt.subplots(figsize=(10, 5))
    if not buses.empty:
        for bus, values in buses.groupby("bus", sort=True):
            axis.plot(values["time_hours"], values["voltage_pu"], linewidth=0.8, label=f"Bus {int(bus)}")
        axis.legend(ncol=3, fontsize=7, loc="center left", bbox_to_anchor=(1, 0.5))
    else:
        _empty_note(axis, "No converged AC power-flow snapshots")
    _failure_note(axis, power_flow)
    axis.set(xlabel="Simulation time (h)", ylabel="Voltage magnitude (pu)", title="Bus voltage profiles")
    figure.tight_layout()
    path = output / "bus_voltage_profiles.png"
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
        vmin=0.9,
        vmax=1.1,
        cmap="viridis",
    )
    figure.colorbar(image, ax=axis, label="Voltage magnitude (pu)")
    axis.set(xlabel="Time step", ylabel="Bus", title="Bus voltage heatmap")
    _failure_note(axis, power_flow)
    figure.tight_layout()
    path = output / "bus_voltage_heatmap.png"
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
    figure.savefig(path, dpi=150)
    plt.close(figure)
    saved.append(path)

    figure, axis = plt.subplots(figsize=(10, 4))
    if not power_flow.empty:
        axis.plot(
            power_flow["time_hours"],
            power_flow["maximum_line_loading_percent"],
            marker=".",
            label="Maximum line loading",
        )
        axis.legend(loc="best")
    else:
        _empty_note(axis, "No AC power-flow results in this run")
    axis.set(xlabel="Simulation time (h)", ylabel="Line loading (%)", title="Maximum line loading")
    _failure_note(axis, power_flow)
    figure.tight_layout()
    path = output / "maximum_line_loading.png"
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
    figure.savefig(path, dpi=150)
    plt.close(figure)
    saved.append(path)
    return tuple(saved)