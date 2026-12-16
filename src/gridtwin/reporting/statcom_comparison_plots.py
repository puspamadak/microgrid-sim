"""Standalone PNG plots for matched STATCOM comparison runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from gridtwin.core.config import STATCOMRunConfig


def _failure_count(series: pd.DataFrame, case: str) -> int:
    column = f"{case}_converged"
    if column not in series:
        return 0
    return int((~series[column].astype(str).str.lower().eq("true")).sum())


def _note_failures(axis: Any, series: pd.DataFrame) -> None:
    failures = {
        case: _failure_count(series, case)
        for case in ("statcom_off", "statcom_on")
    }
    note = "; ".join(
        f"{case.replace('_', ' ')}: {count} failed snapshot(s)"
        for case, count in failures.items()
        if count
    )
    if note:
        axis.text(
            0.99,
            0.98,
            note,
            transform=axis.transAxes,
            ha="right",
            va="top",
            color="#a12a23",
            fontsize=8,
        )


def _profile_steps(series: pd.DataFrame) -> dict[str, int | None]:
    steps = sorted(int(step) for step in series["step"].dropna().unique())
    if not steps:
        return {name: None for name in ("initial", "peak_demand", "minimum_voltage", "final")}

    load_column = "statcom_off_load_kw"
    if load_column not in series or series[load_column].notna().sum() == 0:
        load_column = "statcom_on_load_kw"
    peak = (
        int(series.loc[series[load_column].idxmax(), "step"])
        if load_column in series and series[load_column].notna().any()
        else steps[0]
    )
    voltage_columns = [
        column
        for column in ("statcom_off_voltage_min_pu", "statcom_on_voltage_min_pu")
        if column in series
    ]
    if voltage_columns:
        minimums = series[voltage_columns].min(axis=1, skipna=True)
        minimum_step = (
            int(series.loc[minimums.idxmin(), "step"])
            if minimums.notna().any()
            else steps[0]
        )
    else:
        minimum_step = steps[0]
    return {
        "initial": steps[0],
        "peak_demand": peak,
        "minimum_voltage": minimum_step,
        "final": steps[-1],
    }


def generate_statcom_comparison_plots(
    comparison_directory: str | Path,
    *,
    min_voltage_pu: float,
    max_voltage_pu: float,
    statcoms: tuple[STATCOMRunConfig, ...],
) -> tuple[Path, ...]:
    """Create voltage, realized-Q, reactive-balance, and loss comparison PNGs."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    root = Path(comparison_directory)
    series = pd.read_csv(root / "comparison_timeseries.csv")
    voltages = pd.read_csv(root / "bus_voltage_profiles.csv")
    reactive = pd.read_csv(root / "reactive_power.csv")
    output = root / "comparison_plots"
    output.mkdir(exist_ok=True)
    saved: list[Path] = []
    profile_steps = _profile_steps(series)
    (root / "profile_snapshots.json").write_text(
        json.dumps(profile_steps, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    for condition, step in profile_steps.items():
        figure, axis = plt.subplots(figsize=(10, 5))
        if step is not None:
            snapshot = voltages.loc[voltages["step"] == step]
            buses = np.arange(1, 34)
            for case, label, style in (
                ("statcom_off", "STATCOM OFF", "--"),
                ("statcom_on", "STATCOM ON", "-"),
            ):
                values = (
                    snapshot.loc[snapshot["case"] == case]
                    .set_index("bus")["voltage_pu"]
                    .reindex(buses)
                )
                axis.plot(buses, values, marker=".", linewidth=1.5, linestyle=style, label=label)
                if values.notna().sum() == 0:
                    axis.text(
                        0.02,
                        0.95 if case == "statcom_off" else 0.89,
                        f"{label}: no converged voltage results",
                        transform=axis.transAxes,
                        va="top",
                        color="#a12a23",
                        fontsize=8,
                    )
            time_value = series.loc[series["step"] == step, "time_hours"]
            time_hours = float(time_value.iloc[0]) if not time_value.empty else float(step)
            axis.set_title(
                f"Bus voltage profile: {condition.replace('_', ' ')} "
                f"(step {step}, {time_hours:g} h)"
            )
        else:
            axis.text(0.5, 0.5, "No simulation snapshots available", ha="center", va="center")
        axis.axhline(1.0, color="#555555", linestyle=":", label="Nominal 1.0 p.u.")
        axis.axhline(min_voltage_pu, color="#a12a23", linestyle="--", label="Voltage limits")
        axis.axhline(max_voltage_pu, color="#a12a23", linestyle="--")
        axis.set(
            xlabel="Bus number",
            ylabel="Voltage magnitude (p.u.)",
            xlim=(1, 33),
            xticks=range(1, 34, 2),
        )
        axis.legend(loc="best", fontsize=8)
        figure.tight_layout()
        path = output / f"bus_voltage_{condition}.png"
        figure.savefig(path, dpi=150)
        plt.close(figure)
        saved.append(path)

    time = series["time_hours"]
    figure, axis = plt.subplots(figsize=(10, 5))
    for case, label, style in (
        ("statcom_off", "STATCOM OFF", "--"),
        ("statcom_on", "STATCOM ON", "-"),
    ):
        minimum = series.get(f"{case}_voltage_min_pu")
        maximum = series.get(f"{case}_voltage_max_pu")
        if minimum is not None and maximum is not None:
            axis.plot(time, minimum, linestyle=style, label=f"{label} minimum")
            axis.plot(time, maximum, linestyle=style, label=f"{label} maximum")
            axis.fill_between(time, minimum, maximum, alpha=0.1)
    axis.axhline(min_voltage_pu, color="#a12a23", linestyle="--", label="Voltage limits")
    axis.axhline(max_voltage_pu, color="#a12a23", linestyle="--")
    axis.set(xlabel="Simulation time (h)", ylabel="Voltage magnitude (p.u.)",
             title="Minimum and maximum bus voltage")
    _note_failures(axis, series)
    axis.legend(loc="best", fontsize=8)
    figure.tight_layout()
    path = output / "voltage_extremes_over_time.png"
    figure.savefig(path, dpi=150)
    plt.close(figure)
    saved.append(path)

    figure, axis = plt.subplots(figsize=(10, 5))
    for case, label, style in (
        ("statcom_off", "STATCOM OFF", "--"),
        ("statcom_on", "STATCOM ON", "-"),
    ):
        column = f"{case}_voltage_max_deviation_pu"
        if column in series:
            axis.plot(time, series[column], linestyle=style, label=label)
    axis.set(xlabel="Simulation time (h)", ylabel="Maximum |V - 1.0| (p.u.)",
             title="Maximum bus voltage deviation from nominal")
    _note_failures(axis, series)
    axis.legend(loc="best")
    figure.tight_layout()
    path = output / "voltage_deviation_over_time.png"
    figure.savefig(path, dpi=150)
    plt.close(figure)
    saved.append(path)

    figure, axis = plt.subplots(figsize=(10, 5))
    statcom_rows = reactive.loc[reactive["device_kind"] == "statcom"]
    colors = plt.get_cmap("tab10")
    all_ids = sorted(statcom_rows["device_id"].dropna().unique())
    q_by_case: dict[str, pd.DataFrame] = {}
    for index, device_id in enumerate(all_ids):
        device_rows = statcom_rows.loc[statcom_rows["device_id"] == device_id]
        for case, label, style in (
            ("statcom_off", "OFF", "--"),
            ("statcom_on", "ON", "-"),
        ):
            device = device_rows.loc[device_rows["case"] == case]
            if device.empty:
                continue
            axis.plot(
                device["time_hours"],
                device["q_kvar"],
                color=colors(index % 10),
                linestyle=style,
                alpha=0.75,
                label=f"{device_id} ({label})",
            )
    for case in ("statcom_off", "statcom_on"):
        frame = statcom_rows.loc[statcom_rows["case"] == case]
        q_by_case[case] = frame.pivot_table(
            index="step", columns="device_id", values="q_kvar", aggfunc="first"
        )
        expected = len(all_ids)
        if expected and not q_by_case[case].empty:
            total = q_by_case[case].sum(axis=1, min_count=expected)
            steps = total.index.to_series()
            times = series.set_index("step")["time_hours"].reindex(steps)
            axis.plot(
                times,
                total.values,
                color="black",
                linestyle=":" if case == "statcom_off" else "-.",
                linewidth=2,
                label=f"Total STATCOM Q ({case.replace('statcom_', '').upper()})",
            )
    total_q_min = sum(item.component_spec().effective_min_q_kvar for item in statcoms)
    total_q_max = sum(item.component_spec().effective_max_q_kvar for item in statcoms)
    axis.axhline(total_q_min, color="#a12a23", linestyle="--", label="Configured Q limits")
    axis.axhline(total_q_max, color="#a12a23", linestyle="--")
    axis.axhline(0, color="#555555", linewidth=0.7)
    axis.set(xlabel="Simulation time (h)", ylabel="Reactive power (kvar)",
             title="Realized STATCOM reactive power")
    _note_failures(axis, series)
    axis.legend(loc="best", fontsize=8)
    figure.tight_layout()
    path = output / "statcom_reactive_output.png"
    figure.savefig(path, dpi=150)
    plt.close(figure)
    saved.append(path)

    figure, axis = plt.subplots(figsize=(11, 6))
    grouped = (
        reactive.groupby(["case", "step", "time_hours", "entry_type", "device_kind"], dropna=False)[
            "q_kvar"
        ]
        .agg(lambda values: values.sum(min_count=1))
        .reset_index()
    )
    kinds = sorted(grouped["device_kind"].dropna().unique())
    color_by_kind = {kind: colors(index % 10) for index, kind in enumerate(kinds)}
    for kind in kinds:
        for case, case_label, style in (
            ("statcom_off", "OFF", "--"),
            ("statcom_on", "ON", "-"),
        ):
            rows = grouped.loc[
                (grouped["device_kind"] == kind) & (grouped["case"] == case)
            ].sort_values("step")
            if rows.empty:
                continue
            axis.plot(
                rows["time_hours"],
                rows["q_kvar"],
                linestyle=style,
                color=color_by_kind[kind],
                label=f"{case_label} {kind}",
            )
    axis.axhline(0, color="#555555", linewidth=0.7)
    axis.set(xlabel="Simulation time (h)", ylabel="Reactive power (kvar)",
             title="Reactive power supply, load demand, and network losses")
    axis.text(
        0.01,
        0.02,
        "Positive device/grid Q = network injection; load demand and losses are positive sinks.",
        transform=axis.transAxes,
        fontsize=8,
    )
    _note_failures(axis, series)
    axis.legend(loc="best", ncol=2, fontsize=8)
    figure.tight_layout()
    path = output / "reactive_power_balance.png"
    figure.savefig(path, dpi=150)
    plt.close(figure)
    saved.append(path)

    figure, axis = plt.subplots(figsize=(10, 5))
    for case, label, style in (
        ("statcom_off", "STATCOM OFF", "--"),
        ("statcom_on", "STATCOM ON", "-"),
    ):
        column = f"{case}_reactive_losses_kvar"
        if column in series:
            axis.plot(time, series[column], linestyle=style, label=label)
    axis.set(xlabel="Simulation time (h)", ylabel="Reactive power losses (kvar)",
             title="Solved network reactive power losses")
    _note_failures(axis, series)
    axis.legend(loc="best")
    figure.tight_layout()
    path = output / "reactive_power_losses.png"
    figure.savefig(path, dpi=150)
    plt.close(figure)
    saved.append(path)
    return tuple(saved)
