"""Static visualizations for separate reduced-order frequency simulations."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")


def generate_dynamic_frequency_plot(run_directory: str | Path) -> Path:
    """Plot frequency, RoCoF, and frequency-related load shedding for one dynamic run."""
    import matplotlib.pyplot as plt

    root = Path(run_directory)
    series = pd.read_csv(root / "frequency.csv")
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    config = metadata["configuration"]
    figure, (frequency_axis, rocof_axis, shedding_axis) = plt.subplots(
        3, 1, sharex=True, figsize=(10, 8)
    )
    time = series["time_seconds"]
    frequency_axis.plot(time, series["frequency_hz"], label="System frequency")
    frequency_axis.axhline(
        config["frequency_min_hz"], color="#a12a23", linestyle="--", label="Permitted limits"
    )
    frequency_axis.axhline(
        config["frequency_max_hz"], color="#a12a23", linestyle="--"
    )
    frequency_axis.set_ylabel("Frequency (Hz)")
    frequency_axis.set_title("Dynamic frequency response")
    frequency_axis.legend(loc="best")
    rocof_axis.plot(time, series["rocof_hz_per_s"], label="RoCoF")
    rocof_axis.set_ylabel("RoCoF (Hz/s)")
    rocof_axis.legend(loc="best")
    shedding_axis.step(
        time,
        series["load_shed_kw"],
        where="post",
        label="Frequency-related load shedding",
    )
    shedding_axis.set(xlabel="Time (s)", ylabel="Load shed (kW)")
    shedding_axis.legend(loc="best")
    figure.tight_layout()
    output = root / "plots"
    output.mkdir(exist_ok=True)
    path = output / "frequency_response.png"
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path
