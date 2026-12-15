"""Research plots for experiment batches and decoded simulator outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from gridtwin.experiments.runner import ExperimentRecord
from gridtwin.optimization.problem import CandidateSolution
from gridtwin.evaluation.comparison import compare_experiments


def _finish(figure: object, path: str | Path | None) -> object:
    if path is not None:
        figure.savefig(path, bbox_inches="tight")  # type: ignore[attr-defined]
    return figure


def _snapshots(record: ExperimentRecord) -> Sequence[object]:
    return record.network_results.get("snapshots", ())


def _field(value: object, name: str, default: object = None) -> object:
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def _nondominated(candidates: Sequence[CandidateSolution]) -> tuple[CandidateSolution, ...]:
    front = []
    for candidate in candidates:
        objectives = candidate.evaluation.objectives
        dominated = any(
            other is not candidate
            and all(left <= right for left, right in zip(other.evaluation.objectives, objectives))
            and any(left < right for left, right in zip(other.evaluation.objectives, objectives))
            for other in candidates
        )
        if not dominated:
            front.append(candidate)
    return tuple(front)


def plot_convergence(records: Sequence[ExperimentRecord], path: str | Path | None = None) -> object:
    """Plot first-objective best-so-far history for each algorithm and run."""

    import matplotlib.pyplot as plt

    figure, axis = plt.subplots()
    labeled: set[str] = set()
    for record in records:
        points = [
            (item.generation, item.best_objectives[0])
            for item in record.convergence_history
            if item.best_objectives
        ]
        if points:
            label = record.algorithm if record.algorithm not in labeled else "_nolegend_"
            axis.plot([point[0] for point in points], [point[1] for point in points], alpha=0.45, label=label)
            labeled.add(record.algorithm)
    axis.set(xlabel="Generation", ylabel="Best objective 1", title="Convergence")
    if labeled:
        axis.legend()
    return _finish(figure, path)


def plot_algorithm_comparison(
    records: Sequence[ExperimentRecord],
    objective_index: int = 0,
    scenario: str | None = None,
    path: str | Path | None = None,
) -> object:
    """Compare mean objective values with one-standard-deviation error bars."""

    import matplotlib.pyplot as plt

    selected = [record for record in records if scenario is None or record.name == scenario]
    comparisons = compare_experiments(selected)
    rows = [item for item in comparisons if objective_index < len(item.objectives)]
    if not rows:
        raise ValueError("no matching objective values to plot")
    labels = [f"{item.scenario}\n{item.algorithm}" for item in rows]
    values = [item.objectives[objective_index].mean for item in rows]
    errors = [item.objectives[objective_index].standard_deviation for item in rows]
    figure, axis = plt.subplots()
    axis.bar(labels, values, yerr=errors, capsize=4)
    axis.set(ylabel=f"Objective {objective_index + 1}", title="Algorithm comparison")
    axis.tick_params(axis="x", labelrotation=25)
    figure.tight_layout()
    return _finish(figure, path)


def plot_voltage_profiles(
    records: Sequence[ExperimentRecord], path: str | Path | None = None
) -> object:
    """Plot bus voltage profiles from stored network power-flow snapshots."""

    import matplotlib.pyplot as plt

    figure, axis = plt.subplots()
    plotted = False
    for record in records:
        snapshots = _snapshots(record)
        if not snapshots:
            continue
        bus_count = len(_field(snapshots[0], "buses", ()))
        for bus_index in range(bus_count):
            values = [
                _field(_field(snapshot, "buses", ())[bus_index], "voltage_pu")
                for snapshot in snapshots
            ]
            axis.plot(range(len(values)), values, alpha=0.55, label=f"{record.algorithm} bus {bus_index + 1}")
            plotted = True
    if not plotted:
        raise ValueError("records do not contain network voltage snapshots")
    axis.set(xlabel="Time step", ylabel="Voltage (pu)", title="Bus voltage profiles")
    return _finish(figure, path)


def plot_power_losses(
    records: Sequence[ExperimentRecord], path: str | Path | None = None
) -> object:
    """Plot active and reactive network losses for stored snapshots."""

    import matplotlib.pyplot as plt

    figure, (active_axis, reactive_axis) = plt.subplots(2, 1, sharex=True)
    plotted = False
    for record in records:
        snapshots = _snapshots(record)
        if not snapshots:
            continue
        label = f"{record.algorithm}, seed {record.random_seed}"
        steps = range(len(snapshots))
        active_axis.plot(steps, [_field(snapshot, "total_active_losses_kw") for snapshot in snapshots], label=label)
        reactive_axis.plot(steps, [_field(snapshot, "total_reactive_losses_kvar") for snapshot in snapshots], label=label)
        plotted = True
    if not plotted:
        raise ValueError("records do not contain network power-flow snapshots")
    active_axis.set_ylabel("Active loss (kW)")
    reactive_axis.set_ylabel("Reactive loss (kvar)")
    reactive_axis.set_xlabel("Time step")
    active_axis.set_title("Power-flow losses")
    active_axis.legend()
    return _finish(figure, path)


def plot_dispatch(record: ExperimentRecord, path: str | Path | None = None) -> object:
    """Plot decoded dispatch power and battery SOC for one experiment."""

    import matplotlib.pyplot as plt

    series_names = (
        "pv_used_kw",
        "wind_used_kw",
        "battery_power_kw",
        "grid_import_kw",
        "grid_export_kw",
    )
    available = {
        name: record.energy_dispatch[name]
        for name in series_names
        if name in record.energy_dispatch and record.energy_dispatch[name]
    }
    if not available and not record.battery_soc_history:
        raise ValueError("record does not contain decoded dispatch or battery SOC")
    figure, power_axis = plt.subplots()
    for name, values in available.items():
        power_axis.plot(range(len(values)), values, label=name.removesuffix("_kw"))
    power_axis.set(xlabel="Time step", ylabel="Power (kW)", title="Energy dispatch")
    if available:
        power_axis.legend(loc="upper left")
    if record.battery_soc_history:
        soc_axis = power_axis.twinx()
        soc_axis.plot(
            range(len(record.battery_soc_history)), record.battery_soc_history,
            color="black", linestyle="--", label="battery SOC",
        )
        soc_axis.set_ylabel("Battery SOC")
        soc_axis.set_ylim(0, 1)
    return _finish(figure, path)


def plot_pareto_front(
    records: Sequence[ExperimentRecord],
    objective_x: int = 0,
    objective_y: int = 1,
    path: str | Path | None = None,
) -> object:
    """Plot feasible candidate objective pairs from multi-objective runs."""

    import matplotlib.pyplot as plt

    figure, axis = plt.subplots()
    algorithms = sorted({record.algorithm for record in records})
    plotted = False
    for algorithm in algorithms:
        candidates = tuple(
            candidate
            for record in records
            if record.algorithm == algorithm
            for candidate in record.result.candidates
            if candidate.evaluation.feasible
            and len(candidate.evaluation.objectives) > max(objective_x, objective_y)
        )
        points = [
            (candidate.evaluation.objectives[objective_x], candidate.evaluation.objectives[objective_y])
            for candidate in _nondominated(candidates)
        ]
        if points:
            axis.scatter([point[0] for point in points], [point[1] for point in points], label=algorithm)
            plotted = True
    if not plotted:
        raise ValueError("records contain no feasible candidates with the requested objectives")
    axis.set(
        xlabel=f"Objective {objective_x + 1}",
        ylabel=f"Objective {objective_y + 1}",
        title="Feasible candidate objective front",
    )
    axis.legend()
    return _finish(figure, path)
