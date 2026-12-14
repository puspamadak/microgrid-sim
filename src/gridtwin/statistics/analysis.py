"""Summary statistics for independent experiment outcomes."""

from dataclasses import dataclass
from statistics import mean, median, pstdev, stdev
from typing import Mapping, Sequence

from gridtwin.experiments.runner import ExperimentRecord


@dataclass(frozen=True)
class SummaryStatistics:
    count: int
    mean: float
    sample_standard_deviation: float | None


def summarize(values: Sequence[float]) -> SummaryStatistics:
    """Return mean and sample standard deviation for nonempty run outcomes."""

    if not values:
        raise ValueError("at least one observation is required")
    return SummaryStatistics(len(values), mean(values), stdev(values) if len(values) > 1 else None)


@dataclass(frozen=True)
class ObjectiveStatistics:
    objective_index: int
    count: int
    best: float
    mean: float
    standard_deviation: float
    median: float
    worst: float


@dataclass(frozen=True)
class ConvergenceCharacteristics:
    mean_initial_objective: float | None
    mean_final_objective: float | None
    mean_objective_change: float | None
    mean_generation_to_final_best: float | None


@dataclass(frozen=True)
class AlgorithmComparison:
    scenario: str
    algorithm: str
    run_count: int
    objectives: tuple[ObjectiveStatistics, ...]
    best_seed: int
    worst_seed: int
    feasibility_rate: float
    mean_execution_time_seconds: float
    convergence: ConvergenceCharacteristics
    network_metrics: Mapping[str, ObjectiveStatistics]


def compare_experiments(records: Sequence[ExperimentRecord]) -> tuple[AlgorithmComparison, ...]:
    """Aggregate outcomes by scenario and algorithm, without significance claims.

    Standard deviation is the population standard deviation of the supplied
    independent runs. Best/worst seeds refer to the first objective, minimized.
    """

    if not records:
        raise ValueError("at least one experiment record is required")
    groups: dict[tuple[str, str], list[ExperimentRecord]] = {}
    for record in records:
        if not record.objective_values:
            raise ValueError("experiment records must contain objective values")
        groups.setdefault((record.name, record.algorithm), []).append(record)

    comparisons = []
    for (scenario, algorithm), group in sorted(groups.items()):
        objective_count = len(group[0].objective_values)
        if any(len(record.objective_values) != objective_count for record in group):
            raise ValueError("objective counts must match within each comparison group")
        per_objective = tuple(
            ObjectiveStatistics(
                objective_index=index,
                count=len(group),
                best=min(record.objective_values[index] for record in group),
                mean=mean(record.objective_values[index] for record in group),
                standard_deviation=pstdev(record.objective_values[index] for record in group),
                median=median(record.objective_values[index] for record in group),
                worst=max(record.objective_values[index] for record in group),
            )
            for index in range(objective_count)
        )
        with_history = [record for record in group if record.convergence_history]
        convergence_pairs = [
            (record.convergence_history[0].best_objectives[0], record.convergence_history[-1].best_objectives[0])
            for record in with_history
            if record.convergence_history
            and record.convergence_history[0].best_objectives
            and record.convergence_history[-1].best_objectives
        ]
        generations = []
        for record in with_history:
            history = record.convergence_history
            if history and history[-1].best_objectives:
                final_value = history[-1].best_objectives[0]
                generations.append(
                    next(
                        (item.generation for item in history if item.best_objectives and item.best_objectives[0] == final_value),
                        history[-1].generation,
                    )
                )
        best_record = min(group, key=lambda record: record.objective_values[0])
        worst_record = max(group, key=lambda record: record.objective_values[0])
        metric_names = sorted({name for record in group for name in record.network_metrics})
        network_summaries = {}
        for name in metric_names:
            metric_values = [
                float(value)
                for record in group
                if (value := record.network_metrics.get(name)) is not None
            ]
            if metric_values:
                network_summaries[name] = ObjectiveStatistics(
                    objective_index=-1,
                    count=len(metric_values),
                    best=min(metric_values),
                    mean=mean(metric_values),
                    standard_deviation=pstdev(metric_values),
                    median=median(metric_values),
                    worst=max(metric_values),
                )
        comparisons.append(
            AlgorithmComparison(
                scenario=scenario,
                algorithm=algorithm,
                run_count=len(group),
                objectives=per_objective,
                best_seed=best_record.random_seed,
                worst_seed=worst_record.random_seed,
                feasibility_rate=sum(record.feasible for record in group) / len(group),
                mean_execution_time_seconds=mean(record.execution_time_seconds for record in group),
                convergence=ConvergenceCharacteristics(
                    mean_initial_objective=mean(start for start, _ in convergence_pairs)
                    if convergence_pairs
                    else None,
                    mean_final_objective=mean(end for _, end in convergence_pairs)
                    if convergence_pairs
                    else None,
                    mean_objective_change=mean(end - start for start, end in convergence_pairs)
                    if convergence_pairs
                    else None,
                    mean_generation_to_final_best=mean(generations) if generations else None,
                ),
                network_metrics=network_summaries,
            )
        )
    return tuple(comparisons)
