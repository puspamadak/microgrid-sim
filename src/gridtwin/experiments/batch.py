"""Batch execution across scenarios, algorithms, and independent seeds."""

from collections.abc import Mapping, Sequence

from gridtwin.experiments.reproducibility import validate_seed
from gridtwin.experiments.runner import ExperimentRecord, run_experiment
from gridtwin.experiments.scenarios import ExperimentScenario
from gridtwin.optimization.base import Optimizer


def run_batch(
    scenarios: Sequence[ExperimentScenario],
    algorithms: Mapping[str, Optimizer],
    random_seeds: Sequence[int],
) -> tuple[ExperimentRecord, ...]:
    """Run every algorithm/scenario/seed combination with identical scenario inputs."""

    if not scenarios or not algorithms or not random_seeds:
        raise ValueError("scenarios, algorithms, and random_seeds must all be nonempty")
    if len({scenario.name for scenario in scenarios}) != len(scenarios):
        raise ValueError("scenario names must be unique")
    if any(not name for name in algorithms):
        raise ValueError("algorithm names must not be empty")
    for seed in random_seeds:
        validate_seed(seed)
    if len(set(random_seeds)) != len(random_seeds):
        raise ValueError("random_seeds must be unique independent seeds")

    records = []
    for scenario in scenarios:
        for algorithm_name, optimizer in algorithms.items():
            for seed in random_seeds:
                records.append(
                    run_experiment(
                        name=scenario.name,
                        problem=scenario.problem,
                        optimizer=optimizer,
                        random_seed=seed,
                        configuration=scenario.configuration,
                        algorithm=algorithm_name,
                        output_decoder=scenario.output_decoder,
                    )
                )
    return tuple(records)
