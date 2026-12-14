"""Experiment runner contract, independent of concrete optimizers and simulators."""

from dataclasses import dataclass

from gridtwin.optimization.problem import OptimizationProblem, OptimizationResult
from gridtwin.algorithms.base import Optimizer


@dataclass(frozen=True)
class ExperimentRecord:
    name: str
    random_seed: int
    result: OptimizationResult


def run_experiment(
    name: str,
    problem: OptimizationProblem,
    optimizer: Optimizer,
    random_seed: int,
) -> ExperimentRecord:
    """Run a seeded optimizer against a problem and preserve its provenance."""

    return ExperimentRecord(name, random_seed, optimizer.optimize(problem, random_seed))
