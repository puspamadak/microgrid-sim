"""Optimization problem and candidate records independent of solver choice."""

from dataclasses import dataclass
from math import isfinite
from typing import Sequence

from gridtwin.core.interfaces import OptimizationProblem


@dataclass(frozen=True)
class Evaluation:
    """Objective values and inequality violations, where feasible means all <= 0."""

    objectives: tuple[float, ...]
    inequality_constraints: tuple[float, ...] = ()

    @property
    def feasible(self) -> bool:
        return all(value <= 0 for value in self.inequality_constraints)


@dataclass(frozen=True)
class CandidateSolution:
    decision: tuple[float, ...]
    evaluation: Evaluation


@dataclass(frozen=True)
class ConvergenceRecord:
    generation: int
    evaluations: int
    population_size: int
    feasible_count: int
    best_objectives: tuple[float, ...] | None
    best_constraint_violation: float | None
    pareto_front_size: int | None = None
    hypervolume: float | None = None
    mean_objectives: tuple[float, ...] | None = None
    worst_objectives: tuple[float, ...] | None = None
    best_feasible_objectives: tuple[float, ...] | None = None
    objective_improvement: float | None = None
    unique_candidates: int | None = None


@dataclass(frozen=True)
class OptimizationResult:
    candidates: tuple[CandidateSolution, ...]
    evaluations: int
    runtime_seconds: float
    random_seed: int
    convergence_history: tuple[ConvergenceRecord, ...] = ()
    termination_reason: str = "not_recorded"
    stopping_generation: int | None = None
    iterations_executed: int | None = None
    max_iterations: int | None = None
    converged: bool = False
    feasible_candidate_found: bool | None = None


def evaluate_candidate(problem: OptimizationProblem, decision: Sequence[float]) -> CandidateSolution:
    """Validate candidate shape and bounds before evaluating the problem."""

    vector = tuple(float(value) for value in decision)
    lower_bounds, upper_bounds = problem.bounds
    if len(vector) != problem.dimension or len(lower_bounds) != problem.dimension or len(upper_bounds) != problem.dimension:
        raise ValueError("decision and bounds must match problem dimension")
    if any(not isfinite(value) for value in vector):
        raise ValueError("decision variables must be finite")
    if any(lower > upper for lower, upper in zip(lower_bounds, upper_bounds)):
        raise ValueError("each lower bound must be less than or equal to its upper bound")
    if any(value < lower or value > upper for value, lower, upper in zip(vector, lower_bounds, upper_bounds)):
        raise ValueError("decision variables must lie within problem bounds")

    evaluation = problem.evaluate(vector)
    if not evaluation.objectives:
        raise ValueError("problem evaluation must return at least one objective")
    if any(not isfinite(value) for value in evaluation.objectives + evaluation.inequality_constraints):
        raise ValueError("objectives and constraint values must be finite")
    return CandidateSolution(vector, evaluation)
