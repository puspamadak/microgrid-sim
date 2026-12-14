"""Reusable, algorithm-independent optimization building blocks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol, Sequence

import numpy as np

from gridtwin.optimization.problem import (
    CandidateSolution,
    ConvergenceRecord,
    Evaluation,
    OptimizationProblem,
    evaluate_candidate,
)


@dataclass(frozen=True)
class DecisionVariable:
    """One bounded decision coordinate, with bounds expressed in its physical unit."""

    name: str
    lower_bound: float
    upper_bound: float
    unit: str = ""

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("decision variable name must not be empty")
        if not np.isfinite(self.lower_bound) or not np.isfinite(self.upper_bound):
            raise ValueError("decision variable bounds must be finite")
        if self.lower_bound > self.upper_bound:
            raise ValueError("lower_bound must be less than or equal to upper_bound")


class ObjectiveFunction(Protocol):
    """A deterministic objective to minimize over a decision vector."""

    @property
    def name(self) -> str: ...

    def evaluate(self, decision: tuple[float, ...]) -> float: ...


class Constraint(Protocol):
    """A deterministic inequality constraint; values <= 0 are feasible."""

    @property
    def name(self) -> str: ...

    def evaluate(self, decision: tuple[float, ...]) -> float: ...


@dataclass(frozen=True)
class FunctionalObjective:
    name: str
    function: Callable[[tuple[float, ...]], float]

    def evaluate(self, decision: tuple[float, ...]) -> float:
        return float(self.function(decision))


@dataclass(frozen=True)
class FunctionalConstraint:
    name: str
    function: Callable[[tuple[float, ...]], float]

    def evaluate(self, decision: tuple[float, ...]) -> float:
        return float(self.function(decision))


@dataclass(frozen=True)
class VectorOptimizationProblem:
    """Compose variables, objectives, and signed inequality constraints."""

    variables: tuple[DecisionVariable, ...]
    objectives: tuple[ObjectiveFunction, ...]
    constraints: tuple[Constraint, ...] = ()

    def __post_init__(self) -> None:
        if not self.variables:
            raise ValueError("optimization problem must define decision variables")
        if not self.objectives:
            raise ValueError("optimization problem must define at least one objective")
        if len({variable.name for variable in self.variables}) != len(self.variables):
            raise ValueError("decision variable names must be unique")
        if any(not objective.name for objective in self.objectives):
            raise ValueError("objective names must not be empty")
        if any(not constraint.name for constraint in self.constraints):
            raise ValueError("constraint names must not be empty")

    @property
    def dimension(self) -> int:
        return len(self.variables)

    @property
    def bounds(self) -> tuple[tuple[float, ...], tuple[float, ...]]:
        return (
            tuple(variable.lower_bound for variable in self.variables),
            tuple(variable.upper_bound for variable in self.variables),
        )

    def evaluate(self, decision: Sequence[float]) -> Evaluation:
        vector = tuple(float(value) for value in decision)
        if len(vector) != self.dimension:
            raise ValueError("decision vector must match problem dimension")
        if any(not np.isfinite(value) for value in vector):
            raise ValueError("decision variables must be finite")
        lower, upper = self.bounds
        if any(value < lo or value > hi for value, lo, hi in zip(vector, lower, upper)):
            raise ValueError("decision variables must lie within problem bounds")
        evaluation = Evaluation(
            objectives=tuple(objective.evaluate(vector) for objective in self.objectives),
            inequality_constraints=tuple(constraint.evaluate(vector) for constraint in self.constraints),
        )
        if any(not np.isfinite(value) for value in evaluation.objectives + evaluation.inequality_constraints):
            raise ValueError("objectives and constraint values must be finite")
        return evaluation


@dataclass(frozen=True)
class Fitness:
    """Objective vector and aggregate positive constraint violation."""

    objectives: tuple[float, ...]
    constraint_violation: float

    @property
    def feasible(self) -> bool:
        return self.constraint_violation == 0.0

    def dominates(self, other: "Fitness") -> bool:
        if self.feasible != other.feasible:
            return self.feasible
        if not self.feasible and self.constraint_violation != other.constraint_violation:
            return self.constraint_violation < other.constraint_violation
        if len(self.objectives) != len(other.objectives):
            raise ValueError("fitness objective counts must match")
        return all(a <= b for a, b in zip(self.objectives, other.objectives)) and any(
            a < b for a, b in zip(self.objectives, other.objectives)
        )


def constraint_violation(evaluation: Evaluation) -> float:
    """Sum positive parts of signed inequality constraints."""

    return sum(max(0.0, value) for value in evaluation.inequality_constraints)


def evaluate_fitness(problem: OptimizationProblem, decision: Sequence[float]) -> tuple[CandidateSolution, Fitness]:
    """Validate and evaluate a candidate, returning its solver-neutral fitness."""

    candidate = evaluate_candidate(problem, decision)
    fitness = Fitness(candidate.evaluation.objectives, constraint_violation(candidate.evaluation))
    return candidate, fitness


class PopulationInitializer(Protocol):
    """Create candidate decision vectors for a problem using a seeded generator."""

    def initialize(
        self, problem: OptimizationProblem, population_size: int, rng: np.random.Generator
    ) -> tuple[tuple[float, ...], ...]: ...


@dataclass(frozen=True)
class UniformPopulationInitializer:
    """Sample each coordinate independently and uniformly within its bounds."""

    def initialize(
        self, problem: OptimizationProblem, population_size: int, rng: np.random.Generator
    ) -> tuple[tuple[float, ...], ...]:
        if population_size <= 0:
            raise ValueError("population_size must be positive")
        lower, upper = problem.bounds
        if len(lower) != problem.dimension or len(upper) != problem.dimension:
            raise ValueError("problem bounds must match problem dimension")
        samples = rng.uniform(lower, upper, size=(population_size, problem.dimension))
        return tuple(tuple(float(value) for value in row) for row in samples)


@dataclass(frozen=True)
class TerminationCriteria:
    """Shared generation/evaluation budgets and optional objective targets."""

    max_generations: int
    max_evaluations: int | None = None
    target_objectives: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if self.max_generations <= 0:
            raise ValueError("max_generations must be positive")
        if self.max_evaluations is not None and self.max_evaluations <= 0:
            raise ValueError("max_evaluations must be positive")
        if self.target_objectives is not None and not self.target_objectives:
            raise ValueError("target_objectives must not be empty")
        if self.target_objectives is not None and any(not np.isfinite(value) for value in self.target_objectives):
            raise ValueError("target objectives must be finite")

    def reached(
        self, generation: int, evaluations: int, best: CandidateSolution | None = None
    ) -> bool:
        if generation >= self.max_generations:
            return True
        if self.max_evaluations is not None and evaluations >= self.max_evaluations:
            return True
        return (
            best is not None
            and best.evaluation.feasible
            and self.target_objectives is not None
            and len(best.evaluation.objectives) == len(self.target_objectives)
            and all(value <= target for value, target in zip(best.evaluation.objectives, self.target_objectives))
        )


class ConvergenceHistory:
    """Append-only generation summaries suitable for single or multiple objectives."""

    def __init__(self) -> None:
        self._records: list[ConvergenceRecord] = []

    @property
    def records(self) -> tuple[ConvergenceRecord, ...]:
        return tuple(self._records)

    def append(self, record: ConvergenceRecord) -> None:
        if record.generation < 0:
            raise ValueError("generation must be nonnegative")
        if self._records and record.generation <= self._records[-1].generation:
            raise ValueError("convergence generations must be strictly increasing")
        if record.evaluations < 0 or record.population_size < 0:
            raise ValueError("evaluation and population counts must be nonnegative")
        if not 0 <= record.feasible_count <= record.population_size:
            raise ValueError("feasible_count must not exceed population_size")
        self._records.append(record)
