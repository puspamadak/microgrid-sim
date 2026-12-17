"""Shared implementation primitives for population-based optimizers."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from time import perf_counter
from typing import Iterable, Sequence

import numpy as np

from gridtwin.optimization.framework import evaluate_fitness
from gridtwin.optimization.problem import (
    CandidateSolution,
    ConvergenceRecord,
    OptimizationProblem,
    OptimizationResult,
)


ObjectiveDirection = str


def _objective_signs(objective_direction: ObjectiveDirection, count: int) -> tuple[float, ...]:
    if objective_direction == "min":
        return (1.0,) * count
    if objective_direction == "max":
        return (-1.0,) * count
    raise ValueError("objective_direction must be 'min' or 'max'")


@dataclass(frozen=True)
class RankedCandidate:
    """A validated candidate and solver-neutral fitness values.

    ``objectives`` always stores the raw objective values in problem units.
    ``objective_signs`` converts them into minimisation coordinates for
    lexicographic ranking; ``min`` uses +1 and ``max`` uses -1.
    """

    candidate: CandidateSolution
    objectives: tuple[float, ...]
    constraint_violation: float
    objective_signs: tuple[float, ...] = ()

    @property
    def feasible(self) -> bool:
        return self.constraint_violation == 0.0

    def signed_objectives(self) -> tuple[float, ...]:
        signs = self.objective_signs or (1.0,) * len(self.objectives)
        return tuple(sign * value for sign, value in zip(signs, self.objectives))

    def rank_key(self) -> tuple[float, ...]:
        if self.feasible:
            return (0.0, 0.0, *self.signed_objectives())
        return (1.0, self.constraint_violation, *self.signed_objectives())


def evaluate_population(
    problem: OptimizationProblem,
    positions: Iterable[Sequence[float]],
    *,
    objective_direction: ObjectiveDirection = "min",
) -> tuple[list[RankedCandidate], int]:
    """Validate, evaluate, and rank a population in minimisation coordinates."""

    if objective_direction not in ("min", "max"):
        raise ValueError("objective_direction must be 'min' or 'max'")
    ranked: list[RankedCandidate] = []
    for position in positions:
        candidate, fitness = evaluate_fitness(problem, position)
        ranked.append(
            RankedCandidate(
                candidate,
                fitness.objectives,
                fitness.constraint_violation,
                _objective_signs(objective_direction, len(fitness.objectives)),
            )
        )
    return ranked, len(ranked)


def clip_position(position: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """Clamp decision coordinates to problem bounds, without changing problem state."""

    return np.clip(position, lower, upper)


def best_ranked(ranked: Iterable[RankedCandidate]) -> RankedCandidate:
    """Select one deterministic best candidate using constrained lexicographic ranking."""

    return min(ranked, key=lambda item: item.rank_key())


def normalised_decision(
    decision: Sequence[float],
    bounds: tuple[Sequence[float], Sequence[float]],
) -> tuple[float, ...]:
    """Map a bounded decision vector onto ``[0, 1]`` per coordinate.

    Zero-width bounds are represented by zero in every compared vector. This
    comparator is used for deterministic diversity counts instead of raw
    floating-point equality.
    """

    lower, upper = bounds
    if len(decision) != len(lower) or len(lower) != len(upper):
        raise ValueError("decision and bounds must match problem dimension")
    values: list[float] = []
    for value, low, high in zip(decision, lower, upper):
        span = float(high) - float(low)
        if span <= 0.0:
            values.append(0.0)
        else:
            values.append((float(value) - float(low)) / span)
    return tuple(values)


def normalised_distance(
    left: Sequence[float],
    right: Sequence[float],
    bounds: tuple[Sequence[float], Sequence[float]],
) -> float:
    """Return the maximum normalized coordinate distance between two decisions."""

    left_normalised = normalised_decision(left, bounds)
    right_normalised = normalised_decision(right, bounds)
    if not left_normalised:
        return 0.0
    return max(
        abs(a - b) for a, b in zip(left_normalised, right_normalised)
    )


def count_unique_decisions(
    decisions: Iterable[Sequence[float]],
    bounds: tuple[Sequence[float], Sequence[float]],
    tolerance: float = 1e-6,
) -> int:
    """Count deterministic unique decisions under a normalized max-norm tolerance.

    Representatives are kept in first-seen order. A decision is considered a
    duplicate when its maximum normalized coordinate distance to an existing
    representative is less than or equal to ``tolerance``.
    """

    if not isfinite(tolerance) or tolerance < 0:
        raise ValueError("diversity tolerance must be finite and nonnegative")
    representatives: list[tuple[float, ...]] = []
    for decision in decisions:
        vector = normalised_decision(decision, bounds)
        if not any(
            not vector
            or max(abs(a - b) for a, b in zip(vector, representative)) <= tolerance
            for representative in representatives
        ):
            representatives.append(vector)
    return len(representatives)


def convergence_record(
    generation: int,
    evaluations: int,
    population: Sequence[RankedCandidate],
    *,
    bounds: tuple[Sequence[float], Sequence[float]] | None = None,
    objective_direction: ObjectiveDirection = "min",
    previous_record: ConvergenceRecord | None = None,
    objective_improvement: float | None = None,
    diversity_tolerance: float = 1e-6,
) -> ConvergenceRecord:
    """Summarize a population for one convergence-history entry."""

    if not population:
        raise ValueError("population must not be empty")
    if objective_direction not in ("min", "max"):
        raise ValueError("objective_direction must be 'min' or 'max'")
    best = best_ranked(population)
    feasible = [item for item in population if item.feasible]
    best_feasible = min(feasible, key=lambda item: item.rank_key()) if feasible else None
    signs = _objective_signs(objective_direction, len(best.objectives))
    worst_objectives = tuple(
        max(values, key=lambda value: sign * value)
        for sign, values in zip(
            signs,
            zip(*(item.objectives for item in population)),
        )
    )
    mean_objectives = tuple(
        sum(values) / len(population)
        for values in zip(*(item.objectives for item in population))
    )
    improvement = objective_improvement
    if (
        improvement is None
        and previous_record is not None
        and previous_record.best_feasible_objectives is not None
        and best_feasible is not None
    ):
        improvement = signs[0] * (
            previous_record.best_feasible_objectives[0]
            - best_feasible.objectives[0]
        )
    unique_candidates = (
        count_unique_decisions(
            (item.candidate.decision for item in population),
            bounds,
            diversity_tolerance,
        )
        if bounds is not None
        else None
    )
    return ConvergenceRecord(
        generation=generation,
        evaluations=evaluations,
        population_size=len(population),
        feasible_count=len(feasible),
        best_objectives=best.objectives,
        best_constraint_violation=best.constraint_violation,
        mean_objectives=mean_objectives,
        worst_objectives=worst_objectives,
        best_feasible_objectives=(
            best_feasible.objectives if best_feasible is not None else None
        ),
        objective_improvement=improvement,
        unique_candidates=unique_candidates,
    )


def build_result(
    *,
    population: Sequence[RankedCandidate],
    evaluations: int,
    started_at: float,
    random_seed: int,
    history: Sequence[ConvergenceRecord],
    termination_reason: str = "not_recorded",
    stopping_generation: int | None = None,
    iterations_executed: int | None = None,
    max_iterations: int | None = None,
    converged: bool = False,
    feasible_candidate_found: bool | None = None,
) -> OptimizationResult:
    """Build an immutable result with the population ordered by rank."""

    ordered = sorted(population, key=lambda item: item.rank_key())
    return OptimizationResult(
        candidates=tuple(item.candidate for item in ordered),
        evaluations=evaluations,
        runtime_seconds=perf_counter() - started_at,
        random_seed=random_seed,
        convergence_history=tuple(history),
        termination_reason=termination_reason,
        stopping_generation=stopping_generation,
        iterations_executed=iterations_executed,
        max_iterations=max_iterations,
        converged=converged,
        feasible_candidate_found=feasible_candidate_found,
    )


def validate_population_settings(population_size: int, iterations: int) -> None:
    if population_size <= 1:
        raise ValueError("population_size must be greater than one")
    if iterations <= 0:
        raise ValueError("iterations must be positive")
