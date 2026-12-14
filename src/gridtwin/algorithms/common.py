"""Shared implementation primitives for population-based optimizers."""

from __future__ import annotations

from dataclasses import dataclass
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


@dataclass(frozen=True)
class RankedCandidate:
    """A validated candidate and solver-neutral fitness values."""

    candidate: CandidateSolution
    objectives: tuple[float, ...]
    constraint_violation: float

    @property
    def feasible(self) -> bool:
        return self.constraint_violation == 0.0

    def rank_key(self) -> tuple[float, ...]:
        if self.feasible:
            return (0.0, 0.0, *self.objectives)
        return (1.0, self.constraint_violation, *self.objectives)


def evaluate_population(
    problem: OptimizationProblem,
    positions: Iterable[Sequence[float]],
) -> tuple[list[RankedCandidate], int]:
    """Validate, clip-free evaluate, and rank a population."""

    ranked: list[RankedCandidate] = []
    for position in positions:
        candidate, fitness = evaluate_fitness(problem, position)
        ranked.append(
            RankedCandidate(candidate, fitness.objectives, fitness.constraint_violation)
        )
    return ranked, len(ranked)


def clip_position(position: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """Clamp decision coordinates to problem bounds, without changing problem state."""

    return np.clip(position, lower, upper)


def best_ranked(ranked: Iterable[RankedCandidate]) -> RankedCandidate:
    """Select one deterministic best candidate using constrained lexicographic ranking."""

    return min(ranked, key=lambda item: item.rank_key())


def convergence_record(
    generation: int,
    evaluations: int,
    population: Sequence[RankedCandidate],
) -> ConvergenceRecord:
    """Summarize a population for one convergence-history entry."""

    best = best_ranked(population)
    return ConvergenceRecord(
        generation=generation,
        evaluations=evaluations,
        population_size=len(population),
        feasible_count=sum(item.feasible for item in population),
        best_objectives=best.objectives,
        best_constraint_violation=best.constraint_violation,
    )


def build_result(
    *,
    population: Sequence[RankedCandidate],
    evaluations: int,
    started_at: float,
    random_seed: int,
    history: Sequence[ConvergenceRecord],
) -> OptimizationResult:
    """Build an immutable result with the population ordered by rank."""

    ordered = sorted(population, key=lambda item: item.rank_key())
    return OptimizationResult(
        candidates=tuple(item.candidate for item in ordered),
        evaluations=evaluations,
        runtime_seconds=perf_counter() - started_at,
        random_seed=random_seed,
        convergence_history=tuple(history),
    )


def validate_population_settings(population_size: int, iterations: int) -> None:
    if population_size <= 1:
        raise ValueError("population_size must be greater than one")
    if iterations <= 0:
        raise ValueError("iterations must be positive")
