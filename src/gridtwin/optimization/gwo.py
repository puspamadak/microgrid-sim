"""Grey Wolf Optimizer."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gridtwin.optimization.common import (
    build_result,
    clip_position,
    convergence_record,
    evaluate_population,
    validate_population_settings,
)
from gridtwin.optimization.problem import OptimizationProblem, OptimizationResult


def gwo_leader_position(
    leader: np.ndarray,
    position: np.ndarray,
    coefficient_a: float,
    r1: np.ndarray,
    r2: np.ndarray,
) -> np.ndarray:
    """Apply X1 = X_leader - A*|C*X_leader-X| for one alpha/beta/delta leader."""

    a = 2.0 * coefficient_a * r1 - coefficient_a
    c = 2.0 * r2
    return leader - a * np.abs(c * leader - position)


@dataclass(frozen=True)
class GreyWolfOptimizer:
    """GWO with alpha, beta, and delta leadership and the standard a-line decay."""

    population_size: int = 30
    iterations: int = 100

    def __post_init__(self) -> None:
        validate_population_settings(self.population_size, self.iterations)

    def optimize(self, problem: OptimizationProblem, random_seed: int) -> OptimizationResult:
        from time import perf_counter

        started_at = perf_counter()
        rng = np.random.default_rng(random_seed)
        lower = np.asarray(problem.bounds[0], dtype=float)
        upper = np.asarray(problem.bounds[1], dtype=float)
        positions = clip_position(rng.uniform(lower, upper, (self.population_size, problem.dimension)), lower, upper)
        population, evaluations = evaluate_population(problem, positions)
        history = [convergence_record(0, evaluations, population)]

        for generation in range(1, self.iterations + 1):
            leaders = sorted(range(self.population_size), key=lambda i: population[i].rank_key())[:3]
            alpha, beta, delta = (positions[i].copy() for i in leaders)
            coefficient_a = 2.0 * (1.0 - generation / self.iterations)

            updated = np.empty_like(positions)
            for i, position in enumerate(positions):
                x1 = gwo_leader_position(alpha, position, coefficient_a, rng.random(problem.dimension), rng.random(problem.dimension))
                x2 = gwo_leader_position(beta, position, coefficient_a, rng.random(problem.dimension), rng.random(problem.dimension))
                x3 = gwo_leader_position(delta, position, coefficient_a, rng.random(problem.dimension), rng.random(problem.dimension))
                updated[i] = clip_position((x1 + x2 + x3) / 3.0, lower, upper)

            positions = updated
            population, new_evaluations = evaluate_population(problem, positions)
            evaluations += new_evaluations
            history.append(convergence_record(generation, evaluations, population))

        return build_result(
            population=population,
            evaluations=evaluations,
            started_at=started_at,
            random_seed=random_seed,
            history=history,
        )
