"""Firefly Algorithm."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from gridtwin.optimization.common import (
    build_result,
    clip_position,
    convergence_record,
    evaluate_population,
    validate_population_settings,
)
from gridtwin.optimization.problem import OptimizationProblem, OptimizationResult


def firefly_update(
    position: np.ndarray,
    brighter: np.ndarray,
    attraction: float,
    alpha: float,
    random_step: np.ndarray,
) -> np.ndarray:
    """Apply x_i = x_i + beta*r^(x_j-x_i) + alpha*epsilon."""

    return position + attraction * (brighter - position) + alpha * random_step


@dataclass(frozen=True)
class FireflyAlgorithm:
    """FA: brighter fireflies attract darker fireflies through light absorption."""

    population_size: int = 30
    iterations: int = 100
    beta0: float = 1.0
    gamma: float = 1.0
    alpha: float = 0.2
    alpha_decay: float = 0.97

    def __post_init__(self) -> None:
        validate_population_settings(self.population_size, self.iterations)
        if self.beta0 < 0 or self.gamma < 0:
            raise ValueError("beta0 and gamma must be nonnegative")
        if self.alpha < 0:
            raise ValueError("alpha must be nonnegative")
        if not 0 < self.alpha_decay <= 1:
            raise ValueError("alpha_decay must be between zero and one")

    def optimize(self, problem: OptimizationProblem, random_seed: int) -> OptimizationResult:
        started_at = perf_counter()
        rng = np.random.default_rng(random_seed)
        lower = np.asarray(problem.bounds[0], dtype=float)
        upper = np.asarray(problem.bounds[1], dtype=float)
        span = upper - lower
        positions = clip_position(rng.uniform(lower, upper, (self.population_size, problem.dimension)), lower, upper)
        population, evaluations = evaluate_population(problem, positions)
        history = [convergence_record(0, evaluations, population)]
        alpha = self.alpha

        for generation in range(1, self.iterations + 1):
            updated = positions.copy()
            for i in range(self.population_size):
                for j in range(self.population_size):
                    if population[j].rank_key() >= population[i].rank_key():
                        continue
                    distance = np.linalg.norm(positions[i] - positions[j])
                    beta = self.beta0 * np.exp(-self.gamma * distance * distance)
                    random_step = rng.uniform(-0.5, 0.5, problem.dimension)
                    updated[i] = firefly_update(updated[i], positions[j], beta, alpha, random_step)
                    updated[i] = clip_position(updated[i], lower, upper)
            positions = updated
            population, new_evaluations = evaluate_population(problem, positions)
            evaluations += new_evaluations
            history.append(convergence_record(generation, evaluations, population))
            alpha *= self.alpha_decay

        return build_result(
            population=population,
            evaluations=evaluations,
            started_at=started_at,
            random_seed=random_seed,
            history=history,
        )
