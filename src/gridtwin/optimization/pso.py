"""Particle Swarm Optimization."""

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


def update_pso_velocity(
    velocity: np.ndarray,
    position: np.ndarray,
    personal_best: np.ndarray,
    global_best: np.ndarray,
    inertia: float,
    cognitive: float,
    social: float,
    r1: np.ndarray,
    r2: np.ndarray,
) -> np.ndarray:
    """Apply v = w*v + c1*r1*(p-x) + c2*r2*(g-x)."""

    return inertia * velocity + cognitive * r1 * (personal_best - position) + social * r2 * (
        global_best - position
    )


@dataclass(frozen=True)
class ParticleSwarmOptimizer:
    """PSO: velocity is momentum plus cognitive and social acceleration."""

    population_size: int = 30
    iterations: int = 100
    inertia: float = 0.72
    cognitive: float = 1.49
    social: float = 1.49
    velocity_clamp: float | None = None

    def __post_init__(self) -> None:
        validate_population_settings(self.population_size, self.iterations)
        if self.inertia < 0:
            raise ValueError("inertia must be nonnegative")
        if self.cognitive < 0 or self.social < 0:
            raise ValueError("cognitive and social parameters must be nonnegative")
        if self.velocity_clamp is not None and self.velocity_clamp <= 0:
            raise ValueError("velocity_clamp must be positive")

    def optimize(self, problem: OptimizationProblem, random_seed: int) -> OptimizationResult:
        started_at = perf_counter()
        rng = np.random.default_rng(random_seed)
        lower = np.asarray(problem.bounds[0], dtype=float)
        upper = np.asarray(problem.bounds[1], dtype=float)
        if lower.size != problem.dimension or upper.size != problem.dimension:
            raise ValueError("problem bounds must match problem dimension")

        positions = clip_position(rng.uniform(lower, upper, (self.population_size, problem.dimension)), lower, upper)
        span = upper - lower
        velocities = rng.uniform(-span, span, positions.shape) * 0.1
        population, evaluations = evaluate_population(problem, positions)
        personal_positions = positions.copy()
        personal = population

        best_personal = min(range(self.population_size), key=lambda i: personal[i].rank_key())
        global_position = personal_positions[best_personal].copy()
        history = [convergence_record(0, evaluations, population)]

        for generation in range(1, self.iterations + 1):
            for i in range(self.population_size):
                r1 = rng.random(problem.dimension)
                r2 = rng.random(problem.dimension)
                velocities[i] = update_pso_velocity(
                    velocities[i], positions[i], personal_positions[i], global_position,
                    self.inertia, self.cognitive, self.social, r1, r2,
                )
                if self.velocity_clamp is not None:
                    velocities[i] = np.clip(velocities[i], -self.velocity_clamp, self.velocity_clamp)
                positions[i] = clip_position(positions[i] + velocities[i], lower, upper)

            population, new_evaluations = evaluate_population(problem, positions)
            evaluations += new_evaluations
            for i in range(self.population_size):
                if population[i].rank_key() < personal[i].rank_key():
                    personal[i] = population[i]
                    personal_positions[i] = positions[i].copy()

            best_personal = min(range(self.population_size), key=lambda i: personal[i].rank_key())
            global_position = personal_positions[best_personal].copy()
            tracked_population = list(population)
            replacement_index = min(
                range(self.population_size),
                key=lambda i: tracked_population[i].rank_key(),
            )
            if personal[best_personal].rank_key() < tracked_population[replacement_index].rank_key():
                tracked_population[replacement_index] = personal[best_personal]
            population = tracked_population
            history.append(convergence_record(generation, evaluations, population))

        return build_result(
            population=population,
            evaluations=evaluations,
            started_at=started_at,
            random_seed=random_seed,
            history=history,
        )
