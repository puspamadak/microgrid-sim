"""Genetic Algorithm with tournament selection and simulated binary operators."""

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


def sbx_crossover(
    parent_a: np.ndarray,
    parent_b: np.ndarray,
    rng: np.random.Generator,
    eta_c: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply the simulated-binary crossover equation coordinate-wise."""

    child_a = parent_a.copy()
    child_b = parent_b.copy()
    for i in range(parent_a.size):
        if rng.random() <= 0.5:
            x1 = min(parent_a[i], parent_b[i])
            x2 = max(parent_a[i], parent_b[i])
            if x2 - x1 < 1e-14:
                continue
            u = rng.random()
            if u <= 0.5:
                beta_q = (2.0 * u) ** (1.0 / (eta_c + 1.0))
            else:
                beta_q = (1.0 / (2.0 * (1.0 - u))) ** (1.0 / (eta_c + 1.0))
            child_a[i] = 0.5 * ((x1 + x2) - beta_q * (x2 - x1))
            child_b[i] = 0.5 * ((x1 + x2) + beta_q * (x2 - x1))
    return child_a, child_b


def polynomial_mutation(
    position: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    rng: np.random.Generator,
    eta_m: float,
    mutation_probability: float,
) -> np.ndarray:
    """Apply bounded polynomial mutation coordinate-wise."""

    child = position.copy()
    for i in range(child.size):
        if rng.random() >= mutation_probability:
            continue
        value = child[i]
        lo = lower[i]
        hi = upper[i]
        span = hi - lo
        if span == 0:
            continue
        u = rng.random()
        delta_l = (value - lo) / span
        delta_r = (hi - value) / span
        if u < 0.5:
            base = 2.0 * u + (1.0 - 2.0 * u) * (1.0 - delta_l) ** (eta_m + 1.0)
            delta_q = base ** (1.0 / (eta_m + 1.0)) - 1.0
        else:
            base = 2.0 * (1.0 - u) + 2.0 * (u - 0.5) * (1.0 - delta_r) ** (eta_m + 1.0)
            delta_q = 1.0 - base ** (1.0 / (eta_m + 1.0))
        child[i] = value + delta_q * span
    return np.clip(child, lower, upper)


@dataclass(frozen=True)
class GeneticAlgorithm:
    """GA with tournament selection, SBX crossover, and polynomial mutation."""

    population_size: int = 40
    iterations: int = 100
    crossover_probability: float = 0.9
    mutation_probability: float = 0.1
    tournament_size: int = 3
    eta_c: float = 20.0
    eta_m: float = 20.0
    elitism: int = 1

    def __post_init__(self) -> None:
        validate_population_settings(self.population_size, self.iterations)
        if not 0 <= self.crossover_probability <= 1:
            raise ValueError("crossover_probability must be between zero and one")
        if not 0 <= self.mutation_probability <= 1:
            raise ValueError("mutation_probability must be between zero and one")
        if self.tournament_size <= 1:
            raise ValueError("tournament_size must be greater than one")
        if self.tournament_size > self.population_size:
            raise ValueError("tournament_size must not exceed population_size")
        if self.eta_c <= 0 or self.eta_m <= 0:
            raise ValueError("eta_c and eta_m must be positive")
        if self.elitism < 0 or self.elitism >= self.population_size:
            raise ValueError("elitism must be between zero and population_size - 1")

    def optimize(self, problem: OptimizationProblem, random_seed: int) -> OptimizationResult:
        started_at = perf_counter()
        rng = np.random.default_rng(random_seed)
        lower = np.asarray(problem.bounds[0], dtype=float)
        upper = np.asarray(problem.bounds[1], dtype=float)
        positions = clip_position(rng.uniform(lower, upper, (self.population_size, problem.dimension)), lower, upper)
        population, evaluations = evaluate_population(problem, positions)
        history = [convergence_record(0, evaluations, population)]

        for generation in range(1, self.iterations + 1):
            ranked_indices = sorted(range(self.population_size), key=lambda i: population[i].rank_key())
            next_positions: list[np.ndarray] = []
            for i in range(min(self.elitism, self.population_size)):
                next_positions.append(positions[ranked_indices[i]].copy())

            def tournament() -> np.ndarray:
                contenders = rng.choice(self.population_size, size=self.tournament_size, replace=False)
                winner = min(contenders, key=lambda i: population[int(i)].rank_key())
                return positions[int(winner)].copy()

            while len(next_positions) < self.population_size:
                parent_a = tournament()
                parent_b = tournament()
                if rng.random() < self.crossover_probability:
                    child_a, child_b = sbx_crossover(parent_a, parent_b, rng, self.eta_c)
                else:
                    child_a, child_b = parent_a.copy(), parent_b.copy()
                next_positions.append(polynomial_mutation(child_a, lower, upper, rng, self.eta_m, self.mutation_probability))
                if len(next_positions) < self.population_size:
                    next_positions.append(polynomial_mutation(child_b, lower, upper, rng, self.eta_m, self.mutation_probability))

            positions = np.asarray(next_positions[:self.population_size])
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
