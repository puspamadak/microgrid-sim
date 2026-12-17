"""Particle Swarm Optimization with configurable convergence diagnostics.

All objectives are treated in a single configured direction. ``min`` matches
the original implementation; ``max`` ranks objective values by negation while
reporting raw objective values in the convergence history. Feasibility uses
the problem contract (all inequality constraint values <= 0). Infeasible
candidates never define the best feasible objective used for early stopping.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from time import perf_counter

import numpy as np

from gridtwin.optimization.common import (
    RankedCandidate,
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


def _begin_generation(problem: OptimizationProblem, generation: int) -> None:
    """Notify optional diagnostic-aware problems of the active generation."""

    hook = getattr(problem, "begin_generation", None)
    if callable(hook):
        hook(generation)


@dataclass(frozen=True)
class ParticleSwarmOptimizer:
    """PSO with optional stagnation-based early stopping and diversity records.

    ``convergence_patience`` is the number of consecutive generations whose
    best-feasible primary-objective improvement is at most
    ``convergence_tolerance`` before stopping. ``None`` preserves fixed-iteration
    behavior. Early stopping is only permitted at or after
    ``convergence_min_generations`` and never occurs when no feasible candidate
    exists. Negative objective direction is handled by ``objective_direction``.
    Diversity counts compare bounded decisions after normalization to ``[0, 1]``
    with max-norm tolerance ``diversity_tolerance``.
    """

    population_size: int = 30
    iterations: int = 100
    inertia: float = 0.72
    cognitive: float = 1.49
    social: float = 1.49
    velocity_clamp: float | None = None
    convergence_patience: int | None = None
    convergence_tolerance: float = 0.0
    convergence_min_generations: int = 1
    objective_direction: str = "min"
    diversity_tolerance: float = 1e-6

    def __post_init__(self) -> None:
        validate_population_settings(self.population_size, self.iterations)
        if self.inertia < 0:
            raise ValueError("inertia must be nonnegative")
        if self.cognitive < 0 or self.social < 0:
            raise ValueError("cognitive and social parameters must be nonnegative")
        if self.velocity_clamp is not None and self.velocity_clamp <= 0:
            raise ValueError("velocity_clamp must be positive")
        if self.convergence_patience is not None and self.convergence_patience < 1:
            raise ValueError("convergence_patience must be at least one generation")
        if not isfinite(self.convergence_tolerance) or self.convergence_tolerance < 0:
            raise ValueError("convergence_tolerance must be finite and nonnegative")
        if self.convergence_min_generations < 1:
            raise ValueError("convergence_min_generations must be at least one")
        if self.objective_direction not in ("min", "max"):
            raise ValueError("objective_direction must be 'min' or 'max'")
        if not isfinite(self.diversity_tolerance) or self.diversity_tolerance < 0:
            raise ValueError("diversity_tolerance must be finite and nonnegative")

    def optimize(self, problem: OptimizationProblem, random_seed: int) -> OptimizationResult:
        started_at = perf_counter()
        rng = np.random.default_rng(random_seed)
        lower = np.asarray(problem.bounds[0], dtype=float)
        upper = np.asarray(problem.bounds[1], dtype=float)
        if lower.size != problem.dimension or upper.size != problem.dimension:
            raise ValueError("problem bounds must match problem dimension")

        _begin_generation(problem, 0)
        positions = clip_position(rng.uniform(lower, upper, (self.population_size, problem.dimension)), lower, upper)
        span = upper - lower
        velocities = rng.uniform(-span, span, positions.shape) * 0.1
        population, evaluations = evaluate_population(
            problem, positions, objective_direction=self.objective_direction
        )
        personal_positions = positions.copy()
        personal = population

        best_personal = min(range(self.population_size), key=lambda i: personal[i].rank_key())
        global_position = personal_positions[best_personal].copy()
        bounds = (tuple(float(value) for value in lower), tuple(float(value) for value in upper))
        sign = 1.0 if self.objective_direction == "min" else -1.0

        def best_feasible_in(candidates: list[RankedCandidate]) -> RankedCandidate | None:
            feasible = [item for item in candidates if item.feasible]
            return min(feasible, key=lambda item: item.rank_key()) if feasible else None

        global_best_feasible = best_feasible_in(population)
        history = [
            convergence_record(
                0,
                evaluations,
                population,
                bounds=bounds,
                objective_direction=self.objective_direction,
                diversity_tolerance=self.diversity_tolerance,
            )
        ]
        stagnant_generations = 0
        termination_reason: str | None = None
        converged = False
        stopping_generation = 0

        for generation in range(1, self.iterations + 1):
            _begin_generation(problem, generation)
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

            population, new_evaluations = evaluate_population(
                problem, positions, objective_direction=self.objective_direction
            )
            evaluations += new_evaluations

            previous_feasible_signed = (
                sign * global_best_feasible.objectives[0]
                if global_best_feasible is not None
                else None
            )
            generation_best_feasible = best_feasible_in(population)
            if generation_best_feasible is not None and (
                global_best_feasible is None
                or generation_best_feasible.rank_key() < global_best_feasible.rank_key()
            ):
                global_best_feasible = generation_best_feasible
            current_feasible_signed = (
                sign * global_best_feasible.objectives[0]
                if global_best_feasible is not None
                else None
            )
            improvement = (
                previous_feasible_signed - current_feasible_signed
                if previous_feasible_signed is not None
                and current_feasible_signed is not None
                else None
            )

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
            history.append(
                convergence_record(
                    generation,
                    evaluations,
                    population,
                    bounds=bounds,
                    objective_direction=self.objective_direction,
                    objective_improvement=improvement,
                    diversity_tolerance=self.diversity_tolerance,
                )
            )
            stopping_generation = generation

            if self.convergence_patience is not None:
                if global_best_feasible is None or improvement is None:
                    stagnant_generations = 0
                elif improvement <= self.convergence_tolerance:
                    stagnant_generations += 1
                else:
                    stagnant_generations = 0
                if (
                    stagnant_generations >= self.convergence_patience
                    and generation >= self.convergence_min_generations
                ):
                    termination_reason = "convergence_tolerance_reached"
                    converged = True
                    break

        feasible_found = global_best_feasible is not None
        if termination_reason is None:
            termination_reason = (
                "max_iterations"
                if feasible_found
                else "max_iterations_no_feasible_candidate"
            )
        iterations_executed = len(history) - 1
        return build_result(
            population=population,
            evaluations=evaluations,
            started_at=started_at,
            random_seed=random_seed,
            history=history,
            termination_reason=termination_reason,
            stopping_generation=stopping_generation,
            iterations_executed=iterations_executed,
            max_iterations=self.iterations,
            converged=converged,
            feasible_candidate_found=feasible_found,
        )
