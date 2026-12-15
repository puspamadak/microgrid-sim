"""Experimental Spider-Monkey/Firefly hybrid; not a paper reproduction."""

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


def experimental_smofa_update(
    position: np.ndarray,
    local_leader: np.ndarray,
    brighter_firefly: np.ndarray | None,
    rng: np.random.Generator,
    leader_influence: float,
    beta0: float,
    gamma: float,
    alpha: float,
) -> np.ndarray:
    """Apply this experimental hybrid's group-leader and Firefly terms.

    The update is x + c*r1*(leader-x) + beta*(brighter-x) + alpha*epsilon,
    where beta=beta0*exp(-gamma*distance_squared), r1 is uniform on [0, 1],
    and epsilon is uniform on [-0.5, 0.5]. The Firefly term is omitted when
    no brighter candidate exists.
    """

    updated = position + leader_influence * rng.random(position.size) * (local_leader - position)
    if brighter_firefly is not None:
        distance_squared = float(np.sum((position - brighter_firefly) ** 2))
        attraction = beta0 * np.exp(-gamma * distance_squared)
        updated = updated + attraction * (brighter_firefly - position)
    return updated + alpha * rng.uniform(-0.5, 0.5, position.size)


@dataclass(frozen=True)
class ExperimentalSMOFA:
    """A transparent, experimental hybrid of group leadership and Firefly moves.

    No original SMO-FA paper/reference was supplied with GridTwin. This class
    therefore does not claim to reproduce a published hybrid procedure.
    """

    population_size: int = 30
    iterations: int = 100
    group_count: int = 3
    leader_influence: float = 0.5
    beta0: float = 1.0
    gamma: float = 1.0
    alpha: float = 0.2
    alpha_decay: float = 0.97

    def __post_init__(self) -> None:
        validate_population_settings(self.population_size, self.iterations)
        if not 1 <= self.group_count <= self.population_size:
            raise ValueError("group_count must be between one and population_size")
        if not 0.0 <= self.leader_influence <= 1.0:
            raise ValueError("leader_influence must be between zero and one")
        if self.beta0 < 0 or self.gamma < 0 or self.alpha < 0:
            raise ValueError("beta0, gamma, and alpha must be nonnegative")
        if not 0.0 < self.alpha_decay <= 1.0:
            raise ValueError("alpha_decay must be between zero and one")

    def optimize(self, problem: OptimizationProblem, random_seed: int) -> OptimizationResult:
        started_at = perf_counter()
        rng = np.random.default_rng(random_seed)
        lower = np.asarray(problem.bounds[0], dtype=float)
        upper = np.asarray(problem.bounds[1], dtype=float)
        positions = clip_position(
            rng.uniform(lower, upper, (self.population_size, problem.dimension)), lower, upper
        )
        population, evaluations = evaluate_population(problem, positions)
        history = [convergence_record(0, evaluations, population)]
        alpha = self.alpha

        for generation in range(1, self.iterations + 1):
            groups = np.array_split(rng.permutation(self.population_size), self.group_count)
            local_leaders: dict[int, int] = {}
            for group in groups:
                leader = min(group, key=lambda index: population[int(index)].rank_key())
                for index in group:
                    local_leaders[int(index)] = int(leader)

            updated = positions.copy()
            for index in range(self.population_size):
                brighter = [
                    other
                    for other in range(self.population_size)
                    if population[other].rank_key() < population[index].rank_key()
                ]
                firefly_target = (
                    positions[int(rng.choice(brighter))] if brighter else None
                )
                updated[index] = experimental_smofa_update(
                    positions[index],
                    positions[local_leaders[index]],
                    firefly_target,
                    rng,
                    self.leader_influence,
                    self.beta0,
                    self.gamma,
                    alpha,
                )
            positions = clip_position(updated, lower, upper)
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