"""NSGA-II multi-objective optimization using pymoo's established implementation."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from time import perf_counter
from typing import Sequence

import numpy as np

from gridtwin.optimization.framework import constraint_violation
from gridtwin.optimization.multiobjective import hypervolume, non_dominated_solutions
from gridtwin.optimization.problem import (
    CandidateSolution,
    ConvergenceRecord,
    Evaluation,
    OptimizationProblem,
    OptimizationResult,
)


def _population_candidates(
    decisions: np.ndarray,
    objectives: np.ndarray,
    constraints: np.ndarray | None,
) -> tuple[CandidateSolution, ...]:
    return tuple(
        CandidateSolution(
            tuple(float(value) for value in decision),
            Evaluation(
                tuple(float(value) for value in objective),
                () if constraints is None else tuple(float(value) for value in constraints[index]),
            ),
        )
        for index, (decision, objective) in enumerate(zip(decisions, objectives))
    )


@dataclass(frozen=True)
class NSGAII:
    """NSGA-II with feasibility-first constraints and optional hypervolume tracking.

    Pymoo supplies binary non-dominated sorting, crowding-distance survival,
    selection, SBX crossover, and polynomial mutation. All objectives are
    minimized; inequality constraint values use GridTwin's <= 0 convention.
    """

    population_size: int = 100
    generations: int = 100
    reference_point: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if self.population_size < 4:
            raise ValueError("NSGA-II population_size must be at least four")
        if self.generations <= 0:
            raise ValueError("generations must be positive")
        if self.reference_point is not None and (
            not self.reference_point or any(not isfinite(value) for value in self.reference_point)
        ):
            raise ValueError("reference_point must be a nonempty finite vector")

    def optimize(self, problem: OptimizationProblem, random_seed: int) -> OptimizationResult:
        from pymoo.algorithms.moo.nsga2 import NSGA2
        from pymoo.core.callback import Callback
        from pymoo.core.problem import Problem
        from pymoo.optimize import minimize

        started_at = perf_counter()
        dimension = problem.dimension
        lower = np.asarray(problem.bounds[0], dtype=float)
        upper = np.asarray(problem.bounds[1], dtype=float)
        if lower.size != dimension or upper.size != dimension:
            raise ValueError("problem bounds must match problem dimension")
        probe = problem.evaluate(tuple(float(value) for value in lower))
        if len(probe.objectives) < 2:
            raise ValueError("NSGA-II requires at least two objectives")
        if self.reference_point is not None and len(self.reference_point) != len(probe.objectives):
            raise ValueError("reference_point dimension must match objective count")

        class GridTwinProblem(Problem):
            def __init__(self) -> None:
                super().__init__(
                    n_var=dimension,
                    n_obj=len(probe.objectives),
                    n_ieq_constr=len(probe.inequality_constraints),
                    xl=lower,
                    xu=upper,
                )

            def _evaluate(self, x: np.ndarray, out: dict[str, np.ndarray], *args: object, **kwargs: object) -> None:
                evaluations = [
                    problem.evaluate(tuple(float(value) for value in decision)) for decision in x
                ]
                out["F"] = np.asarray([evaluation.objectives for evaluation in evaluations])
                if self.n_ieq_constr:
                    out["G"] = np.asarray(
                        [evaluation.inequality_constraints for evaluation in evaluations]
                    )

        history: list[ConvergenceRecord] = []
        reference = self.reference_point

        class StatisticsCallback(Callback):
            def _update(self, algorithm: object) -> None:
                population = algorithm.pop  # type: ignore[attr-defined]
                decisions = population.get("X")
                objectives = population.get("F")
                constraints = population.get("G")
                candidates = _population_candidates(decisions, objectives, constraints)
                front = non_dominated_solutions(candidates)
                feasible = [candidate for candidate in candidates if candidate.evaluation.feasible]
                best = min(
                    candidates,
                    key=lambda candidate: (
                        not candidate.evaluation.feasible,
                        constraint_violation(candidate.evaluation),
                        candidate.evaluation.objectives,
                    ),
                )
                generation = int(algorithm.n_gen)  # type: ignore[attr-defined]
                history.append(
                    ConvergenceRecord(
                        generation=generation,
                        evaluations=int(algorithm.evaluator.n_eval),  # type: ignore[attr-defined]
                        population_size=len(candidates),
                        feasible_count=len(feasible),
                        best_objectives=best.evaluation.objectives,
                        best_constraint_violation=constraint_violation(best.evaluation),
                        pareto_front_size=len(front),
                        hypervolume=(
                            None
                            if reference is None
                            else hypervolume(front, reference)
                        ),
                        mean_objectives=tuple(
                            float(value) for value in np.mean(objectives, axis=0)
                        ),
                    )
                )

        algorithm = NSGA2(pop_size=self.population_size)
        result = minimize(
            GridTwinProblem(),
            algorithm,
            termination=("n_gen", self.generations),
            seed=random_seed,
            callback=StatisticsCallback(),
            verbose=False,
        )
        final_population = result.pop
        decisions = final_population.get("X")
        objectives = final_population.get("F")
        constraints = final_population.get("G")
        candidates = _population_candidates(decisions, objectives, constraints)
        front = non_dominated_solutions(candidates)
        return OptimizationResult(
            candidates=front,
            evaluations=int(result.algorithm.evaluator.n_eval),
            runtime_seconds=perf_counter() - started_at,
            random_seed=random_seed,
            convergence_history=tuple(history),
        )