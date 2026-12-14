"""Pareto-front utilities for minimization problems."""

from __future__ import annotations

from math import isfinite
from typing import Sequence

import numpy as np

from gridtwin.optimization.problem import CandidateSolution


def _constraint_violation(candidate: CandidateSolution) -> float:
    return sum(max(0.0, value) for value in candidate.evaluation.inequality_constraints)


def _dominates(left: CandidateSolution, right: CandidateSolution) -> bool:
    left_violation = _constraint_violation(left)
    right_violation = _constraint_violation(right)
    if (left_violation == 0.0) != (right_violation == 0.0):
        return left_violation == 0.0
    if left_violation and right_violation and left_violation != right_violation:
        return left_violation < right_violation
    left_values = left.evaluation.objectives
    right_values = right.evaluation.objectives
    if len(left_values) != len(right_values):
        raise ValueError("candidate objective counts must match")
    return all(a <= b for a, b in zip(left_values, right_values)) and any(
        a < b for a, b in zip(left_values, right_values)
    )


def non_dominated_solutions(
    candidates: Sequence[CandidateSolution],
) -> tuple[CandidateSolution, ...]:
    """Return constrained non-dominated candidates, preserving input order.

    Feasible candidates dominate infeasible ones. If the population is
    infeasible, only candidates with minimum summed positive constraint
    violation can appear on the returned front.
    """

    if not candidates:
        return ()
    objective_count = len(candidates[0].evaluation.objectives)
    if any(len(candidate.evaluation.objectives) != objective_count for candidate in candidates):
        raise ValueError("candidate objective counts must match")

    feasible = [candidate for candidate in candidates if _constraint_violation(candidate) == 0.0]
    if feasible:
        eligible = feasible
    else:
        minimum_violation = min(_constraint_violation(candidate) for candidate in candidates)
        eligible = [
            candidate
            for candidate in candidates
            if _constraint_violation(candidate) == minimum_violation
        ]
    return tuple(
        candidate
        for index, candidate in enumerate(eligible)
        if not any(
            other_index != index and _dominates(other, candidate)
            for other_index, other in enumerate(eligible)
        )
    )


def hypervolume(
    candidates: Sequence[CandidateSolution], reference_point: Sequence[float]
) -> float:
    """Compute minimization hypervolume for feasible non-dominated candidates.

    The reference point is explicit because hypervolume is meaningless without
    a declared dominated region. Solutions outside that region contribute zero.
    """

    reference = np.asarray(reference_point, dtype=float)
    if reference.ndim != 1 or reference.size == 0 or not np.isfinite(reference).all():
        raise ValueError("reference_point must be a nonempty finite vector")
    front = non_dominated_solutions(candidates)
    if any(len(candidate.evaluation.objectives) != reference.size for candidate in front):
        raise ValueError("reference point dimension must match objective count")
    points = [
        candidate.evaluation.objectives
        for candidate in front
        if _constraint_violation(candidate) == 0.0
        and all(value <= limit for value, limit in zip(candidate.evaluation.objectives, reference))
    ]
    if not points:
        return 0.0
    from pymoo.indicators.hv import HV

    value = float(HV(ref_point=reference).do(np.asarray(points, dtype=float)))
    if not isfinite(value):
        raise ValueError("hypervolume computation produced a non-finite value")
    return value