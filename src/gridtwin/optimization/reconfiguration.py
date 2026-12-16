"""Finite-candidate optimization for distribution network switching."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Callable, Sequence

from gridtwin.network.topology import SwitchAction


@dataclass(frozen=True)
class SwitchPlanEvaluation:
    """AC-scored result for one candidate switch sequence."""

    actions: tuple[SwitchAction, ...]
    feasible: bool
    constraint_violation: float
    objective: float
    failure_reason: str | None = None

    def __post_init__(self) -> None:
        if (
            not isfinite(self.constraint_violation)
            or self.constraint_violation < 0
            or not isfinite(self.objective)
        ):
            raise ValueError("switch plan scores must be finite and violation nonnegative")


@dataclass(frozen=True)
class NetworkReconfigurationResult:
    """Selected switch plan and auditable candidate evaluations."""

    selected: SwitchPlanEvaluation
    baseline: SwitchPlanEvaluation
    evaluations: tuple[SwitchPlanEvaluation, ...]


class NetworkReconfigurationOptimizer:
    """Enumerate a finite set of switch plans and prefer feasible AC outcomes.

    Candidate topology and AC evaluation stay outside this class. The caller
    supplies plans that pass its topology policy and an evaluator that returns
    constraint violation, objective, and any failure reason.
    """

    @staticmethod
    def _rank(item: SwitchPlanEvaluation) -> tuple[float, float, float]:
        return (
            0.0 if item.feasible else 1.0,
            item.constraint_violation,
            item.objective,
        )

    def optimize(
        self,
        candidate_plans: Sequence[tuple[SwitchAction, ...]],
        *,
        baseline: SwitchPlanEvaluation,
        evaluator: Callable[[tuple[SwitchAction, ...]], SwitchPlanEvaluation],
    ) -> NetworkReconfigurationResult:
        """Return the best improving candidate, or retain the baseline plan."""

        evaluations = tuple(evaluator(plan) for plan in candidate_plans)
        best = min((baseline, *evaluations), key=self._rank)
        selected = best if self._rank(best) < self._rank(baseline) else baseline
        return NetworkReconfigurationResult(selected, baseline, evaluations)
