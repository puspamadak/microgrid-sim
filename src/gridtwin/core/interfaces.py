"""Solver-neutral interfaces shared across GridTwin's optimization modules."""

from __future__ import annotations

from typing import Protocol, Sequence, TYPE_CHECKING

if TYPE_CHECKING:
    from gridtwin.optimization.problem import Evaluation


class OptimizationProblem(Protocol):
    """Pure problem interface; implementations evaluate decisions without simulator state."""

    @property
    def dimension(self) -> int:
        """Number of decision variables."""

    @property
    def bounds(self) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """Lower and upper decision-variable bounds."""

    def evaluate(self, decision: Sequence[float]) -> Evaluation:
        """Evaluate an immutable candidate without mutating simulator state."""
