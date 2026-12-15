"""Algorithm-independent optimizer contract."""

from typing import Protocol

from gridtwin.core.interfaces import OptimizationProblem
from gridtwin.optimization.problem import OptimizationResult


class Optimizer(Protocol):
    """Search an optimization problem and return candidate solutions only."""

    def optimize(self, problem: OptimizationProblem, random_seed: int) -> OptimizationResult:
        """Run a seeded search; implementations must not manipulate simulators."""
