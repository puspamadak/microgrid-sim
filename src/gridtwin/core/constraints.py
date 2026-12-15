"""Solver-neutral inequality constraint interfaces and adapters."""

from dataclasses import dataclass
from typing import Callable, Protocol


class Constraint(Protocol):
    """A deterministic inequality constraint; values <= 0 are feasible."""

    @property
    def name(self) -> str: ...

    def evaluate(self, decision: tuple[float, ...]) -> float: ...


@dataclass(frozen=True)
class FunctionalConstraint:
    """Adapt a function to the common constraint interface."""

    name: str
    function: Callable[[tuple[float, ...]], float]

    def evaluate(self, decision: tuple[float, ...]) -> float:
        return float(self.function(decision))
