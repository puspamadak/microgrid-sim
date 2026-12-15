"""Solver-neutral objective interfaces and adapters."""

from dataclasses import dataclass
from typing import Callable, Protocol


class ObjectiveFunction(Protocol):
    """A deterministic objective to minimize over a decision vector."""

    @property
    def name(self) -> str: ...

    def evaluate(self, decision: tuple[float, ...]) -> float: ...


@dataclass(frozen=True)
class FunctionalObjective:
    """Adapt a function to the common objective interface."""

    name: str
    function: Callable[[tuple[float, ...]], float]

    def evaluate(self, decision: tuple[float, ...]) -> float:
        return float(self.function(decision))
