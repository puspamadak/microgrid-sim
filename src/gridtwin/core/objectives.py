"""Solver-neutral objective interfaces and adapters."""

from dataclasses import dataclass
from typing import Callable, Protocol


def weighted_unserved_energy_kwh(
    demand_kw: tuple[tuple[float, ...], ...],
    served_fractions: tuple[tuple[float, ...], ...],
    priority_weights: tuple[float, ...],
    timestep_hours: float,
) -> float:
    """Calculate sum(weight * unserved power * timestep) in kWh."""
    if not demand_kw or len(demand_kw) != len(priority_weights):
        raise ValueError("one priority weight is required per demand profile")
    if len(served_fractions) != len(demand_kw):
        raise ValueError("served fractions must match demand profiles")
    if timestep_hours <= 0:
        raise ValueError("timestep_hours must be positive")
    total = 0.0
    for load_index, demand_profile in enumerate(demand_kw):
        fractions = served_fractions[load_index]
        if len(fractions) != len(demand_profile):
            raise ValueError("served fractions must match demand horizon")
        for demand, fraction in zip(demand_profile, fractions):
            if demand < 0 or not 0 <= fraction <= 1:
                raise ValueError("demand must be nonnegative and fractions must be in [0,1]")
            total += priority_weights[load_index] * demand * (1.0 - fraction) * timestep_hours
    return total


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
