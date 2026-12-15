"""Convergence summaries used in cross-algorithm evaluation."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ConvergenceCharacteristics:
    mean_initial_objective: float | None
    mean_final_objective: float | None
    mean_objective_change: float | None
    mean_generation_to_final_best: float | None
