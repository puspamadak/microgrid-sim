"""Immutable experiment scenario definitions."""

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from gridtwin.core.interfaces import OptimizationProblem

OutputDecoder = Callable[[Sequence[float]], Mapping[str, Any]]


@dataclass(frozen=True)
class ExperimentScenario:
    """A named immutable input case shared unchanged by every algorithm/run."""

    name: str
    problem: OptimizationProblem
    configuration: Mapping[str, Any] = field(default_factory=dict)
    output_decoder: OutputDecoder | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("scenario name must not be empty")
