"""Statistical analysis for repeated experiments."""
"""Summary statistics for independent experiment outcomes."""

from dataclasses import dataclass
from statistics import mean, stdev
from typing import Sequence


@dataclass(frozen=True)
class SummaryStatistics:
    count: int
    mean: float
    sample_standard_deviation: float | None


def summarize(values: Sequence[float]) -> SummaryStatistics:
    """Return mean and sample standard deviation for nonempty run outcomes."""

    if not values:
        raise ValueError("at least one observation is required")
    return SummaryStatistics(len(values), mean(values), stdev(values) if len(values) > 1 else None)
