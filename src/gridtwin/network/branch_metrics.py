"""Validated branch current and thermal-rating measurements.

Currents and ratings are measured in A at the result boundary. IEEE-33
``case33bw`` uses 99999 kA as a placeholder, not a physical ampacity.
"""

from __future__ import annotations

from dataclasses import replace
from math import isclose, isfinite
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from gridtwin.network.base import LineResult

IEEE33_PLACEHOLDER_RATING_KA = 99999.0


def validate_branch_rating_ka(
    rating_ka: object,
) -> tuple[float | None, str | None]:
    """Return a supported positive rating in kA, or its unavailability reason."""
    if rating_ka is None:
        return None, "branch current rating is missing"
    if isinstance(rating_ka, bool):
        return None, "branch current rating must be numeric, not boolean"
    try:
        numeric_rating_ka = float(rating_ka)
    except (TypeError, ValueError, OverflowError):
        return None, "branch current rating is not numeric"
    if not isfinite(numeric_rating_ka):
        return None, "branch current rating is non-finite"
    if numeric_rating_ka <= 0:
        return None, "branch current rating must be positive"
    if isclose(numeric_rating_ka, IEEE33_PLACEHOLDER_RATING_KA, rel_tol=0.0, abs_tol=0.01):
        return None, "99999 kA is the IEEE-33 benchmark placeholder, not a thermal rating"
    if not isfinite(numeric_rating_ka * 1000.0):
        return None, "branch current rating cannot be represented in A"
    return numeric_rating_ka, None


def branch_current_metrics(
    current_from_ka: float | None,
    current_to_ka: float | None,
    rating_ka: object,
) -> dict[str, float | str | None]:
    """Calculate branch RMS current and valid thermal loading from AC results.

    The reported branch current is the larger measured terminal current. Loading
    uses ``current_a / rated_current_a * 100``; no P-only current approximation
    or rating fallback is used.
    """
    currents_ka = [
        abs(value)
        for value in (current_from_ka, current_to_ka)
        if value is not None and isfinite(value)
    ]
    converted_current_a = max(currents_ka) * 1000.0 if currents_ka else None
    current_a = (
        converted_current_a
        if converted_current_a is not None and isfinite(converted_current_a)
        else None
    )
    validated_rating_ka, rating_reason = validate_branch_rating_ka(rating_ka)
    rated_current_a = (
        validated_rating_ka * 1000.0 if validated_rating_ka is not None else None
    )
    loading_percent = (
        current_a / rated_current_a * 100.0
        if current_a is not None and rated_current_a is not None
        else None
    )
    loading_reason = rating_reason
    if loading_reason is None and current_a is None:
        loading_reason = "branch current measurement is unavailable"
    if loading_percent is not None and not isfinite(loading_percent):
        loading_percent = None
        loading_reason = "calculated thermal loading is non-finite"
    return {
        "current_a": current_a,
        "rated_current_a": rated_current_a,
        "loading_percent": loading_percent,
        "rating_unavailable_reason": rating_reason,
        "loading_unavailable_reason": loading_reason,
    }


def with_relative_current_utilization(
    lines: tuple[LineResult, ...],
) -> tuple[LineResult, ...]:
    """Normalize measured current to the maximum current in this snapshot."""
    maximum_current_a = max(
        (line.current_a for line in lines if line.current_a is not None),
        default=0.0,
    )
    return tuple(
        replace(
            line,
            relative_current_utilization_percent=(
                line.current_a / maximum_current_a * 100.0
                if line.current_a is not None and maximum_current_a > 0
                else 0.0 if line.current_a == 0.0 else None
            ),
        )
        for line in lines
    )
