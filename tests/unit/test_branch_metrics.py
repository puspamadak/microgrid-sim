from math import nan

import pytest

from gridtwin.network.base import LineResult
from gridtwin.network.branch_metrics import (
    branch_current_metrics,
    validate_branch_rating_ka,
    with_relative_current_utilization,
)


@pytest.mark.parametrize(
    ("rating_ka", "reason"),
    (
        (None, "missing"),
        (True, "boolean"),
        (0.0, "positive"),
        (-0.1, "positive"),
        (nan, "non-finite"),
        (99999.0, "placeholder"),
    ),
)
def test_invalid_ratings_do_not_produce_thermal_loading(
    rating_ka: float | None, reason: str
) -> None:
    metrics = branch_current_metrics(0.12, 0.11, rating_ka)

    assert metrics["current_a"] == pytest.approx(120.0)
    assert metrics["rated_current_a"] is None
    assert metrics["loading_percent"] is None
    assert reason in str(metrics["loading_unavailable_reason"])


def test_valid_rating_converts_units_and_calculates_loading() -> None:
    metrics = branch_current_metrics(0.10, 0.12, 0.20)

    assert validate_branch_rating_ka(0.20) == (0.20, None)
    assert metrics["current_a"] == pytest.approx(120.0)
    assert metrics["rated_current_a"] == pytest.approx(200.0)
    assert metrics["loading_percent"] == pytest.approx(60.0)
    assert metrics["loading_unavailable_reason"] is None


def test_relative_current_utilization_is_snapshot_normalized_and_zero_safe() -> None:
    def line(number: int, current_a: float | None) -> LineResult:
        return LineResult(
            line=number,
            from_bus=number,
            to_bus=number + 1,
            in_service=True,
            active_loss_kw=0.0,
            reactive_loss_kvar=0.0,
            loading_percent=None,
            current_a=current_a,
        )

    relative = with_relative_current_utilization(
        (line(1, 0.0), line(2, 50.0), line(3, None))
    )
    assert [item.relative_current_utilization_percent for item in relative] == [
        0.0,
        100.0,
        None,
    ]

    zero = with_relative_current_utilization((line(1, 0.0), line(2, 0.0)))
    assert [item.relative_current_utilization_percent for item in zero] == [0.0, 0.0]
