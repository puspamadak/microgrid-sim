"""Shared validation and profile helpers for network inputs."""

from math import isfinite


def _validate_profile(values: tuple[float, ...], label: str, *, nonnegative: bool = False) -> None:
    if not values or any(not isfinite(value) for value in values):
        raise ValueError(f"{label} must contain finite values")
    if nonnegative and any(value < 0 for value in values):
        raise ValueError(f"{label} must be nonnegative")


def _validate_bus(bus: int) -> None:
    if isinstance(bus, bool) or not isinstance(bus, int) or not 1 <= bus <= 33:
        raise ValueError("bus indices must be between 1 and 33")


def _validate_profile_lengths(profiles: tuple[tuple[float, ...], ...]) -> None:
    lengths = {len(profile) for profile in profiles}
    steps = max(lengths, default=1)
    if any(length not in (1, steps) for length in lengths):
        raise ValueError("profiles must have length 1 or match the longest profile")


def _profile_value(profile: tuple[float, ...], step: int) -> float:
    return profile[0] if len(profile) == 1 else profile[step]
