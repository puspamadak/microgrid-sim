"""Deterministic random number generator creation for experiment runs."""

import numpy as np


def validate_seed(random_seed: int) -> int:
    """Validate and return a nonnegative integer experiment seed."""

    if isinstance(random_seed, bool) or not isinstance(random_seed, int) or random_seed < 0:
        raise ValueError("random_seed must be a nonnegative integer")
    return random_seed


def create_rng(random_seed: int) -> np.random.Generator:
    """Create an isolated NumPy generator from a nonnegative experiment seed."""

    return np.random.default_rng(validate_seed(random_seed))
