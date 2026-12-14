"""Deterministic random number generator creation for experiment runs."""

import numpy as np


def create_rng(random_seed: int) -> np.random.Generator:
    """Create an isolated NumPy generator from a nonnegative experiment seed."""

    if isinstance(random_seed, bool) or random_seed < 0:
        raise ValueError("random_seed must be a nonnegative integer")
    return np.random.default_rng(random_seed)
