"""Plotting entry points; plotting backends are imported only by implementations."""


def plot_time_series(*args: object, **kwargs: object) -> None:
    """Reserved interface for research plots; not implemented in the foundation release."""

    raise NotImplementedError("time-series plotting is not implemented yet")
