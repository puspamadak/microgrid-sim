"""Power-balance calculations for the time-series microgrid simulator."""


def balance_error_kw(
    *,
    pv_generation_kw: float,
    wind_generation_kw: float,
    battery_power_kw: float,
    grid_import_kw: float,
    unserved_load_kw: float,
    grid_export_kw: float,
    load_kw: float,
    conventional_generation_kw: float = 0.0,
) -> float:
    """Return physical supply minus served demand; unserved demand is not supply.

    ``load_kw`` is the demand actually served after demand response and
    involuntary shedding. ``unserved_load_kw`` is retained for call
    compatibility and reporting, but does not enter the physical balance.
    """

    return (
        pv_generation_kw
        + wind_generation_kw
        + conventional_generation_kw
        + battery_power_kw
        + grid_import_kw
        - grid_export_kw
        - load_kw
    )
