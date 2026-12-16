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
    """Return supply minus demand; a balanced step has zero error."""

    return (
        pv_generation_kw
        + wind_generation_kw
        + conventional_generation_kw
        + battery_power_kw
        + grid_import_kw
        + unserved_load_kw
        - grid_export_kw
        - load_kw
    )
