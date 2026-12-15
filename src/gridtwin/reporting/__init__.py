"""Machine-readable result export and plotting interfaces."""

from gridtwin.reporting.export import export_batch, export_csv, export_json, export_parquet
from gridtwin.reporting.plots import (
    plot_algorithm_comparison,
    plot_convergence,
    plot_dispatch,
    plot_pareto_front,
    plot_power_losses,
    plot_voltage_profiles,
)
from gridtwin.reporting.report import RESULT_SCHEMA_VERSION, build_simulation_summary

__all__ = [
    "RESULT_SCHEMA_VERSION",
    "build_simulation_summary",
    "export_batch",
    "export_csv",
    "export_json",
    "export_parquet",
    "plot_algorithm_comparison",
    "plot_convergence",
    "plot_dispatch",
    "plot_pareto_front",
    "plot_power_losses",
    "plot_voltage_profiles",
]
