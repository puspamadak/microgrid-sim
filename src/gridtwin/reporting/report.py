"""Simulation summary construction for versioned result reports."""

import json
from typing import Any

from gridtwin.core.config import SimulationConfig
from gridtwin.core.types import SimulationResult

RESULT_SCHEMA_VERSION = "gridtwin.simulation.v1"


def build_simulation_summary(
    config: SimulationConfig,
    simulation: SimulationResult,
    flow_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    timestep_hours = config.timestep_minutes / 60
    converged = [row for row in flow_rows if row["converged"] is True]
    valid_constraint_results = [row for row in converged if isinstance(row["constraint_feasible"], bool)]
    voltage_rows = [row for row in flow_rows if row["converged"] is False]
    balance_tolerance = 1e-6
    max_balance_error = max((abs(value) for value in simulation.power_balance_error_kw), default=0.0)
    soc_bounds_ok = (
        config.battery is None
        or all(
            config.battery.min_soc - 1e-9 <= value <= config.battery.max_soc + 1e-9
            for value in simulation.battery_soc
        )
    )
    enabled = config.environment == "ieee33"
    return {
        "schema_version": RESULT_SCHEMA_VERSION,
        "interval_count": config.time_steps,
        "timestep_hours": timestep_hours,
        "energy_kwh": {
            "load_demand": sum(simulation.load_kw) * timestep_hours,
            "pv_generation_used": sum(simulation.pv_generation_kw) * timestep_hours,
            "wind_generation_used": sum(simulation.wind_generation_kw) * timestep_hours,
            "grid_import": sum(simulation.grid_import_kw) * timestep_hours,
            "grid_export": sum(simulation.grid_export_kw) * timestep_hours,
            "renewable_curtailment": sum(
                pv + wind
                for pv, wind in zip(simulation.pv_curtailed_kw, simulation.wind_curtailed_kw)
            )
            * timestep_hours,
            "unserved": sum(simulation.unserved_load_kw) * timestep_hours,
        },
        "maximum_absolute_power_balance_error_kw": max_balance_error,
        "power_balance_feasible": max_balance_error <= balance_tolerance,
        "battery_soc_feasible": soc_bounds_ok,
        "battery_intervention_count": len(simulation.battery_interventions),
        "battery_self_discharge_kwh": sum(simulation.battery_self_discharge_kwh),
        "battery_degradation_cost": sum(simulation.battery_degradation_cost),
        "grid_operating_cost": sum(simulation.grid_import_kw) * timestep_hours * config.grid.import_price_per_kwh,
        "grid_export_revenue": sum(simulation.grid_export_kw) * timestep_hours * config.grid.export_price_per_kwh,
        "operating_modes": {
            mode: simulation.operating_mode.count(mode)
            for mode in sorted({value.value for value in simulation.operating_mode})
        },
        "fault_events": [
            {"step": event.step, "kind": event.kind, "target_id": event.target_id}
            for event in simulation.fault_events
        ],
        "operating_constraint_violation_count": len(simulation.operating_constraint_violations),
        "reconnection_checks": [
            {
                "step": item.step,
                "accepted": item.accepted,
                "assessed": item.assessed,
                "errors": list(item.errors),
            }
            for item in simulation.reconnection_checks
        ],
        "reactive_intervention_count": len(simulation.reactive_interventions),
        "power_flow": {
            "enabled": enabled,
            "converged_intervals": len(converged),
            "failed_intervals": [row["step"] for row in voltage_rows],
            "convergence_rate": (
                len(converged) / config.time_steps if enabled and config.time_steps else None
            ),
            "network_constraints_feasible_on_converged_intervals": (
                all(row["constraint_feasible"] for row in valid_constraint_results)
                if valid_constraint_results
                else None
            ),
            "all_intervals_assessed": len(converged) == config.time_steps if enabled else None,
            "constraint_violation_count": sum(
                len(json.loads(row["constraint_violations"])) for row in converged
            ),
            "active_losses_kwh": sum(row["active_losses_kw"] for row in converged) * timestep_hours,
            "reactive_losses_kvarh": sum(row["reactive_losses_kvar"] for row in converged)
            * timestep_hours,
            "minimum_voltage_pu": None,
            "maximum_voltage_pu": None,
            "maximum_line_loading_percent": max(
                (row["maximum_line_loading_percent"] for row in converged if row["maximum_line_loading_percent"] is not None),
                default=None,
            ),
        },
    }
