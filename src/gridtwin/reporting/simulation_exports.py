"""Normalized, additive CSV exports for persisted simulation results."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from gridtwin.core.config import SimulationConfig
from gridtwin.core.types import SimulationResult


def _write_rows(path: Path, rows: list[dict[str, Any]], fields: tuple[str, ...]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _elapsed_timestamp(step: int, timestep_minutes: int) -> str:
    elapsed_minutes = step * timestep_minutes
    hours, minutes = divmod(elapsed_minutes, 60)
    return f"T+{hours:02d}:{minutes:02d}"


def write_standard_simulation_exports(
    run_directory: Path,
    config: SimulationConfig,
    profiles: dict[str, tuple[float, ...]],
    simulation: SimulationResult,
    time_rows: list[dict[str, Any]],
    flow_rows: list[dict[str, Any]],
    bus_rows: list[dict[str, Any]],
    line_rows: list[dict[str, Any]],
) -> None:
    """Write normalized exports from accepted simulation and network records."""
    dt_hours = config.timestep_minutes / 60
    dispatch_rows: list[dict[str, Any]] = []
    for row in time_rows:
        demand_response = json.loads(row["demand_response"] or "[]")
        demand_reduction_kw = sum(
            item["actual_reduction_kw"] for item in demand_response
        )
        dispatch_rows.append(
            {
                "step": row["step"],
                "timestamp": _elapsed_timestamp(row["step"], config.timestep_minutes),
                "timestep_minutes": config.timestep_minutes,
                "time_hours": row["time_hours"],
                "operating_mode": row["operating_mode"],
                "grid_available": row["grid_available"],
                "requested_load_kw": row["load_kw"],
                "demand_after_demand_response_kw": max(
                    0.0, row["load_kw"] - demand_reduction_kw
                ),
                "served_load_kw": row["served_load_kw"],
                "unserved_load_kw": row["unserved_load_kw"],
                "pv_available_kw": row["pv_generation_kw"] + row["pv_curtailed_kw"],
                "pv_generated_kw": row["pv_generation_kw"],
                "pv_used_kw": row["pv_generation_kw"],
                "pv_curtailed_kw": row["pv_curtailed_kw"],
                "wind_available_kw": row["wind_generation_kw"] + row["wind_curtailed_kw"],
                "wind_generated_kw": row["wind_generation_kw"],
                "wind_used_kw": row["wind_generation_kw"],
                "wind_curtailed_kw": row["wind_curtailed_kw"],
                "conventional_generation_kw": row["conventional_generation_kw"],
                "battery_power_kw": row["battery_power_kw"],
                "battery_charge_kw": max(0.0, -row["battery_power_kw"]),
                "battery_discharge_kw": max(0.0, row["battery_power_kw"]),
                "battery_soc": row["battery_soc"],
                "grid_import_kw": row["grid_import_kw"],
                "grid_export_kw": row["grid_export_kw"],
                "requested_grid_import_kw": row["requested_grid_import_kw"],
                "requested_grid_export_kw": row["requested_grid_export_kw"],
                "statcom_reactive_kvar": row["statcom_reactive_kvar"],
                "power_balance_residual_kw": row["power_balance_error_kw"],
                "active_network_losses_kw": row["active_network_losses_kw"],
                "reactive_network_losses_kvar": row["reactive_network_losses_kvar"],
                "ac_active_power_balance_residual_kw": row[
                    "ac_active_power_balance_residual_kw"
                ],
                "ac_reactive_power_balance_residual_kvar": row[
                    "ac_reactive_power_balance_residual_kvar"
                ],
                "demand_response_reduction_kw": demand_reduction_kw,
                "load_shedding_kw": row["load_shedding_kw"],
                "ems_decisions": row["ems_rules_applied"],
            }
        )
    _write_rows(
        run_directory / "source_dispatch.csv",
        dispatch_rows,
        tuple(dispatch_rows[0]) if dispatch_rows else (
            "step", "timestamp", "timestep_minutes", "time_hours",
            "operating_mode", "grid_available", "requested_load_kw",
            "demand_after_demand_response_kw",
            "served_load_kw", "unserved_load_kw", "pv_available_kw",
            "pv_generated_kw", "pv_used_kw", "pv_curtailed_kw",
            "wind_available_kw", "wind_generated_kw", "wind_used_kw",
            "wind_curtailed_kw", "conventional_generation_kw",
            "battery_power_kw", "battery_charge_kw", "battery_discharge_kw",
            "battery_soc", "grid_import_kw", "grid_export_kw",
            "requested_grid_import_kw", "requested_grid_export_kw",
            "statcom_reactive_kvar", "power_balance_residual_kw",
            "active_network_losses_kw", "reactive_network_losses_kvar",
            "ac_active_power_balance_residual_kw",
            "ac_reactive_power_balance_residual_kvar",
            "demand_response_reduction_kw", "load_shedding_kw", "ems_decisions",
        ),
    )

    load_rows: list[dict[str, Any]] = []
    interruption_hours = [0.0] * len(config.loads)
    for step in range(config.time_steps):
        response_by_load = {
            item.load_id: item
            for item in (
                simulation.demand_response_by_step[step]
                if step < len(simulation.demand_response_by_step)
                else ()
            )
        }
        for index, load in enumerate(config.loads):
            requested_kw = profiles["load_profiles_kw"][index][step]
            response = response_by_load.get(load.id)
            reduction_kw = response.actual_reduction_kw if response else 0.0
            demand_after_dr_kw = max(0.0, requested_kw - reduction_kw)
            shed_kw = (
                simulation.load_shedding_kw[step][index]
                if step < len(simulation.load_shedding_kw)
                and index < len(simulation.load_shedding_kw[step])
                else 0.0
            )
            served_fraction = (
                simulation.load_served_fraction[step][index]
                if step < len(simulation.load_served_fraction)
                and index < len(simulation.load_served_fraction[step])
                else (1.0 if demand_after_dr_kw <= 1e-9 else max(0.0, 1.0 - shed_kw / demand_after_dr_kw))
            )
            interrupted = served_fraction < load.max_served_fraction - 1e-9
            interruption_hours[index] = (
                interruption_hours[index] + dt_hours if interrupted else 0.0
            )
            maximum_duration = load.max_interruption_duration_hours
            duration_violation = bool(
                interrupted
                and maximum_duration is not None
                and interruption_hours[index] >= maximum_duration - 1e-9
            )
            served_kw = max(0.0, demand_after_dr_kw - shed_kw)
            requested_q_kvar = (
                load.nominal_reactive_power_kvar * demand_after_dr_kw / load.active_power_kw
            )
            served_q_kvar = (
                requested_q_kvar * served_kw / demand_after_dr_kw
                if demand_after_dr_kw > 1e-9
                else 0.0
            )
            load_rows.append(
                {
                    "step": step,
                    "timestamp": _elapsed_timestamp(step, config.timestep_minutes),
                    "timestep_minutes": config.timestep_minutes,
                    "time_hours": step * dt_hours,
                    "load_id": load.id,
                    "bus": load.bus,
                    "priority_weight": load.priority_weight,
                    "requested_active_power_kw": requested_kw,
                    "requested_reactive_power_kvar": (
                        load.nominal_reactive_power_kvar * requested_kw / load.active_power_kw
                    ),
                    "demand_response_reduction_kw": reduction_kw,
                    "demand_after_demand_response_kw": demand_after_dr_kw,
                    "served_active_power_kw": served_kw,
                    "served_reactive_power_kvar": served_q_kvar,
                    "served_fraction": served_fraction,
                    "unserved_active_power_kw": shed_kw,
                    "involuntary_unserved_energy_kwh": shed_kw * dt_hours,
                    "weighted_unserved_energy_kwh": (
                        shed_kw * dt_hours * load.priority_weight
                    ),
                    "interruption_duration_hours": interruption_hours[index],
                    "maximum_interruption_duration_hours": maximum_duration,
                    "maximum_interruption_violation": duration_violation,
                    "deferred_energy_kwh": response.deferred_energy_kwh if response else 0.0,
                    "recovered_energy_kwh": response.recovered_energy_kwh if response else 0.0,
                    "unrecovered_deferred_energy_kwh": (
                        response.unrecovered_energy_kwh if response else 0.0
                    ),
                    "demand_response_compensation_cost": (
                        response.compensation_cost if response else 0.0
                    ),
                }
            )
    _write_rows(
        run_directory / "load_results.csv",
        load_rows,
        (
            "step", "timestamp", "timestep_minutes", "time_hours", "load_id", "bus",
            "priority_weight", "requested_active_power_kw",
            "requested_reactive_power_kvar", "demand_response_reduction_kw",
            "demand_after_demand_response_kw", "served_active_power_kw",
            "served_reactive_power_kvar", "served_fraction",
            "unserved_active_power_kw", "involuntary_unserved_energy_kwh",
            "weighted_unserved_energy_kwh", "interruption_duration_hours",
            "maximum_interruption_duration_hours", "maximum_interruption_violation",
            "deferred_energy_kwh", "recovered_energy_kwh",
            "unrecovered_deferred_energy_kwh", "demand_response_compensation_cost",
        ),
    )

    network_rows: list[dict[str, Any]] = []
    for row in flow_rows:
        network_rows.append({"record_type": "snapshot", **row})
    for row in bus_rows:
        network_rows.append({"record_type": "bus", **row})
    for row in line_rows:
        network_rows.append({"record_type": "line", **row})
    _write_rows(
        run_directory / "network_results.csv",
        network_rows,
        (
            "record_type", "step", "time_hours", "operating_mode", "grid_available",
            "converged", "constraint_feasible",
            "active_losses_kw", "reactive_losses_kvar",
            "active_power_balance_residual_kw",
            "reactive_power_balance_residual_kvar",
            "grid_active_exchange_kw", "grid_reactive_exchange_kvar",
            "maximum_line_loading_percent",
            "maximum_branch_current_a", "maximum_current_branch_id",
            "constraint_violations", "failure_reason", "bus", "voltage_pu",
            "voltage_angle_degree", "in_service", "active_load_kw",
            "reactive_load_kvar", "line", "branch_id", "from_bus", "to_bus",
            "active_loss_kw", "reactive_loss_kvar",
            "active_power_from_kw", "reactive_power_from_kvar", "current_from_ka",
            "active_power_to_kw", "reactive_power_to_kvar", "current_to_ka",
            "current_a", "rated_current_a", "rating_unavailable_reason",
            "loading_unavailable_reason", "loading_percent",
            "relative_current_utilization_percent", "topology_valid",
            "topology_errors", "switch_states",
        ),
    )

    violation_rows: list[dict[str, Any]] = []
    for row in time_rows:
        for item in json.loads(row["operating_constraint_violations"] or "[]"):
            violation_rows.append(
                {
                    "step": row["step"],
                    "time_hours": row["time_hours"],
                    "source": "dispatch",
                    **item,
                }
            )
    for row in flow_rows:
        if row.get("converged") is False:
            violation_rows.append(
                {
                    "step": row["step"],
                    "time_hours": row["time_hours"],
                    "source": "power_flow",
                    "kind": "power_flow_failure",
                    "details": row.get("failure_reason"),
                }
            )
        for item in json.loads(row.get("constraint_violations") or "[]"):
            violation_rows.append(
                {
                    "step": row["step"],
                    "time_hours": row["time_hours"],
                    "source": "network",
                    **item,
                }
            )
    _write_rows(
        run_directory / "violations.csv",
        violation_rows,
        (
            "step", "time_hours", "source", "kind", "element", "measured",
            "limit", "excess", "details",
        ),
    )
