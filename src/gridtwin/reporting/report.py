"""Simulation summary construction for versioned result reports."""

import json
from math import fsum
from typing import Any

from gridtwin.components.battery import aggregate_battery_spec
from gridtwin.core.config import SimulationConfig
from gridtwin.core.types import SimulationResult

RESULT_SCHEMA_VERSION = "gridtwin.simulation.v2"


def build_simulation_summary(
    config: SimulationConfig,
    simulation: SimulationResult,
    flow_rows: list[dict[str, Any]],
    *,
    bus_rows: list[dict[str, Any]] | None = None,
    line_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    timestep_hours = config.timestep_minutes / 60
    converged = [row for row in flow_rows if row["converged"] is True]
    valid_constraint_results = [row for row in converged if isinstance(row["constraint_feasible"], bool)]
    voltage_rows = [row for row in flow_rows if row["converged"] is False]
    ac_active_residuals = [
        abs(float(row["active_power_balance_residual_kw"]))
        for row in converged
        if row.get("active_power_balance_residual_kw") is not None
    ]
    ac_reactive_residuals = [
        abs(float(row["reactive_power_balance_residual_kvar"]))
        for row in converged
        if row.get("reactive_power_balance_residual_kvar") is not None
    ]
    balance_tolerance = 1e-4
    max_balance_error = max((abs(value) for value in simulation.power_balance_error_kw), default=0.0)
    aggregate_battery = aggregate_battery_spec(
        tuple(device.component_spec() for device in config.battery_devices)
    )
    if simulation.battery_soc_by_device:
        soc_bounds_ok = all(
            device.min_soc - 1e-9 <= value <= device.max_soc + 1e-9
            for device, series in zip(
                config.battery_devices, simulation.battery_soc_by_device
            )
            for value in series
        )
    else:
        soc_bounds_ok = (
            aggregate_battery is None
            or all(
                aggregate_battery.min_soc - 1e-9
                <= value
                <= aggregate_battery.max_soc + 1e-9
                for value in simulation.battery_soc
            )
        )
    enabled = config.environment == "ieee33"
    all_line_rows = line_rows or []
    valid_rating_lines = {
        row.get("branch_id", row.get("line"))
        for row in all_line_rows
        if row.get("rated_current_a") is not None
    }
    all_branch_ids = {
        row.get("branch_id", row.get("line"))
        for row in all_line_rows
    }
    measured_currents = [
        row for row in all_line_rows if row.get("current_a") is not None
    ]
    maximum_current_row = max(
        measured_currents,
        key=lambda row: row["current_a"],
        default=None,
    )
    thermal_overload_rows = [
        row for row in all_line_rows
        if row.get("loading_percent") is not None
        and row["loading_percent"] > config.max_line_loading_pct
    ]
    thermal_assessment_available = bool(valid_rating_lines)
    branch_metrics_snapshot_step = max(
        (row.get("step") for row in all_line_rows if row.get("step") is not None),
        default=None,
    )
    final_branch_rows = [
        row for row in all_line_rows
        if row.get("step") == branch_metrics_snapshot_step
    ]
    load_metrics: dict[str, dict[str, Any]] = {}
    if config.loads and simulation.load_shedding_kw:
        for index, load in enumerate(config.loads):
            shedding = tuple(
                row[index] if index < len(row) else 0.0
                for row in simulation.load_shedding_kw
            )
            served = tuple(
                row[index] if index < len(row) else 1.0
                for row in simulation.load_served_fraction
            )
            interrupted_hours = 0.0
            interruption_count = 0
            current_interruption = 0.0
            maximum_interruption = 0.0
            restored_energy = 0.0
            previous_shed = 0.0
            for step, shed_kw in enumerate(shedding):
                interrupted = shed_kw > 1e-9 or (
                    step < len(served) and served[step] < 1.0 - 1e-9
                )
                if interrupted:
                    interrupted_hours += timestep_hours
                    current_interruption += timestep_hours
                    if current_interruption == timestep_hours:
                        interruption_count += 1
                    maximum_interruption = max(maximum_interruption, current_interruption)
                else:
                    current_interruption = 0.0
                if step:
                    restored_energy += max(0.0, previous_shed - shed_kw) * timestep_hours
                previous_shed = shed_kw
            unserved_energy = fsum(shedding) * timestep_hours
            load_metrics[load.id] = {
                "priority_weight": load.priority_weight,
                "unserved_energy_kwh": unserved_energy,
                "weighted_unserved_energy_kwh": unserved_energy * load.priority_weight,
                "load_shedding_duration_hours": interrupted_hours,
                "interruption_count": interruption_count,
                "maximum_interruption_duration_hours": maximum_interruption,
                "restored_energy_kwh": restored_energy,
            }
    else:
        unserved_energy = fsum(simulation.unserved_load_kw) * timestep_hours
        load_metrics["aggregate"] = {
            "priority_weight": 1.0,
            "unserved_energy_kwh": unserved_energy,
            "weighted_unserved_energy_kwh": unserved_energy,
            "load_shedding_duration_hours": sum(
                value > 1e-9 for value in simulation.unserved_load_kw
            )
            * timestep_hours,
            "interruption_count": sum(
                value > 1e-9
                and (index == 0 or simulation.unserved_load_kw[index - 1] <= 1e-9)
                for index, value in enumerate(simulation.unserved_load_kw)
            ),
            "maximum_interruption_duration_hours": max(
                (
                    (end - start) * timestep_hours
                    for start, end in _interruption_ranges(simulation.unserved_load_kw)
                ),
                default=0.0,
            ),
            "restored_energy_kwh": fsum(
                max(0.0, previous - current)
                for previous, current in zip(
                    simulation.unserved_load_kw,
                    simulation.unserved_load_kw[1:],
                )
            )
            * timestep_hours,
        }

    demand_response_by_load: dict[str, dict[str, float]] = {}
    for step_results in simulation.demand_response_by_step:
        for item in step_results:
            totals = demand_response_by_load.setdefault(
                item.load_id,
                {
                    "requested_reduction_energy_kwh": 0.0,
                    "actual_reduction_energy_kwh": 0.0,
                    "deferred_energy_kwh": 0.0,
                    "recovered_energy_kwh": 0.0,
                    "cancelled_energy_kwh": 0.0,
                    "unrecovered_energy_kwh": 0.0,
                    "compensation_cost": 0.0,
                },
            )
            totals["requested_reduction_energy_kwh"] += item.requested_reduction_kw * timestep_hours
            totals["actual_reduction_energy_kwh"] += item.actual_reduction_kw * timestep_hours
            totals["deferred_energy_kwh"] += item.deferred_energy_kwh
            totals["recovered_energy_kwh"] += item.recovered_energy_kwh
            totals["cancelled_energy_kwh"] += item.cancelled_energy_kwh
            totals["unrecovered_energy_kwh"] = item.unrecovered_energy_kwh
            totals["compensation_cost"] += item.compensation_cost

    total_demand_response_cost = fsum(
        values["compensation_cost"] for values in demand_response_by_load.values()
    )
    statcom_energy_by_device = {
        item.id: fsum(abs(value) for value in simulation.statcom_reactive_kvar[index])
        * timestep_hours
        for index, item in enumerate(config.statcoms)
        if index < len(simulation.statcom_reactive_kvar)
    }
    explicitly_allocated_unserved_energy = fsum(
        item["unserved_energy_kwh"] for item in load_metrics.values()
    )
    unserved_energy = fsum(simulation.unserved_load_kw) * timestep_hours
    renewable_used = (
        fsum(simulation.pv_generation_kw) + fsum(simulation.wind_generation_kw)
    ) * timestep_hours
    renewable_curtailed = fsum(
        pv + wind
        for pv, wind in zip(simulation.pv_curtailed_kw, simulation.wind_curtailed_kw)
    ) * timestep_hours
    battery_throughput = fsum(abs(value) for value in simulation.battery_power_kw) * timestep_hours
    battery_soc = simulation.battery_soc
    imported_energy_kwh = fsum(simulation.grid_import_kw) * timestep_hours
    grid_emissions_kg_co2e = (
        imported_energy_kwh * config.effective_grid_import_emissions_kg_per_kwh
    )
    conventional_generation_kwh = (
        fsum(simulation.conventional_generation_kw) * timestep_hours
    )
    conventional_generator = config.conventional_generator
    conventional_emissions_kg_co2e = (
        conventional_generation_kwh * conventional_generator.emissions_kg_per_kwh
        if conventional_generator is not None
        else 0.0
    )
    carbon_cost = (
        grid_emissions_kg_co2e + conventional_emissions_kg_co2e
    ) * config.effective_grid_carbon_price_per_kg
    conventional_generation_cost = (
        conventional_generation_kwh * conventional_generator.marginal_cost_per_kwh
        if conventional_generator is not None
        else 0.0
    )
    total_operating_cost = (
        fsum(simulation.grid_import_kw) * timestep_hours * config.effective_grid_import_price_per_kwh
        - fsum(simulation.grid_export_kw) * timestep_hours * config.effective_grid_export_price_per_kwh
        + fsum(simulation.battery_degradation_cost)
        + conventional_generation_cost
        + fsum(row["switching_cost"] for row in flow_rows if row["converged"] is True)
        + total_demand_response_cost
        + carbon_cost
        + (
            unserved_energy * config.unserved_energy_cost_per_kwh
            if config.unserved_energy_cost_per_kwh is not None
            else 0.0
        )
    )
    return {
        "schema_version": RESULT_SCHEMA_VERSION,
        "interval_count": config.time_steps,
        "timestep_hours": timestep_hours,
        "energy_kwh": {
            "load_demand": sum(simulation.load_kw) * timestep_hours,
            "served_load": (
                fsum(simulation.served_load_kw) * timestep_hours
                if simulation.served_load_kw
                else max(
                    0.0,
                    sum(simulation.load_kw) - sum(simulation.unserved_load_kw),
                )
                * timestep_hours
            ),
            "pv_generation_used": sum(simulation.pv_generation_kw) * timestep_hours,
            "wind_generation_used": sum(simulation.wind_generation_kw) * timestep_hours,
            "conventional_generation": conventional_generation_kwh,
            "conventional_generation_cost": conventional_generation_cost,
            "conventional_generation_emissions_kg_co2e": conventional_emissions_kg_co2e,
            "grid_import": sum(simulation.grid_import_kw) * timestep_hours,
            "grid_export": sum(simulation.grid_export_kw) * timestep_hours,
            "grid_import_emissions_kg_co2e": grid_emissions_kg_co2e,
            "renewable_curtailment": sum(
                pv + wind
                for pv, wind in zip(simulation.pv_curtailed_kw, simulation.wind_curtailed_kw)
            )
            * timestep_hours,
            "unserved": sum(simulation.unserved_load_kw) * timestep_hours,
            "involuntary_unserved": sum(simulation.unserved_load_kw) * timestep_hours,
            "demand_response_reduction": fsum(
                item["actual_reduction_energy_kwh"]
                for item in demand_response_by_load.values()
            ),
            "renewable_generation_available": renewable_used + renewable_curtailed,
            "renewable_utilization": (
                renewable_used / (renewable_used + renewable_curtailed)
                if renewable_used + renewable_curtailed > 0
                else None
            ),
            "battery_throughput": battery_throughput,
        },
        "load_priority": {
            "total_unserved_energy_kwh": unserved_energy,
            "unallocated_unserved_energy_kwh": max(
                0.0, unserved_energy - explicitly_allocated_unserved_energy
            ),
            "weighted_unserved_energy_kwh": fsum(
                item["weighted_unserved_energy_kwh"] for item in load_metrics.values()
            ),
            "per_load": load_metrics,
        },
        "demand_response": {
            "per_load": demand_response_by_load,
            "total_requested_reduction_energy_kwh": fsum(
                item["requested_reduction_energy_kwh"]
                for item in demand_response_by_load.values()
            ),
            "total_actual_reduction_energy_kwh": fsum(
                item["actual_reduction_energy_kwh"]
                for item in demand_response_by_load.values()
            ),
            "total_deferred_energy_kwh": fsum(
                item["deferred_energy_kwh"] for item in demand_response_by_load.values()
            ),
            "total_recovered_energy_kwh": fsum(
                item["recovered_energy_kwh"] for item in demand_response_by_load.values()
            ),
            "total_cancelled_energy_kwh": fsum(
                item["cancelled_energy_kwh"] for item in demand_response_by_load.values()
            ),
            "total_unrecovered_energy_kwh": fsum(
                item["unrecovered_energy_kwh"] for item in demand_response_by_load.values()
            ),
            "total_compensation_cost": total_demand_response_cost,
        },
        "reactive_dispatch": {
            "pv_reactive_energy_kvarh": fsum(
                abs(value) for value in simulation.pv_reactive_kvar
            )
            * timestep_hours,
            "wind_reactive_energy_kvarh": fsum(
                abs(value) for value in simulation.wind_reactive_kvar
            )
            * timestep_hours,
            "battery_reactive_energy_kvarh": fsum(
                abs(value) for value in simulation.battery_reactive_kvar
            )
            * timestep_hours,
            "statcom_energy_kvarh_by_device": statcom_energy_by_device,
        },
        "battery": {
            "throughput_kwh": battery_throughput,
            "charging_energy_kwh": fsum(
                max(0.0, -value) for value in simulation.battery_power_kw
            )
            * timestep_hours,
            "discharging_energy_kwh": fsum(
                max(0.0, value) for value in simulation.battery_power_kw
            )
            * timestep_hours,
            "final_soc": battery_soc[-1] if battery_soc else None,
            "soc_minimum": min(battery_soc) if battery_soc else None,
            "soc_mean": fsum(battery_soc) / len(battery_soc) if battery_soc else None,
            "soc_maximum": max(battery_soc) if battery_soc else None,
            "degradation_proxy_cost": fsum(simulation.battery_degradation_cost),
        },
        "maximum_absolute_power_balance_error_kw": max_balance_error,
        "power_balance_feasible": max_balance_error <= balance_tolerance,
        "battery_soc_feasible": soc_bounds_ok,
        "battery_intervention_count": len(simulation.battery_interventions),
        "battery_self_discharge_kwh": sum(simulation.battery_self_discharge_kwh),
        "battery_degradation_cost": sum(simulation.battery_degradation_cost),
        "conventional_generation_cost": conventional_generation_cost,
        "conventional_generation_emissions_kg_co2e": conventional_emissions_kg_co2e,
        "grid_operating_cost": (
            sum(simulation.grid_import_kw)
            * timestep_hours
            * config.effective_grid_import_price_per_kwh
        ),
        "grid_import_emissions_kg_co2e": grid_emissions_kg_co2e,
        "carbon_cost": carbon_cost,
        "grid_export_revenue": (
            sum(simulation.grid_export_kw)
            * timestep_hours
            * config.effective_grid_export_price_per_kwh
        ),
        "unserved_energy_cost": (
            unserved_energy * config.unserved_energy_cost_per_kwh
            if config.unserved_energy_cost_per_kwh is not None
            else None
        ),
        "total_operating_cost": total_operating_cost,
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
            "thermal_limit_assessment_available": thermal_assessment_available,
            "constraint_assessment_scope": (
                "voltage, topology, grid exchange, and configured branch thermal limits"
                if thermal_assessment_available
                else "voltage, topology, and grid exchange; branch thermal limits unavailable"
            ),
            "bus_count": len({row.get("bus") for row in (bus_rows or [])}),
            "branch_count": len(all_branch_ids),
            "branches_with_valid_thermal_ratings": len(valid_rating_lines),
            "branches_without_valid_thermal_ratings": len(all_branch_ids - valid_rating_lines),
            "maximum_branch_current_a": (
                maximum_current_row.get("current_a") if maximum_current_row else None
            ),
            "maximum_current_branch_id": (
                maximum_current_row.get("branch_id", maximum_current_row.get("line"))
                if maximum_current_row else None
            ),
            "thermal_overload_events": (
                len(thermal_overload_rows) if thermal_assessment_available else None
            ),
            "thermal_overload_branches": (
                len(
                    {
                        row.get("branch_id", row.get("line"))
                        for row in thermal_overload_rows
                    }
                )
                if thermal_assessment_available
                else None
            ),
            "branch_metrics_snapshot_step": branch_metrics_snapshot_step,
            "branch_metrics": [
                {
                    "branch_id": row.get("branch_id", f"line_{int(row['line']):02d}"),
                    "from_bus": row.get("from_bus"),
                    "to_bus": row.get("to_bus"),
                    "active_power_from_kw": row.get("active_power_from_kw"),
                    "reactive_power_from_kvar": row.get("reactive_power_from_kvar"),
                    "current_from_ka": row.get("current_from_ka"),
                    "active_power_to_kw": row.get("active_power_to_kw"),
                    "reactive_power_to_kvar": row.get("reactive_power_to_kvar"),
                    "current_to_ka": row.get("current_to_ka"),
                    "current_a": row.get("current_a"),
                    "rated_current_a": row.get("rated_current_a"),
                    "loading_percent": row.get("loading_percent"),
                    "rating_unavailable_reason": row.get("rating_unavailable_reason"),
                    "loading_unavailable_reason": row.get("loading_unavailable_reason"),
                    "relative_current_utilization_percent": row.get(
                        "relative_current_utilization_percent"
                    ),
                    "active_loss_kw": row.get("active_loss_kw"),
                    "reactive_loss_kvar": row.get("reactive_loss_kvar"),
                    "in_service": row.get("in_service"),
                }
                for row in final_branch_rows
            ],
            "all_intervals_assessed": len(converged) == config.time_steps if enabled else None,
            "maximum_active_balance_residual_kw": max(ac_active_residuals, default=None),
            "maximum_reactive_balance_residual_kvar": max(
                ac_reactive_residuals, default=None
            ),
            "network_power_balance_feasible": (
                max(ac_active_residuals, default=0.0) <= 1e-4
                and max(ac_reactive_residuals, default=0.0) <= 1e-4
                if enabled and converged
                else None
            ),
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
            "voltage_deviation_pu": (
                fsum(abs(row["voltage_pu"] - 1.0) for row in bus_rows or [])
                / len(bus_rows)
                if bus_rows
                else None
            ),
            "voltage_violation_intervals": len(
                {
                    row["step"]
                    for row in bus_rows or []
                    if row["in_service"]
                    and not config.min_voltage_pu <= row["voltage_pu"] <= config.max_voltage_pu
                }
            ),
            "voltage_violation_duration_hours": len(
                {
                    row["step"]
                    for row in bus_rows or []
                    if row["in_service"]
                    and not config.min_voltage_pu <= row["voltage_pu"] <= config.max_voltage_pu
                }
            )
            * timestep_hours,
            "line_overload_intervals": (
                len(
                    {
                        row["step"]
                        for row in all_line_rows
                        if row["loading_percent"] is not None
                        and row["loading_percent"] > config.max_line_loading_pct
                    }
                )
                if thermal_assessment_available
                else None
            ),
            "line_overload_duration_hours": (
                len(
                    {
                        row["step"]
                        for row in all_line_rows
                        if row["loading_percent"] is not None
                        and row["loading_percent"] > config.max_line_loading_pct
                    }
                )
                * timestep_hours
                if thermal_assessment_available
                else None
            ),
            "topology_changes": _topology_change_count(flow_rows),
            "rejected_switching_operations": sum(
                bool(row.get("failure_reason"))
                and "switch" in str(row.get("failure_reason")).lower()
                for row in flow_rows
            ),
        },
    }


def _interruption_ranges(values: tuple[float, ...]) -> tuple[tuple[int, int], ...]:
    ranges: list[tuple[int, int]] = []
    start: int | None = None
    for index, value in enumerate(values):
        if value > 1e-9 and start is None:
            start = index
        elif value <= 1e-9 and start is not None:
            ranges.append((start, index))
            start = None
    if start is not None:
        ranges.append((start, len(values)))
    return tuple(ranges)


def _topology_change_count(flow_rows: list[dict[str, Any]]) -> int:
    import json

    previous: dict[str, bool] | None = None
    changes = 0
    for row in flow_rows:
        if row.get("converged") is not True:
            continue
        try:
            states = json.loads(row.get("switch_states", "{}"))
        except (TypeError, json.JSONDecodeError):
            continue
        if not isinstance(states, dict):
            continue
        if previous is not None:
            changes += sum(previous.get(key) != value for key, value in states.items())
        previous = states
    return changes
