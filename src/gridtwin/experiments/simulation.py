"""CLI-oriented simulation execution and versioned result persistence."""

from __future__ import annotations

import csv
import json
from dataclasses import replace
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
import platform
from time import perf_counter
from typing import Any
from uuid import uuid4

from gridtwin import __version__
from gridtwin.core.config import SimulationConfig
from gridtwin.components.solar import SolarPVSpec
from gridtwin.components.wind import WindSourceSpec
from gridtwin.ems.rule_based_controller import RuleBasedEMS, RuleBasedEMSConfig
from gridtwin.ems.optimization_controller import OptimizationEMSController
from gridtwin.network.ieee33 import (
    BatteryConfig,
    IEEE33Config,
    NetworkInput,
    PandapowerIEEE33Simulator,
    PVConfig,
    PowerFlowConvergenceError,
    STATCOMConfig,
    WindConfig,
    SwitchingConfig,
    SwitchingEvent,
)
from gridtwin.network.topology import SwitchingOperationError
from gridtwin.simulation.engine import TimeSeriesMicrogridSimulator
from gridtwin.core.types import MicrogridInput, SimulationResult
from gridtwin.simulation.profiles import synthetic_profiles
from gridtwin.reporting.report import RESULT_SCHEMA_VERSION, build_simulation_summary
from gridtwin.core.operating import FaultEvent, GridModeEvent, OperatingModeError


def _time_to_step(time: str, start_time: str, timestep_minutes: int) -> int:
    event_minutes = int(time[:2]) * 60 + int(time[3:])
    start_minutes = int(start_time[:2]) * 60 + int(start_time[3:])
    delta = (event_minutes - start_minutes) % (24 * 60)
    if delta % timestep_minutes:
        raise ValueError(f"event time {time} does not align with timestep_minutes")
    return delta // timestep_minutes


def _grid_mode_events(config: SimulationConfig) -> tuple[GridModeEvent, ...]:
    return tuple(
        GridModeEvent(
            step=_time_to_step(event.time, config.grid.start_time, config.timestep_minutes),
            action=event.action,
            voltage_difference_pu=event.voltage_difference_pu,
            phase_angle_difference_degree=event.phase_angle_difference_degree,
            frequency_difference_hz=event.frequency_difference_hz,
        )
        for event in config.grid.events
    )


def _fault_events(config: SimulationConfig) -> tuple[FaultEvent, ...]:
    return tuple(
        FaultEvent(
            step=_time_to_step(event.time, config.grid.start_time, config.timestep_minutes),
            kind=event.kind,
            target_id=event.target_id,
        )
        for event in config.grid.faults
    )


def _new_run_directory(output_root: Path) -> Path:
    output_root.mkdir(parents=True, exist_ok=True)
    for _ in range(10):
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-" + uuid4().hex[:8]
        directory = output_root / run_id
        try:
            directory.mkdir()
        except FileExistsError:
            continue
        return directory
    raise FileExistsError(f"could not allocate a unique run directory under {output_root}")


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: tuple[str, ...]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _power_flow(
    config: SimulationConfig,
    profiles: dict[str, tuple[float, ...]],
    simulation: SimulationResult,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    flow_rows: list[dict[str, Any]] = []
    bus_rows: list[dict[str, Any]] = []
    line_rows: list[dict[str, Any]] = []
    log_lines = []
    if config.environment != "ieee33":
        return flow_rows, bus_rows, line_rows, log_lines

    simulator = PandapowerIEEE33Simulator()
    base_load = config.load_base_kw or 3715.0
    timestep_hours = config.timestep_minutes / 60
    switching = SwitchingConfig(
        enabled=config.switching.enabled,
        initial_topology=config.switching.initial_topology,
        permitted_topology=config.switching.permitted_topology,
        require_connected=config.switching.require_connected,
        switching_policy=config.switching.switching_policy,
        operation_cost=config.switching.operation_cost,
        start_time=config.switching.start_time,
        events=tuple(SwitchingEvent(**event.model_dump()) for event in config.switching.events),
    )
    step_config = IEEE33Config(
        min_voltage_pu=config.min_voltage_pu,
        max_voltage_pu=config.max_voltage_pu,
        max_line_loading_pct=config.max_line_loading_pct,
        load_scale=tuple(value / base_load for value in profiles["load_kw"]),
        pv=(
            (
                PVConfig(
                    config.pv.bus,
                    tuple(simulation.pv_generation_kw),
                    reactive_power_kvar=tuple(simulation.pv_reactive_kvar)
                    if simulation.pv_reactive_kvar
                    else (0.0,),
                    inverter=config.pv.inverter_spec(),
                    reactive_control_mode=config.pv.reactive_control_mode,
                    target_power_factor=config.pv.target_power_factor,
                    reactive_injection_sign=config.pv.reactive_injection_sign,
                    volt_var_curve=config.pv.volt_var_curve(),
                    grid_forming=config.pv.grid_forming,
                    rated_power_kw=config.pv.capacity_kw,
                ),
            )
            if config.pv
            else ()
        ),
        wind=(
            (
                WindConfig(
                    config.wind.bus,
                    tuple(simulation.wind_generation_kw),
                    reactive_power_kvar=tuple(simulation.wind_reactive_kvar)
                    if simulation.wind_reactive_kvar
                    else (0.0,),
                    inverter=config.wind.inverter_spec(),
                    reactive_control_mode=config.wind.reactive_control_mode,
                    target_power_factor=config.wind.target_power_factor,
                    reactive_injection_sign=config.wind.reactive_injection_sign,
                    volt_var_curve=config.wind.volt_var_curve(),
                    grid_forming=config.wind.grid_forming,
                    rated_power_kw=config.wind.capacity_kw,
                ),
            )
            if config.wind
            else ()
        ),
        batteries=(
            (
                BatteryConfig(
                    config.battery.bus,
                    tuple(simulation.battery_power_kw),
                    config.battery.capacity_kwh,
                    config.battery.initial_soc,
                    reactive_power_kvar=tuple(simulation.battery_reactive_kvar)
                    if simulation.battery_reactive_kvar
                    else (0.0,),
                    inverter=config.battery.inverter_spec(),
                    reactive_control_mode=config.battery.reactive_control_mode,
                    volt_var_curve=config.battery.volt_var_curve(),
                    grid_forming=config.battery.grid_forming,
                    max_discharge_power_kw=config.battery.max_discharge_power_kw,
                    max_charge_power_kw=config.battery.max_charge_power_kw,
                    min_soc=config.battery.min_soc,
                    state_of_charge_profile=tuple(simulation.battery_soc),
                ),
            )
            if config.battery
            else ()
        ),
        statcoms=tuple(
            STATCOMConfig(
                bus=item.bus,
                q_injection_kvar=tuple(simulation.statcom_reactive_kvar[idx])
                if idx < len(simulation.statcom_reactive_kvar) and simulation.statcom_reactive_kvar[idx]
                else (item.q_setpoint_kvar,),
                rated_reactive_power_kvar=item.rated_reactive_power_kvar,
                min_reactive_power_kvar=item.min_reactive_power_kvar,
                max_reactive_power_kvar=item.max_reactive_power_kvar,
                mode="fixed_q" if config.ems == "optimization" else item.mode,
                voltage_setpoint_pu=item.voltage_setpoint_pu,
                max_ramp_rate_kvar_per_hour=item.max_ramp_rate_kvar_per_hour,
                volt_var_curve=item.volt_var_curve(),
                id=item.id,
            )
            for idx, item in enumerate(config.statcoms)
        ),
        timestep_hours=timestep_hours,
        algorithm=config.power_flow_algorithm,
        max_iterations=config.power_flow_max_iterations,
        tolerance_mva=config.power_flow_tolerance_mva,
        switching=switching,
        grid_available=simulation.grid_available or (True,),
        fault_events=_fault_events(config),
    )
    failure: PowerFlowConvergenceError | SwitchingOperationError | OperatingModeError | None = None
    network_result = None
    try:
        network_result = simulator.simulate(NetworkInput(), step_config)
    except (PowerFlowConvergenceError, SwitchingOperationError, OperatingModeError) as error:
        failure = error
        snapshots = error.snapshots
    else:
        snapshots = network_result.snapshots

    # Automatically revalidate voltage/thermal violations with progressively
    # lower aggregate load. This is a steady-state redispatch intervention,
    # not a claim of dynamic frequency or transient stability.
    coordinated_load_scale = tuple(value / base_load for value in profiles["load_kw"])
    for _ in range(20):
        if not any(
            violation.kind in {
                "undervoltage", "overvoltage", "thermal_overload", "grid_forming_source_limit"
            }
            for snapshot in snapshots for violation in snapshot.constraint_violations
        ):
            break
        coordinated_load_scale = tuple(max(0.0, value * 0.95) for value in coordinated_load_scale)
        adjusted_config = replace(step_config, load_scale=coordinated_load_scale)
        try:
            adjusted_network_result = simulator.simulate(NetworkInput(), adjusted_config)
        except (PowerFlowConvergenceError, SwitchingOperationError) as error:
            failure = error
            snapshots = error.snapshots
            break
        snapshots = adjusted_network_result.snapshots
        if network_result is not None:
            network_result = adjusted_network_result

    for step, snapshot in enumerate(snapshots):
        time_hours = step * timestep_hours
        violations = [
            {
                "kind": item.kind,
                "element": item.element,
                "measured": item.measured,
                "limit": item.limit,
                "excess": item.excess,
            }
            for item in snapshot.constraint_violations
        ]
        flow_rows.append(
            {
                "step": step,
                "time_hours": time_hours,
                "converged": True,
                "constraint_feasible": snapshot.feasible,
                "active_losses_kw": snapshot.total_active_losses_kw,
                "reactive_losses_kvar": snapshot.total_reactive_losses_kvar,
                "maximum_line_loading_percent": max(
                    (line.loading_percent for line in snapshot.lines if line.loading_percent is not None),
                    default=None,
                ),
                "constraint_violations": json.dumps(violations, sort_keys=True),
                "topology_valid": snapshot.topology_valid,
                "topology_errors": json.dumps(snapshot.topology_errors),
                "connected_buses": json.dumps(snapshot.topology_connected_buses),
                "isolated_buses": json.dumps(snapshot.topology_isolated_buses),
                "island_count": snapshot.topology_island_count,
                "radial": snapshot.topology_radial,
                "switch_states": json.dumps(dict(snapshot.switch_states), sort_keys=True),
                "switching_cost": snapshot.switching_cost,
                "coordinated_load_scale": coordinated_load_scale[step]
                if step < len(coordinated_load_scale) else None,
                "reactive_dispatch": json.dumps(
                    [
                        {
                            "device_id": item.device_id,
                            "device_kind": item.device_kind,
                            "bus": item.bus,
                            "active_power_kw": item.active_power_kw,
                            "applied_reactive_kvar": item.applied_reactive_kvar,
                            "clipped": item.clipped,
                        }
                        for item in snapshot.reactive_dispatch
                    ],
                    sort_keys=True,
                ),
                "failure_reason": "",
            }
        )
        bus_rows.extend(
            {
                "step": step,
                "time_hours": time_hours,
                "bus": bus.bus,
                "voltage_pu": bus.voltage_pu,
                "voltage_angle_degree": bus.voltage_angle_degree,
                "in_service": bus.in_service,
            }
            for bus in snapshot.buses
        )
        line_rows.extend(
            {
                "step": step,
                "time_hours": time_hours,
                "line": line.line,
                "from_bus": line.from_bus,
                "to_bus": line.to_bus,
                "in_service": line.in_service,
                "active_loss_kw": line.active_loss_kw,
                "reactive_loss_kvar": line.reactive_loss_kvar,
                "loading_percent": line.loading_percent,
            }
            for line in snapshot.lines
        )
        log_lines.append(
            f"step={step} power_flow=converged constraints_feasible={snapshot.feasible}"
        )
    if failure is not None:
        step = failure.step
        flow_rows.append(
            {
                "step": step,
                "time_hours": step * timestep_hours,
                "converged": False,
                "constraint_feasible": "unknown",
                "active_losses_kw": None,
                "reactive_losses_kvar": None,
                "maximum_line_loading_percent": None,
                "constraint_violations": "[]",
                "topology_valid": False if isinstance(failure, SwitchingOperationError) else None,
                "topology_errors": json.dumps(failure.errors) if isinstance(failure, SwitchingOperationError) else "[]",
                "connected_buses": "[]",
                "isolated_buses": "[]",
                "island_count": None,
                "radial": None,
                "switch_states": "{}",
                "switching_cost": 0.0,
                "reactive_dispatch": "[]",
                "failure_reason": str(failure),
            }
        )
        flow_rows.sort(key=lambda row: row["step"])
        log_lines.append(f"step={step} power_flow=failed reason={failure}")
    return flow_rows, bus_rows, line_rows, log_lines


def run_simulation(
    config: SimulationConfig,
    *,
    source_config: str | Path | None = None,
) -> Path:
    """Execute a validated simulation and return its unique result directory."""

    started = perf_counter()
    output_root = Path(config.output_directory)
    run_directory = _new_run_directory(output_root)
    config_data = config.model_dump(mode="json")
    (run_directory / "configuration.json").write_text(
        json.dumps(config_data, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (run_directory / "execution.log").write_text(
        f"run_id={run_directory.name}\nstarted_utc={datetime.now(timezone.utc).isoformat()}\n",
        encoding="utf-8",
    )
    profiles = synthetic_profiles(config)
    timestep_hours = config.timestep_minutes / 60
    battery_spec = config.battery.component_spec() if config.battery else None
    schedule = None

    pv_spec = (
        SolarPVSpec(
            capacity_kw=config.pv.capacity_kw,
            latitude_deg=config.pv.latitude_deg,
            day_of_year=config.pv.day_of_year,
            panel_efficiency=config.pv.panel_efficiency,
            inverter=config.pv.inverter_spec(),
        )
        if config.pv
        else None
    )
    wind_spec = (
        WindSourceSpec(
            capacity_kw=config.wind.capacity_kw,
            mean_wind_speed_mps=config.wind.wind_speed_mean_mps,
            cut_in_speed_mps=config.wind.cut_in_speed_mps,
            rated_speed_mps=config.wind.rated_speed_mps,
            cut_out_speed_mps=config.wind.cut_out_speed_mps,
            efficiency=config.wind.wind_efficiency,
            inverter=config.wind.inverter_spec(),
        )
        if config.wind
        else None
    )
    statcom_specs = tuple(item.component_spec() for item in config.statcoms)
    pv_req_q = (
        (config.pv.q_setpoint_kvar,) * config.time_steps
        if config.pv and config.pv.reactive_control_mode == "fixed_q"
        else ()
    )
    wind_req_q = (
        (config.wind.q_setpoint_kvar,) * config.time_steps
        if config.wind and config.wind.reactive_control_mode == "fixed_q"
        else ()
    )
    batt_req_q = (
        (config.battery.q_setpoint_kvar,) * config.time_steps
        if config.battery and config.battery.reactive_control_mode == "fixed_q"
        else ()
    )
    inputs = MicrogridInput(
        load_kw=profiles["load_kw"],
        renewable_generation_kw=tuple(
            pv + wind for pv, wind in zip(profiles["pv_kw"], profiles["wind_kw"])
        ),
        timestep_hours=timestep_hours,
        pv_generation_kw=profiles["pv_kw"],
        wind_generation_kw=profiles["wind_kw"],
        battery=battery_spec,
        initial_soc=config.battery.initial_soc if config.battery else 0.5,
        grid_import_limit_kw=config.grid_import_limit_kw,
        grid_export_limit_kw=config.grid_export_limit_kw,
        scheduled_dispatch=schedule,
        load_specs=config.loads,
        load_profiles_kw=profiles.get("load_profiles_kw", ()) if config.loads else (),
        battery_dispatch_policy=config.battery.dispatch_policy if config.battery else "clip",
        pv_spec=pv_spec,
        wind_spec=wind_spec,
        statcoms=statcom_specs,
        pv_requested_reactive_kvar=pv_req_q,
        wind_requested_reactive_kvar=wind_req_q,
        battery_requested_reactive_kvar=batt_req_q,
        grid_available_at_start=config.grid.available_at_start,
        grid_mode_events=_grid_mode_events(config),
        fault_events=_fault_events(config),
        grid_forming_sources=tuple(
            name for name, source in (
                ("pv", config.pv), ("wind", config.wind), ("battery", config.battery)
            ) if source is not None and source.grid_forming
        ),
        grid_forming_source_buses=tuple(
            (name, source.bus)
            for name, source in (
                ("pv", config.pv), ("wind", config.wind), ("battery", config.battery)
            ) if source is not None and source.grid_forming
        ),
        grid_import_price_per_kwh=config.grid.import_price_per_kwh,
        grid_export_price_per_kwh=config.grid.export_price_per_kwh,
        max_grid_import_ramp_kw_per_hour=config.grid.max_import_ramp_kw_per_hour,
        max_grid_export_ramp_kw_per_hour=config.grid.max_export_ramp_kw_per_hour,
        reconnection_limits=config.grid.reconnection_limits(),
    )
    try:
        controller = (
            RuleBasedEMS(
                RuleBasedEMSConfig(
                    policy=config.rule_based_ems.policy,
                    battery_reserve_soc=config.rule_based_ems.battery_reserve_soc,
                    voltage_support_low_pu=config.rule_based_ems.voltage_support_low_pu,
                    voltage_support_high_pu=config.rule_based_ems.voltage_support_high_pu,
                    line_loading_limit_percent=config.rule_based_ems.line_loading_limit_percent,
                    restoration_fraction_per_step=config.rule_based_ems.restoration_fraction_per_step,
                    emergency_curtailment_fraction=config.rule_based_ems.emergency_curtailment_fraction,
                    battery_wear_cost_per_kwh=config.rule_based_ems.battery_wear_cost_per_kwh,
                )
            )
            if config.ems == "rule-based"
            else OptimizationEMSController(
                algorithm=config.optimization_algorithm or "pso",
                random_seed=config.random_seed,
                population_size=config.optimization_population_size,
                iterations=config.optimization_iterations,
                horizon_steps=config.optimization_horizon_steps,
                objective_mode=config.optimization_objective_mode,
                objective_scales=config.optimization_objective_scales,
                objective_weights=config.optimization_objective_weights,
            )
        )
        simulation = TimeSeriesMicrogridSimulator(ems_controller=controller).simulate(inputs)
    except OperatingModeError as error:
        with (run_directory / "execution.log").open("a", encoding="utf-8") as stream:
            stream.write(f"operating_mode=failed step={error.step} reason={error}\n")
        (run_directory / "failure.json").write_text(
            json.dumps(
                {"kind": "operating_mode", "step": error.step, "reason": str(error)},
                indent=2,
                sort_keys=True,
            ) + "\n",
            encoding="utf-8",
        )
        raise
    except (OSError, ValueError, RuntimeError) as error:
        (run_directory / "failure.json").write_text(
            json.dumps(
                {
                    "kind": "simulation",
                    "run_id": run_directory.name,
                    "random_seed": config.random_seed,
                    "source_config": str(source_config) if source_config is not None else None,
                    "error_type": type(error).__name__,
                    "reason": str(error),
                    "configuration": config_data,
                },
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )
        with (run_directory / "execution.log").open("a", encoding="utf-8") as stream:
            stream.write(f"simulation=failed error={error}\n")
        raise
    flow_rows, bus_rows, line_rows, flow_log = _power_flow(config, profiles, simulation)
    optimization_records = (
        controller.records_as_dicts()
        if isinstance(controller, OptimizationEMSController)
        else ()
    )
    if optimization_records:
        (run_directory / "optimization.json").write_text(
            json.dumps(optimization_records, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    time_rows = [
        {
            "step": step,
            "time_hours": step * timestep_hours,
            "operating_mode": simulation.operating_mode[step].value,
            "grid_available": simulation.grid_available[step],
            "load_kw": simulation.load_kw[step],
            "pv_generation_kw": simulation.pv_generation_kw[step],
            "wind_generation_kw": simulation.wind_generation_kw[step],
            "battery_power_kw": simulation.battery_power_kw[step],
            "battery_soc": simulation.battery_soc[step] if simulation.battery_soc else None,
            "grid_import_kw": simulation.grid_import_kw[step],
            "grid_export_kw": simulation.grid_export_kw[step],
            "grid_import_cost": (
                simulation.grid_import_kw[step] * timestep_hours * config.grid.import_price_per_kwh
            ),
            "grid_export_revenue": (
                simulation.grid_export_kw[step] * timestep_hours * config.grid.export_price_per_kwh
            ),
            "fault_events": json.dumps(
                [
                    {"kind": event.kind, "target_id": event.target_id}
                    for event in simulation.fault_events if event.step == step
                ],
                sort_keys=True,
            ),
            "operating_constraint_violations": json.dumps(
                [
                    {
                        "kind": item.kind,
                        "measured": item.measured,
                        "limit": item.limit,
                        "excess": item.excess,
                    }
                    for item in simulation.operating_constraint_violations
                    if item.step == step
                ],
                sort_keys=True,
            ),
            "reconnection_check": json.dumps(
                next(
                    (
                        {
                            "accepted": check.accepted,
                            "assessed": check.assessed,
                            "errors": check.errors,
                        }
                        for check in simulation.reconnection_checks if check.step == step
                    ),
                    None,
                ),
                sort_keys=True,
            ),
            "pv_curtailed_kw": simulation.pv_curtailed_kw[step],
            "wind_curtailed_kw": simulation.wind_curtailed_kw[step],
            "renewable_curtailment_kw": simulation.pv_curtailed_kw[step]
            + simulation.wind_curtailed_kw[step],
            "unserved_load_kw": simulation.unserved_load_kw[step],
            "load_shedding_kw": json.dumps(
                {
                    load.id: simulation.load_shedding_kw[step][index]
                    for index, load in enumerate(config.loads)
                } if simulation.load_shedding_kw else {},
                sort_keys=True,
            ),
            "demand_response": json.dumps(
                [
                    {
                        "load_id": item.load_id,
                        "requested_reduction_kw": item.requested_reduction_kw,
                        "actual_reduction_kw": item.actual_reduction_kw,
                        "deferred_energy_kwh": item.deferred_energy_kwh,
                        "recovered_energy_kwh": item.recovered_energy_kwh,
                        "unrecovered_energy_kwh": item.unrecovered_energy_kwh,
                        "compensation_cost": item.compensation_cost,
                    }
                    for item in (
                        simulation.demand_response_by_step[step]
                        if step < len(simulation.demand_response_by_step)
                        else ()
                    )
                ],
                sort_keys=True,
            ),
            "load_served_fraction": json.dumps(
                {
                    load.id: simulation.load_served_fraction[step][index]
                    for index, load in enumerate(config.loads)
                } if simulation.load_served_fraction else {},
                sort_keys=True,
            ),
            "power_balance_error_kw": simulation.power_balance_error_kw[step],
            "pv_reactive_kvar": simulation.pv_reactive_kvar[step] if simulation.pv_reactive_kvar else 0.0,
            "wind_reactive_kvar": simulation.wind_reactive_kvar[step] if simulation.wind_reactive_kvar else 0.0,
            "battery_reactive_kvar": simulation.battery_reactive_kvar[step] if simulation.battery_reactive_kvar else 0.0,
            "statcom_reactive_kvar": json.dumps(
                {
                    item.id: simulation.statcom_reactive_kvar[idx][step]
                    for idx, item in enumerate(config.statcoms)
                } if simulation.statcom_reactive_kvar else {},
                sort_keys=True,
            ),
            "ems_rules_applied": json.dumps(
                dict(simulation.ems_decision_trace).get(step, ()),
            ),
        }
        for step in range(config.time_steps)
    ]
    _write_csv(
        run_directory / "timeseries.csv",
        time_rows,
        (
            "step", "time_hours", "operating_mode", "grid_available", "load_kw",
            "pv_generation_kw", "wind_generation_kw",
            "battery_power_kw", "battery_soc", "grid_import_kw", "grid_export_kw",
            "grid_import_cost", "grid_export_revenue", "fault_events",
            "operating_constraint_violations",
            "reconnection_check",
            "pv_curtailed_kw", "wind_curtailed_kw", "renewable_curtailment_kw",
            "unserved_load_kw", "load_shedding_kw", "demand_response", "load_served_fraction",
            "power_balance_error_kw", "pv_reactive_kvar", "wind_reactive_kvar",
            "battery_reactive_kvar", "statcom_reactive_kvar",
            "ems_rules_applied",
        ),
    )
    flow_fields = (
        "step", "time_hours", "converged", "constraint_feasible", "active_losses_kw",
        "reactive_losses_kvar", "maximum_line_loading_percent", "constraint_violations",
        "topology_valid", "topology_errors", "switch_states", "switching_cost",
        "connected_buses", "isolated_buses", "island_count", "radial",
        "reactive_dispatch", "coordinated_load_scale", "failure_reason",
    )
    _write_csv(run_directory / "power_flow.csv", flow_rows, flow_fields)
    _write_csv(
        run_directory / "bus_voltages.csv",
        bus_rows,
        ("step", "time_hours", "bus", "voltage_pu", "voltage_angle_degree", "in_service"),
    )
    _write_csv(
        run_directory / "line_loadings.csv",
        line_rows,
        (
            "step", "time_hours", "line", "from_bus", "to_bus", "in_service",
            "active_loss_kw", "reactive_loss_kvar", "loading_percent",
        ),
    )
    summary = build_simulation_summary(
        config,
        simulation,
        flow_rows,
        bus_rows=bus_rows,
        line_rows=line_rows,
    )
    if bus_rows:
        voltages = [row["voltage_pu"] for row in bus_rows if row["in_service"]]
        summary["power_flow"]["minimum_voltage_pu"] = min(voltages, default=None)
        summary["power_flow"]["maximum_voltage_pu"] = max(voltages, default=None)
    (run_directory / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    runtime = perf_counter() - started
    metadata = {
        "schema_version": RESULT_SCHEMA_VERSION,
        "run_id": run_directory.name,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_config": str(source_config) if source_config is not None else None,
        "random_seed": config.random_seed,
        "configuration": config_data,
        "profile_generator": "deterministic_synthetic_v1",
        "simulation_scope": "quasi-static energy balance with independent steady-state AC power-flow snapshots",
        "transient_stability_simulated": False,
        "execution_time_seconds": runtime,
        "software_versions": {
            "gridtwin": __version__,
            "python": platform.python_version(),
            "numpy": version("numpy"),
            "scipy": version("scipy"),
            "pandas": version("pandas"),
            "pandapower": version("pandapower") if config.environment == "ieee33" else None,
        },
        "network_benchmark": (
            {
                "name": "pandapower case33bw",
                "base_mva": 10.0,
                "nominal_voltage_kv": 12.66,
                "solver": config.power_flow_algorithm,
                "max_iterations": config.power_flow_max_iterations,
                "tolerance_mva": config.power_flow_tolerance_mva,
                "base_load_kw": config.load_base_kw,
            }
            if config.environment == "ieee33"
            else None
        ),
        "ems": {
            "name": config.ems,
            "rule_based_policy": (
                config.rule_based_ems.policy if config.ems == "rule-based" else None
            ),
            "rule_based_thresholds": (
                config.rule_based_ems.model_dump(mode="json")
                if config.ems == "rule-based"
                else {}
            ),
            "algorithm": config.optimization_algorithm,
            "objective_mode": config.optimization_objective_mode if config.ems == "optimization" else None,
            "objective_scales": list(config.optimization_objective_scales) if config.ems == "optimization" else [],
            "objective_weights": list(config.optimization_objective_weights) if config.ems == "optimization" else [],
            "population_size": config.optimization_population_size if config.ems == "optimization" else None,
            "iterations": config.optimization_iterations if config.ems == "optimization" else None,
            "horizon_steps": config.optimization_horizon_steps if config.ems == "optimization" else None,
            "profile_assumption": "persistence" if config.ems == "optimization" else None,
            "optimization_steps": len(optimization_records),
            "optimization_records_file": "optimization.json" if optimization_records else None,
        },
    }
    (run_directory / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    with (run_directory / "execution.log").open("a", encoding="utf-8") as stream:
        for intervention in simulation.battery_interventions:
            stream.write(
                f"battery_intervention step={intervention.step} "
                f"requested_kw={intervention.requested_power_kw:.4f} "
                f"applied_kw={intervention.applied_power_kw:.4f} "
                f"reason={intervention.reason}\n"
            )
        for reactive_item in simulation.reactive_interventions:
            stream.write(
                f"reactive_intervention device={reactive_item.device_id} "
                f"requested_kvar={reactive_item.requested_reactive_kvar:.4f} "
                f"applied_kvar={reactive_item.applied_reactive_kvar:.4f} "
                f"reason={reactive_item.reason}\n"
            )
        stream.write("\n".join(flow_log))
        stream.write(f"\ncompleted runtime_seconds={runtime:.6f}\n")
    from gridtwin.reporting.simulation_plots import generate_simulation_plots

    try:
        generate_simulation_plots(run_directory)
    except (OSError, ValueError, RuntimeError) as error:
        (run_directory / "failure.json").write_text(
            json.dumps(
                {
                    "kind": "plot_generation",
                    "run_id": run_directory.name,
                    "random_seed": config.random_seed,
                    "error_type": type(error).__name__,
                    "reason": str(error),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        with (run_directory / "execution.log").open("a", encoding="utf-8") as stream:
            stream.write(f"plot_generation=failed error={error}\n")
        raise
    return run_directory


def resolve_run(run_id: str, results_root: str | Path = "results") -> Path:
    """Resolve a run identifier, explicit directory, or ``latest``."""

    candidate = Path(run_id)
    if candidate.is_dir():
        return candidate
    root = Path(results_root)
    if run_id == "latest":
        runs = [path for path in root.iterdir() if path.is_dir() and (path / "metadata.json").is_file()] if root.exists() else []
        if not runs:
            raise FileNotFoundError(f"no completed runs found under {root}")
        return max(runs, key=lambda path: path.name)
    selected = root / run_id
    if not selected.is_dir() or not (selected / "metadata.json").is_file():
        raise FileNotFoundError(f"run '{run_id}' was not found under {root}")
    return selected


def load_summary(run_id: str, results_root: str | Path = "results") -> dict[str, Any]:
    run_directory = resolve_run(run_id, results_root)
    return json.loads((run_directory / "summary.json").read_text(encoding="utf-8"))
