"""CLI-oriented simulation execution and versioned result persistence."""

from __future__ import annotations

import csv
import json
import logging
from dataclasses import replace
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
import platform
from time import perf_counter
from typing import Any
from uuid import uuid4

from gridtwin import __version__
from gridtwin.core.config import FaultEventConfig, SimulationConfig, SwitchingEventConfig
from gridtwin.components.solar import SolarPVSpec
from gridtwin.components.wind import WindSourceSpec
from gridtwin.ems.rule_based_controller import RuleBasedEMS, RuleBasedEMSConfig
from gridtwin.ems.optimization_controller import OptimizationEMSController
from gridtwin.optimization.reconfiguration import (
    NetworkReconfigurationOptimizer,
    SwitchPlanEvaluation,
)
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
from gridtwin.network.base import NetworkLoadProfile
from gridtwin.network.topology import SwitchAction, SwitchingOperationError
from gridtwin.simulation.engine import TimeSeriesMicrogridSimulator
from gridtwin.core.types import MicrogridInput, SimulationResult
from gridtwin.simulation.profiles import synthetic_profiles
from gridtwin.reporting.report import RESULT_SCHEMA_VERSION, build_simulation_summary
from gridtwin.core.operating import FaultEvent, GridModeEvent, OperatingModeError

logger = logging.getLogger(__name__)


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


def _demand_response_reduction_kw(
    simulation: SimulationResult, load_id: str, step: int
) -> float:
    if step >= len(simulation.demand_response_by_step):
        return 0.0
    return sum(
        result.actual_reduction_kw
        for result in simulation.demand_response_by_step[step]
        if result.load_id == load_id
    )


def map_dispatch_to_network_input(
    config: SimulationConfig,
    profiles: dict[str, tuple[float, ...]],
    simulation: SimulationResult,
) -> NetworkInput:
    """Map the accepted, DR-adjusted served P/Q load at each configured bus.

    Positive DER and grid P/Q are injections into the network. The IEEE-33 AC
    slack supplies any remaining active/reactive demand and pandapower's line
    losses; all profile powers at this boundary are kW/kvar.
    """
    loads = []
    steps = config.time_steps
    for load_index, load in enumerate(config.loads):
        active_profile = profiles["load_profiles_kw"][load_index]
        active_kw: list[float] = []
        reactive_kvar: list[float] = []
        for step in range(steps):
            requested_after_dr = max(
                0.0,
                active_profile[step]
                - _demand_response_reduction_kw(simulation, load.id, step),
            )
            fraction = (
                simulation.load_served_fraction[step][load_index]
                if step < len(simulation.load_served_fraction)
                and load_index < len(simulation.load_served_fraction[step])
                else 1.0
            )
            served_kw = requested_after_dr * fraction
            active_kw.append(served_kw)
            reactive_kvar.append(
                load.nominal_reactive_power_kvar * served_kw / load.active_power_kw
            )
        loads.append(
            NetworkLoadProfile(
                load_id=load.id,
                bus=load.bus,
                active_power_kw=tuple(active_kw),
                reactive_power_kvar=tuple(reactive_kvar),
            )
        )
    return NetworkInput(
        load_profiles=tuple(loads),
        replace_benchmark_loads=bool(loads),
        requested_grid_import_kw=simulation.grid_import_kw,
        requested_grid_export_kw=simulation.grid_export_kw,
        grid_import_limit_kw=config.grid_import_limit_kw,
        grid_export_limit_kw=config.grid_export_limit_kw,
    )


def map_dispatch_to_ieee33(
    config: SimulationConfig,
    profiles: dict[str, tuple[float, ...]],
    simulation: SimulationResult,
) -> tuple[NetworkInput, IEEE33Config]:
    """Map one authoritative simulation result into all IEEE-33 AC inputs.

    The returned network input carries served per-load P/Q and grid exchange
    limits. ``IEEE33Config`` carries realized DER, battery, STATCOM, topology,
    and grid-availability profiles.
    """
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
        events=tuple(
            SwitchingEvent(**event.model_dump())
            for event in config.switching.events
        ),
    )
    load_scale = (
        tuple(1.0 for _ in range(config.time_steps))
        if config.loads
        else _served_load_scale(profiles, simulation, base_load)
    )
    network_config = IEEE33Config(
        min_voltage_pu=config.min_voltage_pu,
        max_voltage_pu=config.max_voltage_pu,
        max_line_loading_pct=config.max_line_loading_pct,
        load_scale=load_scale,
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
            if config.pv else ()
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
            if config.wind else ()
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
            if config.battery else ()
        ),
        statcoms=tuple(
            STATCOMConfig(
                bus=item.bus,
                q_injection_kvar=tuple(simulation.statcom_reactive_kvar[index])
                if index < len(simulation.statcom_reactive_kvar)
                and simulation.statcom_reactive_kvar[index]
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
            for index, item in enumerate(config.statcoms)
        ),
        timestep_hours=timestep_hours,
        algorithm=config.power_flow_algorithm,
        max_iterations=config.power_flow_max_iterations,
        tolerance_mva=config.power_flow_tolerance_mva,
        switching=switching,
        grid_available=simulation.grid_available or (True,),
        fault_events=_fault_events(config),
    )
    return (
        map_dispatch_to_network_input(config, profiles, simulation),
        network_config,
    )


def _ac_constraint_evaluator(
    config: SimulationConfig,
    profiles: dict[str, tuple[float, ...]],
) -> Any:
    """Build a pure per-candidate AC feasibility check for online IEEE-33 EMS."""
    from gridtwin.ems.coordinated_dispatch import CoordinatedDispatchRequest
    from gridtwin.network.ieee33 import PandapowerIEEE33Simulator

    simulator = PandapowerIEEE33Simulator()
    timestep_hours = config.timestep_minutes / 60

    def evaluate(
        step: int,
        request: CoordinatedDispatchRequest,
        battery_soc: float | None,
    ) -> tuple[float, ...]:
        # Candidate evaluation is a one-snapshot AC solve. Scheduled switching
        # and persistent faults through this step are replayed into that snapshot.
        grid_available = config.grid.available_at_start
        mode_events = _grid_mode_events(config)
        fault_events = _fault_events(config)
        for event_step in range(step + 1):
            if any(
                fault.step == event_step
                and (
                    fault.kind == "grid_outage"
                    or (fault.kind == "bus_outage" and fault.target_id == "1")
                )
                for fault in fault_events
            ):
                grid_available = False
            for event in mode_events:
                if event.step == event_step:
                    grid_available = event.action == "reconnect"

        switch_events = tuple(
            SwitchingEvent(time="00:00", switch_id=event.switch_id, action=event.action)
            for event in config.switching.events
            if _time_to_step(event.time, config.switching.start_time, config.timestep_minutes) <= step
        )
        faults = tuple(
            FaultEventConfig(time="00:00", kind=event.kind, target_id=event.target_id)
            for event in config.grid.faults
            if _time_to_step(event.time, config.grid.start_time, config.timestep_minutes) <= step
        )
        trial_config = config.model_copy(update={
            "duration_hours": timestep_hours,
            "grid_import_limit_kw": request.grid_import_limit_kw,
            "grid_export_limit_kw": request.grid_export_limit_kw,
            "switching": config.switching.model_copy(update={
                "start_time": "00:00", "events": switch_events,
            }),
            "grid": config.grid.model_copy(update={
                "available_at_start": grid_available,
                "start_time": "00:00", "events": (), "faults": faults,
            }),
        })
        active_loads = tuple(
            replace(
                load,
                demand_active_kw=load.demand_active_kw * load.served_fraction,
                demand_reactive_kvar=load.demand_reactive_kvar * load.served_fraction,
                served_fraction=1.0,
            )
            for load in request.loads
        )
        total_load = sum(load.demand_active_kw for load in active_loads)
        if not active_loads:
            total_load = profiles["load_kw"][step]
        one_profiles = {
            "load_kw": (total_load,),
            "load_profiles_kw": tuple((load.demand_active_kw,) for load in active_loads),
            "pv_kw": (request.pv_active_kw,),
            "wind_kw": (request.wind_active_kw,),
        }
        load_served = tuple((1.0,) for _ in active_loads)
        simulated = SimulationResult(
            grid_import_kw=(request.grid_import_kw,),
            grid_export_kw=(request.grid_export_kw,),
            unserved_load_kw=(0.0,),
            load_kw=(total_load,),
            served_load_kw=(total_load,),
            pv_generation_kw=(request.pv_active_kw,),
            wind_generation_kw=(request.wind_active_kw,),
            battery_power_kw=(request.battery_active_kw,),
            battery_soc=(battery_soc if battery_soc is not None else (
                config.battery.initial_soc if config.battery else 0.5
            ),),
            pv_reactive_kvar=(request.pv_reactive_kvar,),
            wind_reactive_kvar=(request.wind_reactive_kvar,),
            battery_reactive_kvar=(request.battery_reactive_kvar,),
            statcom_reactive_kvar=tuple(
                (request.statcom_reactive_kvar / max(1, len(config.statcoms)),)
                for _ in config.statcoms
            ),
            load_served_fraction=load_served,
            load_shedding_kw=tuple((0.0,) for _ in active_loads),
            grid_available=(grid_available,),
        )
        network_input, network_config = map_dispatch_to_ieee33(
            trial_config, one_profiles, simulated
        )
        power_flow_failed = False
        try:
            result = simulator.simulate(network_input, network_config)
            snapshot = result.snapshots[0]
        except (PowerFlowConvergenceError, SwitchingOperationError, OperatingModeError) as error:
            power_flow_failed = True
            logger.warning(
                "AC candidate evaluation failed at simulation step %d: %s", step, error
            )
            snapshots = getattr(error, "snapshots", ())
            snapshot = snapshots[0] if snapshots else None
            if snapshot is None:
                return (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
        if snapshot is None:
            return (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
        undervoltage = max(
            (config.min_voltage_pu - bus.voltage_pu for bus in snapshot.buses if bus.in_service),
            default=0.0,
        )
        overvoltage = max(
            (bus.voltage_pu - config.max_voltage_pu for bus in snapshot.buses if bus.in_service),
            default=0.0,
        )
        thermal = max(
            ((line.loading_percent or 0.0) - config.max_line_loading_pct)
            / config.max_line_loading_pct
            for line in snapshot.lines if line.in_service
        ) if snapshot.lines else 0.0
        grid = max(
            (item.excess / max(1.0, item.limit) for item in snapshot.constraint_violations
             if item.kind.startswith("grid_")),
            default=0.0,
        )
        return (
            1.0 if power_flow_failed else 0.0,
            0.0 if snapshot.topology_valid else 1.0,
            max(0.0, undervoltage),
            max(0.0, overvoltage),
            max(0.0, thermal),
            max(0.0, grid),
        )

    return evaluate


def _optimize_switching_schedule(
    config: SimulationConfig,
    profiles: dict[str, tuple[float, ...]],
    simulation: SimulationResult,
) -> tuple[SimulationConfig, dict[int, tuple[str, ...]], list[str]]:
    """Greedily select switch plans by AC feasibility, losses and voltage deviation.

    Each trial is validated by the solver-independent topology controller and
    evaluated with the same IEEE-33 AC solver and physical dispatch as the run.
    The committed plan is replayed before considering the next interval.
    """
    if not config.switching.optimize_network:
        return config, {}, []
    simulator = PandapowerIEEE33Simulator()
    selected_events = list(config.switching.events)
    selected_actions: dict[int, tuple[str, ...]] = {}
    trace: list[str] = []
    switch_ids = config.switching.candidate_switch_ids
    normal_states = {
        switch_id: switch_id == "sectionalizing_5_6"
        for switch_id in switch_ids
    }

    def event_step(event: SwitchingEventConfig) -> int:
        return _time_to_step(event.time, config.switching.start_time, config.timestep_minutes)

    def score(events: list[SwitchingEventConfig], step: int) -> tuple[tuple[float, ...], str | None]:
        trial = config.model_copy(update={
            "switching": config.switching.model_copy(update={"events": tuple(events)}),
        })
        network_input, network_config = map_dispatch_to_ieee33(trial, profiles, simulation)
        try:
            result = simulator.simulate(network_input, network_config)
        except (PowerFlowConvergenceError, SwitchingOperationError, OperatingModeError) as error:
            snapshots = getattr(error, "snapshots", ())
            if len(snapshots) <= step:
                return (1.0, 1.0e9, 1.0e9), str(error)
            snapshot = snapshots[step]
        else:
            if len(result.snapshots) <= step:
                return (1.0, 1.0e9, 1.0e9), "AC solver returned no candidate snapshot"
            snapshot = result.snapshots[step]
        severity = sum(
            item.excess / max(1.0, item.limit)
            for item in snapshot.constraint_violations
        )
        if not snapshot.topology_valid:
            severity += 1.0e6
        voltage_deviation = sum(
            abs(bus.voltage_pu - 1.0) for bus in snapshot.buses if bus.in_service
        ) / max(1, sum(bus.in_service for bus in snapshot.buses))
        operation_cost = snapshot.switching_cost
        objective = (
            snapshot.total_active_losses_kw
            + 1000.0 * voltage_deviation
            + operation_cost
        )
        feasible = snapshot.feasible and snapshot.topology_valid
        return (0.0 if feasible else 1.0, severity, objective), None

    for step in range(config.time_steps):
        states = dict(normal_states)
        for event in sorted(selected_events, key=event_step):
            if event_step(event) <= step and event.switch_id in states:
                states[event.switch_id] = event.action == "close"
        event_minute = (
            int(config.switching.start_time[:2]) * 60
            + int(config.switching.start_time[3:])
            + step * config.timestep_minutes
        ) % 1440
        time_text = f"{event_minute // 60:02d}:{event_minute % 60:02d}"
        baseline_score, baseline_error = score(selected_events, step)
        failures: list[str] = [baseline_error] if baseline_error else []

        plans: list[tuple[SwitchAction, ...]] = []
        for switch_id in switch_ids:
            plans.append((SwitchAction(
                switch_id, "open" if states[switch_id] else "close"
            ),))
        ties = [item for item in switch_ids if item.startswith("tie_")]
        sectionalizers = [item for item in switch_ids if not item.startswith("tie_")]
        for tie_id in ties:
            for sectionalizer_id in sectionalizers:
                if not states[tie_id] and states[sectionalizer_id]:
                    plans.append((
                        SwitchAction(tie_id, "close"),
                        SwitchAction(sectionalizer_id, "open"),
                    ))
                elif states[tie_id] and not states[sectionalizer_id]:
                    plans.append((
                        SwitchAction(sectionalizer_id, "close"),
                        SwitchAction(tie_id, "open"),
                    ))

        def evaluate_plan(plan: tuple[SwitchAction, ...]) -> SwitchPlanEvaluation:
            candidate_events = [
                *selected_events,
                *(
                    SwitchingEventConfig(time=time_text, switch_id=action.switch_id, action=action.action)
                    for action in plan
                ),
            ]
            candidate_score, error = score(candidate_events, step)
            if error:
                failures.append(error)
            elif candidate_score[0] > 0:
                failures.append(
                    f"{','.join(f'{action.switch_id}:{action.action}' for action in plan)} "
                    f"infeasible violation={candidate_score[1]:.8g}"
                )
            return SwitchPlanEvaluation(
                plan,
                feasible=candidate_score[0] == 0.0,
                constraint_violation=candidate_score[1],
                objective=candidate_score[2],
                failure_reason=error,
            )

        baseline_evaluation = SwitchPlanEvaluation(
            (),
            feasible=baseline_score[0] == 0.0,
            constraint_violation=baseline_score[1],
            objective=baseline_score[2],
            failure_reason=baseline_error,
        )
        optimization_result = NetworkReconfigurationOptimizer().optimize(
            plans, baseline=baseline_evaluation, evaluator=evaluate_plan
        )
        chosen_plan = optimization_result.selected.actions
        if chosen_plan:
            selected_events.extend(
                SwitchingEventConfig(time=time_text, switch_id=action.switch_id, action=action.action)
                for action in chosen_plan
            )
            action_text = tuple(f"{item.switch_id}:{item.action}" for item in chosen_plan)
            selected_actions[step] = action_text
            trace.append(
                f"network_switch_optimizer step={step} selected={','.join(action_text)} "
                f"violation={optimization_result.selected.constraint_violation:.8g} "
                f"objective={optimization_result.selected.objective:.8g} "
                f"rejected_candidates={len(failures)}"
            )
        else:
            trace.append(
                f"network_switch_optimizer step={step} selected=none "
                f"evaluated_candidates={len(plans)} rejected_candidates={len(failures)} "
                f"reasons={' | '.join(dict.fromkeys(failures))[:500]}"
            )

    optimized = config.model_copy(update={
        "switching": config.switching.model_copy(update={"events": tuple(selected_events)}),
    })
    return optimized, selected_actions, trace


def _served_load_scale(
    profiles: dict[str, tuple[float, ...]],
    simulation: SimulationResult,
    base_load_kw: float,
) -> tuple[float, ...]:
    return tuple(
        max(0.0, demand - simulation.unserved_load_kw[step]) / base_load_kw
        for step, demand in enumerate(profiles["load_kw"])
    )


def _apply_ac_interventions(
    config: SimulationConfig,
    profiles: dict[str, tuple[float, ...]],
    simulation: SimulationResult,
    snapshots: tuple[Any, ...],
) -> tuple[SimulationResult, bool]:
    """Apply one explicit AC-driven renewable curtailment or weighted shed step."""
    unserved = list(simulation.unserved_load_kw)
    pv = list(simulation.pv_generation_kw)
    wind = list(simulation.wind_generation_kw)
    pv_curtailed = list(simulation.pv_curtailed_kw)
    wind_curtailed = list(simulation.wind_curtailed_kw)
    shedding = [list(row) for row in simulation.load_shedding_kw]
    served = [list(row) for row in simulation.load_served_fraction]
    changed = False

    for step, snapshot in enumerate(snapshots):
        kinds = {item.kind for item in snapshot.constraint_violations}
        if not kinds:
            continue
        if "overvoltage" in kinds or "grid_export_limit" in kinds:
            export_excess = max(
                (
                    item.excess for item in snapshot.constraint_violations
                    if item.kind == "grid_export_limit"
                ),
                default=0.0,
            )
            for output, curtailed in (
                (wind, wind_curtailed),
                (pv, pv_curtailed),
            ):
                if output[step] <= 1e-9:
                    continue
                reduction = (
                    min(output[step], export_excess)
                    if export_excess > 0
                    else output[step] * 0.05
                )
                if reduction <= 1e-9:
                    continue
                output[step] -= reduction
                curtailed[step] += reduction
                changed = True
                break
            continue

        shed_relevant = any(
            item.kind in {
                "undervoltage",
                "thermal_overload",
                "grid_import_limit",
                "grid_forming_reactive_limit",
                "grid_forming_apparent_power",
            }
            or (
                item.kind == "grid_forming_source_limit"
                and item.measured > item.limit
            )
            for item in snapshot.constraint_violations
        )
        if not shed_relevant:
            continue
        if config.loads:
            if not shedding:
                shedding = [[0.0 for _ in config.loads] for _ in range(config.time_steps)]
            if not served:
                served = [[1.0 for _ in config.loads] for _ in range(config.time_steps)]
            for load_index in sorted(
                range(len(config.loads)),
                key=lambda index: (
                    config.loads[index].priority_weight,
                    config.loads[index].id,
                ),
            ):
                load = config.loads[load_index]
                fraction = served[step][load_index]
                if not load.interruptible or fraction <= load.min_served_fraction + 1e-9:
                    continue
                demand_after_dr = max(
                    0.0,
                    profiles["load_profiles_kw"][load_index][step]
                    - _demand_response_reduction_kw(simulation, load.id, step),
                )
                reduction_fraction = min(0.05, fraction - load.min_served_fraction)
                reduction_kw = demand_after_dr * reduction_fraction
                if reduction_kw <= 1e-9:
                    continue
                served[step][load_index] -= reduction_fraction
                shedding[step][load_index] += reduction_kw
                unserved[step] += reduction_kw
                changed = True
                break
        else:
            served_kw = max(0.0, profiles["load_kw"][step] - unserved[step])
            reduction_kw = served_kw * 0.05
            if reduction_kw > 1e-9:
                unserved[step] += reduction_kw
                changed = True

    if not changed:
        return simulation, False
    return (
        replace(
            simulation,
            unserved_load_kw=tuple(unserved),
            pv_generation_kw=tuple(pv),
            wind_generation_kw=tuple(wind),
            pv_curtailed_kw=tuple(pv_curtailed),
            wind_curtailed_kw=tuple(wind_curtailed),
            load_shedding_kw=tuple(tuple(row) for row in shedding),
            load_served_fraction=tuple(tuple(row) for row in served),
        ),
        True,
    )


def _synchronize_simulation_from_network(
    config: SimulationConfig,
    profiles: dict[str, tuple[float, ...]],
    simulation: SimulationResult,
    snapshots: tuple[Any, ...],
) -> SimulationResult:
    """Persist realized AC slack/DER dispatch and network-served load in the result."""
    imports = list(simulation.grid_import_kw)
    exports = list(simulation.grid_export_kw)
    unserved = list(simulation.unserved_load_kw)
    served_load = list(simulation.served_load_kw)
    pv = list(simulation.pv_generation_kw)
    wind = list(simulation.wind_generation_kw)
    battery = list(simulation.battery_power_kw)
    pv_q = list(simulation.pv_reactive_kvar)
    wind_q = list(simulation.wind_reactive_kvar)
    battery_q = list(simulation.battery_reactive_kvar)
    statcom_q = [list(row) for row in simulation.statcom_reactive_kvar]
    shedding = [list(row) for row in simulation.load_shedding_kw]
    balance = list(simulation.power_balance_error_kw)

    for step, snapshot in enumerate(snapshots):
        if step >= config.time_steps:
            break
        grid_p_kw = snapshot.grid_active_exchange_kw
        imports[step] = max(0.0, grid_p_kw)
        exports[step] = max(0.0, -grid_p_kw)
        dispatch_by_kind: dict[str, list[Any]] = {}
        for result in snapshot.reactive_dispatch:
            dispatch_by_kind.setdefault(result.device_kind, []).append(result)
        for kind, profile in (
            ("pv", pv), ("wind", wind), ("battery", battery),
        ):
            actual = dispatch_by_kind.get(kind, ())
            if actual:
                profile[step] = sum(item.active_power_kw for item in actual)
        for kind, profile in (
            ("pv", pv_q), ("wind", wind_q), ("battery", battery_q),
        ):
            actual = dispatch_by_kind.get(kind, ())
            if actual:
                profile[step] = sum(item.applied_reactive_kvar for item in actual)
        if config.statcoms:
            if not statcom_q:
                statcom_q = [[0.0] * config.time_steps for _ in config.statcoms]
            by_id = {
                item.device_id: item.applied_reactive_kvar
                for item in snapshot.reactive_dispatch
                if item.device_kind == "statcom"
            }
            for index, item in enumerate(config.statcoms):
                if item.id in by_id:
                    statcom_q[index][step] = by_id[item.id]

        if config.loads:
            mapped = map_dispatch_to_network_input(config, profiles, simulation)
            actual_served = sum(
                item.active_power_kw[step] for item in mapped.load_profiles
            )
            requested_after_dr = sum(
                max(
                    0.0,
                    profiles["load_profiles_kw"][index][step]
                    - _demand_response_reduction_kw(simulation, load.id, step),
                )
                for index, load in enumerate(config.loads)
            )
            unserved[step] = max(0.0, requested_after_dr - actual_served)
            served_load[step] = actual_served
            if not shedding:
                shedding = [[0.0] * len(config.loads) for _ in range(config.time_steps)]
            for index, load in enumerate(config.loads):
                requested = max(
                    0.0,
                    profiles["load_profiles_kw"][index][step]
                    - _demand_response_reduction_kw(simulation, load.id, step),
                )
                shedding[step][index] = max(
                    0.0, requested - mapped.load_profiles[index].active_power_kw[step]
                )
        else:
            served_load[step] = max(0.0, profiles["load_kw"][step] - unserved[step])

        balance[step] = (
            pv[step]
            + wind[step]
            + battery[step]
            + grid_p_kw
            - served_load[step]
            - snapshot.total_active_losses_kw
        )

    return replace(
        simulation,
        grid_import_kw=tuple(imports),
        grid_export_kw=tuple(exports),
        unserved_load_kw=tuple(unserved),
        served_load_kw=tuple(served_load),
        pv_generation_kw=tuple(pv),
        wind_generation_kw=tuple(wind),
        battery_power_kw=tuple(battery),
        pv_reactive_kvar=tuple(pv_q),
        wind_reactive_kvar=tuple(wind_q),
        battery_reactive_kvar=tuple(battery_q),
        statcom_reactive_kvar=tuple(tuple(row) for row in statcom_q),
        load_shedding_kw=tuple(tuple(row) for row in shedding),
        power_balance_error_kw=tuple(balance),
    )


def _power_flow(
    config: SimulationConfig,
    profiles: dict[str, tuple[float, ...]],
    simulation: SimulationResult,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[str],
    SimulationResult,
]:
    flow_rows: list[dict[str, Any]] = []
    bus_rows: list[dict[str, Any]] = []
    line_rows: list[dict[str, Any]] = []
    log_lines = []
    if config.environment != "ieee33":
        return flow_rows, bus_rows, line_rows, log_lines, simulation

    config, optimized_switch_actions, switch_optimizer_trace = _optimize_switching_schedule(
        config, profiles, simulation
    )
    log_lines.extend(switch_optimizer_trace)
    simulator = PandapowerIEEE33Simulator()
    base_load = config.load_base_kw or 3715.0
    timestep_hours = config.timestep_minutes / 60
    network_input, step_config = map_dispatch_to_ieee33(
        config, profiles, simulation
    )
    failure: PowerFlowConvergenceError | SwitchingOperationError | OperatingModeError | None = None
    try:
        network_result = simulator.simulate(network_input, step_config)
    except (PowerFlowConvergenceError, SwitchingOperationError, OperatingModeError) as error:
        failure = error
        snapshots = error.snapshots
    else:
        snapshots = network_result.snapshots

    # AC interventions change the authoritative load or generation dispatch,
    # then rerun the same network with those updated per-interval profiles.
    for _ in range(20):
        if failure is not None:
            break
        adjusted_simulation, changed = _apply_ac_interventions(
            config, profiles, simulation, snapshots
        )
        if not changed:
            break
        simulation = adjusted_simulation
        network_input, adjusted_config = map_dispatch_to_ieee33(
            config, profiles, simulation
        )
        try:
            adjusted_network_result = simulator.simulate(network_input, adjusted_config)
        except (
            PowerFlowConvergenceError,
            SwitchingOperationError,
            OperatingModeError,
        ) as error:
            failure = error
            snapshots = error.snapshots
            break
        snapshots = adjusted_network_result.snapshots

    coordinated_load_scale = (
        (1.0,)
        if config.loads
        else _served_load_scale(profiles, simulation, base_load)
    )
    simulation = _synchronize_simulation_from_network(
        config, profiles, simulation, snapshots
    )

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
                "grid_active_exchange_kw": snapshot.grid_active_exchange_kw,
                "grid_reactive_exchange_kvar": snapshot.grid_reactive_exchange_kvar,
                "requested_grid_import_kw": snapshot.requested_grid_import_kw,
                "requested_grid_export_kw": snapshot.requested_grid_export_kw,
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
                "switch_optimizer_actions": json.dumps(
                    optimized_switch_actions.get(step, ())
                ),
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
                "active_load_kw": bus.active_load_kw,
                "reactive_load_kvar": bus.reactive_load_kvar,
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
                "topology_valid": (
                    False
                    if isinstance(failure, SwitchingOperationError)
                    or getattr(failure, "topology_errors", ())
                    else None
                ),
                "topology_errors": json.dumps(
                    failure.errors
                    if isinstance(failure, SwitchingOperationError)
                    else getattr(failure, "topology_errors", ())
                ),
                "connected_buses": json.dumps(
                    getattr(failure, "topology_connected_buses", ())
                ),
                "isolated_buses": json.dumps(
                    getattr(failure, "topology_isolated_buses", ())
                ),
                "island_count": getattr(failure, "topology_island_count", None),
                "radial": getattr(failure, "topology_radial", None),
                "switch_states": "{}",
                "switching_cost": 0.0,
                "reactive_dispatch": "[]",
                "grid_active_exchange_kw": None,
                "grid_reactive_exchange_kvar": None,
                "requested_grid_import_kw": None,
                "requested_grid_export_kw": None,
                "failure_reason": str(failure),
            }
        )
        flow_rows.sort(key=lambda row: row["step"])
        log_lines.append(f"step={step} power_flow=failed reason={failure}")
    return flow_rows, bus_rows, line_rows, log_lines, simulation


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
        # Pass the configured carbon price into the EMS as an added marginal
        # import cost. The report still keeps tariff and carbon cost separate.
        grid_import_price_per_kwh=(
            config.grid.import_price_per_kwh
            + config.grid.import_emissions_kg_per_kwh * config.grid.carbon_price_per_kg
        ),
        grid_export_price_per_kwh=config.grid.export_price_per_kwh,
        max_grid_import_ramp_kw_per_hour=config.grid.max_import_ramp_kw_per_hour,
        max_grid_export_ramp_kw_per_hour=config.grid.max_export_ramp_kw_per_hour,
        reconnection_limits=config.grid.reconnection_limits(),
        network_candidate_evaluator=(
            _ac_constraint_evaluator(config, profiles)
            if config.optimization_ac_network_constraints
            else None
        ),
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
    flow_rows, bus_rows, line_rows, flow_log, simulation = _power_flow(
        config, profiles, simulation
    )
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
            "served_load_kw": (
                simulation.served_load_kw[step]
                if step < len(simulation.served_load_kw)
                else simulation.load_kw[step] - simulation.unserved_load_kw[step]
            ),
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
            "load_availability": json.dumps(
                {
                    load.id: profiles["load_availability_profiles"][index][step]
                    for index, load in enumerate(config.loads)
                } if profiles.get("load_availability_profiles") else {},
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
            "served_load_kw",
            "pv_generation_kw", "wind_generation_kw",
            "battery_power_kw", "battery_soc", "grid_import_kw", "grid_export_kw",
            "grid_import_cost", "grid_export_revenue", "fault_events",
            "operating_constraint_violations",
            "reconnection_check",
            "pv_curtailed_kw", "wind_curtailed_kw", "renewable_curtailment_kw",
            "unserved_load_kw", "load_shedding_kw", "load_availability", "demand_response", "load_served_fraction",
            "power_balance_error_kw", "pv_reactive_kvar", "wind_reactive_kvar",
            "battery_reactive_kvar", "statcom_reactive_kvar",
            "ems_rules_applied",
        ),
    )
    flow_fields = (
        "step", "time_hours", "converged", "constraint_feasible", "active_losses_kw",
        "reactive_losses_kvar", "grid_active_exchange_kw", "grid_reactive_exchange_kvar",
        "requested_grid_import_kw", "requested_grid_export_kw",
        "maximum_line_loading_percent", "constraint_violations",
        "topology_valid", "topology_errors", "switch_states", "switch_optimizer_actions", "switching_cost",
        "connected_buses", "isolated_buses", "island_count", "radial",
        "reactive_dispatch", "coordinated_load_scale", "failure_reason",
    )
    _write_csv(run_directory / "power_flow.csv", flow_rows, flow_fields)
    _write_csv(
        run_directory / "bus_voltages.csv",
        bus_rows,
        (
            "step", "time_hours", "bus", "voltage_pu", "voltage_angle_degree",
            "in_service", "active_load_kw", "reactive_load_kvar",
        ),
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
