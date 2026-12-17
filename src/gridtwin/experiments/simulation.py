"""CLI-oriented simulation execution and versioned result persistence."""

from __future__ import annotations

import csv
import json
import logging
import platform
import shutil
from dataclasses import replace
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Any
from uuid import uuid4

from gridtwin import __version__
from gridtwin.components.battery import BatteryIntervention, aggregate_battery_spec
from gridtwin.components.inverter import InverterSpec
from gridtwin.components.solar import SolarPVSpec
from gridtwin.components.wind import WindSourceSpec
from gridtwin.core.config import FaultEventConfig, SimulationConfig, SwitchingEventConfig
from gridtwin.core.operating import (
    FaultEvent,
    GridModeEvent,
    OperatingConstraintViolation,
    OperatingModeError,
)
from gridtwin.core.provenance import git_commit_sha
from gridtwin.core.types import MicrogridInput, SimulationResult
from gridtwin.ems.optimization_controller import OptimizationEMSController
from gridtwin.ems.rule_based_controller import RuleBasedEMS, RuleBasedEMSConfig
from gridtwin.network.base import (
    NetworkLoadProfile,
    NetworkSolveStatus,
    RecoveryTerminationReason,
)
from gridtwin.network.ieee33 import (
    BatteryConfig,
    ConventionalGeneratorConfig,
    IEEE33Config,
    NetworkInput,
    PandapowerIEEE33Simulator,
    PowerFlowConvergenceError,
    PVConfig,
    STATCOMConfig,
    SwitchingConfig,
    SwitchingEvent,
    WindConfig,
)
from gridtwin.network.topology import SwitchAction, SwitchingOperationError
from gridtwin.optimization.reconfiguration import (
    NetworkReconfigurationOptimizer,
    SwitchPlanEvaluation,
)
from gridtwin.reporting.report import RESULT_SCHEMA_VERSION, build_simulation_summary
from gridtwin.simulation.engine import TimeSeriesMicrogridSimulator
from gridtwin.simulation.profiles import synthetic_profiles

logger = logging.getLogger(__name__)


def _time_to_step(time: str, start_time: str, timestep_minutes: int) -> int:
    event_minutes = int(time[:2]) * 60 + int(time[3:])
    start_minutes = int(start_time[:2]) * 60 + int(start_time[3:])
    delta = (event_minutes - start_minutes) % (24 * 60)
    if delta % timestep_minutes:
        raise ValueError(f"event time {time} does not align with timestep_minutes")
    return delta // timestep_minutes


def _aggregate_inverter_spec(devices: tuple[Any, ...]) -> InverterSpec | None:
    inverters = [
        inverter
        for device in devices
        if (inverter := device.inverter_spec()) is not None
    ]
    if not inverters:
        return None
    return InverterSpec(
        apparent_power_kva=sum(item.apparent_power_kva for item in inverters),
        min_power_factor=min(item.min_power_factor for item in inverters),
        priority_mode=inverters[0].priority_mode,
        allow_reactive_at_zero_active_power=all(
            item.allow_reactive_at_zero_active_power for item in inverters
        ),
    )


def _aggregate_pv_spec(devices: tuple[Any, ...]) -> SolarPVSpec | None:
    if not devices:
        return None
    return SolarPVSpec(
        capacity_kw=sum(device.capacity_kw for device in devices),
        latitude_deg=devices[0].latitude_deg,
        day_of_year=devices[0].day_of_year,
        panel_efficiency=devices[0].panel_efficiency,
        inverter=_aggregate_inverter_spec(devices),
    )


def _aggregate_wind_spec(devices: tuple[Any, ...]) -> WindSourceSpec | None:
    if not devices:
        return None
    return WindSourceSpec(
        capacity_kw=sum(device.capacity_kw for device in devices),
        mean_wind_speed_mps=devices[0].wind_speed_mean_mps,
        cut_in_speed_mps=devices[0].cut_in_speed_mps,
        rated_speed_mps=devices[0].rated_speed_mps,
        cut_out_speed_mps=devices[0].cut_out_speed_mps,
        efficiency=devices[0].wind_efficiency,
        inverter=_aggregate_inverter_spec(devices),
    )


def _device_reactive_weight(device: Any) -> float:
    inverter = device.inverter_spec()
    if inverter is not None:
        return inverter.apparent_power_kva
    return float(
        getattr(device, "capacity_kw", None)
        or getattr(device, "capacity_kwh", None)
        or 1.0
    )


def _split_profile(
    total_profile: tuple[float, ...], devices: tuple[Any, ...]
) -> tuple[tuple[float, ...], ...]:
    """Split an aggregate profile across devices by inverter or nameplate share."""

    if not devices:
        return ()
    if not total_profile:
        return tuple(() for _ in devices)
    if len(devices) == 1:
        return (tuple(total_profile),)
    weights = [_device_reactive_weight(device) for device in devices]
    total_weight = sum(weights)
    if total_weight <= 0:
        weights = [1.0] * len(devices)
        total_weight = float(len(devices))
    return tuple(
        tuple(value * weight / total_weight for value in total_profile)
        for weight in weights
    )


def _per_device_series(
    series_by_device: tuple[tuple[float, ...], ...],
    aggregate: tuple[float, ...],
    devices: tuple[Any, ...],
    index: int,
) -> tuple[float, ...]:
    if index < len(series_by_device) and series_by_device[index]:
        return tuple(series_by_device[index])
    split = _split_profile(aggregate, devices)
    return tuple(split[index]) if index < len(split) else tuple(aggregate)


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
        grid_import_limit_kw=config.effective_grid_import_limit_kw,
        grid_export_limit_kw=config.effective_grid_export_limit_kw,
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
    pv_devices = config.pv_devices
    wind_devices = config.wind_devices
    battery_devices = config.battery_devices
    pv_used = simulation.pv_generation_by_device or _split_profile(
        simulation.pv_generation_kw, pv_devices
    )
    wind_used = simulation.wind_generation_by_device or _split_profile(
        simulation.wind_generation_kw, wind_devices
    )
    battery_power = simulation.battery_power_by_device or _split_profile(
        simulation.battery_power_kw, battery_devices
    )
    battery_soc = simulation.battery_soc_by_device or _split_profile(
        simulation.battery_soc, battery_devices
    )
    pv_reactive = _split_profile(simulation.pv_reactive_kvar, pv_devices)
    wind_reactive = _split_profile(simulation.wind_reactive_kvar, wind_devices)
    battery_reactive = _split_profile(
        simulation.battery_reactive_kvar, battery_devices
    )
    network_config = IEEE33Config(
        min_voltage_pu=config.min_voltage_pu,
        max_voltage_pu=config.max_voltage_pu,
        max_line_loading_pct=config.max_line_loading_pct,
        line_ratings_ka=config.line_ratings_ka,
        load_scale=load_scale,
        pv=tuple(
            PVConfig(
                device.bus,
                _per_device_series(pv_used, simulation.pv_generation_kw, pv_devices, index),
                reactive_power_kvar=(
                    tuple(pv_reactive[index])
                    if index < len(pv_reactive) and pv_reactive[index]
                    else (0.0,)
                ),
                inverter=device.inverter_spec(),
                reactive_control_mode=device.reactive_control_mode,
                target_power_factor=device.target_power_factor,
                reactive_injection_sign=device.reactive_injection_sign,
                volt_var_curve=device.volt_var_curve(),
                grid_forming=device.grid_forming,
                rated_power_kw=device.capacity_kw,
                id=config.pv_device_ids[index],
            )
            for index, device in enumerate(pv_devices)
        ),
        wind=tuple(
            WindConfig(
                device.bus,
                _per_device_series(wind_used, simulation.wind_generation_kw, wind_devices, index),
                reactive_power_kvar=(
                    tuple(wind_reactive[index])
                    if index < len(wind_reactive) and wind_reactive[index]
                    else (0.0,)
                ),
                inverter=device.inverter_spec(),
                reactive_control_mode=device.reactive_control_mode,
                target_power_factor=device.target_power_factor,
                reactive_injection_sign=device.reactive_injection_sign,
                volt_var_curve=device.volt_var_curve(),
                grid_forming=device.grid_forming,
                rated_power_kw=device.capacity_kw,
                id=config.wind_device_ids[index],
            )
            for index, device in enumerate(wind_devices)
        ),
        batteries=tuple(
            BatteryConfig(
                device.bus,
                _per_device_series(
                    battery_power, simulation.battery_power_kw, battery_devices, index
                ),
                device.capacity_kwh,
                device.initial_soc,
                reactive_power_kvar=(
                    tuple(battery_reactive[index])
                    if index < len(battery_reactive) and battery_reactive[index]
                    else (0.0,)
                ),
                inverter=device.inverter_spec(),
                reactive_control_mode=device.reactive_control_mode,
                volt_var_curve=device.volt_var_curve(),
                grid_forming=device.grid_forming,
                id=config.battery_device_ids[index],
                max_discharge_power_kw=device.max_discharge_power_kw,
                max_charge_power_kw=device.max_charge_power_kw,
                min_soc=device.min_soc,
                state_of_charge_profile=_per_device_series(
                    battery_soc, simulation.battery_soc, battery_devices, index
                ),
            )
            for index, device in enumerate(battery_devices)
        ),
        generators=(
            (
                ConventionalGeneratorConfig(
                    bus=config.conventional_generator.bus,
                    generation_kw=simulation.conventional_generation_kw
                    or (0.0,),
                    reactive_power_kvar=simulation.conventional_generator_reactive_kvar
                    or (0.0,),
                    capacity_kw=config.conventional_generator.capacity_kw,
                    min_reactive_power_kvar=(
                        config.conventional_generator.min_reactive_power_kvar
                    ),
                    max_reactive_power_kvar=(
                        config.conventional_generator.max_reactive_power_kvar
                    ),
                    id=config.conventional_generator.id,
                    grid_forming=config.conventional_generator.grid_forming,
                ),
            )
            if config.conventional_generator is not None
            else ()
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
        grid_available = config.effective_grid_available_at_start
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
                config.battery_devices[0].initial_soc
                if config.battery_devices
                else 0.5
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
    """Apply one AC-driven renewable adjustment or weighted load-shedding step."""
    unserved = list(simulation.unserved_load_kw)
    pv = list(
        simulation.pv_generation_kw or (0.0,) * config.time_steps
    )
    wind = list(
        simulation.wind_generation_kw or (0.0,) * config.time_steps
    )
    pv_curtailed = list(
        simulation.pv_curtailed_kw or (0.0,) * config.time_steps
    )
    wind_curtailed = list(
        simulation.wind_curtailed_kw or (0.0,) * config.time_steps
    )
    shedding = [list(row) for row in simulation.load_shedding_kw]
    served = [list(row) for row in simulation.load_served_fraction]
    pv_by_device = [
        list(profile)
        for profile in (
            simulation.pv_generation_by_device
            or _split_profile(tuple(pv), config.pv_devices)
        )
    ]
    wind_by_device = [
        list(profile)
        for profile in (
            simulation.wind_generation_by_device
            or _split_profile(tuple(wind), config.wind_devices)
        )
    ]
    changed = False

    def adjust_renewable(
        kind: str,
        step: int,
        *,
        increase: bool,
        amount_kw: float,
        target_buses: tuple[int, ...] = (),
    ) -> float:
        output, curtailed, devices, by_device, aggregate_key, device_key = (
            (pv, pv_curtailed, config.pv_devices, pv_by_device, "pv_kw", "pv_profiles_kw")
            if kind == "pv"
            else (
                wind,
                wind_curtailed,
                config.wind_devices,
                wind_by_device,
                "wind_kw",
                "wind_profiles_kw",
            )
        )
        aggregate_available = profiles.get(aggregate_key, tuple(output))[step]
        if not devices:
            headroom = (
                max(0.0, aggregate_available - output[step])
                if increase else output[step]
            )
            adjustment = min(amount_kw, headroom)
            output[step] += adjustment if increase else -adjustment
            curtailed[step] = max(0.0, aggregate_available - output[step])
            return adjustment

        device_availability = profiles.get(device_key, ())
        if len(device_availability) != len(devices):
            device_availability = _split_profile(
                profiles.get(aggregate_key, tuple(output)), devices
            )
        order = sorted(
            range(len(devices)),
            key=lambda index: (
                0 if devices[index].bus in target_buses else 1,
                min(
                    (abs(devices[index].bus - bus) for bus in target_buses),
                    default=0,
                ),
                index,
            ),
        )
        remaining = amount_kw
        adjusted = 0.0
        for index in order:
            current = by_device[index][step]
            headroom = (
                max(0.0, device_availability[index][step] - current)
                if increase else current
            )
            delta = min(remaining, headroom)
            by_device[index][step] += delta if increase else -delta
            adjusted += delta
            remaining -= delta
            if remaining <= 1e-9:
                break
        output[step] += adjusted if increase else -adjusted
        curtailed[step] = max(0.0, aggregate_available - output[step])
        return adjusted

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
            target_buses = tuple(
                item.element
                for item in snapshot.constraint_violations
                if item.kind == "overvoltage"
            )
            for kind in ("wind", "pv"):
                available_output = (
                    wind[step] if kind == "wind" else pv[step]
                )
                reduction = (
                    min(available_output, export_excess)
                    if export_excess > 0
                    else available_output * 0.05
                )
                if adjust_renewable(
                    kind,
                    step,
                    increase=False,
                    amount_kw=reduction,
                    target_buses=target_buses,
                ) <= 1e-9:
                    continue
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
        if kinds.intersection(
            {"undervoltage", "thermal_overload", "grid_import_limit"}
        ):
            target_buses = tuple(
                item.element
                for item in snapshot.constraint_violations
                if item.kind == "undervoltage"
            )
            renewable_redispatched = False
            for kind in ("pv", "wind"):
                available = profiles.get(
                    "pv_kw" if kind == "pv" else "wind_kw",
                    (),
                )
                if step >= len(available):
                    continue
                current = pv[step] if kind == "pv" else wind[step]
                headroom = (
                    max(0.0, available[step] - current)
                )
                if headroom <= 1e-9:
                    continue
                adjusted = adjust_renewable(
                    kind,
                    step,
                    increase=True,
                    amount_kw=headroom,
                    target_buses=target_buses,
                )
                if adjusted > 1e-9:
                    changed = True
                    renewable_redispatched = True
                    break
            if renewable_redispatched:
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
                served_after_intervention = fraction - reduction_fraction
                maximum_duration = load.max_interruption_duration_hours
                if (
                    maximum_duration is not None
                    and served_after_intervention
                    < load.max_served_fraction - 1e-9
                ):
                    elapsed_hours = 0.0
                    for prior_step in range(step - 1, -1, -1):
                        if (
                            served[prior_step][load_index]
                            >= load.max_served_fraction - 1e-9
                        ):
                            break
                        elapsed_hours += config.timestep_minutes / 60.0
                    proposed_duration = elapsed_hours + config.timestep_minutes / 60.0
                    if proposed_duration > maximum_duration + 1e-9:
                        continue
                reduction_kw = demand_after_dr * reduction_fraction
                if reduction_kw <= 1e-9:
                    continue
                served[step][load_index] = served_after_intervention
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
            pv_generation_by_device=(
                tuple(tuple(row) for row in pv_by_device)
                if config.pv_devices else simulation.pv_generation_by_device
            ),
            wind_generation_by_device=(
                tuple(tuple(row) for row in wind_by_device)
                if config.wind_devices else simulation.wind_generation_by_device
            ),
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
    pv_curtailed = list(
        simulation.pv_curtailed_kw or (0.0,) * config.time_steps
    )
    wind_curtailed = list(
        simulation.wind_curtailed_kw or (0.0,) * config.time_steps
    )
    pv_by_device = [
        list(profile)
        for profile in (
            simulation.pv_generation_by_device
            or _split_profile(tuple(pv), config.pv_devices)
        )
    ]
    wind_by_device = [
        list(profile)
        for profile in (
            simulation.wind_generation_by_device
            or _split_profile(tuple(wind), config.wind_devices)
        )
    ]
    battery = list(simulation.battery_power_kw)
    battery_by_device = [
        list(profile)
        for profile in (
            simulation.battery_power_by_device
            or _split_profile(tuple(battery), config.battery_devices)
        )
    ]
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
        dispatch_by_id = {
            result.device_id: result for result in snapshot.reactive_dispatch
        }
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
        for device_ids, values in (
            (config.pv_device_ids, pv_by_device),
            (config.wind_device_ids, wind_by_device),
        ):
            for index, device_id in enumerate(device_ids):
                result = dispatch_by_id.get(device_id)
                if result is not None:
                    values[index][step] = result.active_power_kw
        battery_dispatch_by_id = {
            item.device_id: item
            for item in snapshot.reactive_dispatch
            if item.device_kind == "battery"
        }
        for index, device_id in enumerate(config.battery_device_ids):
            result = battery_dispatch_by_id.get(device_id)
            if result is not None and index < len(battery_by_device):
                battery_by_device[index][step] = result.active_power_kw
        if battery_by_device:
            battery[step] = sum(profile[step] for profile in battery_by_device)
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

    battery_soc_by_device: list[list[float]] = []
    battery_soc: list[float] = []
    battery_self_discharge: list[float] = [0.0] * config.time_steps
    battery_degradation_cost: list[float] = [0.0] * config.time_steps
    battery_soc_violations: list[OperatingConstraintViolation] = []
    battery_interventions = list(simulation.battery_interventions)
    if config.battery_devices and len(battery_by_device) == len(config.battery_devices):
        timestep_hours = config.timestep_minutes / 60
        battery_specs = tuple(
            device.component_spec() for device in config.battery_devices
        )
        battery_soc_by_device = [[] for _ in battery_specs]
        battery_soc_before_by_device = [[] for _ in battery_specs]
        for index, (_, spec) in enumerate(
            zip(config.battery_devices, battery_specs)
        ):
            soc = spec.resolved_initial_soc()
            for step, power_kw in enumerate(battery_by_device[index]):
                battery_soc_before_by_device[index].append(soc)
                energy_before_kwh = soc * spec.capacity_kwh
                energy_after_self_discharge_kwh = spec.energy_after_self_discharge_kwh(
                    energy_before_kwh, timestep_hours
                )
                battery_self_discharge[step] += (
                    energy_before_kwh - energy_after_self_discharge_kwh
                )
                if power_kw >= 0:
                    energy_after_kwh = (
                        energy_after_self_discharge_kwh
                        - power_kw * timestep_hours / spec.discharge_efficiency
                    )
                else:
                    energy_after_kwh = (
                        energy_after_self_discharge_kwh
                        + spec.charge_efficiency * abs(power_kw) * timestep_hours
                    )
                soc = energy_after_kwh / spec.capacity_kwh
                if (
                    soc < spec.min_soc - 1e-9
                    or soc > spec.max_soc + 1e-9
                ):
                    limit = spec.min_soc if soc < spec.min_soc else spec.max_soc
                    battery_soc_violations.append(
                        OperatingConstraintViolation(
                            step,
                            "battery_soc",
                            soc,
                            limit,
                            abs(soc - limit),
                        )
                    )
                elif soc < spec.min_soc:
                    soc = spec.min_soc
                elif soc > spec.max_soc:
                    soc = spec.max_soc
                battery_soc_by_device[index].append(soc)
                battery_degradation_cost[step] += (
                    abs(power_kw)
                    * timestep_hours
                    * spec.degradation_cost_per_kwh
                )
        total_capacity = sum(spec.capacity_kwh for spec in battery_specs)
        battery_soc = [
            sum(
                spec.capacity_kwh * battery_soc_by_device[index][step]
                for index, spec in enumerate(battery_specs)
            )
            / total_capacity
            for step in range(config.time_steps)
        ]
        for step, applied_power_kw in enumerate(battery):
            requested_power_kw = (
                simulation.battery_power_kw[step]
                if step < len(simulation.battery_power_kw)
                else applied_power_kw
            )
            if abs(applied_power_kw - requested_power_kw) <= 1e-6:
                continue
            soc_before = sum(
                spec.capacity_kwh * battery_soc_before_by_device[index][step]
                for index, spec in enumerate(battery_specs)
            ) / total_capacity
            battery_interventions.append(
                BatteryIntervention(
                    step,
                    requested_power_kw,
                    applied_power_kw,
                    soc_before,
                    battery_soc[step],
                    "AC network dispatch adjusted battery active power",
                )
            )

    for step in range(min(config.time_steps, len(pv))):
        pv_available = profiles.get("pv_kw", ())
        if step < len(pv_available):
            pv_curtailed[step] = max(0.0, pv_available[step] - pv[step])
        wind_available = profiles.get("wind_kw", ())
        if step < len(wind_available):
            wind_curtailed[step] = max(0.0, wind_available[step] - wind[step])

    operating_violations = [
        *simulation.operating_constraint_violations,
        *battery_soc_violations,
    ]
    if (
        config.loads
        and len(simulation.load_served_fraction) == config.time_steps
        and all(len(row) == len(config.loads) for row in simulation.load_served_fraction)
    ):
        operating_violations = [
            item
            for item in operating_violations
            if item.kind != "maximum_interruption_duration"
        ]
        timestep_hours = config.timestep_minutes / 60.0
        for load_index, load in enumerate(config.loads):
            maximum = load.max_interruption_duration_hours
            if maximum is None:
                continue
            interrupted_hours = 0.0
            for step, row in enumerate(simulation.load_served_fraction):
                if row[load_index] >= load.max_served_fraction - 1e-9:
                    interrupted_hours = 0.0
                    continue
                interrupted_hours += timestep_hours
                if interrupted_hours > maximum + 1e-9:
                    operating_violations.append(
                        OperatingConstraintViolation(
                            step,
                            "maximum_interruption_duration",
                            interrupted_hours,
                            maximum,
                            interrupted_hours - maximum,
                        )
                    )

    return replace(
        simulation,
        grid_import_kw=tuple(imports),
        grid_export_kw=tuple(exports),
        unserved_load_kw=tuple(unserved),
        served_load_kw=tuple(served_load),
        pv_generation_kw=tuple(pv),
        wind_generation_kw=tuple(wind),
        pv_curtailed_kw=tuple(pv_curtailed),
        wind_curtailed_kw=tuple(wind_curtailed),
        pv_generation_by_device=(
            tuple(tuple(row) for row in pv_by_device)
            if config.pv_devices else simulation.pv_generation_by_device
        ),
        wind_generation_by_device=(
            tuple(tuple(row) for row in wind_by_device)
            if config.wind_devices else simulation.wind_generation_by_device
        ),
        battery_power_kw=tuple(battery),
        battery_power_by_device=(
            tuple(tuple(row) for row in battery_by_device)
            if battery_by_device
            else simulation.battery_power_by_device
        ),
        battery_soc=(tuple(battery_soc) if battery_soc else simulation.battery_soc),
        battery_soc_by_device=(
            tuple(tuple(row) for row in battery_soc_by_device)
            if battery_soc_by_device
            else simulation.battery_soc_by_device
        ),
        battery_self_discharge_kwh=(
            tuple(battery_self_discharge)
            if battery_soc_by_device
            else simulation.battery_self_discharge_kwh
        ),
        battery_degradation_cost=(
            tuple(battery_degradation_cost)
            if battery_soc_by_device
            else simulation.battery_degradation_cost
        ),
        battery_interventions=tuple(battery_interventions),
        pv_reactive_kvar=tuple(pv_q),
        wind_reactive_kvar=tuple(wind_q),
        battery_reactive_kvar=tuple(battery_q),
        statcom_reactive_kvar=tuple(tuple(row) for row in statcom_q),
        load_shedding_kw=tuple(tuple(row) for row in shedding),
        power_balance_error_kw=tuple(balance),
        operating_constraint_violations=tuple(operating_violations),
    )


def _enforced_network_violations(snapshot: Any) -> tuple[Any, ...]:
    thermal_evaluated = any(
        line.rated_current_a is not None for line in snapshot.lines
    )
    return tuple(
        item
        for item in snapshot.constraint_violations
        if thermal_evaluated or item.kind != "thermal_overload"
    )


def _network_snapshot_feasible(snapshot: Any) -> bool:
    return snapshot.topology_valid and not _enforced_network_violations(snapshot)


def _network_violation_score(snapshots: tuple[Any, ...]) -> float:
    score = 0.0
    for snapshot in snapshots:
        if not snapshot.topology_valid:
            score += 1.0
        for item in _enforced_network_violations(snapshot):
            score += max(0.0, item.excess) / max(abs(item.limit), 1.0)
    return score


def _violation_details(snapshot: Any) -> list[dict[str, Any]]:
    return [
        {
            "kind": item.kind,
            "element": item.element,
            "measured": item.measured,
            "limit": item.limit,
            "excess": item.excess,
        }
        for item in _enforced_network_violations(snapshot)
    ]


def _recovery_intervention_details(
    config: SimulationConfig,
    profiles: dict[str, tuple[float, ...]],
    before: SimulationResult,
    after: SimulationResult,
) -> dict[int, list[dict[str, Any]]]:
    details: dict[int, list[dict[str, Any]]] = {}
    for step in range(config.time_steps):
        step_details: list[dict[str, Any]] = []
        if config.loads and before.load_served_fraction and after.load_served_fraction:
            for index, load in enumerate(config.loads):
                old_fraction = before.load_served_fraction[step][index]
                new_fraction = after.load_served_fraction[step][index]
                if new_fraction >= old_fraction - 1e-12:
                    continue
                demand_after_dr = max(
                    0.0,
                    profiles["load_profiles_kw"][index][step]
                    - _demand_response_reduction_kw(before, load.id, step),
                )
                step_details.append({
                    "kind": "load_shedding",
                    "load_id": load.id,
                    "served_fraction_before": old_fraction,
                    "served_fraction_after": new_fraction,
                    "reduction_kw": demand_after_dr * (old_fraction - new_fraction),
                    "outcome": "applied",
                })
        else:
            reduction = after.unserved_load_kw[step] - before.unserved_load_kw[step]
            if reduction > 1e-9:
                step_details.append({
                    "kind": "load_shedding",
                    "reduction_kw": reduction,
                    "outcome": "applied",
                })
        for label, old_profile, new_profile in (
            ("pv", before.pv_generation_kw, after.pv_generation_kw),
            ("wind", before.wind_generation_kw, after.wind_generation_kw),
        ):
            old_value = old_profile[step] if step < len(old_profile) else 0.0
            new_value = new_profile[step] if step < len(new_profile) else 0.0
            change = new_value - old_value
            if change > 1e-9:
                step_details.append({
                    "kind": "renewable_redispatch",
                    "resource": label,
                    "increase_kw": change,
                    "outcome": "applied",
                })
            elif change < -1e-9:
                step_details.append({
                    "kind": "renewable_curtailment",
                    "resource": label,
                    "reduction_kw": -change,
                    "outcome": "applied",
                })
        if step_details:
            details[step] = step_details
    return details


def _has_recovery_action(
    config: SimulationConfig,
    profiles: dict[str, tuple[float, ...]],
    simulation: SimulationResult,
    snapshot: Any,
) -> tuple[bool, bool]:
    """Return whether any action exists and whether it requires load shedding."""
    kinds = {item.kind for item in _enforced_network_violations(snapshot)}
    if kinds & {"overvoltage", "grid_export_limit"} and (
        simulation.pv_generation_kw[snapshot.step] > 1e-9
        or simulation.wind_generation_kw[snapshot.step] > 1e-9
    ):
        return True, False
    shedding_kinds = {
        "undervoltage",
        "thermal_overload",
        "grid_import_limit",
        "grid_forming_reactive_limit",
        "grid_forming_apparent_power",
        "grid_forming_source_limit",
    }
    if not kinds.intersection(shedding_kinds):
        return False, False
    step = snapshot.step
    for kind, current in (
        ("pv", simulation.pv_generation_kw[step]),
        ("wind", simulation.wind_generation_kw[step]),
    ):
        available = profiles.get(f"{kind}_kw", ())
        if step < len(available) and available[step] > current + 1e-9:
            return True, False
    if not config.loads:
        return (
            profiles["load_kw"][step] - simulation.unserved_load_kw[step] > 1e-9,
            True,
        )
    served = (
        simulation.load_served_fraction[step]
        if step < len(simulation.load_served_fraction)
        else (1.0,) * len(config.loads)
    )
    available = False
    for index, load in enumerate(config.loads):
        if (
            not load.interruptible
            or served[index] <= load.min_served_fraction + 1e-9
        ):
            continue
        reduction_fraction = min(
            0.05, served[index] - load.min_served_fraction
        )
        if (
            load.max_interruption_duration_hours is not None
            and served[index] - reduction_fraction
            < load.max_served_fraction - 1e-9
        ):
            elapsed_hours = 0.0
            for prior_step in range(step - 1, -1, -1):
                if (
                    simulation.load_served_fraction[prior_step][index]
                    >= load.max_served_fraction - 1e-9
                ):
                    break
                elapsed_hours += config.timestep_minutes / 60.0
            proposed_duration = elapsed_hours + config.timestep_minutes / 60.0
            if (
                proposed_duration
                > load.max_interruption_duration_hours + 1e-9
            ):
                continue
        available = True
        break
    return available, True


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
        if not network_result.converged:
            failure = PowerFlowConvergenceError(
                0, "network simulator returned a non-converged result"
            )
            snapshots = ()

    initial_snapshots = snapshots
    recovery_attempted_by_step = [False] * config.time_steps
    recovery_iterations_by_step = [0] * config.time_steps
    recovery_interventions_by_step: list[list[dict[str, Any]]] = [
        [] for _ in range(config.time_steps)
    ]
    recovery_termination_reason: RecoveryTerminationReason | None = None

    # AC interventions change the authoritative load or generation dispatch,
    # then rerun the same network with those updated per-interval profiles.
    for iteration in range(20):
        if failure is not None:
            recovery_termination_reason = (
                RecoveryTerminationReason.POWER_FLOW_NON_CONVERGENCE
            )
            break
        if snapshots and all(_network_snapshot_feasible(item) for item in snapshots):
            recovery_termination_reason = RecoveryTerminationReason.CONSTRAINTS_SATISFIED
            break
        previous_simulation = simulation
        previous_snapshots = snapshots
        adjusted_simulation, changed = _apply_ac_interventions(
            config, profiles, simulation, snapshots
        )
        if not changed:
            actions = [
                _has_recovery_action(config, profiles, simulation, snapshot)
                for snapshot in snapshots
                if not _network_snapshot_feasible(snapshot)
            ]
            if any(needs_shedding for _, needs_shedding in actions) and not any(
                available and needs_shedding
                for available, needs_shedding in actions
            ):
                recovery_termination_reason = (
                    RecoveryTerminationReason.NO_SHEDDABLE_LOAD_REMAINING
                )
            else:
                recovery_termination_reason = (
                    RecoveryTerminationReason.INTERVENTION_FAILED
                )
            break
        intervention_details = _recovery_intervention_details(
            config, profiles, simulation, adjusted_simulation
        )
        for step, details in intervention_details.items():
            recovery_attempted_by_step[step] = True
            recovery_iterations_by_step[step] += 1
            recovery_interventions_by_step[step].extend(details)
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
            for details in intervention_details.values():
                for detail in details:
                    detail["outcome"] = "applied_power_flow_non_converged"
            recovery_termination_reason = (
                RecoveryTerminationReason.POWER_FLOW_NON_CONVERGENCE
            )
            break
        snapshots = adjusted_network_result.snapshots
        if not adjusted_network_result.converged:
            failure = PowerFlowConvergenceError(
                0, "network simulator returned a non-converged recovery result"
            )
            snapshots = ()
            for details in intervention_details.values():
                for detail in details:
                    detail["outcome"] = "applied_power_flow_non_converged"
            recovery_termination_reason = (
                RecoveryTerminationReason.POWER_FLOW_NON_CONVERGENCE
            )
            break
        if snapshots and all(_network_snapshot_feasible(item) for item in snapshots):
            recovery_termination_reason = RecoveryTerminationReason.CONSTRAINTS_SATISFIED
            break
        if _network_violation_score(snapshots) >= (
            _network_violation_score(previous_snapshots) - 1e-9
        ):
            simulation = previous_simulation
            snapshots = previous_snapshots
            for details in intervention_details.values():
                for detail in details:
                    detail["outcome"] = "rolled_back_no_improvement"
            recovery_termination_reason = (
                RecoveryTerminationReason.NO_IMPROVING_INTERVENTION
            )
            break
        if iteration == 19:
            recovery_termination_reason = (
                RecoveryTerminationReason.ITERATION_LIMIT_REACHED
            )

    if recovery_termination_reason is None:
        recovery_termination_reason = (
            RecoveryTerminationReason.ITERATION_LIMIT_REACHED
        )

    initial_violations_by_step = {
        snapshot.step: _violation_details(snapshot)
        for snapshot in initial_snapshots
    }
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
        maximum_current_line = max(
            (line for line in snapshot.lines if line.current_a is not None),
            key=lambda line: line.current_a,
            default=None,
        )
        network_load_kw = sum(bus.active_load_kw for bus in snapshot.buses)
        network_load_kvar = sum(bus.reactive_load_kvar for bus in snapshot.buses)
        active_balance_residual_kw = (
            snapshot.grid_active_exchange_kw
            + simulation.pv_generation_kw[step]
            + simulation.wind_generation_kw[step]
            + simulation.battery_power_kw[step]
            + (
                simulation.conventional_generation_kw[step]
                if simulation.conventional_generation_kw
                else 0.0
            )
            - network_load_kw
            - snapshot.total_active_losses_kw
        )
        reactive_balance_residual_kvar = (
            snapshot.grid_reactive_exchange_kvar
            + sum(item.applied_reactive_kvar for item in snapshot.reactive_dispatch)
            + (
                simulation.conventional_generator_reactive_kvar[step]
                if config.conventional_generator is not None
                and not config.conventional_generator.grid_forming
                and simulation.conventional_generator_reactive_kvar
                else 0.0
            )
            - network_load_kvar
            - snapshot.total_reactive_losses_kvar
        )
        violations = _violation_details(snapshot)
        thermal_assessment_available = any(
            line.rated_current_a is not None for line in snapshot.lines
        )
        solve_status = (
            NetworkSolveStatus.CONVERGED_FEASIBLE
            if _network_snapshot_feasible(snapshot)
            else NetworkSolveStatus.CONVERGED_INFEASIBLE
        )
        constraint_feasible = (
            solve_status is NetworkSolveStatus.CONVERGED_FEASIBLE
        )
        requested_after_dr = (
            sum(
                max(
                    0.0,
                    profiles["load_profiles_kw"][index][step]
                    - _demand_response_reduction_kw(simulation, load.id, step),
                )
                for index, load in enumerate(config.loads)
            )
            if config.loads
            else profiles["load_kw"][step]
        )
        final_served_fraction = (
            1.0
            if requested_after_dr <= 1e-12
            else max(
                0.0,
                min(1.0, simulation.served_load_kw[step] / requested_after_dr),
            )
        )
        initial_violations = initial_violations_by_step.get(step, [])
        final_dispatch_state = {
            "pv_active_kw": simulation.pv_generation_kw[step],
            "pv_reactive_kvar": (
                simulation.pv_reactive_kvar[step]
                if simulation.pv_reactive_kvar else 0.0
            ),
            "wind_active_kw": simulation.wind_generation_kw[step],
            "wind_reactive_kvar": (
                simulation.wind_reactive_kvar[step]
                if simulation.wind_reactive_kvar else 0.0
            ),
            "battery_active_kw": simulation.battery_power_kw[step],
            "battery_reactive_kvar": (
                simulation.battery_reactive_kvar[step]
                if simulation.battery_reactive_kvar else 0.0
            ),
            "statcom_reactive_kvar": (
                {
                    item.id: simulation.statcom_reactive_kvar[index][step]
                    for index, item in enumerate(config.statcoms)
                }
                if simulation.statcom_reactive_kvar else {}
            ),
            "requested_grid_import_kw": snapshot.requested_grid_import_kw,
            "actual_grid_import_kw": simulation.grid_import_kw[step],
            "actual_grid_export_kw": simulation.grid_export_kw[step],
            "load_served_fraction": (
                {
                    load.id: simulation.load_served_fraction[step][index]
                    for index, load in enumerate(config.loads)
                }
                if simulation.load_served_fraction else {}
            ),
            "load_shedding_kw": (
                {
                    load.id: simulation.load_shedding_kw[step][index]
                    for index, load in enumerate(config.loads)
                }
                if simulation.load_shedding_kw else {}
            ),
            "unserved_load_kw": simulation.unserved_load_kw[step],
        }
        flow_rows.append(
            {
                "step": step,
                "time_hours": time_hours,
                "operating_mode": simulation.operating_mode[step].value,
                "grid_available": simulation.grid_available[step],
                "converged": True,
                "network_solve_status": solve_status.value,
                "constraint_feasible": constraint_feasible,
                "recovery_attempted": recovery_attempted_by_step[step],
                "recovery_iterations": recovery_iterations_by_step[step],
                "recovery_termination_reason": (
                    RecoveryTerminationReason.CONSTRAINTS_SATISFIED.value
                    if constraint_feasible
                    else recovery_termination_reason.value
                ),
                "recovery_interventions": json.dumps(
                    recovery_interventions_by_step[step], sort_keys=True
                ),
                "thermal_feasibility_evaluated": thermal_assessment_available,
                "initial_constraint_violations": json.dumps(
                    initial_violations, sort_keys=True
                ),
                "final_constraint_violations": json.dumps(
                    violations, sort_keys=True
                ),
                "initial_violation_magnitudes": json.dumps(
                    [
                        {
                            "kind": item["kind"],
                            "element": item["element"],
                            "excess": item["excess"],
                        }
                        for item in initial_violations
                    ],
                    sort_keys=True,
                ),
                "final_violation_magnitudes": json.dumps(
                    [
                        {
                            "kind": item["kind"],
                            "element": item["element"],
                            "excess": item["excess"],
                        }
                        for item in violations
                    ],
                    sort_keys=True,
                ),
                "final_served_load_fraction": final_served_fraction,
                "final_dispatch_state": json.dumps(
                    final_dispatch_state, sort_keys=True
                ),
                "active_losses_kw": snapshot.total_active_losses_kw,
                "reactive_losses_kvar": snapshot.total_reactive_losses_kvar,
                "active_power_balance_residual_kw": active_balance_residual_kw,
                "reactive_power_balance_residual_kvar": reactive_balance_residual_kvar,
                "grid_active_exchange_kw": snapshot.grid_active_exchange_kw,
                "grid_reactive_exchange_kvar": snapshot.grid_reactive_exchange_kvar,
                "requested_grid_import_kw": snapshot.requested_grid_import_kw,
                "requested_grid_export_kw": snapshot.requested_grid_export_kw,
                "maximum_line_loading_percent": max(
                    (line.loading_percent for line in snapshot.lines if line.loading_percent is not None),
                    default=None,
                ),
                "maximum_branch_current_a": (
                    maximum_current_line.current_a if maximum_current_line else None
                ),
                "maximum_current_branch_id": (
                    maximum_current_line.branch_id if maximum_current_line else None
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
                "branch_id": line.branch_id,
                "from_bus": line.from_bus,
                "to_bus": line.to_bus,
                "in_service": line.in_service,
                "active_loss_kw": line.active_loss_kw,
                "reactive_loss_kvar": line.reactive_loss_kvar,
                "active_power_from_kw": line.active_power_from_kw,
                "reactive_power_from_kvar": line.reactive_power_from_kvar,
                "current_from_ka": line.current_from_ka,
                "active_power_to_kw": line.active_power_to_kw,
                "reactive_power_to_kvar": line.reactive_power_to_kvar,
                "current_to_ka": line.current_to_ka,
                "current_a": line.current_a,
                "rated_current_a": line.rated_current_a,
                "rating_unavailable_reason": line.rating_unavailable_reason,
                "loading_unavailable_reason": line.loading_unavailable_reason,
                "loading_percent": line.loading_percent,
                "relative_current_utilization_percent": (
                    line.relative_current_utilization_percent
                ),
            }
            for line in snapshot.lines
        )
        log_lines.append(
            f"step={step} power_flow=converged constraints_feasible={constraint_feasible}"
        )
    if failure is not None:
        step = failure.step
        failed_snapshot = next(
            (
                item for item in getattr(failure, "snapshots", ())
                if item.step == step
            ),
            None,
        )
        initial_violations = initial_violations_by_step.get(step, [])
        final_violations = (
            _violation_details(failed_snapshot) if failed_snapshot is not None else []
        )
        requested_after_dr = (
            sum(
                max(
                    0.0,
                    profiles["load_profiles_kw"][index][step]
                    - _demand_response_reduction_kw(simulation, load.id, step),
                )
                for index, load in enumerate(config.loads)
            )
            if config.loads
            else profiles["load_kw"][step]
        )
        final_served_fraction = (
            1.0
            if requested_after_dr <= 1e-12
            else max(
                0.0,
                min(1.0, simulation.served_load_kw[step] / requested_after_dr),
            )
        )
        flow_rows.append(
            {
                "step": step,
                "time_hours": step * timestep_hours,
                "operating_mode": simulation.operating_mode[step].value,
                "grid_available": simulation.grid_available[step],
                "converged": False,
                "network_solve_status": NetworkSolveStatus.NON_CONVERGED.value,
                "constraint_feasible": "unknown",
                "recovery_attempted": recovery_attempted_by_step[step],
                "recovery_iterations": recovery_iterations_by_step[step],
                "recovery_termination_reason": recovery_termination_reason.value,
                "recovery_interventions": json.dumps(
                    recovery_interventions_by_step[step], sort_keys=True
                ),
                "thermal_feasibility_evaluated": (
                    any(
                        line.rated_current_a is not None
                        for line in failed_snapshot.lines
                    )
                    if failed_snapshot is not None else False
                ),
                "initial_constraint_violations": json.dumps(
                    initial_violations, sort_keys=True
                ),
                "final_constraint_violations": json.dumps(
                    final_violations, sort_keys=True
                ),
                "initial_violation_magnitudes": json.dumps(
                    [
                        {
                            "kind": item["kind"],
                            "element": item["element"],
                            "excess": item["excess"],
                        }
                        for item in initial_violations
                    ],
                    sort_keys=True,
                ),
                "final_violation_magnitudes": json.dumps(
                    [
                        {
                            "kind": item["kind"],
                            "element": item["element"],
                            "excess": item["excess"],
                        }
                        for item in final_violations
                    ],
                    sort_keys=True,
                ),
                "final_served_load_fraction": final_served_fraction,
                "final_dispatch_state": json.dumps(
                    {
                        "pv_active_kw": simulation.pv_generation_kw[step],
                        "wind_active_kw": simulation.wind_generation_kw[step],
                        "battery_active_kw": simulation.battery_power_kw[step],
                        "requested_grid_import_kw": simulation.grid_import_kw[step],
                        "actual_grid_import_kw": None,
                        "actual_grid_export_kw": None,
                        "load_served_fraction": (
                            {
                                load.id: simulation.load_served_fraction[step][index]
                                for index, load in enumerate(config.loads)
                            }
                            if simulation.load_served_fraction else {}
                        ),
                        "load_shedding_kw": (
                            {
                                load.id: simulation.load_shedding_kw[step][index]
                                for index, load in enumerate(config.loads)
                            }
                            if simulation.load_shedding_kw else {}
                        ),
                        "unserved_load_kw": simulation.unserved_load_kw[step],
                    },
                    sort_keys=True,
                ),
                "active_losses_kw": None,
                "reactive_losses_kvar": None,
                "active_power_balance_residual_kw": None,
                "reactive_power_balance_residual_kvar": None,
                "maximum_line_loading_percent": None,
                "maximum_branch_current_a": None,
                "maximum_current_branch_id": None,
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
    generate_plots: bool = True,
) -> Path:
    """Execute a validated simulation and return its unique result directory."""

    started = perf_counter()
    output_root = Path(config.output_directory)
    run_directory = _new_run_directory(output_root)
    config_data = config.model_dump(mode="json")
    (run_directory / "configuration.json").write_text(
        json.dumps(config_data, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    log_start = (
        f"run_id={run_directory.name}\n"
        f"started_utc={datetime.now(timezone.utc).isoformat()}\n"
    )
    (run_directory / "execution.log").write_text(log_start, encoding="utf-8")
    (run_directory / "simulation.log").write_text(log_start, encoding="utf-8")
    profiles = synthetic_profiles(config)
    timestep_hours = config.timestep_minutes / 60
    battery_devices = config.battery_devices
    battery_specs = tuple(device.component_spec() for device in battery_devices)
    battery_spec = aggregate_battery_spec(battery_specs)
    schedule = None

    pv_devices = config.pv_devices
    wind_devices = config.wind_devices
    pv_spec = _aggregate_pv_spec(pv_devices)
    wind_spec = _aggregate_wind_spec(wind_devices)
    statcom_specs = tuple(item.component_spec() for item in config.statcoms)
    pv_req_q = (
        (sum(device.q_setpoint_kvar for device in pv_devices),) * config.time_steps
        if any(device.reactive_control_mode == "fixed_q" for device in pv_devices)
        else ()
    )
    wind_req_q = (
        (sum(device.q_setpoint_kvar for device in wind_devices),) * config.time_steps
        if any(device.reactive_control_mode == "fixed_q" for device in wind_devices)
        else ()
    )
    batt_req_q = (
        (sum(device.q_setpoint_kvar for device in battery_devices),) * config.time_steps
        if any(device.reactive_control_mode == "fixed_q" for device in battery_devices)
        else ()
    )
    grid_forming_devices = tuple(
        [
            (f"pv:{device_id}", device)
            for device_id, device in zip(config.pv_device_ids, pv_devices)
            if device.grid_forming
        ]
        + [
            (f"wind:{device_id}", device)
            for device_id, device in zip(config.wind_device_ids, wind_devices)
            if device.grid_forming
        ]
        + [
            (f"battery:{device_id}", device)
            for device_id, device in zip(config.battery_device_ids, battery_devices)
            if device.grid_forming
        ]
        + (
            [
                (
                    f"generator:{config.conventional_generator.id}",
                    config.conventional_generator,
                )
            ]
            if config.conventional_generator is not None
            and config.conventional_generator.grid_forming
            else []
        )
    )
    inputs = MicrogridInput(
        load_kw=profiles["load_kw"],
        renewable_generation_kw=tuple(
            pv + wind for pv, wind in zip(profiles["pv_kw"], profiles["wind_kw"])
        ),
        timestep_hours=timestep_hours,
        pv_generation_kw=profiles["pv_kw"],
        wind_generation_kw=profiles["wind_kw"],
        pv_profiles_kw=profiles.get("pv_profiles_kw", ()),
        wind_profiles_kw=profiles.get("wind_profiles_kw", ()),
        pv_device_ids=config.pv_device_ids,
        wind_device_ids=config.wind_device_ids,
        battery=battery_spec,
        batteries=battery_specs,
        battery_ids=config.battery_device_ids,
        conventional_generator=config.conventional_generator,
        conventional_generator_available_kw=profiles[
            "conventional_generator_available_kw"
        ]
        if config.conventional_generator is not None
        else (),
        initial_soc=(
            battery_spec.resolved_initial_soc() if battery_spec is not None else 0.5
        ),
        grid_import_limit_kw=config.effective_grid_import_limit_kw,
        grid_export_limit_kw=config.effective_grid_export_limit_kw,
        scheduled_dispatch=schedule,
        load_specs=config.loads,
        load_profiles_kw=profiles.get("load_profiles_kw", ()) if config.loads else (),
        battery_dispatch_policy=(
            battery_devices[0].dispatch_policy if battery_devices else "clip"
        ),
        pv_spec=pv_spec,
        wind_spec=wind_spec,
        statcoms=statcom_specs,
        pv_requested_reactive_kvar=pv_req_q,
        wind_requested_reactive_kvar=wind_req_q,
        battery_requested_reactive_kvar=batt_req_q,
        grid_available_at_start=config.effective_grid_available_at_start,
        grid_mode_events=_grid_mode_events(config),
        fault_events=_fault_events(config),
        grid_forming_sources=tuple(name for name, _ in grid_forming_devices),
        grid_forming_source_buses=tuple(
            (name, device.bus) for name, device in grid_forming_devices
        ),
        # Pass the configured carbon price into the EMS as an added marginal
        # import cost. The report still keeps tariff and carbon cost separate.
        grid_import_price_per_kwh=(
            config.effective_grid_import_price_per_kwh
            + config.effective_grid_import_emissions_kg_per_kwh
            * config.effective_grid_carbon_price_per_kg
        ),
        grid_export_price_per_kwh=config.effective_grid_export_price_per_kwh,
        carbon_price_per_kg=config.effective_grid_carbon_price_per_kg,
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
                convergence_patience=config.optimization_convergence_patience,
                convergence_tolerance=config.optimization_convergence_tolerance,
                convergence_min_generations=(
                    config.optimization_convergence_min_generations
                ),
                objective_direction=config.optimization_objective_direction,
                diversity_tolerance=config.optimization_diversity_tolerance,
            )
        )
        simulation = TimeSeriesMicrogridSimulator(ems_controller=controller).simulate(inputs)
    except OperatingModeError as error:
        with (run_directory / "execution.log").open("a", encoding="utf-8") as stream:
            stream.write(f"operating_mode=failed step={error.step} reason={error}\n")
        shutil.copyfile(run_directory / "execution.log", run_directory / "simulation.log")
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
        shutil.copyfile(run_directory / "execution.log", run_directory / "simulation.log")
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
    def _per_device_fields(step: int) -> dict[str, Any]:
        fields: dict[str, Any] = {}
        if len(config.pv_devices) > 1 and len(
            simulation.pv_generation_by_device
        ) == len(config.pv_devices):
            for device_id, series in zip(
                config.pv_device_ids, simulation.pv_generation_by_device
            ):
                fields[f"pv_{device_id}_generation_kw"] = series[step]
        if len(config.wind_devices) > 1 and len(
            simulation.wind_generation_by_device
        ) == len(config.wind_devices):
            for device_id, series in zip(
                config.wind_device_ids, simulation.wind_generation_by_device
            ):
                fields[f"wind_{device_id}_generation_kw"] = series[step]
        if len(config.battery_devices) > 1 and len(
            simulation.battery_power_by_device
        ) == len(config.battery_devices):
            for device_id, power, soc in zip(
                config.battery_device_ids,
                simulation.battery_power_by_device,
                simulation.battery_soc_by_device,
            ):
                fields[f"battery_{device_id}_power_kw"] = power[step]
                fields[f"battery_{device_id}_soc"] = soc[step]
        return fields

    per_device_fields = tuple(_per_device_fields(0))
    flow_by_step = {int(row["step"]): row for row in flow_rows}
    time_rows = [
        {
            **{
                "requested_grid_import_kw": flow_by_step.get(step, {}).get(
                    "requested_grid_import_kw"
                ),
                "requested_grid_export_kw": flow_by_step.get(step, {}).get(
                    "requested_grid_export_kw"
                ),
                "active_network_losses_kw": flow_by_step.get(step, {}).get(
                    "active_losses_kw"
                ),
                "reactive_network_losses_kvar": flow_by_step.get(step, {}).get(
                    "reactive_losses_kvar"
                ),
                "ac_active_power_balance_residual_kw": flow_by_step.get(step, {}).get(
                    "active_power_balance_residual_kw"
                ),
                "ac_reactive_power_balance_residual_kvar": flow_by_step.get(step, {}).get(
                    "reactive_power_balance_residual_kvar"
                ),
            },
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
            "conventional_generation_kw": (
                simulation.conventional_generation_kw[step]
                if simulation.conventional_generation_kw
                else 0.0
            ),
            "conventional_generator_reactive_kvar": (
                simulation.conventional_generator_reactive_kvar[step]
                if simulation.conventional_generator_reactive_kvar
                else 0.0
            ),
            "battery_power_kw": simulation.battery_power_kw[step],
            "battery_soc": simulation.battery_soc[step] if simulation.battery_soc else None,
            "grid_import_kw": simulation.grid_import_kw[step],
            "grid_export_kw": simulation.grid_export_kw[step],
            "grid_import_cost": (
                simulation.grid_import_kw[step]
                * timestep_hours
                * config.effective_grid_import_price_per_kwh
            ),
            "grid_export_revenue": (
                simulation.grid_export_kw[step]
                * timestep_hours
                * config.effective_grid_export_price_per_kwh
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
            **_per_device_fields(step),
        }
        for step in range(config.time_steps)
    ]
    _write_csv(
        run_directory / "timeseries.csv",
        time_rows,
        (
            "step", "time_hours", "operating_mode", "grid_available", "load_kw",
            "served_load_kw",
            "pv_generation_kw", "wind_generation_kw", "conventional_generation_kw",
            "conventional_generator_reactive_kvar",
            "battery_power_kw", "battery_soc", "grid_import_kw", "grid_export_kw",
            "requested_grid_import_kw", "requested_grid_export_kw",
            "grid_import_cost", "grid_export_revenue", "fault_events",
            "operating_constraint_violations",
            "reconnection_check",
            "pv_curtailed_kw", "wind_curtailed_kw", "renewable_curtailment_kw",
            "unserved_load_kw", "load_shedding_kw", "load_availability", "demand_response", "load_served_fraction",
            "power_balance_error_kw", "active_network_losses_kw",
            "reactive_network_losses_kvar",
            "ac_active_power_balance_residual_kw",
            "ac_reactive_power_balance_residual_kvar",
            "pv_reactive_kvar", "wind_reactive_kvar",
            "battery_reactive_kvar", "statcom_reactive_kvar",
            "ems_rules_applied",
            *per_device_fields,
        ),
    )
    flow_fields = (
        "step", "time_hours", "operating_mode", "grid_available", "converged",
        "network_solve_status", "constraint_feasible", "recovery_attempted",
        "recovery_iterations", "recovery_termination_reason",
        "recovery_interventions", "thermal_feasibility_evaluated",
        "initial_constraint_violations", "final_constraint_violations",
        "initial_violation_magnitudes", "final_violation_magnitudes",
        "final_served_load_fraction", "final_dispatch_state", "active_losses_kw",
        "reactive_losses_kvar", "active_power_balance_residual_kw",
        "reactive_power_balance_residual_kvar",
        "grid_active_exchange_kw", "grid_reactive_exchange_kvar",
        "requested_grid_import_kw", "requested_grid_export_kw",
        "maximum_line_loading_percent", "maximum_branch_current_a",
        "maximum_current_branch_id", "constraint_violations",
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
            "step", "time_hours", "line", "branch_id", "from_bus", "to_bus", "in_service",
            "active_loss_kw", "reactive_loss_kvar", "loading_percent",
            "active_power_from_kw", "reactive_power_from_kvar", "current_from_ka",
            "active_power_to_kw", "reactive_power_to_kvar", "current_to_ka",
            "current_a", "rated_current_a", "rating_unavailable_reason",
            "loading_unavailable_reason", "relative_current_utilization_percent",
        ),
    )
    from gridtwin.reporting.simulation_exports import write_standard_simulation_exports

    try:
        write_standard_simulation_exports(
            run_directory,
            config,
            profiles,
            simulation,
            time_rows,
            flow_rows,
            bus_rows,
            line_rows,
        )
    except (OSError, ValueError, TypeError, KeyError) as error:
        (run_directory / "failure.json").write_text(
            json.dumps(
                {
                    "kind": "result_export",
                    "run_id": run_directory.name,
                    "random_seed": config.random_seed,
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
            stream.write(f"result_export=failed error={error}\n")
        shutil.copyfile(run_directory / "execution.log", run_directory / "simulation.log")
        raise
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
    if flow_rows:
        status_counts: dict[str, int] = {}
        termination_counts: dict[str, int] = {}
        for row in flow_rows:
            status = row.get("network_solve_status")
            if status:
                status_counts[status] = status_counts.get(status, 0) + 1
            reason = row.get("recovery_termination_reason")
            if reason:
                termination_counts[reason] = termination_counts.get(reason, 0) + 1
        summary["power_flow"]["network_solve_status_counts"] = status_counts
        summary["power_flow"]["recovery_termination_reason_counts"] = (
            termination_counts
        )
        summary["power_flow"]["recovery_attempted_intervals"] = sum(
            bool(row.get("recovery_attempted")) for row in flow_rows
        )
        summary["power_flow"]["recovery_iterations_total"] = sum(
            int(row.get("recovery_iterations") or 0) for row in flow_rows
        )
        summary["power_flow"]["infeasible_steps"] = [
            int(row["step"])
            for row in flow_rows
            if row.get("network_solve_status")
            == NetworkSolveStatus.CONVERGED_INFEASIBLE.value
        ]
        summary["power_flow"]["non_converged_steps"] = [
            int(row["step"])
            for row in flow_rows
            if row.get("network_solve_status")
            == NetworkSolveStatus.NON_CONVERGED.value
        ]
    thermal_assessment_available = any(
        row.get("rated_current_a") is not None for row in line_rows
    )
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
        "git_commit_sha": git_commit_sha(),
        "thermal_limit_assessment_available": thermal_assessment_available,
        "result_exports": [
            "configuration.json",
            "metadata.json",
            "summary.json",
            "timeseries.csv",
            "source_dispatch.csv",
            "load_results.csv",
            "network_results.csv",
            "power_flow.csv",
            "bus_voltages.csv",
            "line_loadings.csv",
            "violations.csv",
            "simulation.log",
        ],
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
                "line_ratings_ka": [list(item) for item in config.line_ratings_ka],
                "thermal_assessment_available": thermal_assessment_available,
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
            "convergence_patience": config.optimization_convergence_patience if config.ems == "optimization" else None,
            "convergence_tolerance": config.optimization_convergence_tolerance if config.ems == "optimization" else None,
            "convergence_min_generations": config.optimization_convergence_min_generations if config.ems == "optimization" else None,
            "objective_direction": config.optimization_objective_direction if config.ems == "optimization" else None,
            "diversity_tolerance": config.optimization_diversity_tolerance if config.ems == "optimization" else None,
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
    if generate_plots:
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
            shutil.copyfile(run_directory / "execution.log", run_directory / "simulation.log")
            raise
    shutil.copyfile(run_directory / "execution.log", run_directory / "simulation.log")
    from gridtwin.evaluation.validation import (
        VALIDATION_SCHEMA_VERSION,
        write_validation_report,
    )

    try:
        _, validation_payload = write_validation_report(run_directory, config=config)
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        RuntimeError,
        AssertionError,
    ) as error:
        validation_payload = {
            "schema_version": VALIDATION_SCHEMA_VERSION,
            "run_directory": str(run_directory),
            "status": "fail",
            "failed_checks": ["validator_internal_error"],
            "summary": {
                "check_count": 0,
                "passed_check_count": 0,
                "failed_check_count": 1,
                "not_applicable_check_count": 0,
                "accounting_failed_check_count": 0,
                "constraint_failed_check_count": 0,
                "consistency_failed_check_count": 1,
                "internal_error": {
                    "type": type(error).__name__,
                    "message": str(error),
                },
            },
            "checks": [],
        }
        (run_directory / "validation.json").write_text(
            json.dumps(validation_payload, indent=2, sort_keys=True, allow_nan=False)
            + "\n",
            encoding="utf-8",
        )
    if "validation.json" not in metadata["result_exports"]:
        metadata["result_exports"].append("validation.json")
    metadata["validation"] = {
        "file": "validation.json",
        "status": validation_payload["status"],
        "failed_checks": validation_payload["failed_checks"],
        "summary": validation_payload["summary"],
    }
    (run_directory / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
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
