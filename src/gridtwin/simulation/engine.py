"""Time-series microgrid simulation using an injected energy-management policy."""

from dataclasses import replace
from typing import Protocol

from gridtwin.components.battery import (
    BatteryDispatchPolicy,
    BatteryIntervention,
    BatterySpec,
    step_battery,
)
from gridtwin.components.reactive import (
    InverterReactiveDevice,
    ReactiveDispatchResult,
    STATCOMReactiveDevice,
)
from gridtwin.core.operating import (
    FaultEvent,
    GridModeEvent,
    OperatingConstraintViolation,
    OperatingMode,
    OperatingModeError,
    OperatingStateMachine,
    ReconnectionCheck,
)
from gridtwin.core.types import MicrogridInput, SimulationResult
from gridtwin.ems.base import (
    Dispatch,
    EMSContext,
    EMSController,
    EMSNetworkMeasurements,
    EnergyManagementInput,
    EnergyManager,
)
from gridtwin.ems.coordinated_dispatch import (
    CoordinatedDispatchPipeline,
    CoordinatedDispatchRequest,
    LoadDispatchSetpoint,
)
from gridtwin.ems.reactive_power import RuleBasedReactivePowerManager
from gridtwin.ems.rule_based import RuleBasedEnergyManager
from gridtwin.simulation.power_balance import balance_error_kw


class MicrogridSimulator(Protocol):
    """Simulate a profile without exposing mutable implementation state."""

    def simulate(self, inputs: MicrogridInput) -> SimulationResult:
        """Return per-step power flows for the supplied profile."""


def _step_battery_fleet(
    specs: tuple[BatterySpec, ...],
    socs: list[float],
    previous_powers: list[float | None],
    requested_power_kw: float,
    *,
    timestep_hours: float,
    step: int,
    policy: BatteryDispatchPolicy,
    available: tuple[bool, ...],
) -> tuple[float, list[float], list[float], list[BatteryIntervention], float, float]:
    """Allocate one aggregate storage request across devices and advance each SOC."""

    bounds = [
        spec.feasible_power_bounds_kw(
            soc=soc,
            timestep_hours=timestep_hours,
            previous_power_kw=previous,
        )
        for spec, soc, previous in zip(specs, socs, previous_powers)
    ]
    if requested_power_kw >= 0:
        capacities = [
            max(0.0, upper) if is_available else 0.0
            for (_, upper), is_available in zip(bounds, available)
        ]
    else:
        capacities = [
            max(0.0, -lower) if is_available else 0.0
            for (lower, _), is_available in zip(bounds, available)
        ]
    total_capacity = sum(capacities)
    if total_capacity <= 0:
        allocations = [0.0] * len(specs)
    else:
        target = min(abs(requested_power_kw), total_capacity)
        scale = target / total_capacity
        sign = 1.0 if requested_power_kw >= 0 else -1.0
        allocations = [sign * capacity * scale for capacity in capacities]
    outcomes = tuple(
        step_battery(
            spec,
            soc=soc,
            requested_power_kw=allocation,
            timestep_hours=timestep_hours,
            step=step,
            previous_power_kw=previous,
            policy=policy,
        )
        for spec, soc, previous, allocation in zip(
            specs, socs, previous_powers, allocations
        )
    )
    return (
        sum(outcome.applied_power_kw for outcome in outcomes),
        [outcome.soc_after for outcome in outcomes],
        [outcome.applied_power_kw for outcome in outcomes],
        [
            outcome.intervention
            for outcome in outcomes
            if outcome.intervention is not None
        ],
        sum(outcome.self_discharge_loss_kwh for outcome in outcomes),
        sum(outcome.degradation_cost for outcome in outcomes),
    )


def _allocate_profile_step(
    total_used_kw: float,
    profiles: tuple[tuple[float, ...], ...],
    step: int,
    available: tuple[bool, ...] = (),
) -> tuple[float, ...]:
    """Split aggregate renewable use across devices in proportion to availability."""

    available_power = [
        profile[step] if not available or available[index] else 0.0
        for index, profile in enumerate(profiles)
    ]
    total_available = sum(available_power)
    if total_available <= 0:
        return tuple(0.0 for _ in profiles)
    return tuple(
        total_used_kw * value / total_available for value in available_power
    )


class TimeSeriesMicrogridSimulator:
    """Advance a power-balance model at each configured interval."""

    def __init__(
        self,
        energy_manager: EnergyManager | None = None,
        *,
        ems_controller: EMSController | None = None,
    ) -> None:
        self.energy_manager = energy_manager or RuleBasedEnergyManager()
        self.ems_controller = ems_controller

    def simulate(self, inputs: MicrogridInput) -> SimulationResult:
        steps = len(inputs.load_kw)
        pv_available = inputs.pv_generation_kw or inputs.renewable_generation_kw
        wind_available = inputs.wind_generation_kw or (0.0,) * steps
        battery_dispatch: Dispatch | None = None

        if (
            inputs.scheduled_dispatch is None
            and inputs.battery is not None
            and self.ems_controller is None
        ):
            ems_inputs = EnergyManagementInput(
                load_forecast_kw=inputs.load_kw,
                renewable_forecast_kw=inputs.renewable_generation_kw,
                import_price_per_kwh=(inputs.grid_import_price_per_kwh,) * steps,
                export_price_per_kwh=(inputs.grid_export_price_per_kwh,) * steps,
                timestep_hours=inputs.timestep_hours,
                initial_soc=inputs.initial_soc,
                battery=inputs.battery,
            )
            battery_dispatch = self.energy_manager.dispatch(ems_inputs).validate_for(ems_inputs)

        imports = []
        exports = []
        unserved = []
        served_load_values = []
        used_pv = []
        used_wind = []
        conventional_generation: list[float] = []
        conventional_generator_requested: list[float] = []
        conventional_generator_q: list[float] = []
        pv_curtailed = []
        wind_curtailed = []
        battery_power = []
        battery_soc_values: list[float] = []
        battery_interventions: list[BatteryIntervention] = []
        battery_sd_losses: list[float] = []
        battery_deg_costs: list[float] = []
        pv_reactive: list[float] = []
        wind_reactive: list[float] = []
        battery_reactive: list[float] = []
        statcom_reactive_by_device: list[list[float]] = [[] for _ in inputs.statcoms]
        reactive_interventions: list[ReactiveDispatchResult] = []
        balance_errors = []
        load_shedding_kw = []
        load_served_fraction = []
        demand_response_by_step = []
        coordinated_pipeline = (
            CoordinatedDispatchPipeline(inputs.load_specs)
            if inputs.load_specs
            else None
        )
        reactive_check_enabled = bool(
            inputs.network_measurements
            or inputs.statcoms
            or inputs.pv_requested_reactive_kvar
            or inputs.wind_requested_reactive_kvar
            or inputs.battery_requested_reactive_kvar
            or (inputs.pv_spec and inputs.pv_spec.inverter)
            or (inputs.wind_spec and inputs.wind_spec.inverter)
            or (inputs.battery and inputs.battery.inverter)
        )
        ems_decision_trace: list[tuple[int, tuple[str, ...]]] = []
        controller_history = []
        previous_controller_dispatch = None

        pv_device = InverterReactiveDevice(
            device_id="pv",
            device_kind="pv",
            bus=1,
            inverter=inputs.pv_spec.inverter if inputs.pv_spec else None,
            control_mode="fixed_q" if (inputs.pv_spec and inputs.pv_spec.inverter and inputs.pv_requested_reactive_kvar) else "unity",
        )
        wind_device = InverterReactiveDevice(
            device_id="wind",
            device_kind="wind",
            bus=1,
            inverter=inputs.wind_spec.inverter if inputs.wind_spec else None,
            control_mode="fixed_q" if (inputs.wind_spec and inputs.wind_spec.inverter and inputs.wind_requested_reactive_kvar) else "unity",
        )
        battery_device = (
            InverterReactiveDevice(
                device_id="battery",
                device_kind="battery",
                bus=1,
                inverter=inputs.battery.inverter if inputs.battery else None,
                control_mode="fixed_q" if (inputs.battery and inputs.battery.inverter and inputs.battery_requested_reactive_kvar) else "unity",
                allow_negative_active=True,
            )
            if inputs.battery is not None
            else None
        )
        statcom_devices = tuple(STATCOMReactiveDevice(spec) for spec in inputs.statcoms)
        reactive_manager = RuleBasedReactivePowerManager()

        soc = inputs.initial_soc
        previous_battery_kw: float | None = None
        battery_specs = inputs.batteries or (
            (inputs.battery,) if inputs.battery is not None else ()
        )
        fleet_dispatch = len(battery_specs) > 1
        if fleet_dispatch:
            battery_socs = [spec.resolved_initial_soc() for spec in battery_specs]
            total_capacity = sum(spec.capacity_kwh for spec in battery_specs)
            soc = sum(
                spec.capacity_kwh * value
                for spec, value in zip(battery_specs, battery_socs)
            ) / total_capacity
        else:
            battery_socs = [soc]
        previous_battery_powers: list[float | None] = [None] * len(battery_specs)
        battery_power_by_device: list[list[float]] = [[] for _ in battery_specs]
        battery_soc_by_device: list[list[float]] = [[] for _ in battery_specs]
        pv_profiles = inputs.pv_profiles_kw or (
            (inputs.pv_generation_kw,) if inputs.pv_generation_kw else ()
        )
        wind_profiles = inputs.wind_profiles_kw or (
            (inputs.wind_generation_kw,) if inputs.wind_generation_kw else ()
        )
        pv_generation_by_device: list[list[float]] = [[] for _ in pv_profiles]
        wind_generation_by_device: list[list[float]] = [[] for _ in wind_profiles]

        def advance_battery(
            requested_kw: float, available: tuple[bool, ...]
        ) -> float:
            nonlocal soc, previous_battery_kw
            if not battery_specs:
                return 0.0
            if fleet_dispatch:
                (
                    applied,
                    socs_after,
                    powers,
                    interventions,
                    self_discharge,
                    degradation,
                ) = _step_battery_fleet(
                    battery_specs,
                    battery_socs,
                    previous_battery_powers,
                    requested_kw,
                    timestep_hours=inputs.timestep_hours,
                    step=step,
                    policy=inputs.battery_dispatch_policy,
                    available=available,
                )
                battery_socs[:] = socs_after
                total_capacity = sum(spec.capacity_kwh for spec in battery_specs)
                soc = sum(
                    spec.capacity_kwh * value
                    for spec, value in zip(battery_specs, socs_after)
                ) / total_capacity
                previous_battery_powers[:] = powers
                battery_soc_values.append(soc)
                battery_sd_losses.append(self_discharge)
                battery_deg_costs.append(degradation)
                battery_interventions.extend(interventions)
                for index, power in enumerate(powers):
                    battery_power_by_device[index].append(power)
                for index, value in enumerate(socs_after):
                    battery_soc_by_device[index].append(value)
                previous_battery_kw = applied
                return applied
            outcome = step_battery(
                battery_specs[0],
                soc=soc,
                requested_power_kw=requested_kw,
                timestep_hours=inputs.timestep_hours,
                step=step,
                previous_power_kw=previous_battery_kw,
                policy=inputs.battery_dispatch_policy,
            )
            soc = outcome.soc_after
            battery_socs[0] = soc
            previous_battery_powers[0] = outcome.applied_power_kw
            previous_battery_kw = outcome.applied_power_kw
            battery_soc_values.append(soc)
            battery_sd_losses.append(outcome.self_discharge_loss_kwh)
            battery_deg_costs.append(outcome.degradation_cost)
            if outcome.intervention is not None:
                battery_interventions.append(outcome.intervention)
            battery_power_by_device[0].append(outcome.applied_power_kw)
            battery_soc_by_device[0].append(soc)
            return outcome.applied_power_kw

        def reapply_battery_power(
            requested_kw: float,
            *,
            socs_before: tuple[float, ...],
            previous_powers_before: tuple[float | None, ...],
            available: tuple[bool, ...],
            step_index: int,
            intervention_start: int,
        ) -> float:
            nonlocal soc, previous_battery_kw
            if not battery_specs:
                return 0.0
            del battery_interventions[intervention_start:]
            if fleet_dispatch:
                (
                    applied,
                    socs_after,
                    powers,
                    interventions,
                    self_discharge,
                    degradation,
                ) = _step_battery_fleet(
                    battery_specs,
                    list(socs_before),
                    list(previous_powers_before),
                    requested_kw,
                    timestep_hours=inputs.timestep_hours,
                    step=step_index,
                    policy=inputs.battery_dispatch_policy,
                    available=available,
                )
                battery_socs[:] = socs_after
                previous_battery_powers[:] = powers
                battery_interventions.extend(interventions)
                for index, power in enumerate(powers):
                    battery_power_by_device[index][step_index] = power
                for index, value in enumerate(socs_after):
                    battery_soc_by_device[index][step_index] = value
                total_capacity = sum(spec.capacity_kwh for spec in battery_specs)
                soc = sum(
                    spec.capacity_kwh * value
                    for spec, value in zip(battery_specs, socs_after)
                ) / total_capacity
                battery_sd_losses[step_index] = self_discharge
                battery_deg_costs[step_index] = degradation
            else:
                outcome = step_battery(
                    battery_specs[0],
                    soc=socs_before[0],
                    requested_power_kw=requested_kw,
                    timestep_hours=inputs.timestep_hours,
                    step=step_index,
                    previous_power_kw=previous_powers_before[0],
                    policy=inputs.battery_dispatch_policy,
                )
                applied = outcome.applied_power_kw
                battery_socs[0] = outcome.soc_after
                previous_battery_powers[0] = applied
                battery_power_by_device[0][step_index] = applied
                battery_soc_by_device[0][step_index] = outcome.soc_after
                soc = outcome.soc_after
                battery_sd_losses[step_index] = outcome.self_discharge_loss_kwh
                battery_deg_costs[step_index] = outcome.degradation_cost
                if outcome.intervention is not None:
                    battery_interventions.append(outcome.intervention)
            previous_battery_kw = applied
            battery_soc_values[step_index] = soc
            return applied

        previous_statcom_q: dict[str, float] = {}
        state_machine = OperatingStateMachine(
            grid_available=inputs.grid_available_at_start,
            reconnection_limits=inputs.reconnection_limits,
        )
        if not inputs.grid_available_at_start and not inputs.grid_forming_sources:
            raise OperatingModeError(0, "islanded start requires an explicitly grid-forming source")
        events_by_step: dict[int, list[GridModeEvent]] = {}
        for event in inputs.grid_mode_events:
            events_by_step.setdefault(event.step, []).append(event)
        faults_by_step: dict[int, list[FaultEvent]] = {}
        for fault in inputs.fault_events:
            faults_by_step.setdefault(fault.step, []).append(fault)
        unavailable_generators: set[str] = set()
        faulted_buses: set[int] = set()
        operating_modes: list[OperatingMode] = []
        grid_states: list[bool] = []
        previous_grid_import_kw = 0.0
        previous_grid_export_kw = 0.0
        previous_generator_kw = (
            inputs.conventional_generator.initial_power_kw
            if inputs.conventional_generator is not None
            else 0.0
        )
        operating_violations: list[OperatingConstraintViolation] = []
        reconnection_checks: list[ReconnectionCheck] = []

        for step, load_kw in enumerate(inputs.load_kw):
            battery_socs_before_step = tuple(battery_socs)
            previous_battery_powers_before_step = tuple(previous_battery_powers)
            battery_intervention_start = len(battery_interventions)
            step_demand_response = ()
            effective_load_kw = load_kw
            current_faults = faults_by_step.get(step, ())
            for fault in current_faults:
                if fault.kind == "generator_outage":
                    unavailable_generators.add(fault.target_id)
                elif fault.kind == "bus_outage":
                    faulted_buses.add(int(fault.target_id))
            pv_step_available = (
                sum(
                    profile[step]
                    for index, profile in enumerate(pv_profiles)
                    if "pv" not in unavailable_generators
                    and (
                        index >= len(inputs.pv_device_ids)
                        or inputs.pv_device_ids[index] not in unavailable_generators
                    )
                )
                if inputs.pv_profiles_kw
                else (0.0 if "pv" in unavailable_generators else pv_available[step])
            )
            wind_step_available = (
                sum(
                    profile[step]
                    for index, profile in enumerate(wind_profiles)
                    if "wind" not in unavailable_generators
                    and (
                        index >= len(inputs.wind_device_ids)
                        or inputs.wind_device_ids[index] not in unavailable_generators
                    )
                )
                if inputs.wind_profiles_kw
                else (0.0 if "wind" in unavailable_generators else wind_available[step])
            )
            battery_device_ids = inputs.battery_ids or tuple(
                f"battery_{index + 1}" for index in range(len(battery_specs))
            )
            battery_device_available = tuple(
                "battery" not in unavailable_generators
                and device_id not in unavailable_generators
                for device_id in battery_device_ids
            )
            battery_available = (
                any(battery_device_available)
                if battery_specs
                else "battery" not in unavailable_generators
            )
            generator_available_kw = 0.0
            if inputs.conventional_generator is not None:
                available_profile = (
                    inputs.conventional_generator_available_kw
                    or (inputs.conventional_generator.capacity_kw,) * steps
                )
                if (
                    inputs.conventional_generator.id not in unavailable_generators
                    and "generator" not in unavailable_generators
                    and inputs.conventional_generator.bus not in faulted_buses
                ):
                    generator_available_kw = available_profile[step]
            source_buses = dict(inputs.grid_forming_source_buses)
            gfm_available = False
            for source in inputs.grid_forming_sources:
                kind, separator, device_id = source.partition(":")
                if not separator:
                    device_id = ""
                bus = source_buses.get(source)
                if bus is not None and bus in faulted_buses:
                    continue
                if kind == "pv":
                    source_available = (
                        pv_step_available > 0
                        if not device_id or not inputs.pv_profiles_kw
                        else device_id not in unavailable_generators
                        and any(
                            profile[step] > 0
                            for index, profile in enumerate(pv_profiles)
                            if index < len(inputs.pv_device_ids)
                            and inputs.pv_device_ids[index] == device_id
                        )
                    )
                elif kind == "wind":
                    source_available = (
                        wind_step_available > 0
                        if not device_id or not inputs.wind_profiles_kw
                        else device_id not in unavailable_generators
                        and any(
                            profile[step] > 0
                            for index, profile in enumerate(wind_profiles)
                            if index < len(inputs.wind_device_ids)
                            and inputs.wind_device_ids[index] == device_id
                        )
                    )
                elif kind == "battery":
                    indices = (
                        [battery_device_ids.index(device_id)]
                        if device_id in battery_device_ids
                        else list(range(len(battery_specs)))
                    )
                    source_available = any(
                        battery_device_available[index]
                        and battery_socs[index] > battery_specs[index].min_soc + 1e-9
                        and battery_specs[index].max_discharge_power_kw > 0
                        for index in indices
                    )
                elif kind == "generator":
                    source_available = (
                        generator_available_kw > 0
                        and (
                            not device_id
                            or (
                                inputs.conventional_generator is not None
                                and inputs.conventional_generator.id == device_id
                            )
                        )
                    )
                else:
                    source_available = False
                if source_available and (
                    not device_id or device_id not in unavailable_generators
                ):
                    gfm_available = True
                    break
            for fault in current_faults:
                if fault.kind == "grid_outage":
                    state_machine.apply(
                        GridModeEvent(step=step, action="disconnect"),
                        grid_forming_source_available=gfm_available,
                    )
                elif fault.kind == "bus_outage" and int(fault.target_id) == 1:
                    state_machine.apply(
                        GridModeEvent(step=step, action="disconnect"),
                        grid_forming_source_available=gfm_available,
                    )
            for event in events_by_step.get(step, ()):
                validation = state_machine.apply(
                    event, grid_forming_source_available=gfm_available
                )
                if validation is not None:
                    reconnection_checks.append(
                        ReconnectionCheck(
                            step, validation.accepted, validation.assessed, validation.errors
                        )
                    )
            if state_machine.mode == OperatingMode.ISLANDED and not gfm_available:
                raise OperatingModeError(step, "island lost its grid-forming source")
            grid_connected = state_machine.mode == OperatingMode.GRID_CONNECTED
            step_grid_import_limit = inputs.grid_import_limit_kw if grid_connected else 0.0
            step_grid_export_limit = inputs.grid_export_limit_kw if grid_connected else 0.0
            if grid_connected and inputs.max_grid_import_ramp_kw_per_hour is not None:
                step_grid_import_limit = min(
                    step_grid_import_limit,
                    previous_grid_import_kw + inputs.max_grid_import_ramp_kw_per_hour * inputs.timestep_hours,
                )
            if grid_connected and inputs.max_grid_export_ramp_kw_per_hour is not None:
                step_grid_export_limit = min(
                    step_grid_export_limit,
                    previous_grid_export_kw + inputs.max_grid_export_ramp_kw_per_hour * inputs.timestep_hours,
                )
            operating_modes.append(state_machine.mode)
            grid_states.append(grid_connected)
            schedule = inputs.scheduled_dispatch
            step_shed_by_load: tuple[float, ...] = ()
            step_served_fraction: tuple[float, ...] = ()
            load_setpoints: tuple[LoadDispatchSetpoint, ...] = ()
            shed_kw = 0.0
            requested_grid_import = 0.0
            requested_grid_export = 0.0
            pv_req_q = (
                schedule.pv_reactive_kvar[step]
                if schedule and schedule.pv_reactive_kvar
                else (inputs.pv_requested_reactive_kvar[step] if inputs.pv_requested_reactive_kvar else 0.0)
            )
            wind_req_q = (
                schedule.wind_reactive_kvar[step]
                if schedule and schedule.wind_reactive_kvar
                else (inputs.wind_requested_reactive_kvar[step] if inputs.wind_requested_reactive_kvar else 0.0)
            )
            battery_req_q = (
                schedule.battery_reactive_kvar[step]
                if schedule and schedule.battery_reactive_kvar
                else (inputs.battery_requested_reactive_kvar[step] if inputs.battery_requested_reactive_kvar else 0.0)
            )
            controller_dispatch = None
            if self.ems_controller is not None and schedule is None:
                if inputs.load_specs:
                    prior_fractions = (
                        {load.load_id: load.served_fraction for load in previous_controller_dispatch.loads}
                        if previous_controller_dispatch is not None
                        else {}
                    )
                    controller_loads = tuple(
                        LoadDispatchSetpoint(
                            spec.id,
                            profile[step],
                            spec.nominal_reactive_power_kvar
                            * profile[step]
                            / spec.active_power_kw,
                            prior_fractions.get(spec.id, 1.0),
                        )
                        for spec, profile in zip(inputs.load_specs, inputs.load_profiles_kw)
                    )
                else:
                    controller_loads = (LoadDispatchSetpoint("aggregate", load_kw, 0.0),)
                network_measurements = (
                    inputs.network_measurements[step]
                    if inputs.network_measurements
                    else EMSNetworkMeasurements()
                )
                operating_violations.extend(
                    OperatingConstraintViolation(
                        step,
                        violation.kind,
                        violation.measured,
                        violation.limit,
                        violation.excess,
                    )
                    for violation in network_measurements.constraint_violations
                )
                controller_battery_soc = soc if inputs.battery is not None else None
                context = EMSContext(
                    time_hours=step * inputs.timestep_hours,
                    timestep_hours=inputs.timestep_hours,
                    operating_mode=state_machine.mode,
                    loads=controller_loads,
                    pv_available_kw=pv_step_available,
                    pv_available_reactive_kvar=pv_req_q,
                    wind_available_kw=wind_step_available,
                    wind_available_reactive_kvar=wind_req_q,
                    battery=inputs.battery,
                    battery_soc=controller_battery_soc,
                    battery_requested_reactive_kvar=battery_req_q,
                    grid_available=grid_connected,
                    grid_import_limit_kw=step_grid_import_limit,
                    grid_export_limit_kw=step_grid_export_limit,
                    grid_import_price_per_kwh=inputs.grid_import_price_per_kwh,
                    grid_export_price_per_kwh=inputs.grid_export_price_per_kwh,
                    load_specs=inputs.load_specs,
                    network=network_measurements,
                    previous_dispatch=previous_controller_dispatch,
                    dispatch_history=tuple(controller_history),
                    statcoms=inputs.statcoms,
                    network_constraint_evaluator=(
                        lambda candidate, current_step=step, current_soc=controller_battery_soc:
                        inputs.network_candidate_evaluator(current_step, candidate, current_soc)
                    ) if inputs.network_candidate_evaluator is not None else None,
                    conventional_generator=inputs.conventional_generator,
                    generator_available_kw=generator_available_kw,
                    interruption_duration_hours_by_load=(
                        coordinated_pipeline.interruption_duration_hours_by_load
                        if coordinated_pipeline is not None
                        else ()
                    ),
                )
                decision = self.ems_controller.dispatch(context)
                controller_dispatch = decision.dispatch
                controller_history.append(controller_dispatch)
                ems_decision_trace.append((step, decision.rules_applied))
                pv_req_q = controller_dispatch.pv_reactive_kvar
                wind_req_q = controller_dispatch.wind_reactive_kvar
                battery_req_q = controller_dispatch.battery_reactive_kvar

            if schedule is None:
                requested_battery_kw = (
                    controller_dispatch.battery_active_kw
                    if controller_dispatch is not None
                    else (
                        battery_dispatch.discharge_power_kw[step] - battery_dispatch.charge_power_kw[step]
                        if battery_dispatch is not None
                        else 0.0
                    )
                )
                if not battery_available:
                    requested_battery_kw = 0.0
                if battery_specs:
                    battery_kw = advance_battery(
                        requested_battery_kw, battery_device_available
                    )
                else:
                    battery_kw = 0.0

                pv_raw_kw = (
                    max(0.0, min(pv_step_available, controller_dispatch.pv_active_kw))
                    if controller_dispatch is not None
                    else pv_step_available
                )
                wind_raw_kw = (
                    max(0.0, min(wind_step_available, controller_dispatch.wind_active_kw))
                    if controller_dispatch is not None
                    else wind_step_available
                )
                if inputs.pv_spec is not None:
                    pv_op = inputs.pv_spec.resolve_operating_point(pv_raw_kw, pv_req_q)
                    pv_kw = pv_op.active_power_kw
                    pv_q_res = pv_device.dispatch_reactive(active_power_kw=pv_kw, requested_q_kvar=pv_req_q)
                    pv_q = pv_op.reactive_power_kvar
                    if pv_op.clipped_active or pv_op.clipped_reactive:
                        reactive_interventions.append(
                            ReactiveDispatchResult(
                                device_id="pv",
                                device_kind="pv",
                                bus=1,
                                active_power_kw=pv_op.active_power_kw,
                                curtailed_active_kw=pv_op.curtailed_active_kw,
                                requested_reactive_kvar=pv_req_q,
                                applied_reactive_kvar=pv_op.reactive_power_kvar,
                                q_min_kvar=pv_q_res.q_min_kvar,
                                q_max_kvar=pv_q_res.q_max_kvar,
                                clipped=True,
                                reason=pv_op.reason,
                            )
                        )
                else:
                    pv_kw = pv_raw_kw
                    pv_q_res = pv_device.dispatch_reactive(active_power_kw=pv_kw, requested_q_kvar=pv_req_q)
                    pv_q = pv_q_res.applied_reactive_kvar
                    if pv_q_res.clipped:
                        reactive_interventions.append(pv_q_res)

                if inputs.wind_spec is not None:
                    wind_op = inputs.wind_spec.resolve_operating_point(wind_raw_kw, wind_req_q)
                    wind_kw = wind_op.active_power_kw
                    wind_q_res = wind_device.dispatch_reactive(active_power_kw=wind_kw, requested_q_kvar=wind_req_q)
                    wind_q = wind_op.reactive_power_kvar
                    if wind_op.clipped_active or wind_op.clipped_reactive:
                        reactive_interventions.append(
                            ReactiveDispatchResult(
                                device_id="wind",
                                device_kind="wind",
                                bus=1,
                                active_power_kw=wind_op.active_power_kw,
                                curtailed_active_kw=wind_op.curtailed_active_kw,
                                requested_reactive_kvar=wind_req_q,
                                applied_reactive_kvar=wind_op.reactive_power_kvar,
                                q_min_kvar=wind_q_res.q_min_kvar,
                                q_max_kvar=wind_q_res.q_max_kvar,
                                clipped=True,
                                reason=wind_op.reason,
                            )
                        )
                else:
                    wind_kw = wind_raw_kw
                    wind_q_res = wind_device.dispatch_reactive(active_power_kw=wind_kw, requested_q_kvar=wind_req_q)
                    wind_q = wind_q_res.applied_reactive_kvar
                    if wind_q_res.clipped:
                        reactive_interventions.append(wind_q_res)

                pv_used_kw = pv_kw
                wind_used_kw = wind_kw
                if controller_dispatch is not None:
                    requested_generator_kw = controller_dispatch.conventional_generator_kw
                elif inputs.conventional_generator is not None:
                    requested_generator_kw = min(
                        generator_available_kw,
                        max(0.0, load_kw - pv_kw - wind_kw - battery_kw),
                    )
                else:
                    requested_generator_kw = 0.0
                generator_spec = inputs.conventional_generator
                if generator_spec is None or generator_available_kw <= 0:
                    conventional_generator_kw = 0.0
                else:
                    ramp_up = generator_spec.ramp_up_kw_per_hour
                    ramp_down = generator_spec.ramp_down_kw_per_hour
                    upper = generator_available_kw
                    lower = 0.0
                    if ramp_up is not None:
                        upper = min(
                            upper,
                            previous_generator_kw + ramp_up * inputs.timestep_hours,
                        )
                    if ramp_down is not None:
                        lower = max(
                            lower,
                            previous_generator_kw - ramp_down * inputs.timestep_hours,
                        )
                    conventional_generator_kw = min(
                        upper, max(lower, requested_generator_kw)
                    )
                conventional_generator_requested.append(requested_generator_kw)
                generator_q = (
                    controller_dispatch.conventional_generator_reactive_kvar
                    if controller_dispatch is not None
                    else (
                        generator_spec.reactive_power_kvar
                        if conventional_generator_kw > 0 and generator_spec is not None
                        else 0.0
                    )
                )
                if generator_spec is not None:
                    generator_q = min(
                        generator_spec.effective_max_reactive_power_kvar,
                        max(
                            generator_spec.effective_min_reactive_power_kvar,
                            generator_q,
                        ),
                    )
                conventional_generator_q.append(generator_q)
                net_load_kw = (
                    load_kw - pv_kw - wind_kw - battery_kw - conventional_generator_kw
                )
                grid_import_kw = min(max(0.0, net_load_kw), step_grid_import_limit)
                residual_kw = max(0.0, net_load_kw - grid_import_kw)
                coordinated_grid_import_kw = grid_import_kw
                if inputs.load_specs:
                    load_setpoints = controller_dispatch.loads if controller_dispatch is not None else tuple(
                        LoadDispatchSetpoint(
                            load.id,
                            profile[step],
                            load.nominal_reactive_power_kvar
                            * profile[step]
                            / load.active_power_kw,
                        )
                        for load, profile in zip(
                            inputs.load_specs,
                            inputs.load_profiles_kw,
                        )
                    )
                    requested_grid_import = (
                        controller_dispatch.grid_import_kw
                        if controller_dispatch is not None
                        else grid_import_kw
                    )
                    served_demand_kw = sum(
                        load.demand_active_kw * load.served_fraction
                        for load in load_setpoints
                    )
                    net_load_kw = (
                        served_demand_kw
                        - pv_kw
                        - wind_kw
                        - battery_kw
                        - conventional_generator_kw
                    )
                    coordinated_grid_import_kw = min(
                        max(requested_grid_import, max(0.0, net_load_kw)),
                        step_grid_import_limit,
                    )
                    requested_grid_export = (
                        controller_dispatch.grid_export_kw
                        if controller_dispatch is not None
                        else 0.0
                    )
                else:
                    shed_kw = residual_kw
                    effective_load_kw = max(0.0, load_kw - shed_kw)
                if not inputs.load_specs:
                    net_load_kw = (
                        effective_load_kw
                        - pv_kw
                        - wind_kw
                        - battery_kw
                        - conventional_generator_kw
                    )
                    grid_import_kw = min(max(0.0, net_load_kw), step_grid_import_limit)
                    unserved_kw = shed_kw + max(0.0, net_load_kw - grid_import_kw)
                    grid_export_kw = min(max(0.0, -net_load_kw), step_grid_export_limit)
                    curtailment_kw = max(0.0, -net_load_kw - grid_export_kw)
                    renewable_kw = pv_kw + wind_kw
                    pv_curtailment_step = curtailment_kw * pv_kw / renewable_kw if renewable_kw else 0.0
                    wind_curtailment_step = curtailment_kw - pv_curtailment_step
                    pv_used_kw = pv_kw - pv_curtailment_step
                    wind_used_kw = wind_kw - wind_curtailment_step
                    pv_curtailment_kw = max(0.0, pv_raw_kw - pv_used_kw)
                    wind_curtailment_kw = max(0.0, wind_raw_kw - wind_used_kw)
            else:
                pv_used_kw = min(schedule.pv_generation_kw[step], pv_step_available)
                wind_used_kw = min(schedule.wind_generation_kw[step], wind_step_available)
                requested_battery_kw = schedule.battery_power_kw[step]
                if not battery_available:
                    requested_battery_kw = 0.0
                if battery_specs:
                    battery_kw = advance_battery(
                        requested_battery_kw, battery_device_available
                    )
                else:
                    battery_kw = requested_battery_kw

                conventional_generator_kw = (
                    min(
                        generator_available_kw,
                        max(0.0, schedule.conventional_generation_kw[step]),
                    )
                    if schedule.conventional_generation_kw
                    else 0.0
                )
                generator_spec = inputs.conventional_generator
                if generator_spec is not None and generator_available_kw > 0:
                    ramp_up = generator_spec.ramp_up_kw_per_hour
                    ramp_down = generator_spec.ramp_down_kw_per_hour
                    upper = generator_available_kw
                    lower = 0.0
                    if ramp_up is not None:
                        upper = min(
                            upper,
                            previous_generator_kw + ramp_up * inputs.timestep_hours,
                        )
                    if ramp_down is not None:
                        lower = max(
                            lower,
                            previous_generator_kw - ramp_down * inputs.timestep_hours,
                        )
                    conventional_generator_kw = min(
                        upper, max(lower, conventional_generator_kw)
                    )
                conventional_generator_requested.append(
                    schedule.conventional_generation_kw[step]
                    if schedule.conventional_generation_kw
                    else 0.0
                )
                generator_q = (
                    generator_spec.reactive_power_kvar
                    if generator_spec is not None and conventional_generator_kw > 0
                    else 0.0
                )
                conventional_generator_q.append(generator_q)
                pv_q_res = pv_device.dispatch_reactive(active_power_kw=pv_used_kw, requested_q_kvar=pv_req_q)
                pv_q = pv_q_res.applied_reactive_kvar
                if pv_q_res.clipped:
                    reactive_interventions.append(pv_q_res)

                wind_q_res = wind_device.dispatch_reactive(active_power_kw=wind_used_kw, requested_q_kvar=wind_req_q)
                wind_q = wind_q_res.applied_reactive_kvar
                if wind_q_res.clipped:
                    reactive_interventions.append(wind_q_res)

                grid_import_kw = min(schedule.grid_import_kw[step], step_grid_import_limit)
                grid_export_kw = min(schedule.grid_export_kw[step], step_grid_export_limit)
                unserved_kw = schedule.unserved_load_kw[step]
                if inputs.load_specs:
                    load_setpoints = tuple(
                        LoadDispatchSetpoint(
                            load.id,
                            profile[step],
                            load.nominal_reactive_power_kvar
                            * profile[step]
                            / load.active_power_kw,
                        )
                        for load, profile in zip(
                            inputs.load_specs,
                            inputs.load_profiles_kw,
                        )
                    )
                    requested_grid_import = grid_import_kw
                    requested_grid_export = grid_export_kw
                else:
                    unserved_kw = schedule.unserved_load_kw[step] + max(
                        0.0,
                        load_kw - pv_used_kw - wind_used_kw - battery_kw
                        - conventional_generator_kw
                        - grid_import_kw + grid_export_kw,
                    )
                    effective_load_kw = load_kw
                pv_curtailment_kw = max(0.0, pv_available[step] - pv_used_kw)
                wind_curtailment_kw = max(0.0, wind_available[step] - wind_used_kw)

            battery_q_intervention = None
            if battery_device is not None:
                batt_q_res = battery_device.dispatch_reactive(
                    active_power_kw=battery_kw,
                    requested_q_kvar=battery_req_q,
                )
                batt_q = batt_q_res.applied_reactive_kvar
                if batt_q_res.clipped:
                    reactive_interventions.append(batt_q_res)
                    battery_q_intervention = batt_q_res
            else:
                batt_q = 0.0

            if statcom_devices:
                req_statcom = {}
                if schedule and schedule.statcom_reactive_kvar:
                    for idx, device in enumerate(statcom_devices):
                        if idx < len(schedule.statcom_reactive_kvar):
                            req_statcom[device.device_id] = schedule.statcom_reactive_kvar[idx][step]
                elif controller_dispatch is not None:
                    share = controller_dispatch.statcom_reactive_kvar / len(statcom_devices)
                    req_statcom.update(
                        {device.device_id: share for device in statcom_devices}
                    )
                statcom_results = reactive_manager.dispatch(
                    statcom_devices,
                    requested_q_kvar_by_id=req_statcom,
                    previous_q_kvar_by_id=previous_statcom_q,
                    timestep_hours=inputs.timestep_hours,
                )
                for idx, res in enumerate(statcom_results):
                    statcom_reactive_by_device[idx].append(res.applied_reactive_kvar)
                    previous_statcom_q[res.device_id] = res.applied_reactive_kvar
                    if res.clipped:
                        reactive_interventions.append(res)

            if coordinated_pipeline is not None and load_setpoints:
                dispatch = coordinated_pipeline.execute(
                    CoordinatedDispatchRequest(
                        pv_active_kw=pv_used_kw,
                        pv_reactive_kvar=pv_q,
                        pv_available_kw=pv_step_available,
                        wind_active_kw=wind_used_kw,
                        wind_reactive_kvar=wind_q,
                        wind_available_kw=wind_step_available,
                        battery_active_kw=battery_kw,
                        battery_reactive_kvar=batt_q,
                        battery_available_discharge_kw=max(0.0, battery_kw),
                        battery_available_charge_kw=max(0.0, -battery_kw),
                        conventional_generator_kw=conventional_generator_kw,
                        conventional_generator_available_kw=generator_available_kw,
                        conventional_generator_reactive_kvar=generator_q,
                        grid_import_kw=coordinated_grid_import_kw,
                        grid_export_kw=requested_grid_export,
                        grid_import_limit_kw=step_grid_import_limit,
                        grid_export_limit_kw=step_grid_export_limit,
                        statcom_reactive_kvar=sum(
                            result.applied_reactive_kvar for result in statcom_results
                        ) if statcom_devices else 0.0,
                        loads=load_setpoints,
                        check_reactive_balance=reactive_check_enabled,
                        grid_reactive_available=grid_connected,
                    ),
                    timestep_hours=inputs.timestep_hours,
                    time_hours=step * inputs.timestep_hours,
                )
                operating_violations.extend(
                    OperatingConstraintViolation(
                        step,
                        violation.kind,
                        violation.measured,
                        violation.limit,
                        violation.excess,
                    )
                    for violation in dispatch.constraint_violations
                )
                step_demand_response = dispatch.demand_response
                if controller_dispatch is not None:
                    previous_controller_dispatch = replace(
                        controller_dispatch,
                        loads=dispatch.adjusted.loads,
                    )
                step_shed_by_load = tuple(
                    load.demand_active_kw * (1.0 - load.served_fraction)
                    for load in dispatch.adjusted.loads
                )
                step_served_fraction = tuple(
                    load.served_fraction for load in dispatch.adjusted.loads
                )
                shed_kw = sum(step_shed_by_load)
                if schedule is None:
                    effective_load_kw = sum(
                        load.demand_active_kw * load.served_fraction
                        for load in dispatch.adjusted.loads
                    )
                    net_load_kw = (
                        effective_load_kw
                        - pv_used_kw
                        - wind_used_kw
                        - battery_kw
                        - conventional_generator_kw
                    )
                    grid_import_kw = min(max(0.0, net_load_kw), step_grid_import_limit)
                    unserved_kw = shed_kw + max(0.0, net_load_kw - grid_import_kw)
                    grid_export_kw = min(max(0.0, -net_load_kw), step_grid_export_limit)
                    curtailment_kw = max(0.0, -net_load_kw - grid_export_kw)
                    battery_reduction = min(curtailment_kw, max(0.0, battery_kw))
                    if battery_reduction > 1e-9:
                        battery_power_before_rebalance = battery_kw
                        battery_kw = reapply_battery_power(
                            battery_kw - battery_reduction,
                            socs_before=battery_socs_before_step,
                            previous_powers_before=previous_battery_powers_before_step,
                            available=battery_device_available,
                            step_index=step,
                            intervention_start=battery_intervention_start,
                        )
                        if battery_power_before_rebalance - battery_kw > 1e-9:
                            soc_before_rebalance = (
                                sum(
                                    spec.capacity_kwh * value
                                    for spec, value in zip(
                                        battery_specs, battery_socs_before_step
                                    )
                                )
                                / sum(spec.capacity_kwh for spec in battery_specs)
                            )
                            battery_interventions.append(
                                BatteryIntervention(
                                    step,
                                    battery_power_before_rebalance,
                                    battery_kw,
                                    soc_before_rebalance,
                                    soc,
                                    "reduced discharge to avoid surplus after load shedding",
                                )
                            )
                        curtailment_kw = max(
                            0.0,
                            curtailment_kw
                            - max(0.0, battery_power_before_rebalance - battery_kw),
                        )
                        if battery_device is not None:
                            if battery_q_intervention is not None:
                                reactive_interventions[:] = [
                                    item
                                    for item in reactive_interventions
                                    if item is not battery_q_intervention
                                ]
                            batt_q_res = battery_device.dispatch_reactive(
                                active_power_kw=battery_kw,
                                requested_q_kvar=battery_req_q,
                            )
                            batt_q = batt_q_res.applied_reactive_kvar
                            if batt_q_res.clipped:
                                reactive_interventions.append(batt_q_res)
                        if previous_controller_dispatch is not None:
                            previous_controller_dispatch = replace(
                                previous_controller_dispatch,
                                battery_active_kw=battery_kw,
                                battery_reactive_kvar=batt_q,
                            )
                    renewable_kw = max(0.0, pv_used_kw) + max(0.0, wind_used_kw)
                    renewable_curtailment = min(curtailment_kw, renewable_kw)
                    pv_curtailment_step = (
                        renewable_curtailment * max(0.0, pv_used_kw) / renewable_kw
                        if renewable_kw
                        else 0.0
                    )
                    wind_curtailment_step = renewable_curtailment - pv_curtailment_step
                    pv_used_kw -= pv_curtailment_step
                    wind_used_kw -= wind_curtailment_step
                    pv_curtailment_kw = max(0.0, pv_raw_kw - pv_used_kw)
                    wind_curtailment_kw = max(0.0, wind_raw_kw - wind_used_kw)
                else:
                    unserved_kw = shed_kw + max(
                        0.0, -dispatch.active_power_balance_residual_kw
                    )
                effective_load_kw = sum(
                    load.demand_active_kw * load.served_fraction
                    for load in dispatch.adjusted.loads
                )

            residual_unserved_kw = max(0.0, unserved_kw - shed_kw)
            physical_served_load_kw = max(
                0.0,
                effective_load_kw - residual_unserved_kw,
            )
            balance_error = balance_error_kw(
                pv_generation_kw=pv_used_kw,
                wind_generation_kw=wind_used_kw,
                battery_power_kw=battery_kw,
                conventional_generation_kw=conventional_generator_kw,
                grid_import_kw=grid_import_kw,
                unserved_load_kw=unserved_kw,
                grid_export_kw=grid_export_kw,
                load_kw=physical_served_load_kw,
            )
            operating_violations = [
                violation
                for violation in operating_violations
                if not (
                    violation.step == step and violation.kind == "active_balance"
                )
            ]
            if abs(balance_error) > 1e-6:
                operating_violations.append(
                    OperatingConstraintViolation(
                        step,
                        "active_balance",
                        physical_served_load_kw,
                        0.0,
                        abs(balance_error),
                    )
                )

            imports.append(grid_import_kw)
            exports.append(grid_export_kw)
            unserved.append(unserved_kw)
            served_load_values.append(
                physical_served_load_kw
            )
            used_pv.append(pv_used_kw)
            used_wind.append(wind_used_kw)
            pv_curtailed.append(pv_curtailment_kw)
            wind_curtailed.append(wind_curtailment_kw)
            battery_power.append(battery_kw)
            conventional_generation.append(conventional_generator_kw)
            pv_reactive.append(pv_q)
            wind_reactive.append(wind_q)
            battery_reactive.append(batt_q)
            if pv_profiles:
                pv_devices_online = tuple(
                    "pv" not in unavailable_generators
                    and (
                        index >= len(inputs.pv_device_ids)
                        or inputs.pv_device_ids[index] not in unavailable_generators
                    )
                    for index in range(len(pv_profiles))
                )
                for index, value in enumerate(
                    _allocate_profile_step(
                        pv_used_kw, pv_profiles, step, pv_devices_online
                    )
                ):
                    pv_generation_by_device[index].append(value)
            if wind_profiles:
                wind_devices_online = tuple(
                    "wind" not in unavailable_generators
                    and (
                        index >= len(inputs.wind_device_ids)
                        or inputs.wind_device_ids[index] not in unavailable_generators
                    )
                    for index in range(len(wind_profiles))
                )
                for index, value in enumerate(
                    _allocate_profile_step(
                        wind_used_kw, wind_profiles, step, wind_devices_online
                    )
                ):
                    wind_generation_by_device[index].append(value)
            balance_errors.append(balance_error)
            load_shedding_kw.append(step_shed_by_load)
            load_served_fraction.append(step_served_fraction)
            demand_response_by_step.append(step_demand_response)
            if grid_connected and inputs.max_grid_import_ramp_kw_per_hour is not None:
                ramp = inputs.max_grid_import_ramp_kw_per_hour * inputs.timestep_hours
                change = abs(grid_import_kw - previous_grid_import_kw)
                if change > ramp + 1e-9:
                    operating_violations.append(
                        OperatingConstraintViolation(
                            step, "grid_import_ramp", change, ramp, change - ramp
                        )
                    )
            if grid_connected and inputs.max_grid_export_ramp_kw_per_hour is not None:
                ramp = inputs.max_grid_export_ramp_kw_per_hour * inputs.timestep_hours
                change = abs(grid_export_kw - previous_grid_export_kw)
                if change > ramp + 1e-9:
                    operating_violations.append(
                        OperatingConstraintViolation(
                            step, "grid_export_ramp", change, ramp, change - ramp
                        )
                    )
            previous_grid_import_kw = grid_import_kw
            previous_grid_export_kw = grid_export_kw
            previous_generator_kw = conventional_generator_kw

        return SimulationResult(
            grid_import_kw=tuple(imports),
            grid_export_kw=tuple(exports),
            unserved_load_kw=tuple(unserved),
            load_kw=inputs.load_kw,
            served_load_kw=tuple(served_load_values),
            pv_generation_kw=tuple(used_pv),
            wind_generation_kw=tuple(used_wind),
            battery_power_kw=tuple(battery_power),
            conventional_generation_kw=tuple(conventional_generation),
            conventional_generator_reactive_kvar=tuple(conventional_generator_q),
            conventional_generator_requested_kw=tuple(
                conventional_generator_requested
            ),
            battery_soc=tuple(battery_soc_values),
            pv_generation_by_device=tuple(
                tuple(series) for series in pv_generation_by_device
            ),
            wind_generation_by_device=tuple(
                tuple(series) for series in wind_generation_by_device
            ),
            battery_power_by_device=tuple(
                tuple(series) for series in battery_power_by_device
            ),
            battery_soc_by_device=tuple(
                tuple(series) for series in battery_soc_by_device
            ),
            pv_curtailed_kw=tuple(pv_curtailed),
            wind_curtailed_kw=tuple(wind_curtailed),
            power_balance_error_kw=tuple(balance_errors),
            load_shedding_kw=tuple(load_shedding_kw),
            load_served_fraction=tuple(load_served_fraction),
            demand_response_by_step=tuple(demand_response_by_step),
            battery_interventions=tuple(battery_interventions),
            battery_self_discharge_kwh=tuple(battery_sd_losses),
            battery_degradation_cost=tuple(battery_deg_costs),
            pv_reactive_kvar=tuple(pv_reactive),
            wind_reactive_kvar=tuple(wind_reactive),
            battery_reactive_kvar=tuple(battery_reactive),
            statcom_reactive_kvar=tuple(tuple(series) for series in statcom_reactive_by_device),
            reactive_interventions=tuple(reactive_interventions),
            operating_mode=tuple(operating_modes),
            grid_available=tuple(grid_states),
            fault_events=inputs.fault_events,
            operating_constraint_violations=tuple(operating_violations),
            reconnection_checks=tuple(reconnection_checks),
            ems_decision_trace=tuple(ems_decision_trace),
        )

    @staticmethod
    def _soc_trajectory(
        battery: BatterySpec,
        initial_soc: float,
        dispatch: Dispatch,
        timestep_hours: float,
    ) -> tuple[float, ...]:
        soc = initial_soc
        previous_power_kw: float | None = None
        trajectory = []
        for step, (charge_kw, discharge_kw) in enumerate(
            zip(dispatch.charge_power_kw, dispatch.discharge_power_kw)
        ):
            outcome = step_battery(
                battery,
                soc=soc,
                requested_power_kw=discharge_kw - charge_kw,
                timestep_hours=timestep_hours,
                step=step,
                previous_power_kw=previous_power_kw,
                policy="clip",
            )
            soc = outcome.soc_after
            previous_power_kw = outcome.applied_power_kw
            trajectory.append(soc)
        return tuple(trajectory)
