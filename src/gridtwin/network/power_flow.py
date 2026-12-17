"""Steady-state AC power-flow execution using pandapower."""

from __future__ import annotations

from math import isfinite
from typing import TYPE_CHECKING, Any

from gridtwin.components.inverter import InverterSpec
from gridtwin.components.reactive import InverterReactiveDevice, ReactiveDispatchResult
from gridtwin.core.operating import FaultEvent, OperatingModeError
from gridtwin.network.base import (
    BusResult,
    ConstraintViolation,
    LineResult,
    NetworkInput,
    NetworkResult,
    PowerFlowConvergenceError,
    PowerFlowSnapshot,
    _finite_measurement,
)
from gridtwin.network.branch_metrics import (
    branch_current_metrics,
    validate_branch_rating_ka,
    with_relative_current_utilization,
)
from gridtwin.network.reactive_solver import (
    InverterElement,
    create_statcom_element,
    solve_step_with_reactive_control,
    validate_statcom_buses,
)
from gridtwin.network.topology import (
    SwitchAction,
    SwitchingController,
    SwitchingOperationError,
    ieee33_topology,
)
from gridtwin.network.validation import _profile_value

if TYPE_CHECKING:
    from gridtwin.network.ieee33 import IEEE33Config


def _assign_island_references(
    network: Any,
    active_formers: list[int],
    *,
    step: int,
    snapshots: tuple[PowerFlowSnapshot, ...],
    topology_validation: Any,
) -> None:
    """Assign one utility or grid-forming reference to each energized component."""
    active_buses = {
        int(index) for index, row in network.bus.iterrows() if bool(row.in_service)
    }
    adjacency = {bus: set() for bus in active_buses}
    for _, line in network.line.iterrows():
        from_bus, to_bus = int(line.from_bus), int(line.to_bus)
        if bool(line.in_service) and from_bus in active_buses and to_bus in active_buses:
            adjacency[from_bus].add(to_bus)
            adjacency[to_bus].add(from_bus)
    components: list[set[int]] = []
    seen: set[int] = set()
    for bus in sorted(active_buses):
        if bus in seen:
            continue
        component: set[int] = set()
        stack = [bus]
        seen.add(bus)
        while stack:
            current = stack.pop()
            component.add(current)
            for neighbor in adjacency[current] - seen:
                seen.add(neighbor)
                stack.append(neighbor)
        components.append(component)

    grid_buses = {
        int(row.bus) for _, row in network.ext_grid.iterrows()
        if bool(row.in_service) and int(row.bus) in active_buses
    }
    for component in components:
        has_load = any(
            bool(row.in_service)
            and int(row.bus) in component
            and (abs(float(row.p_mw)) > 1e-12 or abs(float(row.q_mvar)) > 1e-12)
            for _, row in network.load.iterrows()
        )
        has_injection = any(
            bool(row.in_service) and int(row.bus) in component
            and abs(float(row.p_mw)) > 1e-12
            for table in (network.sgen, network.storage)
            for _, row in table.iterrows()
        )
        if component & grid_buses or not (has_load or has_injection):
            continue
        candidates = [
            index for index in active_formers
            if int(network.gen.at[index, "bus"]) in component
        ]
        if not candidates:
            buses = ", ".join(str(bus + 1) for bus in sorted(component))
            raise OperatingModeError(
                step,
                f"no available grid-forming reference source for energized electrical island (buses {buses})",
                snapshots,
                topology_errors=(
                    *topology_validation.errors,
                    f"energized islands have no grid-forming reference source (buses {buses})",
                ),
                topology_connected_buses=topology_validation.connected_buses,
                topology_isolated_buses=topology_validation.isolated_buses,
                topology_island_count=topology_validation.island_count,
                topology_radial=topology_validation.radial,
            )
        network.gen.at[candidates[0], "slack"] = True


def _enforce_grid_forming_reactive_limits(
    pp: Any,
    convergence_error: type[Exception],
    network: Any,
    elements: list[dict[str, object]],
    *,
    algorithm: str,
    max_iterations: int,
    tolerance_mva: float,
    step: int,
    snapshots: tuple[PowerFlowSnapshot, ...],
) -> None:
    """Update Q bounds against realized slack P and re-solve when they change."""
    for _ in range(4):
        changed = False
        for element in elements:
            index = int(element["index"])
            if not bool(network.gen.at[index, "in_service"]):
                continue
            inverter = element["inverter"]
            if not isinstance(inverter, InverterSpec):
                continue
            active_kw = float(network.res_gen.at[index, "p_mw"]) * 1000.0
            q_min, q_max = inverter.reactive_bounds_kvar(active_kw)
            if (
                abs(float(network.gen.at[index, "min_q_mvar"]) * 1000.0 - q_min) > 1e-6
                or abs(float(network.gen.at[index, "max_q_mvar"]) * 1000.0 - q_max) > 1e-6
            ):
                network.gen.at[index, "min_q_mvar"] = q_min / 1000.0
                network.gen.at[index, "max_q_mvar"] = q_max / 1000.0
                changed = True
        if not changed:
            return
        try:
            pp.runpp(
                network,
                algorithm=algorithm,
                max_iteration=max_iterations,
                tolerance_mva=tolerance_mva,
                calculate_voltage_angles=True,
                enforce_q_lims=True,
                init="results",
            )
        except convergence_error as error:
            raise PowerFlowConvergenceError(step, str(error), snapshots) from error


def _grid_forming_reactive_result(
    network: Any,
    element: dict[str, object],
    step: int,
) -> ReactiveDispatchResult:
    """Report realized grid-forming P/Q through the common DER result record."""
    index = int(element["index"])
    active_kw = float(network.res_gen.at[index, "p_mw"]) * 1000.0
    reactive_kvar = float(network.res_gen.at[index, "q_mvar"]) * 1000.0
    requested_kw = _profile_value(element["profile"], step)
    inverter = element["inverter"]
    if isinstance(inverter, InverterSpec):
        q_min, q_max = inverter.reactive_bounds_kvar(active_kw)
    else:
        q_min = float(element.get("q_min_kvar", 0.0))
        q_max = float(element.get("q_max_kvar", 0.0))
    return ReactiveDispatchResult(
        device_id=str(element["id"]),
        device_kind=element["kind"],
        bus=int(element["bus"]),
        active_power_kw=active_kw,
        curtailed_active_kw=max(0.0, abs(requested_kw) - abs(active_kw)),
        requested_reactive_kvar=reactive_kvar,
        applied_reactive_kvar=reactive_kvar,
        q_min_kvar=q_min,
        q_max_kvar=q_max,
        clipped=abs(requested_kw - active_kw) > 1e-6,
        reason="grid-forming AC slack dispatch",
    )


class PandapowerIEEE33Simulator:
    """Run AC power flow against fresh copies of pandapower's standard case33bw."""

    def simulate(self, inputs: NetworkInput, config: IEEE33Config) -> NetworkResult:
        import pandapower as pp
        import pandapower.networks as pn
        from pandapower.powerflow import LoadflowNotConverged

        if any(
            len(profile.active_power_kw) not in (1, config.time_steps)
            for profile in inputs.load_profiles
        ):
            raise ValueError("network load profiles must have length 1 or match the power-flow horizon")
        if any(
            len(profile) not in (1, config.time_steps)
            for profile in (
                inputs.requested_grid_import_kw,
                inputs.requested_grid_export_kw,
            )
            if profile
        ):
            raise ValueError("requested grid dispatch must have length 1 or match the power-flow horizon")

        network = pn.case33bw()
        for line, rating_ka in config.line_ratings_ka:
            network.line.at[line - 1, "max_i_ka"] = rating_ka
        topology_records = []
        for _, row in network.line.iterrows():
            rating_ka, _ = validate_branch_rating_ka(row.max_i_ka)
            topology_records.append(
                (
                    int(row.from_bus) + 1,
                    int(row.to_bus) + 1,
                    float(row.r_ohm_per_km * row.length_km),
                    float(row.x_ohm_per_km * row.length_km),
                    rating_ka,
                    bool(row.in_service),
                )
            )
        topology = ieee33_topology(tuple(topology_records))
        switching = config.switching
        controller = SwitchingController(
            topology, permitted_topology=switching.permitted_topology,
            require_connected=switching.require_connected,
            switching_policy=switching.switching_policy, operation_cost=switching.operation_cost,
        )
        initial_validation = controller.validate()
        if not initial_validation.valid:
            raise ValueError("invalid initial network topology: " + "; ".join(initial_validation.errors))
        event_steps: dict[int, list[SwitchAction]] = {}
        fault_steps: dict[int, list[FaultEvent]] = {}
        for fault in config.fault_events:
            fault_steps.setdefault(fault.step, []).append(fault)
        if switching.enabled:
            start_minutes = int(switching.start_time[:2]) * 60 + int(switching.start_time[3:])
            for event in switching.events:
                event_minutes = event.minute_of_day
                delta = (event_minutes - start_minutes) % (24 * 60)
                step_value = delta / (config.timestep_hours * 60)
                if abs(step_value - round(step_value)) > 1e-9:
                    raise ValueError(f"switch event {event.switch_id} does not align to a simulation step")
                event_steps.setdefault(round(step_value), []).append(SwitchAction(event.switch_id, event.action))
        original_load_p_mw = network.load.p_mw.copy()
        original_load_q_mvar = network.load.q_mvar.copy()
        if inputs.replace_benchmark_loads:
            network.load.loc[:, "p_mw"] = 0.0
            network.load.loc[:, "q_mvar"] = 0.0
        input_loads = []
        for bus, load_kw in inputs.bus_load_kw:
            input_loads.append(
                pp.create_load(network, bus=bus - 1, p_mw=load_kw / 1000, q_mvar=0.0)
            )
        profiled_loads = tuple(
            (
                int(
                    pp.create_load(
                        network,
                        bus=profile.bus - 1,
                        p_mw=profile.active_power_kw[0] / 1000,
                        q_mvar=profile.reactive_power_kvar[0] / 1000,
                        name=profile.load_id,
                    )
                ),
                profile,
            )
            for profile in inputs.load_profiles
        )
        for bus, power_kw in inputs.der_generation_kw:
            pp.create_sgen(network, bus=bus - 1, p_mw=power_kw / 1000, q_mvar=0.0)
        conventional_elements: list[dict[str, object]] = []
        grid_forming_elements: list[dict[str, object]] = []
        for asset in config.generators:
            if asset.grid_forming:
                q_min = (
                    -asset.capacity_kw
                    if asset.min_reactive_power_kvar is None
                    else asset.min_reactive_power_kvar
                )
                q_max = (
                    asset.capacity_kw
                    if asset.max_reactive_power_kvar is None
                    else asset.max_reactive_power_kvar
                )
                gen_index = pp.create_gen(
                    network,
                    bus=asset.bus - 1,
                    p_mw=asset.generation_kw[0] / 1000,
                    vm_pu=1.0,
                    slack=False,
                    min_p_mw=0.0,
                    max_p_mw=asset.capacity_kw / 1000,
                    min_q_mvar=q_min / 1000,
                    max_q_mvar=q_max / 1000,
                )
                grid_forming_elements.append(
                    {
                        "kind": "generator",
                        "index": int(gen_index),
                        "profile": asset.generation_kw,
                        "max_kw": asset.capacity_kw,
                        "min_kw": 0.0,
                        "bus": asset.bus,
                        "id": asset.id,
                        "inverter": None,
                        "q_min_kvar": q_min,
                        "q_max_kvar": q_max,
                    }
                )
            else:
                index = int(
                    pp.create_sgen(
                        network,
                        bus=asset.bus - 1,
                        p_mw=asset.generation_kw[0] / 1000,
                        q_mvar=asset.reactive_power_kvar[0] / 1000,
                        name=asset.id,
                    )
                )
                conventional_elements.append(
                    {"index": index, "id": asset.id, "bus": asset.bus, "asset": asset}
                )
        pv_elements = tuple(
            InverterElement(
                key=f"pv_{idx}",
                table="sgen",
                index=int(pp.create_sgen(network, bus=asset.bus - 1, p_mw=0.0, q_mvar=0.0)),
                device=InverterReactiveDevice(
                    device_id=asset.id,
                    device_kind="pv",
                    bus=asset.bus,
                    inverter=asset.inverter,
                    control_mode=asset.reactive_control_mode,
                    q_setpoint_kvar=asset.reactive_power_kvar[0],
                    target_power_factor=asset.target_power_factor,
                    reactive_injection_sign=asset.reactive_injection_sign,
                    volt_var_curve=asset.volt_var_curve,
                ),
                active_profile_kw=asset.generation_kw,
                reactive_profile_kvar=asset.reactive_power_kvar,
            )
            for idx, asset in enumerate(config.pv)
            if not asset.grid_forming
        )
        wind_elements = tuple(
            InverterElement(
                key=f"wind_{idx}",
                table="sgen",
                index=int(pp.create_sgen(network, bus=asset.bus - 1, p_mw=0.0, q_mvar=0.0)),
                device=InverterReactiveDevice(
                    device_id=asset.id,
                    device_kind="wind",
                    bus=asset.bus,
                    inverter=asset.inverter,
                    control_mode=asset.reactive_control_mode,
                    q_setpoint_kvar=asset.reactive_power_kvar[0],
                    target_power_factor=asset.target_power_factor,
                    reactive_injection_sign=asset.reactive_injection_sign,
                    volt_var_curve=asset.volt_var_curve,
                ),
                active_profile_kw=asset.generation_kw,
                reactive_profile_kvar=asset.reactive_power_kvar,
            )
            for idx, asset in enumerate(config.wind)
            if not asset.grid_forming
        )
        battery_elements = tuple(
            InverterElement(
                key=f"battery_{idx}",
                table="storage",
                index=int(
                    pp.create_storage(
                        network,
                        bus=asset.bus - 1,
                        p_mw=0.0,
                        max_e_mwh=asset.capacity_kwh / 1000,
                        soc_percent=asset.initial_soc * 100,
                    )
                ),
                device=InverterReactiveDevice(
                    device_id=asset.id,
                    device_kind="battery",
                    bus=asset.bus,
                    inverter=asset.inverter,
                    control_mode=asset.reactive_control_mode,
                    q_setpoint_kvar=asset.reactive_power_kvar[0],
                    volt_var_curve=asset.volt_var_curve,
                    allow_negative_active=True,
                ),
                active_profile_kw=asset.injection_kw,
                reactive_profile_kvar=asset.reactive_power_kvar,
            )
            for idx, asset in enumerate(config.batteries)
            if not asset.grid_forming
        )
        for asset in config.pv:
            if asset.grid_forming:
                inverter_limit = asset.inverter.apparent_power_kva if asset.inverter else float("inf")
                maximum = min(asset.rated_power_kw or max(asset.generation_kw), inverter_limit)
                if maximum > 0:
                    initial_power = min(asset.generation_kw[0], maximum)
                    q_min, q_max = (
                        asset.inverter.reactive_bounds_kvar(initial_power)
                        if asset.inverter else (0.0, 0.0)
                    )
                    gen_index = pp.create_gen(
                        network, bus=asset.bus - 1, p_mw=initial_power / 1000,
                        vm_pu=1.0, slack=False, min_p_mw=0.0, max_p_mw=maximum / 1000,
                        min_q_mvar=q_min / 1000, max_q_mvar=q_max / 1000,
                    )
                    grid_forming_elements.append(
                        {"kind": "pv", "index": int(gen_index), "profile": asset.generation_kw,
                         "max_kw": maximum, "min_kw": 0.0, "bus": asset.bus,
                         "id": asset.id, "inverter": asset.inverter}
                    )
        for asset in config.wind:
            if asset.grid_forming:
                inverter_limit = asset.inverter.apparent_power_kva if asset.inverter else float("inf")
                maximum = min(asset.rated_power_kw or max(asset.generation_kw), inverter_limit)
                if maximum > 0:
                    initial_power = min(asset.generation_kw[0], maximum)
                    q_min, q_max = (
                        asset.inverter.reactive_bounds_kvar(initial_power)
                        if asset.inverter else (0.0, 0.0)
                    )
                    gen_index = pp.create_gen(
                        network, bus=asset.bus - 1, p_mw=initial_power / 1000,
                        vm_pu=1.0, slack=False, min_p_mw=0.0, max_p_mw=maximum / 1000,
                        min_q_mvar=q_min / 1000, max_q_mvar=q_max / 1000,
                    )
                    grid_forming_elements.append(
                        {"kind": "wind", "index": int(gen_index), "profile": asset.generation_kw,
                         "max_kw": maximum, "min_kw": 0.0, "bus": asset.bus,
                         "id": asset.id, "inverter": asset.inverter}
                    )
        for asset in config.batteries:
            if asset.grid_forming:
                inverter_limit = asset.inverter.apparent_power_kva if asset.inverter else float("inf")
                max_discharge = min(asset.max_discharge_power_kw or max(
                    1.0, max((value for value in asset.injection_kw if value > 0), default=0.0)
                ), inverter_limit)
                max_charge = min(asset.max_charge_power_kw or max(
                    1.0, max((-value for value in asset.injection_kw if value < 0), default=0.0)
                ), inverter_limit)
                initial_power = min(max(asset.injection_kw[0], -max_charge), max_discharge)
                q_min, q_max = (
                    asset.inverter.reactive_bounds_kvar(initial_power)
                    if asset.inverter else (0.0, 0.0)
                )
                gen_index = pp.create_gen(
                    network, bus=asset.bus - 1, p_mw=initial_power / 1000,
                    vm_pu=1.0, slack=False, min_p_mw=-max_charge / 1000,
                    max_p_mw=max_discharge / 1000, min_q_mvar=q_min / 1000,
                    max_q_mvar=q_max / 1000,
                )
                grid_forming_elements.append(
                    {"kind": "battery", "index": int(gen_index), "profile": asset.injection_kw,
                     "max_kw": max_discharge, "min_kw": -max_charge,
                     "bus": asset.bus, "min_soc": asset.min_soc,
                     "initial_soc": asset.initial_soc,
                     "soc_profile": asset.state_of_charge_profile,
                     "id": asset.id, "inverter": asset.inverter}
                )
        statcom_specs = tuple(asset.to_spec() for asset in config.statcoms)
        validate_statcom_buses(statcom_specs)
        statcom_elements = tuple(
            create_statcom_element(
                pp,
                network,
                key=f"statcom_{idx}",
                spec=spec,
                q_profile_kvar=asset.q_injection_kvar,
            )
            for idx, (asset, spec) in enumerate(zip(config.statcoms, statcom_specs))
        )
        inverter_elements = pv_elements + wind_elements + battery_elements
        previous_statcom_q: dict[str, float] = {}
        faulted_buses: set[int] = set()
        faulted_generators: set[str] = set()

        snapshots: list[PowerFlowSnapshot] = []
        for step in range(config.time_steps):
            step_cost = 0.0
            for fault in fault_steps.get(step, ()):
                if fault.kind == "branch_outage":
                    controller.set_branch_fault(fault.target_id, faulted=True)
                elif fault.kind == "bus_outage":
                    bus_id = int(fault.target_id)
                    controller.set_bus_fault(bus_id, faulted=True)
                    faulted_buses.add(bus_id)
                elif fault.kind == "generator_outage":
                    faulted_generators.add(fault.target_id)
            network.bus.loc[:, "in_service"] = True
            for bus_id in faulted_buses:
                network.bus.at[bus_id - 1, "in_service"] = False
            network.ext_grid.loc[:, "in_service"] = (
                _profile_value(config.grid_available, step) and 1 not in faulted_buses
            )
            active_formers: list[int] = []
            for element in grid_forming_elements:
                kind = str(element["kind"])
                index = int(element["index"])
                profile = element["profile"]
                power_kw = _profile_value(profile, step)  # type: ignore[arg-type]
                if kind == "battery":
                    soc_profile = element["soc_profile"]
                    soc = (
                        _profile_value(soc_profile, step)  # type: ignore[arg-type]
                        if soc_profile else float(element["initial_soc"])
                    )
                    available = (
                        kind not in faulted_generators
                        and str(element["id"]) not in faulted_generators
                        and int(element["bus"]) not in faulted_buses
                        and soc > float(element["min_soc"]) + 1e-9
                        and float(element["max_kw"]) > 0
                    )
                else:
                    available = (
                        kind not in faulted_generators
                        and str(element["id"]) not in faulted_generators
                        and int(element["bus"]) not in faulted_buses
                        and power_kw > 0
                    )
                network.gen.at[index, "in_service"] = available
                bounded_power_kw = min(
                    float(element["max_kw"]),
                    max(float(element["min_kw"]), power_kw),
                )
                network.gen.at[index, "p_mw"] = bounded_power_kw / 1000
                network.gen.at[index, "slack"] = False
                inverter = element["inverter"]
                if inverter is not None:
                    q_min, q_max = inverter.reactive_bounds_kvar(bounded_power_kw)
                    network.gen.at[index, "min_q_mvar"] = q_min / 1000
                    network.gen.at[index, "max_q_mvar"] = q_max / 1000
                if available:
                    active_formers.append(index)
            for element in conventional_elements:
                asset = element["asset"]
                index = int(element["index"])
                in_service = (
                    "generator" not in faulted_generators
                    and str(element["id"]) not in faulted_generators
                    and int(element["bus"]) not in faulted_buses
                )
                network.sgen.at[index, "in_service"] = in_service
                network.sgen.at[index, "p_mw"] = (
                    _profile_value(asset.generation_kw, step) / 1000
                    if in_service
                    else 0.0
                )
                network.sgen.at[index, "q_mvar"] = (
                    _profile_value(asset.reactive_power_kvar, step) / 1000
                    if in_service
                    else 0.0
                )
            for element in inverter_elements:
                if (
                    element.device.device_kind in faulted_generators
                    or element.device.device_id in faulted_generators
                ):
                    network[element.table].at[element.index, "in_service"] = False
            for action in event_steps.get(step, ()):
                result = controller.request(action)
                if not result.accepted:
                    raise SwitchingOperationError(
                        step, action, result.validation.errors, tuple(snapshots)
                    )
                step_cost += result.operation_cost
            for branch_index, branch in enumerate(controller.branches):
                network.line.at[branch_index, "in_service"] = branch.operational
            scale = _profile_value(config.load_scale, step)
            if not inputs.replace_benchmark_loads:
                network.load.loc[original_load_p_mw.index, "p_mw"] = original_load_p_mw * scale
                network.load.loc[original_load_q_mvar.index, "q_mvar"] = original_load_q_mvar * scale
            for index, (_, load_kw) in zip(input_loads, inputs.bus_load_kw):
                network.load.at[index, "p_mw"] = load_kw / 1000 * scale
            for index, profile in profiled_loads:
                p_kw = _profile_value(profile.active_power_kw, step)
                q_kvar = _profile_value(profile.reactive_power_kvar, step)
                network.load.at[index, "p_mw"] = p_kw / 1000
                network.load.at[index, "q_mvar"] = q_kvar / 1000

            _assign_island_references(
                network,
                active_formers,
                step=step,
                snapshots=tuple(snapshots),
                topology_validation=controller.validate(),
            )

            reactive_dispatch, previous_statcom_q = solve_step_with_reactive_control(
                pp,
                LoadflowNotConverged,
                network,
                step=step,
                algorithm=config.algorithm,
                max_iterations=config.max_iterations,
                tolerance_mva=config.tolerance_mva,
                timestep_hours=config.timestep_hours,
                inverters=inverter_elements,
                statcoms=statcom_elements,
                previous_statcom_q=previous_statcom_q,
                snapshots=tuple(snapshots),
            )
            _enforce_grid_forming_reactive_limits(
                pp,
                LoadflowNotConverged,
                network,
                grid_forming_elements,
                algorithm=config.algorithm,
                max_iterations=config.max_iterations,
                tolerance_mva=config.tolerance_mva,
                step=step,
                snapshots=tuple(snapshots),
            )

            buses = tuple(
                BusResult(
                    bus=int(index) + 1,
                    voltage_pu=(float(row.vm_pu) if isfinite(float(row.vm_pu)) else 0.0),
                    voltage_angle_degree=(float(row.va_degree) if isfinite(float(row.va_degree)) else 0.0),
                    in_service=bool(network.bus.at[index, "in_service"]),
                    active_load_kw=float(
                        network.res_load.loc[
                            network.load.bus == index, "p_mw"
                        ].sum()
                    ) * 1000.0,
                    reactive_load_kvar=float(
                        network.res_load.loc[
                            network.load.bus == index, "q_mvar"
                        ].sum()
                    ) * 1000.0,
                )
                for index, row in network.res_bus.iterrows()
            )
            lines = with_relative_current_utilization(tuple(
                LineResult(
                    line=int(index) + 1,
                    from_bus=int(network.line.at[index, "from_bus"]) + 1,
                    to_bus=int(network.line.at[index, "to_bus"]) + 1,
                    in_service=bool(network.line.at[index, "in_service"]),
                    active_loss_kw=float(row.pl_mw) * 1000,
                    reactive_loss_kvar=float(row.ql_mvar) * 1000,
                    **branch_current_metrics(
                        _finite_measurement(row.i_from_ka),
                        _finite_measurement(row.i_to_ka),
                        network.line.at[index, "max_i_ka"],
                    ),
                    active_power_from_kw=_finite_measurement(row.p_from_mw, 1000),
                    reactive_power_from_kvar=_finite_measurement(
                        row.q_from_mvar, 1000
                    ),
                    current_from_ka=_finite_measurement(row.i_from_ka),
                    active_power_to_kw=_finite_measurement(row.p_to_mw, 1000),
                    reactive_power_to_kvar=_finite_measurement(
                        row.q_to_mvar, 1000
                    ),
                    current_to_ka=_finite_measurement(row.i_to_ka),
                )
                for index, row in network.res_line.iterrows()
            ))
            violations = []
            grid_p_kw = (
                float(network.res_ext_grid.p_mw.sum()) * 1000.0
                if len(network.res_ext_grid) and bool(network.ext_grid.in_service.any())
                else 0.0
            )
            grid_q_kvar = (
                float(network.res_ext_grid.q_mvar.sum()) * 1000.0
                if len(network.res_ext_grid) and bool(network.ext_grid.in_service.any())
                else 0.0
            )
            if grid_p_kw > inputs.grid_import_limit_kw + 1e-6:
                violations.append(
                    ConstraintViolation(
                        "grid_import_limit", 1, grid_p_kw,
                        inputs.grid_import_limit_kw,
                        grid_p_kw - inputs.grid_import_limit_kw,
                    )
                )
            if grid_p_kw < -inputs.grid_export_limit_kw - 1e-6:
                violations.append(
                    ConstraintViolation(
                        "grid_export_limit", 1, -grid_p_kw,
                        inputs.grid_export_limit_kw,
                        -grid_p_kw - inputs.grid_export_limit_kw,
                    )
                )
            for bus in buses:
                if not bus.in_service:
                    violations.append(
                        ConstraintViolation("bus_outage", bus.bus, 0.0, 1.0, 1.0)
                    )
                    continue
                if bus.voltage_pu < config.min_voltage_pu:
                    violations.append(
                        ConstraintViolation(
                            "undervoltage", bus.bus, bus.voltage_pu,
                            config.min_voltage_pu, config.min_voltage_pu - bus.voltage_pu,
                        )
                    )
                elif bus.voltage_pu > config.max_voltage_pu:
                    violations.append(
                        ConstraintViolation(
                            "overvoltage", bus.bus, bus.voltage_pu,
                            config.max_voltage_pu, bus.voltage_pu - config.max_voltage_pu,
                        )
                    )
            for line in lines:
                if line.loading_percent is not None and line.loading_percent > config.max_line_loading_pct:
                    violations.append(
                        ConstraintViolation(
                            "thermal_overload", line.line, line.loading_percent,
                            config.max_line_loading_pct,
                            line.loading_percent - config.max_line_loading_pct,
                        )
                    )
            for element in grid_forming_elements:
                index = int(element["index"])
                if not bool(network.gen.at[index, "in_service"]):
                    continue
                actual_kw = float(network.res_gen.at[index, "p_mw"]) * 1000
                actual_q_kvar = float(network.res_gen.at[index, "q_mvar"]) * 1000
                maximum_kw = float(element["max_kw"])
                minimum_kw = float(element["min_kw"])
                if actual_kw > maximum_kw + 1e-6:
                    violations.append(
                        ConstraintViolation(
                            "grid_forming_source_limit", index + 1, actual_kw,
                            maximum_kw, actual_kw - maximum_kw,
                        )
                    )
                elif actual_kw < minimum_kw - 1e-6:
                    violations.append(
                        ConstraintViolation(
                            "grid_forming_source_limit", index + 1, actual_kw,
                            minimum_kw, minimum_kw - actual_kw,
                        )
                    )
                inverter = element["inverter"]
                if inverter is not None:
                    q_min, q_max = inverter.reactive_bounds_kvar(actual_kw)
                else:
                    q_min = float(element.get("q_min_kvar", 0.0))
                    q_max = float(element.get("q_max_kvar", 0.0))
                if actual_q_kvar < q_min - 1e-6 or actual_q_kvar > q_max + 1e-6:
                    limit = q_min if actual_q_kvar < q_min else q_max
                    violations.append(
                        ConstraintViolation(
                            "grid_forming_reactive_limit", index + 1, actual_q_kvar,
                            limit, abs(actual_q_kvar - limit),
                        )
                    )
                if inverter is not None:
                    apparent = (actual_kw * actual_kw + actual_q_kvar * actual_q_kvar) ** 0.5
                    if apparent > inverter.apparent_power_kva + 1e-6:
                        violations.append(
                            ConstraintViolation(
                                "grid_forming_apparent_power", index + 1, apparent,
                                inverter.apparent_power_kva,
                                apparent - inverter.apparent_power_kva,
                            )
                        )
                reactive_dispatch += (_grid_forming_reactive_result(network, element, step),)
            topology_validation = controller.validate()
            snapshots.append(
                PowerFlowSnapshot(
                    step=step,
                    buses=buses,
                    lines=lines,
                    total_active_losses_kw=sum(line.active_loss_kw for line in lines),
                    total_reactive_losses_kvar=sum(line.reactive_loss_kvar for line in lines),
                    constraint_violations=tuple(violations),
                    topology_valid=topology_validation.valid,
                    topology_errors=topology_validation.errors,
                    topology_connected_buses=topology_validation.connected_buses,
                    topology_isolated_buses=topology_validation.isolated_buses,
                    topology_island_count=topology_validation.island_count,
                    topology_radial=topology_validation.radial,
                    switch_states=tuple(
                        (branch.switch_id, branch.switch_closed)
                        for branch in controller.branches if branch.switch_id is not None
                    ),
                    switching_cost=step_cost,
                    reactive_dispatch=reactive_dispatch,
                    grid_active_exchange_kw=grid_p_kw,
                    grid_reactive_exchange_kvar=grid_q_kvar,
                    requested_grid_import_kw=(
                        _profile_value(inputs.requested_grid_import_kw, step)
                        if inputs.requested_grid_import_kw else None
                    ),
                    requested_grid_export_kw=(
                        _profile_value(inputs.requested_grid_export_kw, step)
                        if inputs.requested_grid_export_kw else None
                    ),
                )
            )

        final = snapshots[-1]
        return NetworkResult(
            bus_voltage_pu=tuple(bus.voltage_pu for bus in final.buses),
            total_losses_kw=final.total_active_losses_kw,
            constraint_violations=tuple(item.excess for item in final.constraint_violations),
            snapshots=tuple(snapshots),
        )
