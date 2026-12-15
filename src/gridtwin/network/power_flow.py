"""Steady-state AC power-flow execution using pandapower."""

from __future__ import annotations

from math import isfinite
from typing import TYPE_CHECKING

from gridtwin.components.reactive import InverterReactiveDevice
from gridtwin.network.base import (
    BusResult,
    ConstraintViolation,
    LineResult,
    NetworkInput,
    NetworkResult,
    PowerFlowConvergenceError,
    PowerFlowSnapshot,
)
from gridtwin.network.reactive_solver import (
    InverterElement,
    create_statcom_element,
    solve_step_with_reactive_control,
    validate_statcom_buses,
)
from gridtwin.network.validation import _profile_value
from gridtwin.network.topology import (
    SwitchAction,
    SwitchingController,
    SwitchingOperationError,
    ieee33_topology,
)
from gridtwin.core.operating import FaultEvent, OperatingModeError

if TYPE_CHECKING:
    from gridtwin.network.ieee33 import IEEE33Config


class PandapowerIEEE33Simulator:
    """Run AC power flow against fresh copies of pandapower's standard case33bw."""

    def simulate(self, inputs: NetworkInput, config: IEEE33Config) -> NetworkResult:
        import pandapower as pp
        import pandapower.networks as pn
        from pandapower.powerflow import LoadflowNotConverged

        network = pn.case33bw()
        for line, rating_ka in config.line_ratings_ka:
            network.line.at[line - 1, "max_i_ka"] = rating_ka
        topology = ieee33_topology(tuple(
            (int(row.from_bus) + 1, int(row.to_bus) + 1, float(row.r_ohm_per_km * row.length_km),
             float(row.x_ohm_per_km * row.length_km), float(row.max_i_ka), bool(row.in_service))
            for _, row in network.line.iterrows()
        ))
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
        input_loads = []
        for bus, load_kw in inputs.bus_load_kw:
            input_loads.append(
                pp.create_load(network, bus=bus - 1, p_mw=load_kw / 1000, q_mvar=0.0)
            )
        for bus, power_kw in inputs.der_generation_kw:
            pp.create_sgen(network, bus=bus - 1, p_mw=power_kw / 1000, q_mvar=0.0)
        pv_elements = tuple(
            InverterElement(
                key=f"pv_{idx}",
                table="sgen",
                index=int(pp.create_sgen(network, bus=asset.bus - 1, p_mw=0.0, q_mvar=0.0)),
                device=InverterReactiveDevice(
                    device_id=f"{asset.id}_{idx}",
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
                    device_id=f"{asset.id}_{idx}",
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
                    device_id=f"{asset.id}_{idx}",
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
        grid_forming_elements: list[dict[str, object]] = []
        for asset in config.pv:
            if asset.grid_forming:
                maximum = asset.rated_power_kw or max(asset.generation_kw)
                if maximum > 0:
                    gen_index = pp.create_gen(
                        network, bus=asset.bus - 1, p_mw=asset.generation_kw[0] / 1000,
                        vm_pu=1.0, slack=False, min_p_mw=0.0, max_p_mw=maximum / 1000,
                    )
                    grid_forming_elements.append(
                        {"kind": "pv", "index": int(gen_index), "profile": asset.generation_kw,
                         "max_kw": maximum, "min_kw": 0.0, "bus": asset.bus}
                    )
        for asset in config.wind:
            if asset.grid_forming:
                maximum = asset.rated_power_kw or max(asset.generation_kw)
                if maximum > 0:
                    gen_index = pp.create_gen(
                        network, bus=asset.bus - 1, p_mw=asset.generation_kw[0] / 1000,
                        vm_pu=1.0, slack=False, min_p_mw=0.0, max_p_mw=maximum / 1000,
                    )
                    grid_forming_elements.append(
                        {"kind": "wind", "index": int(gen_index), "profile": asset.generation_kw,
                         "max_kw": maximum, "min_kw": 0.0, "bus": asset.bus}
                    )
        for asset in config.batteries:
            if asset.grid_forming:
                max_discharge = asset.max_discharge_power_kw or max(
                    1.0, max((value for value in asset.injection_kw if value > 0), default=0.0)
                )
                max_charge = asset.max_charge_power_kw or max(
                    1.0, max((-value for value in asset.injection_kw if value < 0), default=0.0)
                )
                gen_index = pp.create_gen(
                    network, bus=asset.bus - 1, p_mw=asset.injection_kw[0] / 1000,
                    vm_pu=1.0, slack=False, min_p_mw=-max_charge / 1000,
                    max_p_mw=max_discharge / 1000,
                )
                grid_forming_elements.append(
                    {"kind": "battery", "index": int(gen_index), "profile": asset.injection_kw,
                     "max_kw": max_discharge, "min_kw": -max_charge,
                     "bus": asset.bus, "min_soc": asset.min_soc,
                     "initial_soc": asset.initial_soc,
                     "soc_profile": asset.state_of_charge_profile}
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
                        and int(element["bus"]) not in faulted_buses
                        and soc > float(element["min_soc"]) + 1e-9
                        and float(element["max_kw"]) > 0
                    )
                else:
                    available = (
                        kind not in faulted_generators
                        and int(element["bus"]) not in faulted_buses
                        and power_kw > 0
                    )
                network.gen.at[index, "in_service"] = available
                network.gen.at[index, "p_mw"] = power_kw / 1000
                network.gen.at[index, "slack"] = False
                if available:
                    active_formers.append(index)
            for element in inverter_elements:
                kind = element.key.split("_")[0]
                if kind in faulted_generators:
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
            grid_connected = bool(_profile_value(config.grid_available, step))
            if not grid_connected:
                if not active_formers:
                    raise OperatingModeError(
                        step,
                        "utility grid is disconnected and no available grid-forming generator can establish the island",
                        tuple(snapshots),
                    )
                network.gen.at[active_formers[0], "slack"] = True
            else:
                network.gen.loc[:, "slack"] = False
            scale = _profile_value(config.load_scale, step)
            network.load.loc[original_load_p_mw.index, "p_mw"] = original_load_p_mw * scale
            network.load.loc[original_load_q_mvar.index, "q_mvar"] = original_load_q_mvar * scale
            for index, (_, load_kw) in zip(input_loads, inputs.bus_load_kw):
                network.load.at[index, "p_mw"] = load_kw / 1000 * scale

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

            buses = tuple(
                BusResult(
                    bus=int(index) + 1,
                    voltage_pu=(float(row.vm_pu) if isfinite(float(row.vm_pu)) else 0.0),
                    voltage_angle_degree=(float(row.va_degree) if isfinite(float(row.va_degree)) else 0.0),
                    in_service=bool(network.bus.at[index, "in_service"]),
                )
                for index, row in network.res_bus.iterrows()
            )
            lines = tuple(
                LineResult(
                    line=int(index) + 1,
                    from_bus=int(network.line.at[index, "from_bus"]) + 1,
                    to_bus=int(network.line.at[index, "to_bus"]) + 1,
                    in_service=bool(network.line.at[index, "in_service"]),
                    active_loss_kw=float(row.pl_mw) * 1000,
                    reactive_loss_kvar=float(row.ql_mvar) * 1000,
                    loading_percent=(
                        float(row.loading_percent) if isfinite(float(row.loading_percent)) else None
                    ),
                )
                for index, row in network.res_line.iterrows()
            )
            violations = []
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
                )
            )

        final = snapshots[-1]
        return NetworkResult(
            bus_voltage_pu=tuple(bus.voltage_pu for bus in final.buses),
            total_losses_kw=final.total_active_losses_kw,
            constraint_violations=tuple(item.excess for item in final.constraint_violations),
            snapshots=tuple(snapshots),
        )
