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

        snapshots: list[PowerFlowSnapshot] = []
        for step in range(config.time_steps):
            step_cost = 0.0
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
                    voltage_pu=float(row.vm_pu),
                    voltage_angle_degree=float(row.va_degree),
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
            snapshots.append(
                PowerFlowSnapshot(
                    step=step,
                    buses=buses,
                    lines=lines,
                    total_active_losses_kw=sum(line.active_loss_kw for line in lines),
                    total_reactive_losses_kvar=sum(line.reactive_loss_kvar for line in lines),
                    constraint_violations=tuple(violations),
                    topology_valid=controller.validate().valid,
                    topology_errors=controller.validate().errors,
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
