"""Steady-state AC simulation for code-built custom distribution networks."""

from __future__ import annotations

from math import pi, sqrt

from gridtwin.components.reactive import InverterReactiveDevice
from gridtwin.network.base import (
    BusResult,
    ConstraintViolation,
    LineResult,
    NetworkResult,
    PowerFlowConvergenceError,
    PowerFlowSnapshot,
    _finite_measurement,
)
from gridtwin.network.branch_metrics import (
    branch_current_metrics,
    with_relative_current_utilization,
)
from gridtwin.network.custom import CustomNetwork
from gridtwin.network.reactive_solver import (
    InverterElement,
    create_statcom_element,
    solve_step_with_reactive_control,
    validate_statcom_buses,
)


def _at(profile: tuple[float, ...], step: int) -> float:
    return profile[0] if len(profile) == 1 else profile[step]


def _on(switching_profile: tuple[bool, ...], step: int) -> bool:
    return switching_profile[0] if len(switching_profile) == 1 else switching_profile[step]


def _impedance_shunt_power(
    *,
    rated_voltage_kv: float,
    resistance_ohm: float,
    inductance_h: float,
    capacitance_f: float,
    frequency_hz: float,
) -> tuple[float, float]:
    """Return balanced three-phase R/RL/RLC shunt P/Q in kW/kvar at rated voltage."""

    omega = 2 * pi * frequency_hz
    reactance_ohm = omega * inductance_h
    if capacitance_f > 0:
        reactance_ohm -= 1.0 / (omega * capacitance_f)
    impedance_real = resistance_ohm
    impedance_imaginary = reactance_ohm
    denominator = impedance_real * impedance_real + impedance_imaginary * impedance_imaginary
    if denominator <= 0:
        raise ValueError("R/RL/RLC impedance is singular")
    conductance = impedance_real / denominator
    susceptance = -impedance_imaginary / denominator
    voltage_phase_kv = rated_voltage_kv / sqrt(3)
    active_kw = 3.0 * voltage_phase_kv * voltage_phase_kv * conductance
    reactive_kvar = -3.0 * voltage_phase_kv * voltage_phase_kv * susceptance
    return active_kw, reactive_kvar


class CustomNetworkSimulator:
    """Solve custom network snapshots with pandapower; units are converted at this boundary."""

    def simulate(self, config: CustomNetwork) -> NetworkResult:
        import pandapower as pp
        from pandapower.powerflow import LoadflowNotConverged

        network = pp.create_empty_network(sn_mva=config.base_power_mva)
        for bus in config.buses:
            pp.create_bus(
                network,
                vn_kv=bus.nominal_voltage_kv,
                name=bus.name,
                index=bus.bus_id - 1,
            )
        pp.create_ext_grid(
            network,
            bus=config.external_grid_bus - 1,
            vm_pu=config.external_grid_voltage_pu,
            va_degree=config.external_grid_angle_degree,
        )
        for line in config.lines:
            pp.create_line_from_parameters(
                network,
                from_bus=line.from_bus - 1,
                to_bus=line.to_bus - 1,
                length_km=line.length_km,
                r_ohm_per_km=line.resistance_ohm_per_km,
                x_ohm_per_km=line.reactance_ohm_per_km,
                c_nf_per_km=0.0,
                max_i_ka=line.max_current_ka,
                name=f"line-{line.line_id}",
            )
        loads = []
        for load in config.loads:
            if load.load_type == "P":
                loads.append(
                    pp.create_load(network, bus=load.bus - 1, p_mw=0.0, q_mvar=0.0, name=load.name)
                )
            else:
                rated_voltage = load.rated_voltage_kv
                if rated_voltage is None:
                    raise ValueError("impedance load is missing rated_voltage_kv")
                loads.append(
                    pp.create_shunt(
                        network,
                        bus=load.bus - 1,
                        p_mw=0.0,
                        q_mvar=0.0,
                        name=load.name,
                    )
                )
        generator_elements = tuple(
            InverterElement(
                key=f"gen_{idx}",
                table="sgen",
                index=int(pp.create_sgen(network, bus=generator.bus - 1, p_mw=0.0, q_mvar=0.0, name=generator.name)),
                device=InverterReactiveDevice(
                    device_id=generator.name,
                    device_kind="wind" if generator.technology == "wind" else "pv",
                    bus=generator.bus,
                    inverter=generator.inverter,
                    control_mode=generator.reactive_control_mode,
                    q_setpoint_kvar=generator.reactive_power_kvar[0],
                    target_power_factor=generator.target_power_factor,
                    reactive_injection_sign=generator.reactive_injection_sign,
                    volt_var_curve=generator.volt_var_curve,
                ),
                active_profile_kw=generator.active_power_kw,
                reactive_profile_kvar=generator.reactive_power_kvar,
                switching_profile=generator.switching_profile,
                legacy_unconstrained_q=(
                    generator.inverter is None
                    and generator.reactive_control_mode == "unity"
                    and any(abs(value) > 1e-9 for value in generator.reactive_power_kvar)
                ),
            )
            for idx, generator in enumerate(config.generators)
        )
        battery_elements = tuple(
            InverterElement(
                key=f"battery_{idx}",
                table="storage",
                index=int(
                    pp.create_storage(
                        network,
                        bus=battery.bus - 1,
                        p_mw=0.0,
                        max_e_mwh=battery.capacity_kwh / 1000,
                        soc_percent=battery.initial_soc * 100,
                        name=battery.name,
                    )
                ),
                device=InverterReactiveDevice(
                    device_id=battery.name,
                    device_kind="battery",
                    bus=battery.bus,
                    inverter=battery.inverter,
                    control_mode=battery.reactive_control_mode,
                    q_setpoint_kvar=battery.reactive_power_kvar[0],
                    volt_var_curve=battery.volt_var_curve,
                    allow_negative_active=True,
                ),
                active_profile_kw=battery.injection_kw,
                reactive_profile_kvar=battery.reactive_power_kvar,
            )
            for idx, battery in enumerate(config.batteries)
        )
        statcom_specs = tuple(item.to_spec() for item in config.statcoms)
        validate_statcom_buses(statcom_specs)
        statcom_elements = tuple(
            create_statcom_element(
                pp,
                network,
                key=f"statcom_{idx}",
                spec=spec,
                q_profile_kvar=item.reactive_power_kvar,
            )
            for idx, (item, spec) in enumerate(zip(config.statcoms, statcom_specs))
        )
        inverter_elements = generator_elements + battery_elements
        previous_statcom_q: dict[str, float] = {}

        snapshots: list[PowerFlowSnapshot] = []
        for step in range(config.time_steps):
            for index, item in zip(loads, config.loads):
                if not _on(item.switching_profile, step):
                    if item.load_type == "P":
                        network.load.at[index, "p_mw"] = 0.0
                        network.load.at[index, "q_mvar"] = 0.0
                    else:
                        network.shunt.at[index, "p_mw"] = 0.0
                        network.shunt.at[index, "q_mvar"] = 0.0
                elif item.load_type == "P":
                    network.load.at[index, "p_mw"] = _at(item.active_power_kw, step) / 1000
                    network.load.at[index, "q_mvar"] = _at(item.reactive_power_kvar, step) / 1000
                else:
                    if item.rated_voltage_kv is None:
                        raise ValueError("impedance load is missing rated_voltage_kv")
                    p_kw, q_kvar = _impedance_shunt_power(
                        rated_voltage_kv=item.rated_voltage_kv,
                        resistance_ohm=item.resistance_ohm,
                        inductance_h=item.inductance_h,
                        capacitance_f=item.capacitance_f,
                        frequency_hz=item.frequency_hz,
                    )
                    network.shunt.at[index, "p_mw"] = p_kw / 1000
                    network.shunt.at[index, "q_mvar"] = q_kvar / 1000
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
            lines = with_relative_current_utilization(tuple(
                LineResult(
                    line=position + 1,
                    from_bus=config.lines[position].from_bus,
                    to_bus=config.lines[position].to_bus,
                    in_service=bool(network.line.at[index, "in_service"]),
                    active_loss_kw=float(row.pl_mw) * 1000,
                    reactive_loss_kvar=float(row.ql_mvar) * 1000,
                    **branch_current_metrics(
                        _finite_measurement(row.i_from_ka),
                        _finite_measurement(row.i_to_ka),
                        config.lines[position].max_current_ka,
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
                for position, (index, row) in enumerate(network.res_line.iterrows())
            ))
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
