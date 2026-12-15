"""Steady-state AC simulation for code-built custom distribution networks."""

from __future__ import annotations

from math import isfinite

from gridtwin.network.base import (
    BusResult,
    ConstraintViolation,
    LineResult,
    NetworkResult,
    PowerFlowConvergenceError,
    PowerFlowSnapshot,
)
from gridtwin.network.custom import CustomNetwork


def _at(profile: tuple[float, ...], step: int) -> float:
    return profile[0] if len(profile) == 1 else profile[step]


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
        loads = [
            pp.create_load(network, bus=load.bus - 1, p_mw=0.0, q_mvar=0.0, name=load.name)
            for load in config.loads
        ]
        generators = [
            pp.create_sgen(network, bus=generator.bus - 1, p_mw=0.0, q_mvar=0.0, name=generator.name)
            for generator in config.generators
        ]
        batteries = [
            pp.create_storage(
                network,
                bus=battery.bus - 1,
                p_mw=0.0,
                max_e_mwh=battery.capacity_kwh / 1000,
                soc_percent=battery.initial_soc * 100,
                name=battery.name,
            )
            for battery in config.batteries
        ]
        statcoms = [
            pp.create_sgen(network, bus=item.bus - 1, p_mw=0.0, q_mvar=0.0, name=item.name)
            for item in config.statcoms
        ]

        snapshots = []
        for step in range(config.time_steps):
            for index, item in zip(loads, config.loads):
                network.load.at[index, "p_mw"] = _at(item.active_power_kw, step) / 1000
                network.load.at[index, "q_mvar"] = _at(item.reactive_power_kvar, step) / 1000
            for index, item in zip(generators, config.generators):
                network.sgen.at[index, "p_mw"] = _at(item.active_power_kw, step) / 1000
                network.sgen.at[index, "q_mvar"] = _at(item.reactive_power_kvar, step) / 1000
            for index, item in zip(batteries, config.batteries):
                network.storage.at[index, "p_mw"] = -_at(item.injection_kw, step) / 1000
            for index, item in zip(statcoms, config.statcoms):
                network.sgen.at[index, "q_mvar"] = _at(item.reactive_power_kvar, step) / 1000
            try:
                pp.runpp(
                    network,
                    algorithm=config.algorithm,
                    max_iteration=config.max_iterations,
                    tolerance_mva=config.tolerance_mva,
                    calculate_voltage_angles=True,
                    init="flat",
                )
            except LoadflowNotConverged as error:
                raise PowerFlowConvergenceError(step, str(error)) from error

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
                    line=position + 1,
                    from_bus=config.lines[position].from_bus,
                    to_bus=config.lines[position].to_bus,
                    in_service=bool(network.line.at[index, "in_service"]),
                    active_loss_kw=float(row.pl_mw) * 1000,
                    reactive_loss_kvar=float(row.ql_mvar) * 1000,
                    loading_percent=(
                        float(row.loading_percent) if isfinite(float(row.loading_percent)) else None
                    ),
                )
                for position, (index, row) in enumerate(network.res_line.iterrows())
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
                )
            )

        final = snapshots[-1]
        return NetworkResult(
            bus_voltage_pu=tuple(bus.voltage_pu for bus in final.buses),
            total_losses_kw=final.total_active_losses_kw,
            constraint_violations=tuple(item.excess for item in final.constraint_violations),
            snapshots=tuple(snapshots),
        )
