"""Steady-state AC power-flow execution using pandapower."""

from __future__ import annotations

from math import isfinite
from typing import TYPE_CHECKING

from gridtwin.network.base import (
    BusResult,
    ConstraintViolation,
    LineResult,
    NetworkInput,
    NetworkResult,
    PowerFlowConvergenceError,
    PowerFlowSnapshot,
)
from gridtwin.network.validation import _profile_value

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
        original_load_p_mw = network.load.p_mw.copy()
        original_load_q_mvar = network.load.q_mvar.copy()
        input_loads = []
        for bus, load_kw in inputs.bus_load_kw:
            input_loads.append(
                pp.create_load(network, bus=bus - 1, p_mw=load_kw / 1000, q_mvar=0.0)
            )
        for bus, power_kw in inputs.der_generation_kw:
            pp.create_sgen(network, bus=bus - 1, p_mw=power_kw / 1000, q_mvar=0.0)
        pv_generators = [
            pp.create_sgen(network, bus=asset.bus - 1, p_mw=0.0, q_mvar=0.0)
            for asset in config.pv
        ]
        wind_generators = [
            pp.create_sgen(network, bus=asset.bus - 1, p_mw=0.0, q_mvar=0.0)
            for asset in config.wind
        ]
        batteries = [
            pp.create_storage(
                network,
                bus=asset.bus - 1,
                p_mw=0.0,
                max_e_mwh=asset.capacity_kwh / 1000,
                soc_percent=asset.initial_soc * 100,
            )
            for asset in config.batteries
        ]
        statcoms = [
            pp.create_sgen(network, bus=asset.bus - 1, p_mw=0.0, q_mvar=0.0)
            for asset in config.statcoms
        ]

        snapshots = []
        for step in range(config.time_steps):
            scale = _profile_value(config.load_scale, step)
            network.load.loc[original_load_p_mw.index, "p_mw"] = original_load_p_mw * scale
            network.load.loc[original_load_q_mvar.index, "q_mvar"] = original_load_q_mvar * scale
            for index, (_, load_kw) in zip(input_loads, inputs.bus_load_kw):
                network.load.at[index, "p_mw"] = load_kw / 1000 * scale
            for index, asset in zip(pv_generators, config.pv):
                network.sgen.at[index, "p_mw"] = _profile_value(asset.generation_kw, step) / 1000
            for index, asset in zip(wind_generators, config.wind):
                network.sgen.at[index, "p_mw"] = _profile_value(asset.generation_kw, step) / 1000
            for index, asset in zip(batteries, config.batteries):
                network.storage.at[index, "p_mw"] = -_profile_value(asset.injection_kw, step) / 1000
            for index, asset in zip(statcoms, config.statcoms):
                network.sgen.at[index, "q_mvar"] = _profile_value(asset.q_injection_kvar, step) / 1000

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
                )
            )

        final = snapshots[-1]
        return NetworkResult(
            bus_voltage_pu=tuple(bus.voltage_pu for bus in final.buses),
            total_losses_kw=final.total_active_losses_kw,
            constraint_violations=tuple(item.excess for item in final.constraint_violations),
            snapshots=tuple(snapshots),
        )
