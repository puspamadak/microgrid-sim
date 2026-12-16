"""Configurable rule-based EMS implementing the common EMS controller contract."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Literal

from gridtwin.ems.base import EMSContext, EMSDecision, EMSController
from gridtwin.ems.coordinated_dispatch import (
    CoordinatedDispatchRequest,
    LoadDispatchSetpoint,
)

RuleBasedPolicy = Literal[
    "renewable_first",
    "battery_reserve_first",
    "cost_aware_grid",
    "islanded_emergency",
    "voltage_support",
]


@dataclass(frozen=True)
class RuleBasedEMSConfig:
    """Thresholds and policy used by the shared rule-based strategy."""

    policy: RuleBasedPolicy = "renewable_first"
    battery_reserve_soc: float = 0.2
    voltage_support_low_pu: float = 0.95
    voltage_support_high_pu: float = 1.05
    line_loading_limit_percent: float = 100.0
    restoration_fraction_per_step: float = 0.25
    emergency_curtailment_fraction: float = 0.1
    battery_wear_cost_per_kwh: float = 0.0

    def __post_init__(self) -> None:
        if self.policy not in (
            "renewable_first",
            "battery_reserve_first",
            "cost_aware_grid",
            "islanded_emergency",
            "voltage_support",
        ):
            raise ValueError(f"unsupported rule-based EMS policy: {self.policy}")
        if not 0 <= self.battery_reserve_soc <= 1:
            raise ValueError("battery_reserve_soc must be in [0, 1]")
        if not 0 < self.voltage_support_low_pu < self.voltage_support_high_pu:
            raise ValueError("voltage support limits must be positive and ordered")
        if not isfinite(self.line_loading_limit_percent) or self.line_loading_limit_percent <= 0:
            raise ValueError("line_loading_limit_percent must be finite and positive")
        if not 0 < self.restoration_fraction_per_step <= 1:
            raise ValueError("restoration_fraction_per_step must be in (0, 1]")
        if not 0 < self.emergency_curtailment_fraction <= 1:
            raise ValueError("emergency_curtailment_fraction must be in (0, 1]")
        if not isfinite(self.battery_wear_cost_per_kwh) or self.battery_wear_cost_per_kwh < 0:
            raise ValueError("battery_wear_cost_per_kwh must be finite and nonnegative")


class RuleBasedEMS(EMSController):
    """Resolve renewable, storage, grid, load, and reactive setpoints in rule order.

    Rule order: clip generation to availability and storage to its feasible
    SOC/ramp bounds; respond to measured network violations; dispatch renewable
    power first; use grid/battery according to policy; rely on the common
    coordinator for weighted shedding and restoration; then request bounded
    reactive support. Active-power choices are never changed by a later
    reactive rule.
    """

    def __init__(self, config: RuleBasedEMSConfig = RuleBasedEMSConfig()) -> None:
        self.config = config
        self._interrupted_hours: dict[str, float] = {}

    def dispatch(self, context: EMSContext) -> EMSDecision:
        rules: list[str] = ["safety: renewable and storage capability bounds"]
        pv_kw = max(0.0, context.pv_available_kw)
        wind_kw = max(0.0, context.wind_available_kw)
        loads = self._restore_one_load(context)
        violations = context.network.constraint_violations
        thermal_violation = any(
            item.kind in ("thermal", "thermal_overload") for item in violations
        ) or any(
            loading > self.config.line_loading_limit_percent
            for _, loading in context.network.line_loading_percent
        )
        undervoltage = any(item.kind == "undervoltage" for item in violations) or any(
            voltage < self.config.voltage_support_low_pu
            for _, voltage in context.network.bus_voltages_pu
        )
        overvoltage = any(item.kind == "overvoltage" for item in violations) or any(
            voltage > self.config.voltage_support_high_pu
            for _, voltage in context.network.bus_voltages_pu
        )
        if thermal_violation or undervoltage:
            load_specs = {spec.id: spec for spec in context.load_specs}
            candidates = sorted(
                range(len(loads)),
                key=lambda index: (
                    load_specs[loads[index].load_id].priority_weight
                    if loads[index].load_id in load_specs
                    else 0.0,
                    loads[index].load_id,
                ),
            )
            for index in candidates:
                load = loads[index]
                spec = load_specs.get(load.load_id)
                if spec is None or not spec.interruptible:
                    continue
                floor = spec.min_served_fraction
                served = max(floor, load.served_fraction - self.config.restoration_fraction_per_step)
                if served < load.served_fraction:
                    loads = (
                        *loads[:index],
                        LoadDispatchSetpoint(
                            load.load_id,
                            load.demand_active_kw,
                            load.demand_reactive_kvar,
                            served,
                        ),
                        *loads[index + 1 :],
                    )
                    rules.append("network: shed lower-priority load for thermal/undervoltage violation")
                    break
        if overvoltage:
            retained_fraction = 1.0 - self.config.emergency_curtailment_fraction
            pv_kw *= retained_fraction
            wind_kw *= retained_fraction
            rules.append("network: curtail renewable output for measured overvoltage")
        load_kw = sum(load.demand_active_kw * load.served_fraction for load in loads)
        surplus = max(0.0, pv_kw + wind_kw - load_kw)
        deficit = max(0.0, load_kw - pv_kw - wind_kw)
        battery_kw = 0.0
        battery_min_kw = 0.0
        battery_max_kw = 0.0
        if context.battery is not None and context.battery_soc is not None:
            battery_min_kw, battery_max_kw = context.battery.feasible_power_bounds_kw(
                soc=context.battery_soc,
                timestep_hours=context.timestep_hours,
                previous_power_kw=(
                    context.previous_dispatch.battery_active_kw
                    if context.previous_dispatch is not None
                    else None
                ),
            )
            battery_min_kw = max(battery_min_kw, -context.battery.max_charge_power_kw)
            battery_max_kw = min(battery_max_kw, context.battery.max_discharge_power_kw)
        rules.append("network: prioritize support for measured voltage and thermal violations")

        policy = self.config.policy
        grid_connected = context.grid_available
        use_grid_first = policy in ("battery_reserve_first", "cost_aware_grid")
        if policy == "cost_aware_grid" and grid_connected:
            use_grid_first = (
                context.grid_import_price_per_kwh <= self.config.battery_wear_cost_per_kwh
            )

        grid_import = 0.0
        grid_export = 0.0
        conventional_generator_kw = 0.0
        if surplus > 0.0:
            charge_kw = min(surplus, max(0.0, -battery_min_kw))
            if charge_kw > 0:
                battery_kw = -charge_kw
                rules.append("storage: charge from renewable surplus within SOC and ramp bounds")
            remaining_surplus = max(0.0, surplus - charge_kw)
            if grid_connected:
                grid_export = min(remaining_surplus, context.grid_export_limit_kw)
                if grid_export:
                    rules.append("grid: export remaining renewable surplus within limit")
        elif deficit > 0.0:
            if grid_connected and use_grid_first:
                grid_import = min(deficit, context.grid_import_limit_kw)
                deficit = max(0.0, deficit - grid_import)
                if grid_import:
                    rules.append("grid: serve deficit before storage per configured policy")
            generator = context.conventional_generator
            generator_cost = (
                generator.marginal_cost_per_kwh
                + generator.emissions_kg_per_kwh * context.carbon_price_per_kg
                if generator is not None
                else float("inf")
            )
            use_generator = (
                generator is not None
                and (
                    not grid_connected
                    or generator_cost <= context.grid_import_price_per_kwh
                )
            )
            if deficit > 0 and use_generator:
                conventional_generator_kw = min(
                    deficit, context.generator_available_kw
                )
                deficit = max(0.0, deficit - conventional_generator_kw)
                if conventional_generator_kw > 0:
                    rules.append("generation: dispatch conventional unit within limits")
            if context.battery is not None and context.battery_soc is not None:
                reserve = self.config.battery_reserve_soc
                if policy == "islanded_emergency" and not grid_connected:
                    reserve = context.battery.min_soc
                if policy == "cost_aware_grid" and grid_connected:
                    if context.grid_import_price_per_kwh <= self.config.battery_wear_cost_per_kwh:
                        reserve = context.battery.min_soc
                discharge_ceiling = battery_max_kw
                reserve_power = max(
                    0.0,
                    (context.battery_soc - reserve)
                    * context.battery.capacity_kwh
                    * context.battery.discharge_efficiency
                    / context.timestep_hours,
                )
                discharge_ceiling = min(discharge_ceiling, reserve_power)
                if policy == "islanded_emergency" and not grid_connected:
                    discharge_ceiling = battery_max_kw
                battery_kw = min(deficit, discharge_ceiling)
                deficit = max(0.0, deficit - battery_kw)
                if battery_kw > 0:
                    rules.append("storage: discharge to cover deficit subject to reserve policy")
            if grid_connected and not use_grid_first:
                grid_import = min(deficit, context.grid_import_limit_kw)
                deficit = max(0.0, deficit - grid_import)
                if grid_import:
                    rules.append("grid: import residual deficit within limit")
            if deficit > 0 and not use_generator and generator is not None:
                conventional_generator_kw = min(
                    deficit, context.generator_available_kw
                )
                deficit = max(0.0, deficit - conventional_generator_kw)
                if conventional_generator_kw > 0:
                    rules.append("generation: dispatch conventional unit after lower-cost supply")
            elif grid_connected and use_grid_first:
                additional = min(deficit, max(0.0, context.grid_import_limit_kw - grid_import))
                grid_import += additional
                deficit = max(0.0, deficit - additional)
            if deficit > 1e-9:
                rules.append("loads: coordinator applies weighted shedding after available supply")

        if not grid_connected:
            grid_import = 0.0
            grid_export = 0.0
            rules.append("mode: islanded; utility import/export disabled")

        # A previous dispatch may have left loads curtailed. Restore one load
        # at a time, highest priority first, subject to the configured increment.
        if loads != context.loads and not (thermal_violation or undervoltage or overvoltage):
            rules.append("loads: incrementally restore highest-priority eligible load")

        min_voltage = min(
            (voltage for _, voltage in context.network.bus_voltages_pu),
            default=None,
        )
        max_voltage = max(
            (voltage for _, voltage in context.network.bus_voltages_pu),
            default=None,
        )
        statcom_q = 0.0
        if context.statcoms:
            for statcom in context.statcoms:
                voltage_at_bus = dict(context.network.bus_voltages_pu).get(statcom.bus)
                if voltage_at_bus is None:
                    requested_q = statcom.q_setpoint_kvar
                elif voltage_at_bus < self.config.voltage_support_low_pu:
                    requested_q = statcom.effective_max_q_kvar
                elif voltage_at_bus > self.config.voltage_support_high_pu:
                    requested_q = statcom.effective_min_q_kvar
                else:
                    requested_q = statcom.q_setpoint_kvar
                statcom_q += statcom.resolve_setpoint(
                    requested_q_kvar=requested_q,
                    bus_voltage_pu=voltage_at_bus,
                    timestep_hours=context.timestep_hours,
                ).applied_q_kvar
            if min_voltage is not None and min_voltage < self.config.voltage_support_low_pu:
                rules.append("reactive: inject STATCOM support for undervoltage")
            elif max_voltage is not None and max_voltage > self.config.voltage_support_high_pu:
                rules.append("reactive: absorb STATCOM vars for overvoltage")
            else:
                rules.append("reactive: apply configured STATCOM setpoint")

        if thermal_violation:
            rules.append("network: thermal overload reported; coordinator/network validator must redispatch")
        return EMSDecision(
            dispatch=CoordinatedDispatchRequest(
                pv_active_kw=pv_kw,
                pv_available_kw=context.pv_available_kw,
                pv_reactive_kvar=context.pv_available_reactive_kvar,
                wind_active_kw=wind_kw,
                wind_available_kw=context.wind_available_kw,
                wind_reactive_kvar=context.wind_available_reactive_kvar,
                battery_active_kw=battery_kw,
                battery_reactive_kvar=context.battery_requested_reactive_kvar,
                conventional_generator_kw=conventional_generator_kw,
                conventional_generator_available_kw=context.generator_available_kw,
                conventional_generator_reactive_kvar=(
                    context.conventional_generator.reactive_power_kvar
                    if conventional_generator_kw > 0
                    and context.conventional_generator is not None
                    else 0.0
                ),
                battery_available_discharge_kw=max(0.0, battery_max_kw),
                battery_available_charge_kw=max(0.0, -battery_min_kw),
                grid_import_kw=grid_import,
                grid_export_kw=grid_export,
                grid_import_limit_kw=context.grid_import_limit_kw if grid_connected else 0.0,
                grid_export_limit_kw=context.grid_export_limit_kw if grid_connected else 0.0,
                statcom_reactive_kvar=statcom_q,
                loads=loads,
            ),
            rules_applied=tuple(rules),
        )

    def _restore_one_load(self, context: EMSContext) -> tuple[LoadDispatchSetpoint, ...]:
        previous = (
            {load.load_id: load.served_fraction for load in context.previous_dispatch.loads}
            if context.previous_dispatch is not None
            else {}
        )
        loads = list(context.loads)
        load_specs = {spec.id: spec for spec in context.load_specs}
        for load in loads:
            fraction = previous.get(load.load_id, load.served_fraction)
            if fraction < 1.0 - 1e-9:
                self._interrupted_hours[load.load_id] = (
                    self._interrupted_hours.get(load.load_id, 0.0)
                    + context.timestep_hours
                )
            else:
                self._interrupted_hours.pop(load.load_id, None)
        for index in sorted(
            range(len(loads)),
            key=lambda item: (
                0
                if (
                    load_specs.get(loads[item].load_id) is not None
                    and load_specs[loads[item].load_id].max_interruption_duration_hours
                    is not None
                    and self._interrupted_hours.get(loads[item].load_id, 0.0)
                    >= load_specs[loads[item].load_id].max_interruption_duration_hours
                )
                else 1,
                -next(
                    (spec.priority_weight for spec in context.load_specs
                     if spec.id == loads[item].load_id),
                    0.0,
                ),
                loads[item].load_id,
            ),
        ):
            load = loads[index]
            fraction = previous.get(load.load_id, load.served_fraction)
            if fraction >= 1.0 - 1e-9:
                continue
            spec = next(
                (item for item in context.load_specs if item.id == load.load_id),
                None,
            )
            if spec is not None and spec.recovery_delay_hours is not None:
                elapsed = self._interrupted_hours.get(load.load_id, 0.0)
                if elapsed < spec.recovery_delay_hours:
                    continue
            next_fraction = min(
                1.0,
                fraction + self.config.restoration_fraction_per_step,
            )
            loads[index] = LoadDispatchSetpoint(
                load.load_id,
                load.demand_active_kw,
                load.demand_reactive_kvar,
                next_fraction,
            )
            break
        return tuple(loads)
