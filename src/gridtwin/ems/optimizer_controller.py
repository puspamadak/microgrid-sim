"""Algorithm-independent microgrid energy-management optimization problem."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Callable, Sequence

from gridtwin.components.battery import BatterySpec
from gridtwin.components.generator import ConventionalGeneratorSpec
from gridtwin.components.load import PriorityLoadSpec
from gridtwin.components.statcom import STATCOMSpec
from gridtwin.optimization.framework import (
    DecisionVariable,
    FunctionalConstraint,
    FunctionalObjective,
    VectorOptimizationProblem,
)
from gridtwin.optimization.problem import Evaluation


@dataclass(frozen=True)
class EMSOptimizationInputs:
    """Forecasts and physical limits for a discrete dispatch horizon.

    ``load_by_priority_kw`` is ordered from highest to lowest priority. Renewable
    availability and load are kW; prices and penalties are currency/kWh; SOC is a
    fraction. ``timestep_hours`` converts power setpoints to interval energy.
    """

    load_by_priority_kw: tuple[tuple[float, ...], ...]
    pv_available_kw: tuple[float, ...]
    wind_available_kw: tuple[float, ...]
    import_price_per_kwh: tuple[float, ...]
    export_price_per_kwh: tuple[float, ...]
    timestep_hours: float
    initial_soc: float
    battery: BatterySpec
    grid_import_limit_kw: float
    grid_export_limit_kw: float
    islanded: bool = False
    battery_degradation_per_kwh: float = 0.0
    curtailment_penalty_per_kwh: float = 0.0
    unserved_energy_penalty_per_kwh: float = 1000.0
    balance_tolerance_kw: float = 1e-7
    load_priority_weights: tuple[float, ...] = ()
    load_min_served_fractions: tuple[float, ...] = ()
    load_max_served_fractions: tuple[float, ...] = ()
    load_first_step_min_served_fractions: tuple[float, ...] = ()
    load_interruptible: tuple[bool, ...] = ()
    load_specs: tuple[PriorityLoadSpec, ...] = ()
    statcoms: tuple[STATCOMSpec, ...] = ()
    initial_battery_power_kw: float = 0.0
    conventional_generator: ConventionalGeneratorSpec | None = None
    generator_available_kw: tuple[float, ...] = ()
    carbon_price_per_kg: float = 0.0
    initial_generator_power_kw: float = 0.0
    network_constraint_evaluator: Callable[["EMSDispatch"], tuple[float, ...]] | None = None

    def __post_init__(self) -> None:
        horizon = len(self.pv_available_kw)
        profiles = (
            self.wind_available_kw,
            self.import_price_per_kwh,
            self.export_price_per_kwh,
        )
        if horizon == 0 or any(len(profile) != horizon for profile in profiles):
            raise ValueError("forecast profiles must have equal, nonzero length")
        if self.generator_available_kw and len(self.generator_available_kw) != horizon:
            raise ValueError("generator availability must match the forecast horizon")
        if any(
            not isfinite(value)
            or value < 0
            or (
                self.conventional_generator is not None
                and value > self.conventional_generator.capacity_kw + 1e-9
            )
            for value in self.generator_available_kw
        ):
            raise ValueError("generator availability must be within its capacity")
        if self.conventional_generator is None and any(self.generator_available_kw):
            raise ValueError("generator availability requires a configured generator")
        if not isfinite(self.carbon_price_per_kg) or self.carbon_price_per_kg < 0:
            raise ValueError("carbon_price_per_kg must be finite and nonnegative")
        if not isfinite(self.initial_generator_power_kw) or self.initial_generator_power_kw < 0:
            raise ValueError("initial_generator_power_kw must be finite and nonnegative")
        if (
            self.conventional_generator is not None
            and self.initial_generator_power_kw > self.conventional_generator.capacity_kw
        ):
            raise ValueError("initial generator power exceeds configured capacity")
        if not self.load_by_priority_kw or any(len(group) != horizon for group in self.load_by_priority_kw):
            raise ValueError("load priority profiles must match the nonzero forecast horizon")
        all_values = (
            self.pv_available_kw
            + self.wind_available_kw
            + self.import_price_per_kwh
            + self.export_price_per_kwh
            + tuple(value for group in self.load_by_priority_kw for value in group)
        )
        if any(not isfinite(value) for value in all_values):
            raise ValueError("forecast values must be finite")
        if any(value < 0 for profile in (self.pv_available_kw, self.wind_available_kw) for value in profile):
            raise ValueError("renewable availability must be nonnegative")
        if any(value < 0 for group in self.load_by_priority_kw for value in group):
            raise ValueError("load demand must be nonnegative")
        if not isfinite(self.timestep_hours) or self.timestep_hours <= 0:
            raise ValueError("timestep_hours must be finite and positive")
        if not isfinite(self.initial_battery_power_kw):
            raise ValueError("initial_battery_power_kw must be finite")
        priority_count = len(self.load_by_priority_kw)
        for name, values, expected_type in (
            ("load_priority_weights", self.load_priority_weights, float),
            ("load_min_served_fractions", self.load_min_served_fractions, float),
            ("load_max_served_fractions", self.load_max_served_fractions, float),
            (
                "load_first_step_min_served_fractions",
                self.load_first_step_min_served_fractions,
                float,
            ),
            ("load_interruptible", self.load_interruptible, bool),
        ):
            if values and len(values) != priority_count:
                raise ValueError(f"{name} must match load priority count")
        if self.load_specs:
            if len(self.load_specs) != priority_count:
                raise ValueError("load_specs must match load priority count")
        if not self.battery.min_soc <= self.initial_soc <= self.battery.max_soc:
            raise ValueError("initial_soc must be within battery SOC limits")
        if not isfinite(self.grid_import_limit_kw) or self.grid_import_limit_kw < 0:
            raise ValueError("grid_import_limit_kw must be finite and nonnegative")
        if not isfinite(self.grid_export_limit_kw) or self.grid_export_limit_kw < 0:
            raise ValueError("grid_export_limit_kw must be finite and nonnegative")
        for name, value in (
            ("battery_degradation_per_kwh", self.battery_degradation_per_kwh),
            ("curtailment_penalty_per_kwh", self.curtailment_penalty_per_kwh),
            ("unserved_energy_penalty_per_kwh", self.unserved_energy_penalty_per_kwh),
            ("balance_tolerance_kw", self.balance_tolerance_kw),
        ):
            if not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.load_priority_weights and any(
            not isfinite(value) or value < 0 for value in self.load_priority_weights
        ):
            raise ValueError("load_priority_weights must be finite and nonnegative")
        if self.load_min_served_fractions and any(
            not 0 <= value <= 1 for value in self.load_min_served_fractions
        ):
            raise ValueError("load_min_served_fractions must be between 0 and 1")
        if self.load_max_served_fractions and any(
            not 0 <= value <= 1 for value in self.load_max_served_fractions
        ):
            raise ValueError("load_max_served_fractions must be between 0 and 1")
        if self.load_first_step_min_served_fractions and any(
            not 0 <= value <= 1
            for value in self.load_first_step_min_served_fractions
        ):
            raise ValueError("load_first_step_min_served_fractions must be between 0 and 1")

    @property
    def horizon_steps(self) -> int:
        return len(self.pv_available_kw)

    @property
    def horizon_hours(self) -> float:
        return self.horizon_steps * self.timestep_hours


@dataclass(frozen=True)
class EMSDispatch:
    """Decoded power schedule; battery power is positive when discharging."""

    pv_used_kw: tuple[float, ...]
    wind_used_kw: tuple[float, ...]
    battery_power_kw: tuple[float, ...]
    battery_charge_kw: tuple[float, ...]
    battery_discharge_kw: tuple[float, ...]
    grid_import_kw: tuple[float, ...]
    grid_export_kw: tuple[float, ...]
    load_shed_by_priority_kw: tuple[tuple[float, ...], ...]
    state_of_charge: tuple[float, ...]
    pv_curtailed_kw: tuple[float, ...]
    wind_curtailed_kw: tuple[float, ...]
    statcom_q_kvar: tuple[tuple[float, ...], ...] = ()
    battery_reactive_kvar: tuple[float, ...] = ()
    conventional_generation_kw: tuple[float, ...] = ()


@dataclass(frozen=True)
class EMSNetworkMetrics:
    """Network objectives for one dispatch: active-loss kWh and voltage-deviation pu-hours."""

    active_power_losses_kwh: float
    voltage_deviation_pu_hours: float
    inequality_constraints: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        values = (
            self.active_power_losses_kwh,
            self.voltage_deviation_pu_hours,
            *self.inequality_constraints,
        )
        if any(not isfinite(value) for value in values):
            raise ValueError("network metrics and constraints must be finite")
        if self.active_power_losses_kwh < 0 or self.voltage_deviation_pu_hours < 0:
            raise ValueError("network losses and voltage deviation must be nonnegative")


class EMSOptimizationProblem:
    """Minimize operating cost while satisfying microgrid dispatch constraints.

    Positive battery power discharges; negative power charges. Each constraint
    returns a signed value, with values <= 0 considered feasible.
    """

    def __init__(self, inputs: EMSOptimizationInputs) -> None:
        self.inputs = inputs
        self._indices: list[dict[str, int | tuple[int, ...]]] = []
        self._network_constraint_cache: dict[tuple[float, ...], tuple[float, ...]] = {}
        variables: list[DecisionVariable] = []
        for timestep in range(inputs.horizon_steps):
            indices: dict[str, int | tuple[int, ...]] = {}
            for name, upper, unit in (
                ("pv_used", inputs.pv_available_kw[timestep], "kW"),
                ("wind_used", inputs.wind_available_kw[timestep], "kW"),
                ("battery_power", inputs.battery.max_discharge_power_kw, "kW"),
                ("grid_import", 0.0 if inputs.islanded else inputs.grid_import_limit_kw, "kW"),
                ("grid_export", 0.0 if inputs.islanded else inputs.grid_export_limit_kw, "kW"),
            ):
                lower = -inputs.battery.max_charge_power_kw if name == "battery_power" else 0.0
                indices[name] = len(variables)
                variables.append(DecisionVariable(f"{name}[{timestep}]", lower, upper, unit))
            shed_indices: list[int] = []
            for priority, profile in enumerate(inputs.load_by_priority_kw):
                if inputs.load_specs:
                    spec = inputs.load_specs[priority]
                    minimum = max(
                        spec.min_served_fraction,
                        inputs.load_first_step_min_served_fractions[priority]
                        if timestep == 0
                        and inputs.load_first_step_min_served_fractions
                        else 0.0,
                    )
                    maximum = spec.max_served_fraction
                    interruptible = spec.interruptible
                else:
                    minimum = (
                        inputs.load_min_served_fractions[priority]
                        if inputs.load_min_served_fractions
                        else 0.0
                    )
                    maximum = (
                        inputs.load_max_served_fractions[priority]
                        if inputs.load_max_served_fractions
                        else 1.0
                    )
                    interruptible = (
                        inputs.load_interruptible[priority]
                        if inputs.load_interruptible
                        else True
                    )
                upper_shed = profile[timestep] * (1.0 - minimum) if interruptible else 0.0
                shed_indices.append(len(variables))
                variables.append(
                    DecisionVariable(
                        f"load_shed_priority_{priority}[{timestep}]",
                        0.0,
                        upper_shed,
                        "kW",
                    )
                )
            indices["load_shed"] = tuple(shed_indices)
            if inputs.conventional_generator is not None:
                indices["conventional_generator"] = len(variables)
                generator_available = (
                    inputs.generator_available_kw[timestep]
                    if inputs.generator_available_kw
                    else inputs.conventional_generator.capacity_kw
                )
                variables.append(
                    DecisionVariable(
                        f"conventional_generator[{timestep}]",
                        0.0,
                        generator_available,
                        "kW",
                    )
                )
            statcom_indices: list[int] = []
            for statcom_index, statcom in enumerate(inputs.statcoms):
                statcom_indices.append(len(variables))
                variables.append(
                    DecisionVariable(
                        f"statcom_{statcom_index}_q[{timestep}]",
                        statcom.effective_min_q_kvar,
                        statcom.effective_max_q_kvar,
                        "kvar",
                    )
                )
            indices["statcom_q"] = tuple(statcom_indices)
            inverter = inputs.battery.inverter
            if inverter is not None:
                indices["battery_q"] = len(variables)
                variables.append(DecisionVariable(
                    f"battery_q[{timestep}]",
                    max(
                        -inverter.apparent_power_kva,
                        inverter.min_reactive_power_kvar
                        if inverter.min_reactive_power_kvar is not None
                        else -inverter.apparent_power_kva,
                    ),
                    min(
                        inverter.apparent_power_kva,
                        inverter.max_reactive_power_kvar
                        if inverter.max_reactive_power_kvar is not None
                        else inverter.apparent_power_kva,
                    ),
                    "kvar",
                ))
            generator = inputs.conventional_generator
            if generator is not None:
                previous_power = (
                    inputs.initial_generator_power_kw
                    if timestep == 0
                    else None
                )
                if generator.ramp_up_kw_per_hour is not None:
                    ramp = generator.ramp_up_kw_per_hour * inputs.timestep_hours
                    constraints.append(
                        FunctionalConstraint(
                            f"generator_ramp_up[{timestep}]",
                            lambda decision, t=timestep, prior=previous_power, limit=ramp: (
                                self._value(decision, t, "conventional_generator")
                                - (
                                    prior
                                    if t == 0
                                    else self._value(decision, t - 1, "conventional_generator")
                                )
                                - limit
                            ),
                        )
                    )
                if generator.ramp_down_kw_per_hour is not None:
                    ramp = generator.ramp_down_kw_per_hour * inputs.timestep_hours
                    constraints.append(
                        FunctionalConstraint(
                            f"generator_ramp_down[{timestep}]",
                            lambda decision, t=timestep, prior=previous_power, limit=ramp: (
                                (
                                    prior
                                    if t == 0
                                    else self._value(decision, t - 1, "conventional_generator")
                                )
                                - self._value(decision, t, "conventional_generator")
                                - limit
                            ),
                        )
                    )
            self._indices.append(indices)

        self.variables = tuple(variables)
        objectives = (FunctionalObjective("total_operating_cost", self._operating_cost),)
        constraints = self._build_constraints()
        self.objectives = objectives
        self.constraints = constraints
        self._problem = VectorOptimizationProblem(self.variables, self.objectives, self.constraints)

    @property
    def dimension(self) -> int:
        return self._problem.dimension

    @property
    def bounds(self) -> tuple[tuple[float, ...], tuple[float, ...]]:
        return self._problem.bounds

    def evaluate(self, decision: Sequence[float]) -> Evaluation:
        base = self._problem.evaluate(decision)
        evaluator = self.inputs.network_constraint_evaluator
        if evaluator is None:
            return base
        key = tuple(float(value) for value in decision)
        constraints = self._network_constraint_cache.get(key)
        if constraints is None:
            constraints = tuple(evaluator(self.decode(decision)))
            if any(not isfinite(value) for value in constraints):
                raise ValueError("AC network evaluator returned a non-finite constraint")
            self._network_constraint_cache[key] = constraints
        return Evaluation(
            base.objectives,
            (*base.inequality_constraints, *constraints),
        )

    def repair(self, decision: Sequence[float]) -> tuple[float, ...]:
        """Project a bounded candidate onto energy, SOC and grid-direction feasibility.

        Repair is deterministic and shared by every optimizer at the EMS
        boundary. If generation, grid capacity and interruptible loads cannot
        balance, the remaining signed balance violation stays visible.
        """
        vector = [float(value) for value in decision]
        lower_bounds, upper_bounds = self.bounds
        if (
            len(vector) != self.dimension
            or any(not isfinite(value) for value in vector)
            or any(
                value < lower or value > upper
                for value, lower, upper in zip(vector, lower_bounds, upper_bounds)
            )
        ):
            raise ValueError("repair decision must be finite and within problem bounds")
        inputs = self.inputs
        soc = inputs.initial_soc
        previous_battery_power = inputs.initial_battery_power_kw
        for t in range(inputs.horizon_steps):
            # Enforce battery energy feasibility sequentially.
            p_index = int(self._indices[t]["battery_power"])
            p_min, p_max = inputs.battery.feasible_power_bounds_kw(
                soc=soc,
                timestep_hours=inputs.timestep_hours,
                previous_power_kw=previous_battery_power,
            )
            vector[p_index] = min(p_max, max(p_min, vector[p_index]))
            power = vector[p_index]
            soc = inputs.battery.energy_after_self_discharge_kwh(
                soc * inputs.battery.capacity_kwh,
                inputs.timestep_hours,
            ) / inputs.battery.capacity_kwh
            soc_after_self_discharge = soc
            if inputs.battery.inverter is not None:
                q_index = int(self._indices[t]["battery_q"])
                q_min, q_max = inputs.battery.inverter.reactive_bounds_kvar(power)
                vector[q_index] = min(q_max, max(q_min, vector[q_index]))
            generator_upper = 0.0
            if inputs.conventional_generator is not None:
                index = int(self._indices[t]["conventional_generator"])
                available = (
                    inputs.generator_available_kw[t]
                    if inputs.generator_available_kw
                    else inputs.conventional_generator.capacity_kw
                )
                lower, upper = 0.0, available
                previous = (
                    self._value(tuple(vector), t - 1, "conventional_generator")
                    if t > 0
                    else inputs.initial_generator_power_kw
                )
                generator = inputs.conventional_generator
                if generator.ramp_up_kw_per_hour is not None:
                    upper = min(
                        upper,
                        previous + generator.ramp_up_kw_per_hour * inputs.timestep_hours,
                    )
                if generator.ramp_down_kw_per_hour is not None:
                    lower = max(
                        lower,
                        previous - generator.ramp_down_kw_per_hour * inputs.timestep_hours,
                    )
                generator_upper = upper
                vector[index] = min(upper, max(lower, vector[index]))
            for statcom_index, statcom in enumerate(inputs.statcoms):
                q_index = self._indices[t]["statcom_q"][statcom_index]  # type: ignore[index]
                variable = self.variables[q_index]
                lower, upper = variable.lower_bound, variable.upper_bound
                if t > 0 and statcom.max_ramp_rate_kvar_per_hour is not None:
                    delta = statcom.max_ramp_rate_kvar_per_hour * inputs.timestep_hours
                    previous_q = self._statcom_q(tuple(vector), t - 1, statcom_index)
                    lower = max(lower, previous_q - delta)
                    upper = min(upper, previous_q + delta)
                vector[q_index] = min(upper, max(lower, vector[q_index]))

            # Preserve load minimum-service bounds while shedding by lowest
            # configured priority first when the available supply is short.
            shed_indices = self._indices[t]["load_shed"]
            for index in shed_indices:  # type: ignore[union-attr]
                variable = self.variables[index]
                vector[index] = min(variable.upper_bound, max(variable.lower_bound, vector[index]))
            weights = (
                tuple(spec.priority_weight for spec in inputs.load_specs)
                if inputs.load_specs
                else inputs.load_priority_weights or (1.0,) * len(shed_indices)  # type: ignore[arg-type]
            )
            order = sorted(range(len(shed_indices)), key=lambda i: (weights[i], -i))  # type: ignore[arg-type]

            def balance_without_grid() -> float:
                generation = sum(
                    vector[int(self._indices[t][name])]
                    for name in ("pv_used", "wind_used", "battery_power")
                )
                if inputs.conventional_generator is not None:
                    generation += self._value(
                        tuple(vector), t, "conventional_generator"
                    )
                demand = sum(group[t] for group in inputs.load_by_priority_kw) - sum(
                    vector[shed_indices[i]] for i in range(len(shed_indices))  # type: ignore[index]
                )
                return demand - generation

            net_demand = balance_without_grid()
            grid_import_index = int(self._indices[t]["grid_import"])
            grid_export_index = int(self._indices[t]["grid_export"])
            vector[grid_import_index] = 0.0
            vector[grid_export_index] = 0.0
            battery_index = int(self._indices[t]["battery_power"])
            restoration_floor = (
                t == 0
                and bool(inputs.load_first_step_min_served_fractions)
                and any(
                    inputs.load_first_step_min_served_fractions[index]
                    > (
                        inputs.load_specs[index].min_served_fraction
                        if inputs.load_specs
                        else 0.0
                    )
                    for index in range(
                        len(inputs.load_first_step_min_served_fractions)
                    )
                )
            )
            if net_demand > inputs.balance_tolerance_kw:
                # Use available renewable generation before relying on grid
                # imports, even when the optimizer proposed a lower setpoint.
                for name in ("pv_used", "wind_used"):
                    index = int(self._indices[t][name])
                    addition = min(
                        max(0.0, self.variables[index].upper_bound - vector[index]),
                        net_demand,
                    )
                    vector[index] += addition
                    net_demand -= addition
                    if net_demand <= inputs.balance_tolerance_kw:
                        break
                if (
                    restoration_floor
                    and net_demand > inputs.balance_tolerance_kw
                    and inputs.conventional_generator is not None
                ):
                    generator_index = int(
                        self._indices[t]["conventional_generator"]
                    )
                    increase = min(
                        max(0.0, generator_upper - vector[generator_index]),
                        net_demand,
                    )
                    vector[generator_index] += increase
                    net_demand -= increase
                # Preserve charging when it fits, but remove it before
                # importing or shedding load to cover an avoidable deficit.
                if net_demand > inputs.balance_tolerance_kw and vector[battery_index] < 0:
                    charge_reduction = min(-vector[battery_index], net_demand)
                    vector[battery_index] += charge_reduction
                    net_demand -= charge_reduction
                if net_demand > inputs.balance_tolerance_kw:
                    discharge = min(
                        max(0.0, p_max - vector[battery_index]),
                        net_demand,
                    )
                    vector[battery_index] += discharge
                    net_demand -= discharge
                if inputs.battery.inverter is not None:
                    q_index = int(self._indices[t]["battery_q"])
                    q_min, q_max = inputs.battery.inverter.reactive_bounds_kvar(
                        vector[battery_index]
                    )
                    vector[q_index] = min(q_max, max(q_min, vector[q_index]))
            if net_demand >= 0:
                import_limit = 0.0 if inputs.islanded else inputs.grid_import_limit_kw
                # Restore previously shed load before adding new involuntary
                # shedding whenever local generation or grid capacity permits.
                renewable_indices = tuple(
                    int(self._indices[t][name]) for name in ("pv_used", "wind_used")
                )
                restore_budget = max(0.0, import_limit - net_demand) + sum(
                    max(0.0, self.variables[index].upper_bound - vector[index])
                    for index in renewable_indices
                )
                restore_budget += max(0.0, p_max - vector[battery_index])
                for priority in reversed(order):
                    if restore_budget <= inputs.balance_tolerance_kw:
                        break
                    index = shed_indices[priority]  # type: ignore[index]
                    restored = min(
                        max(0.0, vector[index] - self.variables[index].lower_bound),
                        restore_budget,
                    )
                    vector[index] -= restored
                    net_demand += restored
                    remaining = restored
                    for source_index in renewable_indices:
                        addition = min(
                            max(
                                0.0,
                                self.variables[source_index].upper_bound
                                - vector[source_index],
                            ),
                            remaining,
                        )
                        vector[source_index] += addition
                        net_demand -= addition
                        remaining -= addition
                        if remaining <= inputs.balance_tolerance_kw:
                            break
                    if remaining > inputs.balance_tolerance_kw:
                        discharge = min(
                            max(0.0, p_max - vector[battery_index]),
                            remaining,
                        )
                        vector[battery_index] += discharge
                        net_demand -= discharge
                    restore_budget -= restored
                if inputs.battery.inverter is not None:
                    q_index = int(self._indices[t]["battery_q"])
                    q_min, q_max = inputs.battery.inverter.reactive_bounds_kvar(
                        vector[battery_index]
                    )
                    vector[q_index] = min(q_max, max(q_min, vector[q_index]))
                vector[grid_import_index] = min(net_demand, import_limit)
                shortage = net_demand - vector[grid_import_index]
                # Do not charge the battery from scarce supply while shedding
                # load. Charging remains available when it does not create a
                # supply shortfall.
                if shortage > inputs.balance_tolerance_kw and vector[battery_index] < 0:
                    charge_reduction = min(-vector[battery_index], shortage)
                    vector[battery_index] += charge_reduction
                    shortage -= charge_reduction
                    net_demand -= charge_reduction
                    vector[grid_import_index] = min(net_demand, import_limit)
                    shortage = net_demand - vector[grid_import_index]
                    if inputs.battery.inverter is not None:
                        q_index = int(self._indices[t]["battery_q"])
                        q_min, q_max = inputs.battery.inverter.reactive_bounds_kvar(
                            vector[battery_index]
                        )
                        vector[q_index] = min(q_max, max(q_min, vector[q_index]))
                for priority in order:
                    if shortage <= inputs.balance_tolerance_kw:
                        break
                    index = shed_indices[priority]  # type: ignore[index]
                    headroom = self.variables[index].upper_bound - vector[index]
                    added = min(headroom, shortage)
                    vector[index] += added
                    shortage -= added
            else:
                surplus = -net_demand
                for priority in reversed(order):
                    if surplus <= inputs.balance_tolerance_kw:
                        break
                    index = shed_indices[priority]  # type: ignore[index]
                    restored = min(
                        max(0.0, vector[index] - self.variables[index].lower_bound),
                        surplus,
                    )
                    vector[index] -= restored
                    surplus -= restored
                export_limit = 0.0 if inputs.islanded else inputs.grid_export_limit_kw
                vector[grid_export_index] = min(surplus, export_limit)
                surplus -= vector[grid_export_index]
                battery_index = int(self._indices[t]["battery_power"])
                discharge_reduction = min(max(0.0, vector[battery_index]), surplus)
                vector[battery_index] -= discharge_reduction
                surplus -= discharge_reduction
                if inputs.battery.inverter is not None:
                    q_index = int(self._indices[t]["battery_q"])
                    q_min, q_max = inputs.battery.inverter.reactive_bounds_kvar(vector[battery_index])
                    vector[q_index] = min(q_max, max(q_min, vector[q_index]))
                # Curtail renewable production to remove any surplus beyond
                # the grid export limit; battery SOC/power remains feasible.
                for name in ("pv_used", "wind_used"):
                    index = int(self._indices[t][name])
                    curtailed = min(vector[index], surplus)
                    vector[index] -= curtailed
                    surplus -= curtailed
            final_power = vector[p_index]
            if final_power >= 0:
                soc = soc_after_self_discharge - (
                    final_power
                    * inputs.timestep_hours
                    / (inputs.battery.discharge_efficiency * inputs.battery.capacity_kwh)
                )
            else:
                soc = soc_after_self_discharge + (
                    -final_power
                    * inputs.timestep_hours
                    * inputs.battery.charge_efficiency
                    / inputs.battery.capacity_kwh
                )
            previous_battery_power = final_power

        bound_tolerance = 1e-9
        if any(
            value < lower - bound_tolerance or value > upper + bound_tolerance
            for value, lower, upper in zip(
                vector, lower_bounds, upper_bounds, strict=True
            )
        ):
            raise ValueError("repair produced a decision outside problem bounds")
        return tuple(
            min(upper, max(lower, value))
            for value, lower, upper in zip(
                vector, lower_bounds, upper_bounds, strict=True
            )
        )

    def _value(self, decision: tuple[float, ...], timestep: int, name: str) -> float:
        index = self._indices[timestep].get(name)
        return 0.0 if index is None else decision[int(index)]

    def _shed(self, decision: tuple[float, ...], timestep: int, priority: int) -> float:
        indices = self._indices[timestep]["load_shed"]
        return decision[indices[priority]]  # type: ignore[index]

    def _statcom_q(self, decision: tuple[float, ...], timestep: int, statcom_index: int) -> float:
        indices = self._indices[timestep]["statcom_q"]
        return decision[indices[statcom_index]]  # type: ignore[index]

    def _battery_q(self, decision: tuple[float, ...], timestep: int) -> float:
        index = self._indices[timestep].get("battery_q")
        return 0.0 if index is None else decision[int(index)]

    def _soc_trajectory(self, decision: tuple[float, ...]) -> tuple[float, ...]:
        inputs = self.inputs
        soc = inputs.initial_soc
        trajectory: list[float] = []
        for timestep in range(inputs.horizon_steps):
            soc = inputs.battery.energy_after_self_discharge_kwh(
                soc * inputs.battery.capacity_kwh,
                inputs.timestep_hours,
            ) / inputs.battery.capacity_kwh
            power = self._value(decision, timestep, "battery_power")
            if power >= 0:
                soc -= power * inputs.timestep_hours / (
                    inputs.battery.discharge_efficiency * inputs.battery.capacity_kwh
                )
            else:
                soc += -power * inputs.timestep_hours * inputs.battery.charge_efficiency / inputs.battery.capacity_kwh
            trajectory.append(soc)
        return tuple(trajectory)

    def _operating_cost(self, decision: tuple[float, ...]) -> float:
        inputs = self.inputs
        degradation_per_kwh = (
            inputs.battery_degradation_per_kwh
            if inputs.battery_degradation_per_kwh > 0.0
            else inputs.battery.degradation_cost_per_kwh
        )
        total_cost = 0.0
        for timestep in range(inputs.horizon_steps):
            interval_hours = inputs.timestep_hours
            pv_curtailed = inputs.pv_available_kw[timestep] - self._value(decision, timestep, "pv_used")
            wind_curtailed = inputs.wind_available_kw[timestep] - self._value(decision, timestep, "wind_used")
            weighted_shed = 0.0
            for priority in range(len(inputs.load_by_priority_kw)):
                if inputs.load_specs:
                    weight = inputs.load_specs[priority].priority_weight
                elif inputs.load_priority_weights:
                    weight = inputs.load_priority_weights[priority]
                else:
                    weight = 1.0
                weighted_shed += weight * self._shed(decision, timestep, priority)
            total_cost += interval_hours * (
                self._value(decision, timestep, "grid_import") * inputs.import_price_per_kwh[timestep]
                - self._value(decision, timestep, "grid_export") * inputs.export_price_per_kwh[timestep]
                + abs(self._value(decision, timestep, "battery_power")) * degradation_per_kwh
                + (pv_curtailed + wind_curtailed) * inputs.curtailment_penalty_per_kwh
                + weighted_shed * inputs.unserved_energy_penalty_per_kwh
            )
            if inputs.conventional_generator is not None:
                total_cost += interval_hours * self._value(
                    decision, timestep, "conventional_generator"
                ) * (
                    inputs.conventional_generator.marginal_cost_per_kwh
                    + inputs.conventional_generator.emissions_kg_per_kwh
                    * inputs.carbon_price_per_kg
                )
        return total_cost

    def _build_constraints(self) -> tuple[FunctionalConstraint, ...]:
        inputs = self.inputs
        constraints: list[FunctionalConstraint] = []
        for timestep in range(inputs.horizon_steps):
            def balance(decision: tuple[float, ...], t: int = timestep) -> float:
                supply = sum(
                    self._value(decision, t, name)
                    for name in ("pv_used", "wind_used", "battery_power", "grid_import")
                ) - self._value(decision, t, "grid_export")
                if inputs.conventional_generator is not None:
                    supply += self._value(decision, t, "conventional_generator")
                demand = sum(group[t] for group in inputs.load_by_priority_kw) - sum(
                    self._shed(decision, t, priority) for priority in range(len(inputs.load_by_priority_kw))
                )
                return supply - demand

            constraints.append(
                FunctionalConstraint(
                    f"power_balance_positive[{timestep}]",
                    lambda decision, t=timestep: balance(decision, t) - inputs.balance_tolerance_kw,
                )
            )
            inverter = inputs.battery.inverter
            if inverter is not None:
                def battery_q_bounds(decision: tuple[float, ...], t: int = timestep) -> tuple[float, float]:
                    lower, upper = inverter.reactive_bounds_kvar(
                        self._value(decision, t, "battery_power")
                    )
                    q = self._battery_q(decision, t)
                    return q - upper, lower - q

                constraints.extend((
                    FunctionalConstraint(
                        f"battery_reactive_max[{timestep}]",
                        lambda decision, t=timestep: battery_q_bounds(decision, t)[0],
                    ),
                    FunctionalConstraint(
                        f"battery_reactive_min[{timestep}]",
                        lambda decision, t=timestep: battery_q_bounds(decision, t)[1],
                    ),
                ))
            constraints.append(
                FunctionalConstraint(
                    f"power_balance_negative[{timestep}]",
                    lambda decision, t=timestep: -balance(decision, t) - inputs.balance_tolerance_kw,
                )
            )
            constraints.append(
                FunctionalConstraint(
                    f"battery_soc_min[{timestep}]",
                    lambda decision, t=timestep: inputs.battery.min_soc - self._soc_trajectory(decision)[t],
                )
            )
            constraints.append(
                FunctionalConstraint(
                    f"battery_soc_max[{timestep}]",
                    lambda decision, t=timestep: self._soc_trajectory(decision)[t] - inputs.battery.max_soc,
                )
            )
            constraints.append(
                FunctionalConstraint(
                    f"battery_discharge_limit[{timestep}]",
                    lambda decision, t=timestep: self._value(decision, t, "battery_power")
                    - inputs.battery.max_discharge_power_kw,
                )
            )
            constraints.append(
                FunctionalConstraint(
                    f"battery_charge_limit[{timestep}]",
                    lambda decision, t=timestep: -self._value(decision, t, "battery_power")
                    - inputs.battery.max_charge_power_kw,
                )
            )
            for renewable_name, available in (
                ("pv_used", inputs.pv_available_kw[timestep]),
                ("wind_used", inputs.wind_available_kw[timestep]),
            ):
                constraints.append(
                    FunctionalConstraint(
                        f"{renewable_name}_availability[{timestep}]",
                        lambda decision, t=timestep, key=renewable_name, limit=available: self._value(
                            decision, t, key
                        )
                        - limit,
                    )
                )
            constraints.append(
                FunctionalConstraint(
                    f"grid_import_limit[{timestep}]",
                    lambda decision, t=timestep: self._value(decision, t, "grid_import")
                    - (0.0 if inputs.islanded else inputs.grid_import_limit_kw),
                )
            )
            constraints.append(
                FunctionalConstraint(
                    f"grid_export_limit[{timestep}]",
                    lambda decision, t=timestep: self._value(decision, t, "grid_export")
                    - (0.0 if inputs.islanded else inputs.grid_export_limit_kw),
                )
            )
            constraints.append(
                FunctionalConstraint(
                    f"grid_direction[{timestep}]",
                    lambda decision, t=timestep: min(
                        self._value(decision, t, "grid_import"),
                        self._value(decision, t, "grid_export"),
                    ),
                )
            )
            for priority, profile in enumerate(inputs.load_by_priority_kw):
                if inputs.load_specs:
                    maximum = inputs.load_specs[priority].max_served_fraction
                else:
                    maximum = (
                        inputs.load_max_served_fractions[priority]
                        if inputs.load_max_served_fractions
                        else 1.0
                    )
                minimum_shed_fraction = 1.0 - maximum
                def max_shed(
                    decision: tuple[float, ...],
                    t: int = timestep,
                    p: int = priority,
                    demand: float = profile[timestep],
                    floor: float = minimum_shed_fraction,
                ) -> float:
                    fraction = self._shed(decision, t, p) / demand if demand else 0.0
                    return floor - fraction
                constraints.append(
                    FunctionalConstraint(
                        f"load_max_served[{timestep},{priority}]",
                        max_shed,
                    )
                )
            for priority in range(len(inputs.load_by_priority_kw) - 1):
                higher_demand = inputs.load_by_priority_kw[priority][timestep]
                lower_demand = inputs.load_by_priority_kw[priority + 1][timestep]
                if lower_demand == 0:
                    continue

                def priority_shed(
                    decision: tuple[float, ...],
                    t: int = timestep,
                    high: int = priority,
                    low: int = priority + 1,
                    high_demand: float = higher_demand,
                    low_demand: float = lower_demand,
                ) -> float:
                    high_fraction = self._shed(decision, t, high) / high_demand if high_demand else 0.0
                    low_fraction = self._shed(decision, t, low) / low_demand if low_demand else 0.0
                    return high_fraction - low_fraction

                constraints.append(FunctionalConstraint(f"load_priority[{timestep},{priority}]", priority_shed))
            if timestep > 0:
                if inputs.battery.max_discharge_ramp_kw_per_hour is not None:
                    limit = inputs.battery.max_discharge_ramp_kw_per_hour * inputs.timestep_hours
                    constraints.append(
                        FunctionalConstraint(
                            f"battery_discharge_ramp[{timestep}]",
                            lambda decision, t=timestep, max_delta=limit: (
                                self._value(decision, t, "battery_power")
                                - self._value(decision, t - 1, "battery_power")
                            )
                            - max_delta,
                        )
                    )
                if inputs.battery.max_charge_ramp_kw_per_hour is not None:
                    limit = inputs.battery.max_charge_ramp_kw_per_hour * inputs.timestep_hours
                    constraints.append(
                        FunctionalConstraint(
                            f"battery_charge_ramp[{timestep}]",
                            lambda decision, t=timestep, max_delta=limit: (
                                self._value(decision, t - 1, "battery_power")
                                - self._value(decision, t, "battery_power")
                            )
                            - max_delta,
                        )
                    )
                for statcom_index, statcom in enumerate(inputs.statcoms):
                    if statcom.max_ramp_rate_kvar_per_hour is not None:
                        limit = statcom.max_ramp_rate_kvar_per_hour * inputs.timestep_hours
                        constraints.append(
                            FunctionalConstraint(
                                f"statcom_{statcom_index}_ramp[{timestep}]",
                                lambda decision, t=timestep, idx=statcom_index, max_delta=limit: abs(
                                    self._statcom_q(decision, t, idx)
                                    - self._statcom_q(decision, t - 1, idx)
                                )
                                - max_delta,
                            )
                        )
        return tuple(constraints)

    def decode(self, decision: Sequence[float]) -> EMSDispatch:
        """Return a physical schedule and SOC trajectory for an in-bounds vector."""

        vector = tuple(float(value) for value in decision)
        self._problem.evaluate(vector)
        inputs = self.inputs
        pv_used = tuple(self._value(vector, t, "pv_used") for t in range(inputs.horizon_steps))
        wind_used = tuple(self._value(vector, t, "wind_used") for t in range(inputs.horizon_steps))
        shed = tuple(
            tuple(self._shed(vector, t, priority) for t in range(inputs.horizon_steps))
            for priority in range(len(inputs.load_by_priority_kw))
        )
        battery_power = tuple(
            self._value(vector, t, "battery_power") for t in range(inputs.horizon_steps)
        )
        statcom_q = tuple(
            tuple(self._statcom_q(vector, t, idx) for t in range(inputs.horizon_steps))
            for idx in range(len(inputs.statcoms))
        )
        return EMSDispatch(
            pv_used_kw=pv_used,
            wind_used_kw=wind_used,
            battery_power_kw=battery_power,
            battery_charge_kw=tuple(max(0.0, -power) for power in battery_power),
            battery_discharge_kw=tuple(max(0.0, power) for power in battery_power),
            grid_import_kw=tuple(self._value(vector, t, "grid_import") for t in range(inputs.horizon_steps)),
            grid_export_kw=tuple(self._value(vector, t, "grid_export") for t in range(inputs.horizon_steps)),
            load_shed_by_priority_kw=shed,
            state_of_charge=self._soc_trajectory(vector),
            pv_curtailed_kw=tuple(inputs.pv_available_kw[t] - value for t, value in enumerate(pv_used)),
            wind_curtailed_kw=tuple(inputs.wind_available_kw[t] - value for t, value in enumerate(wind_used)),
            statcom_q_kvar=statcom_q,
            battery_reactive_kvar=tuple(
                self._battery_q(vector, t) for t in range(inputs.horizon_steps)
            ),
            conventional_generation_kw=tuple(
                self._value(vector, t, "conventional_generator")
                for t in range(inputs.horizon_steps)
            ),
        )


class MultiObjectiveEMSOptimizationProblem:
    """Four-objective EMS problem with network metrics supplied by a power-flow evaluator.

    Objectives, all minimized, are operating cost, active losses (kWh over the
    horizon), voltage deviation (pu-hours), and renewable curtailment (kWh).
    The evaluator must calculate the two network metrics from the decoded
    dispatch using the caller's network model and may return additional signed
    inequality constraints. No network behavior is inferred from EMS dispatch.
    """

    def __init__(
        self,
        inputs: EMSOptimizationInputs,
        network_metrics: Callable[[EMSDispatch], EMSNetworkMetrics],
    ) -> None:
        self.inputs = inputs
        self._ems = EMSOptimizationProblem(inputs)
        self._network_metrics = network_metrics
        self._network_cache: dict[tuple[float, ...], EMSNetworkMetrics] = {}

    @property
    def dimension(self) -> int:
        return self._ems.dimension

    @property
    def bounds(self) -> tuple[tuple[float, ...], tuple[float, ...]]:
        return self._ems.bounds

    def evaluate(self, decision: Sequence[float]) -> Evaluation:
        ems_evaluation = self._ems.evaluate(decision)
        dispatch = self._ems.decode(decision)
        key = tuple(float(value) for value in decision)
        network = self._network_cache.get(key)
        if network is None:
            network = self._network_metrics(dispatch)
            self._network_cache[key] = network
        curtailment_kwh = self.inputs.timestep_hours * sum(
            pv + wind
            for pv, wind in zip(dispatch.pv_curtailed_kw, dispatch.wind_curtailed_kw)
        )
        return Evaluation(
            objectives=(
                ems_evaluation.objectives[0],
                network.active_power_losses_kwh,
                network.voltage_deviation_pu_hours,
                curtailment_kwh,
            ),
            inequality_constraints=(
                *ems_evaluation.inequality_constraints,
                *network.inequality_constraints,
            ),
        )


class ParetoEMSOptimizationProblem:
    """Normalized Pareto problem for economic cost, shedding, curtailment and wear.

    Each scale is a documented reference magnitude in the corresponding unit;
    NSGA-II minimizes each normalized value independently. This avoids adding
    unlike quantities into an unscaled scalar objective.
    """

    def __init__(
        self,
        inputs: EMSOptimizationInputs,
        objective_scales: tuple[float, float, float, float],
    ) -> None:
        if len(objective_scales) != 4 or any(not isfinite(v) or v <= 0 for v in objective_scales):
            raise ValueError("multi-objective scales must contain four finite positive values")
        self.inputs = inputs
        self.objective_scales = objective_scales
        self._ems = EMSOptimizationProblem(inputs)

    @property
    def dimension(self) -> int:
        return self._ems.dimension

    @property
    def bounds(self) -> tuple[tuple[float, ...], tuple[float, ...]]:
        return self._ems.bounds

    def evaluate(self, decision: Sequence[float]) -> Evaluation:
        base = self._ems.evaluate(decision)
        dispatch = self._ems.decode(decision)
        dt = self.inputs.timestep_hours
        weights = (
            tuple(spec.priority_weight for spec in self.inputs.load_specs)
            if self.inputs.load_specs
            else self.inputs.load_priority_weights or (1.0,) * len(dispatch.load_shed_by_priority_kw)
        )
        weighted_shed = sum(
            weight * sum(profile)
            for weight, profile in zip(weights, dispatch.load_shed_by_priority_kw)
        ) * dt
        curtailed = sum(dispatch.pv_curtailed_kw + dispatch.wind_curtailed_kw) * dt
        throughput = sum(abs(power) for power in dispatch.battery_power_kw) * dt
        economic_cost = dt * sum(
            dispatch.grid_import_kw[step] * self.inputs.import_price_per_kwh[step]
            - dispatch.grid_export_kw[step] * self.inputs.export_price_per_kwh[step]
            for step in range(self.inputs.horizon_steps)
        )
        values = (
            economic_cost,
            weighted_shed,
            curtailed,
            throughput,
        )
        return Evaluation(
            tuple(value / scale for value, scale in zip(values, self.objective_scales)),
            base.inequality_constraints,
        )

    def decode(self, decision: Sequence[float]) -> EMSDispatch:
        return self._ems.decode(decision)

    def repair(self, decision: Sequence[float]) -> tuple[float, ...]:
        return self._ems.repair(decision)
