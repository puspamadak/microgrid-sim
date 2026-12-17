"""Common coordinated dispatch execution for generation, storage, grid, loads, and network."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from math import isfinite, isnan

from gridtwin.components.load import PriorityLoadSpec
from gridtwin.ems.load_priority import (
    DemandResponseManager,
    DemandResponseResult,
    LoadPriorityManager,
)


@dataclass(frozen=True)
class LoadDispatchSetpoint:
    """Demand and served fraction for one load."""

    load_id: str
    demand_active_kw: float
    demand_reactive_kvar: float
    served_fraction: float = 1.0

    def __post_init__(self) -> None:
        if not self.load_id:
            raise ValueError("load_id must not be empty")
        if not isfinite(self.demand_active_kw) or self.demand_active_kw < 0:
            raise ValueError("demand_active_kw must be finite and nonnegative")
        if not isfinite(self.demand_reactive_kvar):
            raise ValueError("demand_reactive_kvar must be finite")
        if not isfinite(self.served_fraction) or not 0 <= self.served_fraction <= 1:
            raise ValueError("served_fraction must be in [0, 1]")


@dataclass(frozen=True)
class CoordinatedDispatchRequest:
    """EMS request before physical constraint intervention."""

    pv_active_kw: float = 0.0
    pv_reactive_kvar: float = 0.0
    pv_available_kw: float | None = None
    wind_active_kw: float = 0.0
    wind_reactive_kvar: float = 0.0
    wind_available_kw: float | None = None
    battery_active_kw: float = 0.0
    battery_reactive_kvar: float = 0.0
    battery_available_discharge_kw: float = 0.0
    battery_available_charge_kw: float = 0.0
    grid_import_kw: float = 0.0
    grid_export_kw: float = 0.0
    grid_import_limit_kw: float = 0.0
    grid_export_limit_kw: float = 0.0
    grid_reactive_kvar: float = 0.0
    statcom_reactive_kvar: float = 0.0
    conventional_generator_kw: float = 0.0
    conventional_generator_available_kw: float = 0.0
    conventional_generator_reactive_kvar: float = 0.0
    loads: tuple[LoadDispatchSetpoint, ...] = ()
    switch_actions: tuple[str, ...] = ()
    active_network_loss_kw: float = 0.0
    reactive_network_loss_kvar: float = 0.0
    check_reactive_balance: bool = True
    grid_reactive_available: bool = False

    def __post_init__(self) -> None:
        active_values = (
            self.pv_active_kw,
            self.pv_reactive_kvar,
            self.pv_available_kw,
            self.wind_active_kw,
            self.wind_reactive_kvar,
            self.wind_available_kw,
            self.battery_active_kw,
            self.battery_reactive_kvar,
            self.battery_available_discharge_kw,
            self.battery_available_charge_kw,
            self.grid_import_kw,
            self.grid_export_kw,
            self.grid_reactive_kvar,
            self.statcom_reactive_kvar,
            self.conventional_generator_kw,
            self.conventional_generator_available_kw,
            self.conventional_generator_reactive_kvar,
            self.active_network_loss_kw,
            self.reactive_network_loss_kvar,
        )
        if any(value is not None and (not isfinite(value)) for value in active_values):
            raise ValueError("dispatch powers must be finite")
        if any(
            isnan(value)
            for value in (self.grid_import_limit_kw, self.grid_export_limit_kw)
        ):
            raise ValueError("grid limits must not be NaN")
        for name, value in (
            ("pv_active_kw", self.pv_active_kw),
            ("pv_available_kw", self.pv_available_kw),
            ("wind_active_kw", self.wind_active_kw),
            ("wind_available_kw", self.wind_available_kw),
            ("battery_available_discharge_kw", self.battery_available_discharge_kw),
            ("battery_available_charge_kw", self.battery_available_charge_kw),
            ("grid_import_kw", self.grid_import_kw),
            ("grid_export_kw", self.grid_export_kw),
            ("grid_import_limit_kw", self.grid_import_limit_kw),
            ("grid_export_limit_kw", self.grid_export_limit_kw),
            ("active_network_loss_kw", self.active_network_loss_kw),
            ("conventional_generator_kw", self.conventional_generator_kw),
            ("conventional_generator_available_kw", self.conventional_generator_available_kw),
        ):
            if value is not None and value < 0:
                raise ValueError(f"{name} must be nonnegative")
        ids = [load.load_id for load in self.loads]
        if len(ids) != len(set(ids)):
            raise ValueError("load dispatch ids must be unique")


@dataclass(frozen=True)
class DispatchConstraintViolation:
    """One physical or control constraint violation."""

    kind: str
    element: str
    measured: float
    limit: float
    excess: float


@dataclass(frozen=True)
class CoordinatedDispatchResult:
    """Accepted and physically adjusted dispatch plus measured residuals."""

    requested: CoordinatedDispatchRequest
    accepted: CoordinatedDispatchRequest
    adjusted: CoordinatedDispatchRequest
    constraint_violations: tuple[DispatchConstraintViolation, ...]
    active_power_balance_residual_kw: float
    reactive_power_balance_residual_kvar: float
    load_shedding_kw: tuple[tuple[str, float, float], ...]
    unserved_active_energy_kwh: float
    unserved_reactive_energy_kvarh: float
    feasible: bool
    demand_response: tuple[DemandResponseResult, ...] = ()


NetworkValidator = Callable[
    [CoordinatedDispatchRequest],
    tuple[DispatchConstraintViolation, ...],
]


class CoordinatedDispatchPipeline:
    """Apply supply limits, weighted shedding, and network interventions."""

    def __init__(
        self,
        load_specs: Iterable[PriorityLoadSpec],
        *,
        network_validator: NetworkValidator | None = None,
        restoration_fraction_per_step: float = 0.25,
    ) -> None:
        self.load_specs = tuple(load_specs)
        if len({load.id for load in self.load_specs}) != len(self.load_specs):
            raise ValueError("load ids must be unique")
        if not isfinite(restoration_fraction_per_step) or not 0 < restoration_fraction_per_step <= 1:
            raise ValueError("restoration_fraction_per_step must be in (0, 1]")
        self.restoration_fraction_per_step = restoration_fraction_per_step
        self.network_validator = network_validator
        self._recovery_remaining_hours: dict[str, float] = {}
        self._previous_served_fraction: dict[str, float] = {}
        self._interrupted_hours: dict[str, float] = {}
        self.demand_response_manager = DemandResponseManager()
        self.demand_response_results: list[DemandResponseResult] = []
        self._demand_response_totals: dict[str, tuple[float, float, float]] = {}

    @property
    def interruption_duration_hours_by_load(self) -> tuple[tuple[str, float], ...]:
        """Return continuous interruption durations tracked by this coordinator."""
        return tuple(sorted(self._interrupted_hours.items()))

    def apply_scheduled_demand_response(
        self,
        loads: tuple[LoadDispatchSetpoint, ...],
        *,
        time_hours: float,
        timestep_hours: float,
    ) -> tuple[LoadDispatchSetpoint, ...]:
        """Apply configured DR schedules separately from involuntary shedding."""
        specs = {spec.id: spec for spec in self.load_specs}
        adjusted: list[LoadDispatchSetpoint] = []
        for load in loads:
            spec = specs.get(load.load_id)
            nominal = load.demand_active_kw
            actual = nominal
            step_results: list[DemandResponseResult] = []
            if spec is not None:
                for schedule in spec.demand_response_actions:
                    actual, result = self.demand_response_manager.execute_schedule(
                        load.load_id,
                        actual,
                        schedule,
                        time_hours=time_hours,
                        timestep_hours=timestep_hours,
                    )
                    if (
                        result.requested_reduction_kw > 0
                        or result.recovered_energy_kwh > 0
                        or result.deferred_energy_kwh > 0
                        or result.cancelled_energy_kwh > 0
                    ):
                        (
                            previous_deferred,
                            previous_recovered,
                            previous_cancelled,
                        ) = (
                            self._demand_response_totals.get(
                                load.load_id, (0.0, 0.0, 0.0)
                            )
                        )
                        deferred_increment = max(
                            0.0, result.deferred_energy_kwh - previous_deferred
                        )
                        recovered_increment = max(
                            0.0, result.recovered_energy_kwh - previous_recovered
                        )
                        cancelled_increment = max(
                            0.0, result.cancelled_energy_kwh - previous_cancelled
                        )
                        self._demand_response_totals[load.load_id] = (
                            result.deferred_energy_kwh,
                            result.recovered_energy_kwh,
                            result.cancelled_energy_kwh,
                        )
                        step_results.append(
                            replace(
                                result,
                                deferred_energy_kwh=deferred_increment,
                                recovered_energy_kwh=recovered_increment,
                                cancelled_energy_kwh=cancelled_increment,
                                compensation_cost=(
                                    result.actual_reduction_kw
                                    * timestep_hours
                                    * spec.demand_response_compensation_per_kwh
                                ),
                            )
                        )
            reactive_scale = actual / nominal if nominal > 0 else 0.0
            adjusted.append(
                replace(
                    load,
                    demand_active_kw=actual,
                    demand_reactive_kvar=load.demand_reactive_kvar * reactive_scale,
                )
            )
            self.demand_response_results.extend(step_results)
        return tuple(adjusted)

    def execute(
        self,
        request: CoordinatedDispatchRequest,
        *,
        timestep_hours: float,
        time_hours: float = 0.0,
    ) -> CoordinatedDispatchResult:
        if not isfinite(timestep_hours) or timestep_hours <= 0:
            raise ValueError("timestep_hours must be finite and positive")
        self.demand_response_results = []
        scheduled_loads = self.apply_scheduled_demand_response(
            request.loads,
            time_hours=time_hours,
            timestep_hours=timestep_hours,
        )
        scheduled_request = replace(request, loads=scheduled_loads)
        scheduled_request, restoration_requested = self._restore_expired_loads(
            scheduled_request
        )
        scheduled_request = self._balance_grid_reactive(scheduled_request)
        accepted = self._apply_supply_limits(scheduled_request)
        if restoration_requested:
            accepted = self._rebalance_active(accepted)
        grid_import_cap_reached = (
            accepted.grid_import_limit_kw > 1e-9
            and accepted.grid_import_kw
            >= accepted.grid_import_limit_kw - 1e-9
        )
        if grid_import_cap_reached:
            # A saturated utility import cap trips all loads by global operating policy.
            adjusted = replace(
                accepted,
                loads=tuple(
                    replace(load, served_fraction=0.0) for load in accepted.loads
                ),
                battery_active_kw=min(0.0, accepted.battery_active_kw),
                conventional_generator_kw=0.0,
            )
            adjusted = self._rebalance_active(
                self._balance_grid_reactive(adjusted)
            )
            shortages = ()
        else:
            accepted, shortages = self._apply_shedding(accepted, timestep_hours)
            accepted = self._balance_grid_reactive(accepted)
            adjusted = accepted

        violations = list(shortages)
        reactive_residual = self.reactive_balance_residual_kvar(adjusted)
        if adjusted.check_reactive_balance and reactive_residual < -1e-6:
            violations.append(
                DispatchConstraintViolation(
                    "reactive",
                    "microgrid",
                    measured=self.reactive_supply_kvar(adjusted),
                    limit=self.reactive_demand_kvar(adjusted),
                    excess=abs(reactive_residual),
                )
            )
        if self.network_validator is not None:
            violations.extend(self.network_validator(adjusted))

        for _ in range(len(adjusted.loads) * 20 + 1):
            if not violations or not adjusted.loads:
                break
            before = tuple(load.served_fraction for load in adjusted.loads)
            adjusted = self._shed_for_network(adjusted, timestep_hours)
            adjusted = self._balance_grid_reactive(adjusted)
            after = tuple(load.served_fraction for load in adjusted.loads)
            if before == after:
                break
            violations = list(shortages)
            reactive_residual = self.reactive_balance_residual_kvar(adjusted)
            if adjusted.check_reactive_balance and reactive_residual < -1e-6:
                violations.append(
                    DispatchConstraintViolation(
                        "reactive",
                        "microgrid",
                        measured=self.reactive_supply_kvar(adjusted),
                        limit=self.reactive_demand_kvar(adjusted),
                        excess=abs(reactive_residual),
                    )
                )
            if self.network_validator is not None:
                violations = list(violations) + list(self.network_validator(adjusted))
            if not any(
                violation.kind in ("voltage", "thermal", "reactive") for violation in violations
            ):
                break

        active_residual = self.active_balance_residual_kw(adjusted)
        reactive_residual = self.reactive_balance_residual_kvar(adjusted)
        shedding = tuple(
            (
                load.load_id,
                load.demand_active_kw - load.demand_active_kw * load.served_fraction,
                load.demand_reactive_kvar - load.demand_reactive_kvar * load.served_fraction,
            )
            for load in adjusted.loads
            if load.served_fraction < 1.0 - 1e-9
        )
        unserved_active = sum(item[1] for item in shedding) * timestep_hours
        unserved_reactive = sum(item[2] for item in shedding) * timestep_hours
        all_violations = tuple(dict.fromkeys(violations))
        for load in adjusted.loads:
            spec = next(
                (item for item in self.load_specs if item.id == load.load_id),
                None,
            )
            required_fraction = spec.max_served_fraction if spec is not None else 1.0
            if load.served_fraction < required_fraction - 1e-9:
                interrupted_hours = (
                    self._interrupted_hours.get(load.load_id, 0.0)
                    + timestep_hours
                )
                if (
                    spec is not None
                    and spec.max_interruption_duration_hours is not None
                    and load.served_fraction < spec.max_served_fraction - 1e-9
                    and interrupted_hours
                    > spec.max_interruption_duration_hours + 1e-9
                ):
                    all_violations += (
                        DispatchConstraintViolation(
                            "maximum_interruption_duration",
                            load.load_id,
                            interrupted_hours,
                            spec.max_interruption_duration_hours,
                            interrupted_hours - spec.max_interruption_duration_hours,
                        ),
                    )
                self._interrupted_hours[load.load_id] = interrupted_hours
            else:
                self._interrupted_hours.pop(load.load_id, None)
        if abs(active_residual) > 1e-6:
            all_violations += (
                DispatchConstraintViolation(
                    "active_balance",
                    "microgrid",
                    measured=adjusted.loads and sum(
                        load.demand_active_kw * load.served_fraction for load in adjusted.loads
                    ) or 0.0,
                    limit=0.0,
                    excess=abs(active_residual),
                ),
            )
        if adjusted.check_reactive_balance and reactive_residual < -1e-6:
            all_violations += (
                DispatchConstraintViolation(
                    "reactive_balance",
                    "microgrid",
                    measured=self.reactive_supply_kvar(adjusted),
                    limit=self.reactive_demand_kvar(adjusted),
                    excess=abs(reactive_residual),
                ),
            )
        feasible = not all_violations
        return CoordinatedDispatchResult(
            requested=request,
            accepted=accepted,
            adjusted=adjusted,
            constraint_violations=all_violations,
            active_power_balance_residual_kw=active_residual,
            reactive_power_balance_residual_kvar=reactive_residual,
            load_shedding_kw=shedding,
            unserved_active_energy_kwh=unserved_active,
            unserved_reactive_energy_kvarh=unserved_reactive,
            feasible=feasible,
            demand_response=tuple(self.demand_response_results),
        )

    def _restore_expired_loads(
        self,
        request: CoordinatedDispatchRequest,
    ) -> tuple[CoordinatedDispatchRequest, bool]:
        """Request required service for expired continuous interruptions."""
        specs = {spec.id: spec for spec in self.load_specs}
        loads: list[LoadDispatchSetpoint] = []
        restoration_requested = False
        for load in request.loads:
            spec = specs.get(load.load_id)
            if (
                spec is None
                or spec.max_interruption_duration_hours is None
                or load.served_fraction >= spec.max_served_fraction - 1e-9
                or self._interrupted_hours.get(load.load_id, 0.0) + 1e-9
                < spec.max_interruption_duration_hours
            ):
                loads.append(load)
                continue
            loads.append(
                replace(load, served_fraction=spec.max_served_fraction)
            )
            restoration_requested = True
        return replace(request, loads=tuple(loads)), restoration_requested

    def _balance_grid_reactive(
        self, request: CoordinatedDispatchRequest
    ) -> CoordinatedDispatchRequest:
        """Use the connected utility as the unconstrained reactive reference."""
        if not request.grid_reactive_available:
            return request
        required_grid_q = (
            self.reactive_demand_kvar(request)
            - request.pv_reactive_kvar
            - request.wind_reactive_kvar
            - request.battery_reactive_kvar
            - request.conventional_generator_reactive_kvar
            - request.statcom_reactive_kvar
        )
        return replace(request, grid_reactive_kvar=required_grid_q)

    def _apply_supply_limits(
        self,
        request: CoordinatedDispatchRequest,
    ) -> CoordinatedDispatchRequest:
        pv_available = request.pv_available_kw if request.pv_available_kw is not None else request.pv_active_kw
        wind_available = request.wind_available_kw if request.wind_available_kw is not None else request.wind_active_kw
        pv = min(max(0.0, request.pv_active_kw), pv_available)
        wind = min(max(0.0, request.wind_active_kw), wind_available)
        conventional = min(
            max(0.0, request.conventional_generator_kw),
            request.conventional_generator_available_kw,
        )
        battery = min(
            max(request.battery_active_kw, -request.battery_available_charge_kw),
            request.battery_available_discharge_kw,
        )
        grid_import = min(request.grid_import_kw, request.grid_import_limit_kw)
        grid_export = min(request.grid_export_kw, request.grid_export_limit_kw)
        # Curtail active renewable surplus rather than reporting it as a balance violation.
        demand_active = sum(
            load.demand_active_kw * load.served_fraction for load in request.loads
        )
        net_battery_discharge = max(0.0, battery)
        battery_charge = max(0.0, -battery)
        active_target = (
            demand_active
            + battery_charge
            + grid_export
            + request.active_network_loss_kw
            - net_battery_discharge
            - grid_import
            - conventional
        )
        if active_target < 0:
            conventional = max(0.0, conventional + active_target)
            active_target = 0.0
        if pv + wind > max(0.0, active_target):
            remaining = max(0.0, active_target)
            pv = min(pv, remaining)
            remaining = max(0.0, remaining - pv)
            wind = min(wind, remaining)
        return replace(
            request,
            pv_active_kw=pv,
            wind_active_kw=wind,
            conventional_generator_kw=conventional,
            battery_active_kw=battery,
            grid_import_kw=grid_import,
            grid_export_kw=grid_export,
        )

    def _apply_shedding(
        self,
        request: CoordinatedDispatchRequest,
        timestep_hours: float,
    ) -> tuple[CoordinatedDispatchRequest, tuple[DispatchConstraintViolation, ...]]:
        demand = sum(load.demand_active_kw * load.served_fraction for load in request.loads)
        battery = request.battery_active_kw
        charge = max(0.0, -battery)
        discharge = max(0.0, battery)
        supply = (
            request.pv_active_kw
            + request.wind_active_kw
            + request.conventional_generator_kw
            + discharge
            + request.grid_import_kw
        )
        sink = charge + request.grid_export_kw + request.active_network_loss_kw
        shortage = max(0.0, demand + sink - supply)
        if shortage <= 1e-9:
            return request, ()

        specs_by_id = {spec.id: spec for spec in self.load_specs}
        demand_by_load = tuple(
            load.demand_active_kw * load.served_fraction for load in request.loads
        )
        spec_order = tuple(
            specs_by_id[load.load_id].model_copy(
                update={
                    "min_served_fraction": (
                        1.0
                        if (
                            specs_by_id[load.load_id].max_interruption_duration_hours
                            is not None
                            and self._interrupted_hours.get(load.load_id, 0.0)
                            + 1e-9
                            >= specs_by_id[load.load_id].max_interruption_duration_hours
                        )
                        else (
                            min(1.0, specs_by_id[load.load_id].min_served_fraction / load.served_fraction)
                            if load.served_fraction > 0
                            else 1.0
                        )
                    ),
                    "max_served_fraction": 1.0,
                    "interruptible": (
                        specs_by_id[load.load_id].interruptible
                        and load.served_fraction > 0
                    ),
                }
            )
            for load in request.loads
            if load.load_id in specs_by_id
        )
        if len(spec_order) != len(request.loads):
            return request, (
                DispatchConstraintViolation(
                    "missing_load_spec",
                    "microgrid",
                    measured=demand,
                    limit=supply,
                    excess=shortage,
                ),
            )
        recommendations = LoadPriorityManager().recommend_shedding(
            spec_order,
            demand_by_load,
            shortage,
        )
        loads = tuple(
            replace(
                load,
                served_fraction=load.served_fraction * recommendation.served_fraction,
            )
            for load, recommendation in zip(request.loads, recommendations)
        )
        first_remaining = max(
            0.0,
            demand
            + sink
            - supply
            - sum(
                source.demand_active_kw
                * (source.served_fraction - result.served_fraction)
                for source, result in zip(request.loads, loads)
            ),
        )
        if first_remaining > 1e-9:
            expired_specs: list[PriorityLoadSpec] = []
            expired_demand: list[float] = []
            for load, served_load in zip(request.loads, loads):
                spec = specs_by_id[load.load_id]
                expired = (
                    spec.max_interruption_duration_hours is not None
                    and load.served_fraction
                    >= spec.max_served_fraction - 1e-9
                    and self._interrupted_hours.get(load.load_id, 0.0)
                    + 1e-9
                    >= spec.max_interruption_duration_hours
                )
                expired_specs.append(
                    spec.model_copy(
                        update={
                            "min_served_fraction": (
                                min(1.0, spec.min_served_fraction / load.served_fraction)
                                if expired and load.served_fraction > 0
                                else 1.0
                            ),
                            "max_served_fraction": 1.0,
                            "interruptible": expired and spec.interruptible,
                        }
                    )
                )
                expired_demand.append(
                    load.demand_active_kw * served_load.served_fraction
                )
            fallback = LoadPriorityManager().recommend_shedding(
                expired_specs,
                tuple(expired_demand),
                first_remaining,
            )
            loads = tuple(
                replace(
                    load,
                    served_fraction=load.served_fraction * recommendation.served_fraction,
                )
                for load, recommendation in zip(loads, fallback)
            )
        adjusted = replace(request, loads=loads)
        remaining = max(
            0.0,
            demand
            + sink
            - supply
            - sum(
                source.demand_active_kw
                * (source.served_fraction - result.served_fraction)
                for source, result in zip(request.loads, loads)
            ),
        )
        violations = ()
        if remaining > 1e-7:
            violations = (
                DispatchConstraintViolation(
                    "supply_shortage",
                    "microgrid",
                    measured=demand,
                    limit=supply,
                    excess=remaining,
                ),
            )
        return adjusted, violations

    def _shed_for_network(
        self,
        request: CoordinatedDispatchRequest,
        timestep_hours: float,
    ) -> CoordinatedDispatchRequest:
        specs_by_id = {spec.id: spec for spec in self.load_specs}
        ordered = sorted(
            range(len(request.loads)),
            key=lambda index: (
                1
                if (
                    specs_by_id.get(request.loads[index].load_id) is not None
                    and specs_by_id[request.loads[index].load_id].max_interruption_duration_hours
                    is not None
                    and self._interrupted_hours.get(
                        request.loads[index].load_id, 0.0
                    )
                    + 1e-9
                    >= specs_by_id[request.loads[index].load_id].max_interruption_duration_hours
                )
                else 0,
                specs_by_id[request.loads[index].load_id].priority_weight
                if request.loads[index].load_id in specs_by_id
                else 0.0,
                request.loads[index].load_id,
            ),
        )
        loads = list(request.loads)
        for index in ordered:
            spec = specs_by_id.get(loads[index].load_id)
            if spec is None or not spec.interruptible:
                continue
            load = loads[index]
            target = max(spec.min_served_fraction, load.served_fraction - 0.05)
            if target < load.served_fraction - 1e-9:
                loads[index] = replace(load, served_fraction=target)
                break
        return self._rebalance_active(replace(request, loads=tuple(loads)))

    @staticmethod
    def _rebalance_active(
        request: CoordinatedDispatchRequest,
    ) -> CoordinatedDispatchRequest:
        """Re-match grid exchange after load/network intervention without crossing limits."""
        battery_charge = max(0.0, -request.battery_active_kw)
        battery_discharge = max(0.0, request.battery_active_kw)
        net_grid_import = (
            sum(load.demand_active_kw * load.served_fraction for load in request.loads)
            + battery_charge
            + request.active_network_loss_kw
            - request.pv_active_kw
            - request.wind_active_kw
            - request.conventional_generator_kw
            - battery_discharge
        )
        if net_grid_import >= 0.0:
            return replace(
                request,
                grid_import_kw=min(net_grid_import, request.grid_import_limit_kw),
                grid_export_kw=0.0,
            )
        surplus = -net_grid_import
        grid_export = min(surplus, request.grid_export_limit_kw)
        surplus -= grid_export
        conventional = request.conventional_generator_kw - min(
            request.conventional_generator_kw, surplus
        )
        surplus -= request.conventional_generator_kw - conventional
        pv = request.pv_active_kw
        wind = request.wind_active_kw
        wind_reduction = min(wind, surplus)
        wind -= wind_reduction
        surplus -= wind_reduction
        pv -= min(pv, surplus)
        return replace(
            request,
            pv_active_kw=pv,
            wind_active_kw=wind,
            conventional_generator_kw=conventional,
            grid_import_kw=0.0,
            grid_export_kw=grid_export,
        )

    def active_balance_residual_kw(self, request: CoordinatedDispatchRequest) -> float:
        battery = request.battery_active_kw
        supply = (
            request.pv_active_kw
            + request.wind_active_kw
            + request.conventional_generator_kw
            + max(0.0, battery)
            + request.grid_import_kw
        )
        sink = (
            max(0.0, -battery)
            + request.grid_export_kw
            + request.active_network_loss_kw
            + sum(load.demand_active_kw * load.served_fraction for load in request.loads)
        )
        return supply - sink

    def reactive_supply_kvar(self, request: CoordinatedDispatchRequest) -> float:
        return (
            request.pv_reactive_kvar
            + request.wind_reactive_kvar
            + request.conventional_generator_reactive_kvar
            + request.battery_reactive_kvar
            + request.grid_reactive_kvar
            + request.statcom_reactive_kvar
        )

    def reactive_demand_kvar(self, request: CoordinatedDispatchRequest) -> float:
        return (
            sum(
                load.demand_reactive_kvar * load.served_fraction
                for load in request.loads
            )
            + request.reactive_network_loss_kvar
        )

    def reactive_balance_residual_kvar(self, request: CoordinatedDispatchRequest) -> float:
        return self.reactive_supply_kvar(request) - self.reactive_demand_kvar(request)

    def restore_loads(
        self,
        available_served_fractions: tuple[tuple[str, float], ...],
        *,
        elapsed_hours: float,
    ) -> tuple[tuple[str, float], ...]:
        """Restore high-priority loads incrementally after configured delays."""
        if not isfinite(elapsed_hours) or elapsed_hours < 0:
            raise ValueError("elapsed_hours must be finite and nonnegative")
        for load_id in tuple(self._recovery_remaining_hours):
            remaining = max(
                0.0,
                self._recovery_remaining_hours[load_id] - elapsed_hours,
            )
            self._recovery_remaining_hours[load_id] = remaining
        previous = dict(available_served_fractions)
        for spec in self.load_specs:
            if previous.get(spec.id, 1.0) < spec.max_served_fraction - 1e-9:
                self._interrupted_hours[spec.id] = (
                    self._interrupted_hours.get(spec.id, 0.0) + elapsed_hours
                )
            else:
                self._interrupted_hours.pop(spec.id, None)
        ordered = sorted(
            self.load_specs,
            key=lambda load: (
                0
                if (
                    load.max_interruption_duration_hours is not None
                    and self._interrupted_hours.get(load.id, 0.0)
                    >= load.max_interruption_duration_hours
                )
                else 1,
                -load.priority_weight,
                load.id,
            ),
        )
        restored: dict[str, float] = dict(previous)
        for spec in ordered:
            previous_fraction = previous.get(spec.id, spec.min_served_fraction)
            if previous_fraction >= spec.max_served_fraction - 1e-9:
                continue
            remaining_delay = self._recovery_remaining_hours.get(spec.id, 0.0)
            if remaining_delay > 1e-9:
                continue
            if spec.recovery_delay_hours is not None:
                if spec.id not in self._recovery_remaining_hours:
                    self._recovery_remaining_hours[spec.id] = spec.recovery_delay_hours
                    continue
            target = min(
                spec.max_served_fraction,
                previous_fraction + self.restoration_fraction_per_step,
            )
            restored[spec.id] = target
            break
        self._previous_served_fraction = dict(restored)
        return tuple(sorted(restored.items()))
