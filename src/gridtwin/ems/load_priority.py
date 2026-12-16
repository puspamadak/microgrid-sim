"""Rule-based partial load shedding and tracked demand-response state."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Iterable, Literal

from gridtwin.components.load import (
    DemandResponseScheduleSpec,
    LoadSheddingRecommendation,
    LoadShiftState,
    PriorityLoadSpec,
)


@dataclass(frozen=True)
class DemandResponseAction:
    """One bounded demand-response setpoint or shift event."""

    load_id: str
    action: Literal["load_reduction", "load_shifting", "temporary_limit", "recovery"]
    active_power_limit_kw: float | None = None
    duration_hours: float | None = None
    deferred_energy_kwh: float = 0.0
    cancelled_energy_kwh: float = 0.0

    def __post_init__(self) -> None:
        if not self.load_id:
            raise ValueError("load_id must not be empty")
        if self.active_power_limit_kw is not None:
            if not isfinite(self.active_power_limit_kw) or self.active_power_limit_kw < 0:
                raise ValueError("active_power_limit_kw must be finite and nonnegative")
        if self.duration_hours is not None:
            if not isfinite(self.duration_hours) or self.duration_hours <= 0:
                raise ValueError("duration_hours must be finite and positive")
        if not isfinite(self.deferred_energy_kwh) or self.deferred_energy_kwh < 0:
            raise ValueError("deferred_energy_kwh must be finite and nonnegative")
        if not isfinite(self.cancelled_energy_kwh) or self.cancelled_energy_kwh < 0:
            raise ValueError("cancelled_energy_kwh must be finite and nonnegative")


@dataclass(frozen=True)
class DemandResponseResult:
    """Measured demand-response accounting and optional configured compensation."""

    load_id: str
    requested_reduction_kw: float
    actual_reduction_kw: float
    deferred_energy_kwh: float
    recovered_energy_kwh: float
    unrecovered_energy_kwh: float
    compensation_cost: float = 0.0
    cancelled_energy_kwh: float = 0.0

    def __post_init__(self) -> None:
        for name, value in (
            ("requested_reduction_kw", self.requested_reduction_kw),
            ("actual_reduction_kw", self.actual_reduction_kw),
            ("deferred_energy_kwh", self.deferred_energy_kwh),
            ("recovered_energy_kwh", self.recovered_energy_kwh),
            ("unrecovered_energy_kwh", self.unrecovered_energy_kwh),
            ("compensation_cost", self.compensation_cost),
            ("cancelled_energy_kwh", self.cancelled_energy_kwh),
        ):
            if not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")


class LoadPriorityManager:
    """Recommend lower-priority partial shedding while preserving hard limits."""

    def recommend_shedding(
        self,
        loads: Iterable[PriorityLoadSpec],
        active_demand_kw: tuple[float, ...],
        required_shed_kw: float,
    ) -> tuple[LoadSheddingRecommendation, ...]:
        if not isfinite(required_shed_kw) or required_shed_kw < 0:
            raise ValueError("required_shed_kw must be finite and nonnegative")
        load_list = tuple(loads)
        if len(load_list) != len(active_demand_kw):
            raise ValueError("one active demand profile value is required per load")
        if any(not isfinite(demand) or demand < 0 for demand in active_demand_kw):
            raise ValueError("active demand must be finite and nonnegative")

        remaining = required_shed_kw
        fractions = [1.0] * len(load_list)
        for position in sorted(
            range(len(load_list)),
            key=lambda item: (load_list[item].priority_weight, load_list[item].id),
        ):
            load = load_list[position]
            demand = active_demand_kw[position]
            if remaining <= 1e-12 or demand <= 0:
                continue
            if not load.interruptible:
                continue
            if load.max_served_fraction < 1.0:
                fractions[position] = min(fractions[position], load.max_served_fraction)
            available = demand * (fractions[position] - load.min_served_fraction)
            shed_now = min(remaining, max(0.0, available))
            if available > 0:
                fractions[position] -= shed_now / demand
                remaining -= shed_now

        # Restore no more than the configured maximum served fraction.
        recommendations = []
        for position, (load, demand) in enumerate(zip(load_list, active_demand_kw)):
            served_fraction = max(
                load.min_served_fraction,
                min(load.max_served_fraction, fractions[position]),
            )
            shed_fraction = 1.0 - served_fraction
            reactive_demand = demand * (
                load.nominal_reactive_power_kvar / load.active_power_kw
                if load.active_power_kw
                else 0.0
            )
            served_active = demand * served_fraction
            served_reactive = reactive_demand * served_fraction
            recommendations.append(
                LoadSheddingRecommendation(
                    load_id=load.id,
                    served_fraction=served_fraction,
                    shed_fraction=shed_fraction,
                    demand_active_kw=demand,
                    demand_reactive_kvar=reactive_demand,
                    served_active_kw=served_active,
                    served_reactive_kvar=served_reactive,
                    shed_active_kw=demand * shed_fraction,
                    shed_reactive_kvar=reactive_demand * shed_fraction,
                )
            )
        return tuple(recommendations)


class DemandResponseManager:
    """Apply reversible reduction/shift actions and track deferred energy."""

    def __init__(self) -> None:
        self._shifts: dict[str, LoadShiftState] = {}
        self._shift_batches: dict[str, list[tuple[float, float]]] = {}

    def execute_schedule(
        self,
        load_id: str,
        nominal_demand_kw: float,
        schedule: DemandResponseScheduleSpec,
        *,
        time_hours: float,
        timestep_hours: float,
    ) -> tuple[float, DemandResponseResult]:
        """Execute one schedule and return actual demand plus accounting."""
        if not isfinite(nominal_demand_kw) or nominal_demand_kw < 0:
            raise ValueError("nominal_demand_kw must be finite and nonnegative")
        if not isfinite(time_hours) or time_hours < 0:
            raise ValueError("time_hours must be finite and nonnegative")
        if not isfinite(timestep_hours) or timestep_hours <= 0:
            raise ValueError("timestep_hours must be finite and positive")
        if not schedule.start_hour <= time_hours + 1e-9 < schedule.end_hour:
            return nominal_demand_kw, DemandResponseResult(
                load_id,
                requested_reduction_kw=0.0,
                actual_reduction_kw=0.0,
                deferred_energy_kwh=0.0,
                recovered_energy_kwh=0.0,
                unrecovered_energy_kwh=0.0,
            )

        if schedule.action == "recovery":
            previous = self._shifts.get(load_id)
            due_energy = sum(
                energy
                for due_hour, energy in self._shift_batches.get(load_id, ())
                if due_hour <= time_hours + 1e-9
            )
            recovery_limit_kw = (
                schedule.active_power_limit_kw
                if schedule.active_power_limit_kw is not None
                else nominal_demand_kw
            )
            recovered = min(due_energy, recovery_limit_kw * timestep_hours)
            if recovered > 0:
                self._recover_shift_energy(
                    load_id, recovered, eligible_by_hour=time_hours
                )
            actual = nominal_demand_kw + recovered / timestep_hours
        elif schedule.action in ("load_reduction", "temporary_limit"):
            if schedule.active_power_limit_kw is not None:
                actual = min(nominal_demand_kw, schedule.active_power_limit_kw)
            else:
                actual = nominal_demand_kw * (1.0 - schedule.reduction_fraction)
            recovered = 0.0
        elif schedule.action == "load_shifting":
            actual = nominal_demand_kw * (1.0 - schedule.reduction_fraction)
            deferred = max(0.0, nominal_demand_kw - actual) * timestep_hours
            previous = self._shifts.get(load_id)
            deferred_total = deferred + (previous.deferred_energy_kwh if previous else 0.0)
            recovered_already = previous.recovered_energy_kwh if previous else 0.0
            cancelled = previous.cancelled_energy_kwh if previous else 0.0
            state = LoadShiftState(
                load_id,
                deferred_total,
                recovered_already,
                min(cancelled, deferred_total),
            )
            self._shifts[load_id] = state
            if deferred > 0.0:
                self._shift_batches.setdefault(load_id, []).append(
                    (time_hours + schedule.shifted_recovery_delay_hours, deferred)
                )
            actual = actual
            recovered = 0.0
        else:
            raise ValueError(f"unsupported demand-response action: {schedule.action}")

        if schedule.cancelled:
            current_state = self._shifts.get(load_id)
            if current_state is not None and current_state.unreported_energy_kwh > 0.0:
                self.cancel_shift(load_id, current_state.unreported_energy_kwh)

        requested = max(0.0, nominal_demand_kw - actual)
        state = self._shifts.get(load_id)
        deferred_energy = state.deferred_energy_kwh if state else 0.0
        recovered_energy = state.recovered_energy_kwh if state else 0.0
        cancelled_energy = state.cancelled_energy_kwh if state else 0.0
        unrecovered = max(
            0.0,
            deferred_energy - recovered_energy - cancelled_energy,
        )
        return actual, DemandResponseResult(
            load_id=load_id,
            requested_reduction_kw=requested,
            actual_reduction_kw=max(0.0, nominal_demand_kw - actual),
            deferred_energy_kwh=deferred_energy,
            recovered_energy_kwh=recovered_energy,
            unrecovered_energy_kwh=unrecovered,
            cancelled_energy_kwh=cancelled_energy,
        )

    def apply_reduction(
        self,
        action: DemandResponseAction,
        current_demand_kw: float,
    ) -> float:
        if action.action not in ("load_reduction", "temporary_limit", "recovery"):
            raise ValueError("action must be load_reduction, temporary_limit, or recovery")
        if not isfinite(current_demand_kw) or current_demand_kw < 0:
            raise ValueError("current_demand_kw must be finite and nonnegative")
        if action.action == "recovery":
            return current_demand_kw
        if action.active_power_limit_kw is not None:
            return min(current_demand_kw, action.active_power_limit_kw)
        return current_demand_kw

    def apply_shift(self, action: DemandResponseAction) -> LoadShiftState:
        if action.action != "load_shifting":
            raise ValueError("apply_shift requires a load_shifting action")
        previous = self._shifts.get(action.load_id)
        deferred = action.deferred_energy_kwh + (previous.deferred_energy_kwh if previous else 0.0)
        recovered = previous.recovered_energy_kwh if previous else 0.0
        cancelled = action.cancelled_energy_kwh + (previous.cancelled_energy_kwh if previous else 0.0)
        if recovered + cancelled > deferred + 1e-9:
            raise ValueError("recovered and cancelled energy cannot exceed deferred energy")
        state = LoadShiftState(action.load_id, deferred, recovered, cancelled)
        self._shifts[action.load_id] = state
        if action.deferred_energy_kwh > 0.0:
            self._shift_batches.setdefault(action.load_id, []).append(
                (0.0, action.deferred_energy_kwh)
            )
        if action.cancelled_energy_kwh > 0.0:
            self._consume_shift_batches(action.load_id, action.cancelled_energy_kwh)
        return state

    def recover_shift(self, load_id: str, recovered_energy_kwh: float) -> LoadShiftState:
        return self._recover_shift_energy(load_id, recovered_energy_kwh)

    def _recover_shift_energy(
        self,
        load_id: str,
        recovered_energy_kwh: float,
        *,
        eligible_by_hour: float | None = None,
    ) -> LoadShiftState:
        if not isfinite(recovered_energy_kwh) or recovered_energy_kwh < 0:
            raise ValueError("recovered_energy_kwh must be finite and nonnegative")
        previous = self._shifts.get(load_id)
        if previous is None:
            raise ValueError(f"no shifted energy is tracked for load '{load_id}'")
        new_recovered = previous.recovered_energy_kwh + recovered_energy_kwh
        if new_recovered + previous.cancelled_energy_kwh > previous.deferred_energy_kwh + 1e-9:
            raise ValueError(f"recovery exceeds deferred energy for load '{load_id}'")
        state = LoadShiftState(
            load_id,
            previous.deferred_energy_kwh,
            new_recovered,
            previous.cancelled_energy_kwh,
        )
        self._shifts[load_id] = state
        self._consume_shift_batches(
            load_id,
            recovered_energy_kwh,
            eligible_by_hour=eligible_by_hour,
        )
        return state

    def cancel_shift(self, load_id: str, cancelled_energy_kwh: float) -> LoadShiftState:
        if not isfinite(cancelled_energy_kwh) or cancelled_energy_kwh < 0:
            raise ValueError("cancelled_energy_kwh must be finite and nonnegative")
        previous = self._shifts.get(load_id)
        if previous is None:
            raise ValueError(f"no shifted energy is tracked for load '{load_id}'")
        new_cancelled = previous.cancelled_energy_kwh + cancelled_energy_kwh
        if new_cancelled + previous.recovered_energy_kwh > previous.deferred_energy_kwh + 1e-9:
            raise ValueError(f"cancellation exceeds deferred energy for load '{load_id}'")
        state = LoadShiftState(
            load_id,
            previous.deferred_energy_kwh,
            previous.recovered_energy_kwh,
            new_cancelled,
        )
        self._shifts[load_id] = state
        self._consume_shift_batches(load_id, cancelled_energy_kwh)
        return state

    def _consume_shift_batches(
        self,
        load_id: str,
        energy_kwh: float,
        *,
        eligible_by_hour: float | None = None,
    ) -> None:
        remaining = energy_kwh
        batches = self._shift_batches.get(load_id, [])
        updated: list[tuple[float, float]] = []
        for due_hour, available in batches:
            if eligible_by_hour is not None and due_hour > eligible_by_hour + 1e-9:
                updated.append((due_hour, available))
                continue
            consumed = min(available, remaining)
            remaining -= consumed
            left = available - consumed
            if left > 1e-9:
                updated.append((due_hour, left))
        if updated:
            self._shift_batches[load_id] = updated
        else:
            self._shift_batches.pop(load_id, None)

    def shift_state(self, load_id: str) -> LoadShiftState | None:
        return self._shifts.get(load_id)
