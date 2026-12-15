"""Shared pandapower reactive-power and STATCOM steady-state solve helper.

STATCOM pandapower representations and documented limitations:
- ``fixed_q`` and ``volt_var_droop`` modes use ``pandapower.create_shunt`` with
  ``p_mw = 0.0`` and ``q_mvar = -q_kvar / 1000.0`` (pandapower shunt load
  convention: negative ``q_mvar`` injects reactive power, positive absorbs).
  Limitation: a pandapower shunt is a constant-impedance element at nominal
  voltage, so actual reactive power delivered at bus voltage ``V_pu`` scales
  with ``V_pu^2`` rather than staying strictly constant or current-limited.
- ``voltage_regulation`` mode uses ``pandapower.create_gen`` with ``p_mw = 0.0``,
  ``vm_pu = voltage_setpoint_pu``, ``min_q_mvar`` / ``max_q_mvar`` clamped to
  STATCOM rated and ramp-rate limits, and ``enforce_q_lims=True``.
  Limitation: this models a steady-state PV bus with Q saturation; multiple
  ``voltage_regulation`` elements at the same bus with conflicting voltage
  setpoints are rejected, and transient converter dynamics are not modeled.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import Any, Literal

from gridtwin.components.reactive import (
    InverterReactiveDevice,
    ReactiveDispatchResult,
    STATCOMReactiveDevice,
)
from gridtwin.components.statcom import STATCOMSpec
from gridtwin.network.base import PowerFlowConvergenceError, PowerFlowSnapshot
from gridtwin.network.validation import _profile_value


@dataclass(frozen=True)
class InverterElement:
    """Pandapower-bound inverter asset (PV sgen, wind sgen, or battery storage)."""

    key: str
    table: Literal["sgen", "storage"]
    index: int
    device: InverterReactiveDevice
    active_profile_kw: tuple[float, ...]
    reactive_profile_kvar: tuple[float, ...]
    switching_profile: tuple[bool, ...] = (True,)
    legacy_unconstrained_q: bool = False


@dataclass(frozen=True)
class STATCOMElement:
    """Pandapower-bound STATCOM asset (controllable shunt or PV-bus gen)."""

    key: str
    table: Literal["shunt", "gen"]
    index: int
    device: STATCOMReactiveDevice
    spec: STATCOMSpec
    q_profile_kvar: tuple[float, ...]


def create_statcom_element(
    pp: Any,
    network: Any,
    *,
    key: str,
    spec: STATCOMSpec,
    q_profile_kvar: tuple[float, ...],
) -> STATCOMElement:
    """Create the pandapower element representing one STATCOM."""

    bus_idx = spec.bus - 1
    if spec.mode == "voltage_regulation":
        index = pp.create_gen(
            network,
            bus=bus_idx,
            p_mw=0.0,
            vm_pu=spec.voltage_setpoint_pu,
            min_q_mvar=spec.effective_min_q_kvar / 1000.0,
            max_q_mvar=spec.effective_max_q_kvar / 1000.0,
            name=spec.id,
        )
        return STATCOMElement(
            key=key,
            table="gen",
            index=int(index),
            device=STATCOMReactiveDevice(spec),
            spec=spec,
            q_profile_kvar=q_profile_kvar,
        )

    index = pp.create_shunt(
        network,
        bus=bus_idx,
        p_mw=0.0,
        q_mvar=0.0,
        name=spec.id,
    )
    return STATCOMElement(
        key=key,
        table="shunt",
        index=int(index),
        device=STATCOMReactiveDevice(spec),
        spec=spec,
        q_profile_kvar=q_profile_kvar,
    )


def validate_statcom_buses(statcoms: tuple[STATCOMSpec, ...]) -> None:
    """Reject multiple voltage-regulating STATCOMs with conflicting setpoints on one bus."""

    targets: dict[int, float] = {}
    for spec in statcoms:
        if spec.mode != "voltage_regulation":
            continue
        if spec.bus in targets and abs(targets[spec.bus] - spec.voltage_setpoint_pu) > 1e-9:
            raise ValueError(
                f"bus {spec.bus} has multiple voltage_regulation STATCOMs with conflicting voltage setpoints"
            )
        targets[spec.bus] = spec.voltage_setpoint_pu


def _switch_on(profile: tuple[bool, ...], step: int) -> bool:
    return profile[0] if len(profile) == 1 else profile[step]


def _apply_inverter(
    network: Any,
    element: InverterElement,
    *,
    step: int,
    bus_voltage_pu: float | None,
) -> ReactiveDispatchResult:
    if not _switch_on(element.switching_profile, step):
        if element.table == "sgen":
            network.sgen.at[element.index, "p_mw"] = 0.0
            network.sgen.at[element.index, "q_mvar"] = 0.0
        else:
            network.storage.at[element.index, "p_mw"] = 0.0
            network.storage.at[element.index, "q_mvar"] = 0.0
        return ReactiveDispatchResult(
            device_id=element.device.device_id,
            device_kind=element.device.device_kind,
            bus=element.device.bus,
            active_power_kw=0.0,
            curtailed_active_kw=0.0,
            requested_reactive_kvar=0.0,
            applied_reactive_kvar=0.0,
            q_min_kvar=0.0,
            q_max_kvar=0.0,
            clipped=False,
        )

    p_raw = _profile_value(element.active_profile_kw, step)
    q_req = _profile_value(element.reactive_profile_kvar, step)
    if element.legacy_unconstrained_q and element.device.inverter is None:
        p_kw = p_raw
        q_kvar = q_req
        result = ReactiveDispatchResult(
            device_id=element.device.device_id,
            device_kind=element.device.device_kind,
            bus=element.device.bus,
            active_power_kw=p_kw,
            curtailed_active_kw=0.0,
            requested_reactive_kvar=q_req,
            applied_reactive_kvar=q_kvar,
            q_min_kvar=q_req,
            q_max_kvar=q_req,
            clipped=False,
        )
    else:
        explicit_q = q_req if element.device.control_mode == "fixed_q" else None
        result = element.device.dispatch_reactive(
            active_power_kw=p_raw,
            requested_q_kvar=explicit_q,
            bus_voltage_pu=bus_voltage_pu,
        )
        p_kw = result.active_power_kw
        q_kvar = result.applied_reactive_kvar

    if element.table == "sgen":
        network.sgen.at[element.index, "p_mw"] = p_kw / 1000.0
        network.sgen.at[element.index, "q_mvar"] = q_kvar / 1000.0
    else:
        # pandapower storage uses load convention for both P and Q
        network.storage.at[element.index, "p_mw"] = -p_kw / 1000.0
        network.storage.at[element.index, "q_mvar"] = -q_kvar / 1000.0
    return result


def _apply_statcom(
    network: Any,
    element: STATCOMElement,
    *,
    step: int,
    bus_voltage_pu: float | None,
    previous_q_kvar: float | None,
    timestep_hours: float,
    damped_q_kvar: float | None = None,
) -> ReactiveDispatchResult:
    q_lower, q_upper = element.device.reactive_bounds_kvar(
        previous_q_kvar=previous_q_kvar,
        timestep_hours=timestep_hours,
    )
    if element.table == "gen":
        network.gen.at[element.index, "min_q_mvar"] = q_lower / 1000.0
        network.gen.at[element.index, "max_q_mvar"] = q_upper / 1000.0
        return ReactiveDispatchResult(
            device_id=element.device.device_id,
            device_kind="statcom",
            bus=element.device.bus,
            active_power_kw=0.0,
            curtailed_active_kw=0.0,
            requested_reactive_kvar=0.0,
            applied_reactive_kvar=0.0,
            q_min_kvar=q_lower,
            q_max_kvar=q_upper,
            clipped=False,
        )

    req_q = _profile_value(element.q_profile_kvar, step)
    result = element.device.dispatch_reactive(
        requested_q_kvar=req_q if element.spec.mode == "fixed_q" else None,
        bus_voltage_pu=bus_voltage_pu,
        previous_q_kvar=previous_q_kvar,
        timestep_hours=timestep_hours,
    )
    applied_q = result.applied_reactive_kvar if damped_q_kvar is None else min(q_upper, max(q_lower, damped_q_kvar))
    # pandapower shunt uses load convention: negative q_mvar injects reactive power
    network.shunt.at[element.index, "q_mvar"] = -applied_q / 1000.0
    return ReactiveDispatchResult(
        device_id=result.device_id,
        device_kind=result.device_kind,
        bus=result.bus,
        active_power_kw=0.0,
        curtailed_active_kw=0.0,
        requested_reactive_kvar=result.requested_reactive_kvar,
        applied_reactive_kvar=applied_q,
        q_min_kvar=result.q_min_kvar,
        q_max_kvar=result.q_max_kvar,
        clipped=result.clipped,
        reason=result.reason,
    )


def solve_step_with_reactive_control(
    pp: Any,
    LoadflowNotConverged: type[Exception],
    network: Any,
    *,
    step: int,
    algorithm: str,
    max_iterations: int,
    tolerance_mva: float,
    timestep_hours: float,
    inverters: tuple[InverterElement, ...],
    statcoms: tuple[STATCOMElement, ...],
    previous_statcom_q: dict[str, float],
    snapshots: tuple[PowerFlowSnapshot, ...],
    max_control_iterations: int = 25,
    voltage_tolerance_pu: float = 1e-4,
) -> tuple[tuple[ReactiveDispatchResult, ...], dict[str, float]]:
    """Apply inverter & STATCOM setpoints, iterate Volt-Var if enabled, and solve AC power flow."""

    has_volt_var = any(
        (item.device.control_mode == "volt_var" and _switch_on(item.switching_profile, step))
        for item in inverters
    ) or any(item.spec.mode == "volt_var_droop" for item in statcoms)

    results_by_key: dict[str, ReactiveDispatchResult] = {}
    for element in inverters:
        results_by_key[element.key] = _apply_inverter(
            network, element, step=step, bus_voltage_pu=None
        )
    for element in statcoms:
        results_by_key[element.key] = _apply_statcom(
            network,
            element,
            step=step,
            bus_voltage_pu=None,
            previous_q_kvar=previous_statcom_q.get(element.key),
            timestep_hours=timestep_hours,
        )

    def _run_pf() -> None:
        try:
            pp.runpp(
                network,
                algorithm=algorithm,
                max_iteration=max_iterations,
                tolerance_mva=tolerance_mva,
                calculate_voltage_angles=True,
                enforce_q_lims=True,
                init="flat",
            )
        except LoadflowNotConverged as error:
            raise PowerFlowConvergenceError(step, str(error), snapshots) from error

    _run_pf()

    if has_volt_var:
        prev_voltages = {int(idx) + 1: float(row.vm_pu) for idx, row in network.res_bus.iterrows()}
        current_q = {key: res.applied_reactive_kvar for key, res in results_by_key.items()}
        damping = 0.5
        converged_control = False
        for _ in range(max_control_iterations):
            max_dq = 0.0
            for element in inverters:
                if element.device.control_mode != "volt_var" or not _switch_on(element.switching_profile, step):
                    continue
                target_res = _apply_inverter(
                    network,
                    element,
                    step=step,
                    bus_voltage_pu=prev_voltages[element.device.bus],
                )
                blended_q = (1.0 - damping) * current_q[element.key] + damping * target_res.applied_reactive_kvar
                q_min, q_max = target_res.q_min_kvar, target_res.q_max_kvar
                blended_q = min(q_max, max(q_min, blended_q))
                p_applied = target_res.active_power_kw
                if element.device.inverter is not None:
                    s_rated = element.device.inverter.apparent_power_kva
                    if p_applied * p_applied + blended_q * blended_q > s_rated * s_rated:
                        p_limit = sqrt(max(0.0, s_rated * s_rated - blended_q * blended_q))
                        p_applied = p_limit if p_applied >= 0 else -p_limit
                if element.table == "sgen":
                    network.sgen.at[element.index, "p_mw"] = p_applied / 1000.0
                    network.sgen.at[element.index, "q_mvar"] = blended_q / 1000.0
                else:
                    network.storage.at[element.index, "p_mw"] = -p_applied / 1000.0
                    network.storage.at[element.index, "q_mvar"] = -blended_q / 1000.0
                max_dq = max(max_dq, abs(blended_q - target_res.applied_reactive_kvar))
                current_q[element.key] = blended_q
                results_by_key[element.key] = ReactiveDispatchResult(
                    device_id=target_res.device_id,
                    device_kind=target_res.device_kind,
                    bus=target_res.bus,
                    active_power_kw=p_applied,
                    curtailed_active_kw=max(0.0, _profile_value(element.active_profile_kw, step) - p_applied)
                    if not element.device.allow_negative_active
                    else target_res.curtailed_active_kw,
                    requested_reactive_kvar=target_res.requested_reactive_kvar,
                    applied_reactive_kvar=blended_q,
                    q_min_kvar=target_res.q_min_kvar,
                    q_max_kvar=target_res.q_max_kvar,
                    clipped=target_res.clipped,
                    reason=target_res.reason,
                )
            for element in statcoms:
                if element.spec.mode != "volt_var_droop":
                    continue
                target_res = element.device.dispatch_reactive(
                    bus_voltage_pu=prev_voltages[element.device.bus],
                    previous_q_kvar=previous_statcom_q.get(element.key),
                    timestep_hours=timestep_hours,
                )
                blended_q = (1.0 - damping) * current_q[element.key] + damping * target_res.applied_reactive_kvar
                blended_q = min(target_res.q_max_kvar, max(target_res.q_min_kvar, blended_q))
                _apply_statcom(
                    network,
                    element,
                    step=step,
                    bus_voltage_pu=prev_voltages[element.device.bus],
                    previous_q_kvar=previous_statcom_q.get(element.key),
                    timestep_hours=timestep_hours,
                    damped_q_kvar=blended_q,
                )
                max_dq = max(max_dq, abs(blended_q - target_res.applied_reactive_kvar))
                current_q[element.key] = blended_q
                results_by_key[element.key] = ReactiveDispatchResult(
                    device_id=target_res.device_id,
                    device_kind="statcom",
                    bus=target_res.bus,
                    active_power_kw=0.0,
                    curtailed_active_kw=0.0,
                    requested_reactive_kvar=target_res.requested_reactive_kvar,
                    applied_reactive_kvar=blended_q,
                    q_min_kvar=target_res.q_min_kvar,
                    q_max_kvar=target_res.q_max_kvar,
                    clipped=target_res.clipped,
                    reason=target_res.reason,
                )

            _run_pf()
            new_voltages = {int(idx) + 1: float(row.vm_pu) for idx, row in network.res_bus.iterrows()}
            max_dv = max(abs(new_voltages[b] - prev_voltages[b]) for b in new_voltages)
            prev_voltages = new_voltages
            if max_dv < voltage_tolerance_pu and max_dq < 1e-2:
                converged_control = True
                break
        if not converged_control:
            raise PowerFlowConvergenceError(
                step,
                f"Volt-Var reactive power control loop did not converge within {max_control_iterations} iterations",
                snapshots,
            )

    # Read realized STATCOM reactive output from pandapower results
    updated_prev_statcom = dict(previous_statcom_q)
    for element in statcoms:
        if element.table == "shunt":
            realized_q = -float(network.res_shunt.at[element.index, "q_mvar"]) * 1000.0
        else:
            realized_q = float(network.res_gen.at[element.index, "q_mvar"]) * 1000.0
        updated_prev_statcom[element.key] = realized_q
        prev = results_by_key[element.key]
        results_by_key[element.key] = ReactiveDispatchResult(
            device_id=prev.device_id,
            device_kind="statcom",
            bus=prev.bus,
            active_power_kw=0.0,
            curtailed_active_kw=0.0,
            requested_reactive_kvar=prev.requested_reactive_kvar if element.table == "shunt" else realized_q,
            applied_reactive_kvar=realized_q,
            q_min_kvar=prev.q_min_kvar,
            q_max_kvar=prev.q_max_kvar,
            clipped=prev.clipped,
            reason=prev.reason,
        )

    ordered = tuple(
        results_by_key[key]
        for key in (*(el.key for el in inverters), *(el.key for el in statcoms))
    )
    return ordered, updated_prev_statcom
