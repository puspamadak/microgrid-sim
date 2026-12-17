"""Independent, read-only validation of exported simulation runs.

The validator checks accounting identities, constraint limits, and export
consistency from persisted CSV/JSON artifacts. It never repairs or rewrites
physical results: failures are recorded in ``validation.json`` for downstream
reports. EMS energy balances are in kW/kWh; AC residuals are in kW/kvar;
voltage limits are in per-unit and branch loading is in percent.
"""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from gridtwin.core.config import SimulationConfig

VALIDATION_SCHEMA_VERSION = "gridtwin.validation.v1"
VALIDATION_SUMMARY_SCHEMA_VERSION = "gridtwin.validation-summary.v1"

BALANCE_TOLERANCE_KW = 1e-4
AC_BALANCE_TOLERANCE = 1e-4
IDENTITY_TOLERANCE = 1e-4
MATCH_TOLERANCE = 1e-5
VOLTAGE_TOLERANCE_PU = 1e-9
SOC_TOLERANCE = 1e-6
MAX_FAILURE_EXAMPLES = 50

REQUIRED_ARTIFACTS = (
    "configuration.json",
    "metadata.json",
    "summary.json",
    "timeseries.csv",
    "source_dispatch.csv",
    "load_results.csv",
    "network_results.csv",
    "power_flow.csv",
    "bus_voltages.csv",
    "line_loadings.csv",
    "violations.csv",
    "simulation.log",
)

CHECK_IDS = (
    "required_artifacts_present",
    "active_power_balance",
    "reactive_power_balance",
    "renewable_availability_curtailment",
    "battery_soc_energy_balance",
    "grid_import_export_limits",
    "load_served_unserved_demand_response_weighted_shedding",
    "statcom_reactive_power_limits",
    "voltage_constraints",
    "thermal_constraints_valid_ratings_only",
    "dispatch_network_consistency",
    "ac_status_classification",
    "operating_constraint_accounting",
    "optimization_diagnostics_consistency",
)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        result = float(value)
        return result if math.isfinite(result) else None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return None
    try:
        result = float(text)
    except ValueError:
        return None
    return result if math.isfinite(result) else None


def _boolean(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no"}:
        return False
    return None


def _json_cell(value: Any, default: Any) -> Any:
    if value is None:
        return default
    if isinstance(value, (dict, list, bool, int, float)):
        return value
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return default
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return None


def _safe_metric_number(value: float | None) -> float | None:
    if value is None:
        return None
    return value if math.isfinite(value) else None


def _step(row: dict[str, Any]) -> int | None:
    value = _number(row.get("step"))
    return int(value) if value is not None else None


def _rows_by_step(rows: Sequence[dict[str, str]]) -> dict[int, dict[str, str]]:
    result: dict[int, dict[str, str]] = {}
    for row in rows:
        step = _step(row)
        if step is not None:
            result[step] = row
    return result


def _make_check(
    identifier: str,
    category: str,
    description: str,
    *,
    applicable: bool = True,
    failures: Sequence[dict[str, Any]] = (),
    metrics: dict[str, Any] | None = None,
    note: str | None = None,
) -> dict[str, Any]:
    failure_list = list(failures)
    status = "not_applicable" if not applicable else ("fail" if failure_list else "pass")
    return {
        "id": identifier,
        "category": category,
        "description": description,
        "status": status,
        "applicable": applicable,
        "failure_count": len(failure_list),
        "failures": failure_list[:MAX_FAILURE_EXAMPLES],
        "failures_truncated": len(failure_list) > MAX_FAILURE_EXAMPLES,
        "metrics": metrics or {},
        "note": note,
    }


def _missing_or_invalid_number(
    row: dict[str, str],
    field: str,
    *,
    step: int | None,
    failures: list[dict[str, Any]],
    context: str,
) -> float | None:
    value = _number(row.get(field))
    if value is None:
        failures.append(
            {
                "kind": "missing_numeric_value",
                "context": context,
                "step": step,
                "field": field,
            }
        )
    return value


def _check_required_artifacts(root: Path) -> dict[str, Any]:
    failures = [
        {"kind": "missing_artifact", "file": name}
        for name in REQUIRED_ARTIFACTS
        if not (root / name).is_file()
    ]
    return _make_check(
        "required_artifacts_present",
        "consistency",
        "Required simulation exports exist.",
        failures=failures,
        metrics={"required_count": len(REQUIRED_ARTIFACTS)},
    )


def _check_active_balance(
    summary: dict[str, Any],
    timeseries: Sequence[dict[str, str]],
    power_flow: Sequence[dict[str, str]],
    dispatch: Sequence[dict[str, str]],
) -> dict[str, Any]:
    failures: list[dict[str, Any]] = []
    metrics: dict[str, Any] = {}
    network_enabled = bool((summary.get("power_flow") or {}).get("enabled"))
    max_error = 0.0
    max_identity_error = 0.0
    for row in timeseries:
        step = _step(row)
        error = _missing_or_invalid_number(
            row,
            "power_balance_error_kw",
            step=step,
            failures=failures,
            context="timeseries_balance",
        )
        if error is not None:
            max_error = max(max_error, abs(error))
            if abs(error) > BALANCE_TOLERANCE_KW:
                failures.append(
                    {
                        "kind": "ems_power_balance_exceeded",
                        "step": step,
                        "value_kw": error,
                        "tolerance_kw": BALANCE_TOLERANCE_KW,
                    }
                )
            fields = (
                "pv_generation_kw",
                "wind_generation_kw",
                "conventional_generation_kw",
                "battery_power_kw",
                "grid_import_kw",
                "grid_export_kw",
                "served_load_kw",
                "active_network_losses_kw",
            )
            values: dict[str, float | None] = {}
            for name in fields:
                if name == "active_network_losses_kw" and not network_enabled:
                    values[name] = _number(row.get(name)) or 0.0
                else:
                    values[name] = _missing_or_invalid_number(
                        row,
                        name,
                        step=step,
                        failures=failures,
                        context="timeseries_balance",
                    )
            if all(value is not None for value in values.values()):
                identity_error = (
                    values["pv_generation_kw"]
                    + values["wind_generation_kw"]
                    + values["conventional_generation_kw"]
                    + values["battery_power_kw"]
                    + values["grid_import_kw"]
                    - values["grid_export_kw"]
                    - values["served_load_kw"]
                    - values["active_network_losses_kw"]
                    - error
                )
                max_identity_error = max(max_identity_error, abs(identity_error))
                if abs(identity_error) > MATCH_TOLERANCE:
                    failures.append(
                        {
                            "kind": "timeseries_balance_identity_mismatch",
                            "step": step,
                            "mismatch_kw": identity_error,
                        }
                    )
    metrics["maximum_abs_ems_balance_error_kw"] = (
        max_error if timeseries else None
    )
    metrics["maximum_timeseries_balance_identity_error_kw"] = (
        max_identity_error if timeseries else None
    )
    if summary.get("power_balance_feasible") is not True:
        failures.append(
            {
                "kind": "summary_balance_feasible_not_true",
                "value": summary.get("power_balance_feasible"),
            }
        )
    summary_error = _number(summary.get("maximum_absolute_power_balance_error_kw"))
    if summary_error is None or (
        timeseries and abs(summary_error - max_error) > BALANCE_TOLERANCE_KW
    ):
        failures.append(
            {
                "kind": "summary_balance_error_mismatch",
                "summary_kw": summary_error,
                "computed_kw": max_error if timeseries else None,
            }
        )
    max_dispatch_residual = 0.0
    for row in dispatch:
        step = _step(row)
        fields = (
            "pv_used_kw",
            "wind_used_kw",
            "conventional_generation_kw",
            "battery_power_kw",
            "grid_import_kw",
            "grid_export_kw",
            "served_load_kw",
            "active_network_losses_kw",
            "power_balance_residual_kw",
        )
        values: dict[str, float | None] = {}
        for name in fields:
            if name == "active_network_losses_kw" and not network_enabled:
                values[name] = _number(row.get(name)) or 0.0
            else:
                values[name] = _missing_or_invalid_number(
                    row,
                    name,
                    step=step,
                    failures=failures,
                    context="source_dispatch_balance",
                )
        if all(value is not None for value in values.values()):
            expression = (
                values["pv_used_kw"]
                + values["wind_used_kw"]
                + values["conventional_generation_kw"]
                + values["battery_power_kw"]
                + values["grid_import_kw"]
                - values["grid_export_kw"]
                - values["served_load_kw"]
                - values["active_network_losses_kw"]
            )
            mismatch = expression - values["power_balance_residual_kw"]
            max_dispatch_residual = max(
                max_dispatch_residual, abs(values["power_balance_residual_kw"])
            )
            if abs(mismatch) > MATCH_TOLERANCE:
                failures.append(
                    {
                        "kind": "source_dispatch_balance_identity_mismatch",
                        "step": step,
                        "mismatch_kw": mismatch,
                    }
                )
            if abs(values["power_balance_residual_kw"]) > BALANCE_TOLERANCE_KW:
                failures.append(
                    {
                        "kind": "source_dispatch_balance_exceeded",
                        "step": step,
                        "value_kw": values["power_balance_residual_kw"],
                    }
                )
    metrics["maximum_abs_source_dispatch_balance_residual_kw"] = (
        max_dispatch_residual if dispatch else None
    )
    converged = [row for row in power_flow if _boolean(row.get("converged")) is True]
    ac_residuals: list[float] = []
    for row in converged:
        step = _step(row)
        residual = _missing_or_invalid_number(
            row,
            "active_power_balance_residual_kw",
            step=step,
            failures=failures,
            context="ac_active_balance",
        )
        if residual is not None:
            ac_residuals.append(abs(residual))
            if abs(residual) > AC_BALANCE_TOLERANCE:
                failures.append(
                    {
                        "kind": "ac_active_balance_exceeded",
                        "step": step,
                        "value_kw": residual,
                        "tolerance_kw": AC_BALANCE_TOLERANCE,
                    }
                )
    metrics["maximum_abs_ac_active_balance_residual_kw"] = (
        max(ac_residuals) if ac_residuals else None
    )
    power_flow_summary = summary.get("power_flow") or {}
    summary_ac = _number(power_flow_summary.get("maximum_active_balance_residual_kw"))
    computed_ac = max(ac_residuals) if ac_residuals else None
    if converged and (
        summary_ac is None
        or (computed_ac is not None and abs(summary_ac - computed_ac) > 1e-6)
    ):
        failures.append(
            {
                "kind": "summary_ac_active_balance_mismatch",
                "summary_kw": summary_ac,
                "computed_kw": computed_ac,
            }
        )
    return _make_check(
        "active_power_balance",
        "accounting",
        "EMS active power balance and converged AC active balance residuals.",
        failures=failures,
        metrics=metrics,
    )


def _check_reactive_balance(
    config: SimulationConfig,
    summary: dict[str, Any],
    timeseries: Sequence[dict[str, str]],
    power_flow: Sequence[dict[str, str]],
) -> dict[str, Any]:
    if config.environment != "ieee33":
        return _make_check(
            "reactive_power_balance",
            "accounting",
            "AC reactive power balance residual.",
            applicable=False,
            metrics={},
            note="AC network reactive balance is not applicable to standalone runs.",
        )
    failures: list[dict[str, Any]] = []
    converged = [row for row in power_flow if _boolean(row.get("converged")) is True]
    residuals: list[float] = []
    for row in converged:
        step = _step(row)
        residual = _missing_or_invalid_number(
            row,
            "reactive_power_balance_residual_kvar",
            step=step,
            failures=failures,
            context="ac_reactive_balance",
        )
        if residual is not None:
            residuals.append(abs(residual))
            if abs(residual) > AC_BALANCE_TOLERANCE:
                failures.append(
                    {
                        "kind": "ac_reactive_balance_exceeded",
                        "step": step,
                        "value_kvar": residual,
                        "tolerance_kvar": AC_BALANCE_TOLERANCE,
                    }
                )
    power_flow_summary = summary.get("power_flow") or {}
    summary_residual = _number(
        power_flow_summary.get("maximum_reactive_balance_residual_kvar")
    )
    computed = max(residuals) if residuals else None
    metrics = {
        "converged_snapshot_count": len(converged),
        "maximum_abs_ac_reactive_balance_residual_kvar": computed,
    }
    if converged and (
        summary_residual is None
        or (computed is not None and abs(summary_residual - computed) > 1e-6)
    ):
        failures.append(
            {
                "kind": "summary_ac_reactive_balance_mismatch",
                "summary_kvar": summary_residual,
                "computed_kvar": computed,
            }
        )
    ac_active = _number(power_flow_summary.get("maximum_active_balance_residual_kw"))
    expected_network_balance = (
        (ac_active if ac_active is not None else 0.0) <= AC_BALANCE_TOLERANCE
        and (computed if computed is not None else 0.0) <= AC_BALANCE_TOLERANCE
        if converged
        else None
    )
    if power_flow_summary.get("network_power_balance_feasible") != expected_network_balance:
        failures.append(
            {
                "kind": "summary_network_power_balance_classification_mismatch",
                "summary": power_flow_summary.get("network_power_balance_feasible"),
                "computed": expected_network_balance,
            }
        )
    ts_by_step = _rows_by_step(timeseries)
    pf_by_step = _rows_by_step(power_flow)
    for step, flow_row in pf_by_step.items():
        converged_row = _boolean(flow_row.get("converged")) is True
        ts_row = ts_by_step.get(step)
        if ts_row is None:
            failures.append(
                {"kind": "missing_timeseries_step", "step": step, "context": "reactive_balance"}
            )
            continue
        ts_residual = _number(ts_row.get("ac_reactive_power_balance_residual_kvar"))
        if converged_row:
            pf_residual = _number(
                flow_row.get("reactive_power_balance_residual_kvar")
            )
            if (
                ts_residual is None
                or pf_residual is None
                or abs(ts_residual - pf_residual) > MATCH_TOLERANCE
            ):
                failures.append(
                    {
                        "kind": "timeseries_ac_reactive_residual_mismatch",
                        "step": step,
                        "timeseries_kvar": ts_residual,
                        "power_flow_kvar": pf_residual,
                    }
                )
        elif ts_residual is not None:
            failures.append(
                {
                    "kind": "failed_snapshot_reactive_residual_present",
                    "step": step,
                    "value_kvar": ts_residual,
                }
            )
    return _make_check(
        "reactive_power_balance",
        "accounting",
        "Converged AC reactive power balance residual and summary consistency.",
        failures=failures,
        metrics=metrics,
    )


def _check_renewables(
    config: SimulationConfig,
    summary: dict[str, Any],
    timeseries: Sequence[dict[str, str]],
    dispatch: Sequence[dict[str, str]],
) -> dict[str, Any]:
    failures: list[dict[str, Any]] = []
    metrics: dict[str, Any] = {}
    dt = config.timestep_minutes / 60
    ts_by_step = _rows_by_step(timeseries)
    total_used_pv = 0.0
    total_used_wind = 0.0
    total_curtailed = 0.0
    total_available = 0.0
    for row in dispatch:
        step = _step(row)
        fields = {
            "pv_available_kw",
            "pv_used_kw",
            "pv_curtailed_kw",
            "wind_available_kw",
            "wind_used_kw",
            "wind_curtailed_kw",
        }
        values = {
            name: _missing_or_invalid_number(
                row,
                name,
                step=step,
                failures=failures,
                context="renewable_dispatch",
            )
            for name in fields
        }
        if not all(value is not None for value in values.values()):
            continue
        for source, used_field, curtailed_field, available_field in (
            ("pv", "pv_used_kw", "pv_curtailed_kw", "pv_available_kw"),
            ("wind", "wind_used_kw", "wind_curtailed_kw", "wind_available_kw"),
        ):
            available = values[available_field]
            used = values[used_field]
            curtailed = values[curtailed_field]
            if available < -IDENTITY_TOLERANCE or used < -IDENTITY_TOLERANCE or curtailed < -IDENTITY_TOLERANCE:
                failures.append(
                    {
                        "kind": "negative_renewable_value",
                        "step": step,
                        "source": source,
                        "available_kw": available,
                        "used_kw": used,
                        "curtailed_kw": curtailed,
                    }
                )
            if used > available + IDENTITY_TOLERANCE:
                failures.append(
                    {
                        "kind": "renewable_used_exceeds_available",
                        "step": step,
                        "source": source,
                        "used_kw": used,
                        "available_kw": available,
                    }
                )
            if abs(used + curtailed - available) > IDENTITY_TOLERANCE:
                failures.append(
                    {
                        "kind": "renewable_availability_identity_mismatch",
                        "step": step,
                        "source": source,
                        "available_kw": available,
                        "used_plus_curtailed_kw": used + curtailed,
                    }
                )
        total_available += values["pv_available_kw"] + values["wind_available_kw"]
        total_used_pv += values["pv_used_kw"]
        total_used_wind += values["wind_used_kw"]
        total_curtailed += values["pv_curtailed_kw"] + values["wind_curtailed_kw"]
        ts_row = ts_by_step.get(step)
        if ts_row is not None:
            comparisons = (
                ("pv_generation_kw", "pv_used_kw"),
                ("pv_curtailed_kw", "pv_curtailed_kw"),
                ("wind_generation_kw", "wind_used_kw"),
                ("wind_curtailed_kw", "wind_curtailed_kw"),
            )
            for ts_field, dispatch_field in comparisons:
                ts_value = _number(ts_row.get(ts_field))
                if ts_value is None or abs(ts_value - values[dispatch_field]) > IDENTITY_TOLERANCE:
                    failures.append(
                        {
                            "kind": "timeseries_dispatch_renewable_mismatch",
                            "step": step,
                            "field": ts_field,
                            "timeseries": ts_value,
                            "dispatch": values[dispatch_field],
                        }
                    )
    for row in timeseries:
        step = _step(row)
        pv_curt = _number(row.get("pv_curtailed_kw"))
        wind_curt = _number(row.get("wind_curtailed_kw"))
        total_curt = _number(row.get("renewable_curtailment_kw"))
        if (
            pv_curt is not None
            and wind_curt is not None
            and total_curt is not None
            and abs(total_curt - (pv_curt + wind_curt)) > IDENTITY_TOLERANCE
        ):
            failures.append(
                {
                    "kind": "renewable_curtailment_identity_mismatch",
                    "step": step,
                    "total_curtailment_kw": total_curt,
                    "pv_plus_wind_curtailment_kw": pv_curt + wind_curt,
                }
            )
        elif pv_curt is not None and wind_curt is not None and total_curt is None:
            failures.append(
                {
                    "kind": "missing_renewable_curtailment_total",
                    "step": step,
                }
            )
    energy = summary.get("energy_kwh") or {}
    expected_summary = {
        "pv_generation_used": total_used_pv * dt,
        "wind_generation_used": total_used_wind * dt,
        "renewable_curtailment": total_curtailed * dt,
        "renewable_generation_available": total_available * dt,
    }
    for name, expected in expected_summary.items():
        actual = _number(energy.get(name))
        if actual is None or abs(actual - expected) > IDENTITY_TOLERANCE:
            failures.append(
                {
                    "kind": "summary_renewable_energy_mismatch",
                    "field": name,
                    "summary_kwh": actual,
                    "computed_kwh": expected,
                }
            )
    expected_utilization = (
        (total_used_pv + total_used_wind) / total_available
        if total_available > 0
        else None
    )
    actual_utilization = energy.get("renewable_utilization")
    if expected_utilization is None:
        if actual_utilization is not None:
            failures.append(
                {
                    "kind": "summary_renewable_utilization_mismatch",
                    "summary": actual_utilization,
                    "computed": None,
                }
            )
    else:
        actual_number = _number(actual_utilization)
        if (
            actual_number is None
            or abs(actual_number - expected_utilization) > 1e-6
        ):
            failures.append(
                {
                    "kind": "summary_renewable_utilization_mismatch",
                    "summary": actual_utilization,
                    "computed": expected_utilization,
                }
            )
    metrics.update(
        {
            "renewable_available_kwh": total_available * dt,
            "renewable_used_kwh": (total_used_pv + total_used_wind) * dt,
            "renewable_curtailed_kwh": total_curtailed * dt,
            "dispatch_step_count": len(dispatch),
            "timeseries_step_count": len(timeseries),
        }
    )
    return _make_check(
        "renewable_availability_curtailment",
        "accounting",
        "Renewable availability, use, curtailment, and exported energy totals.",
        failures=failures,
        metrics=metrics,
    )


def _battery_equation(
    spec: Any,
    previous_soc: float,
    power_kw: float,
    timestep_hours: float,
) -> float:
    energy_before = previous_soc * spec.capacity_kwh
    energy_after_self_discharge = spec.energy_after_self_discharge_kwh(
        energy_before, timestep_hours
    )
    if power_kw >= 0.0:
        energy_after = (
            energy_after_self_discharge
            - power_kw * timestep_hours / spec.discharge_efficiency
        )
    else:
        energy_after = (
            energy_after_self_discharge
            + spec.charge_efficiency * (-power_kw) * timestep_hours
        )
    return energy_after / spec.capacity_kwh


def _check_battery(
    config: SimulationConfig,
    summary: dict[str, Any],
    timeseries: Sequence[dict[str, str]],
) -> dict[str, Any]:
    devices = config.battery_devices
    if not devices:
        return _make_check(
            "battery_soc_energy_balance",
            "accounting",
            "Battery SOC bounds, SOC update equation, power bounds, and energy totals.",
            applicable=False,
            metrics={},
            note="No battery configured.",
        )
    failures: list[dict[str, Any]] = []
    dt = config.timestep_minutes / 60
    specs = [device.component_spec() for device in devices]
    metrics: dict[str, Any] = {"device_count": len(devices)}
    if len(devices) == 1:
        device_series: list[tuple[Any, str, str]] = [
            (specs[0], "battery_soc", "battery_power_kw")
        ]
    else:
        device_series = []
        for index, (device, spec) in enumerate(zip(devices, specs)):
            identifier = device.id or f"battery_{index + 1}"
            soc_field = f"battery_{identifier}_soc"
            power_field = f"battery_{identifier}_power_kw"
            if timeseries and soc_field in timeseries[0] and power_field in timeseries[0]:
                device_series.append((spec, soc_field, power_field))
        if not device_series:
            failures.append(
                {
                    "kind": "per_device_battery_series_missing",
                    "device_count": len(devices),
                    "note": "Aggregate SOC bounds checked; per-device update equation cannot be verified without exported per-device columns.",
                }
            )
    max_soc_error = 0.0
    all_soc_values: list[float] = []
    for spec, soc_field, power_field in device_series:
        previous_soc = spec.resolved_initial_soc()
        for row in timeseries:
            step = _step(row)
            soc = _missing_or_invalid_number(
                row,
                soc_field,
                step=step,
                failures=failures,
                context="battery_soc",
            )
            power = _missing_or_invalid_number(
                row,
                power_field,
                step=step,
                failures=failures,
                context="battery_power",
            )
            if soc is None or power is None:
                continue
            all_soc_values.append(soc)
            if soc < spec.min_soc - 1e-9 or soc > spec.max_soc + 1e-9:
                failures.append(
                    {
                        "kind": "battery_soc_out_of_bounds",
                        "step": step,
                        "field": soc_field,
                        "soc": soc,
                        "limits": [spec.min_soc, spec.max_soc],
                    }
                )
            if power > spec.max_discharge_power_kw + 1e-6:
                failures.append(
                    {
                        "kind": "battery_discharge_power_limit_exceeded",
                        "step": step,
                        "field": power_field,
                        "power_kw": power,
                        "limit_kw": spec.max_discharge_power_kw,
                    }
                )
            if power < -spec.max_charge_power_kw - 1e-6:
                failures.append(
                    {
                        "kind": "battery_charge_power_limit_exceeded",
                        "step": step,
                        "field": power_field,
                        "power_kw": power,
                        "limit_kw": spec.max_charge_power_kw,
                    }
                )
            expected_soc = _battery_equation(spec, previous_soc, power, dt)
            error = abs(expected_soc - soc)
            max_soc_error = max(max_soc_error, error)
            if error > SOC_TOLERANCE:
                failures.append(
                    {
                        "kind": "battery_soc_update_mismatch",
                        "step": step,
                        "field": soc_field,
                        "expected_soc": expected_soc,
                        "actual_soc": soc,
                        "error": error,
                    }
                )
            previous_soc = soc
    aggregate_soc_values = [
        value
        for row in timeseries
        if (value := _number(row.get("battery_soc"))) is not None
    ]
    metrics["maximum_soc_update_error_fraction"] = max_soc_error
    if all_soc_values:
        metrics["soc_minimum"] = min(all_soc_values)
        metrics["soc_maximum"] = max(all_soc_values)
    if aggregate_soc_values:
        metrics["aggregate_soc_minimum"] = min(aggregate_soc_values)
        metrics["aggregate_soc_maximum"] = max(aggregate_soc_values)
    if summary.get("battery_soc_feasible") is not True:
        failures.append(
            {
                "kind": "summary_battery_soc_feasible_not_true",
                "value": summary.get("battery_soc_feasible"),
            }
        )
    soc_series = [_number(row.get("battery_soc")) for row in timeseries]
    if timeseries and any(value is None for value in soc_series):
        failures.append({"kind": "missing_aggregate_battery_soc"})
    if timeseries and all(value is not None for value in soc_series):
        power_series = [_number(row.get("battery_power_kw")) for row in timeseries]
        if any(value is None for value in power_series):
            failures.append({"kind": "missing_aggregate_battery_power"})
        else:
            values = [value for value in soc_series if value is not None]
            powers = [value for value in power_series if value is not None]
            expected_battery_summary = {
                "final_soc": values[-1],
                "soc_minimum": min(values),
                "soc_maximum": max(values),
                "soc_mean": sum(values) / len(values),
                "throughput_kwh": sum(abs(value) for value in powers) * dt,
                "charging_energy_kwh": sum(max(0.0, -value) for value in powers) * dt,
                "discharging_energy_kwh": sum(max(0.0, value) for value in powers) * dt,
            }
            summary_battery = summary.get("battery") or {}
            for name, expected in expected_battery_summary.items():
                actual = _number(summary_battery.get(name))
                if actual is None or abs(actual - expected) > IDENTITY_TOLERANCE:
                    failures.append(
                        {
                            "kind": "summary_battery_mismatch",
                            "field": name,
                            "summary": actual,
                            "computed": expected,
                        }
                    )
    return _make_check(
        "battery_soc_energy_balance",
        "accounting",
        "Battery SOC bounds, SOC update equation, power bounds, and energy totals.",
        failures=failures,
        metrics=metrics,
    )


def _check_grid_limits(
    config: SimulationConfig,
    summary: dict[str, Any],
    timeseries: Sequence[dict[str, str]],
    dispatch: Sequence[dict[str, str]],
) -> dict[str, Any]:
    failures: list[dict[str, Any]] = []
    network_enabled = bool((summary.get("power_flow") or {}).get("enabled"))
    import_limit = config.effective_grid_import_limit_kw
    export_limit = config.effective_grid_export_limit_kw
    dt = config.timestep_minutes / 60
    max_requested_import = 0.0
    max_requested_export = 0.0
    max_actual_import = 0.0
    max_actual_export = 0.0
    total_import = 0.0
    total_export = 0.0
    dispatch_by_step = _rows_by_step(dispatch)
    for row in timeseries:
        step = _step(row)
        requested_import = (
            _missing_or_invalid_number(
                row,
                "requested_grid_import_kw",
                step=step,
                failures=failures,
                context="grid_limits",
            )
            if network_enabled
            else _number(row.get("requested_grid_import_kw"))
        )
        requested_export = (
            _missing_or_invalid_number(
                row,
                "requested_grid_export_kw",
                step=step,
                failures=failures,
                context="grid_limits",
            )
            if network_enabled
            else _number(row.get("requested_grid_export_kw"))
        )
        actual_import = _missing_or_invalid_number(
            row,
            "grid_import_kw",
            step=step,
            failures=failures,
            context="grid_limits",
        )
        actual_export = _missing_or_invalid_number(
            row,
            "grid_export_kw",
            step=step,
            failures=failures,
            context="grid_limits",
        )
        if actual_import is None or actual_export is None:
            continue
        if requested_import is not None:
            max_requested_import = max(max_requested_import, requested_import)
        if requested_export is not None:
            max_requested_export = max(max_requested_export, requested_export)
        max_actual_import = max(max_actual_import, actual_import)
        max_actual_export = max(max_actual_export, actual_export)
        total_import += actual_import
        total_export += actual_export
        if (
            (requested_import is not None and requested_import < -MATCH_TOLERANCE)
            or (requested_export is not None and requested_export < -MATCH_TOLERANCE)
        ):
            failures.append(
                {
                    "kind": "negative_requested_grid_exchange",
                    "step": step,
                    "requested_import_kw": requested_import,
                    "requested_export_kw": requested_export,
                }
            )
        if actual_import < -MATCH_TOLERANCE or actual_export < -MATCH_TOLERANCE:
            failures.append(
                {
                    "kind": "negative_actual_grid_exchange",
                    "step": step,
                    "actual_import_kw": actual_import,
                    "actual_export_kw": actual_export,
                }
            )
        if requested_import is not None and requested_import > import_limit + MATCH_TOLERANCE:
            failures.append(
                {
                    "kind": "requested_grid_import_limit_exceeded",
                    "step": step,
                    "value_kw": requested_import,
                    "limit_kw": _safe_metric_number(import_limit),
                }
            )
        if requested_export is not None and requested_export > export_limit + MATCH_TOLERANCE:
            failures.append(
                {
                    "kind": "requested_grid_export_limit_exceeded",
                    "step": step,
                    "value_kw": requested_export,
                    "limit_kw": _safe_metric_number(export_limit),
                }
            )
        if actual_import > import_limit + MATCH_TOLERANCE:
            failures.append(
                {
                    "kind": "actual_grid_import_limit_exceeded",
                    "step": step,
                    "value_kw": actual_import,
                    "limit_kw": _safe_metric_number(import_limit),
                    "note": (
                        "Actual AC slack exchange includes solved network losses and any "
                        "protected-load supply above the nominal dispatch request."
                    ),
                }
            )
        if actual_export > export_limit + MATCH_TOLERANCE:
            failures.append(
                {
                    "kind": "actual_grid_export_limit_exceeded",
                    "step": step,
                    "value_kw": actual_export,
                    "limit_kw": _safe_metric_number(export_limit),
                }
            )
        if actual_import > MATCH_TOLERANCE and actual_export > MATCH_TOLERANCE:
            failures.append(
                {
                    "kind": "simultaneous_grid_import_export",
                    "step": step,
                    "import_kw": actual_import,
                    "export_kw": actual_export,
                }
            )
        available = _boolean(row.get("grid_available"))
        if available is False and (
            abs(actual_import) > MATCH_TOLERANCE or abs(actual_export) > MATCH_TOLERANCE
        ):
            failures.append(
                {
                    "kind": "grid_exchange_while_unavailable",
                    "step": step,
                    "actual_import_kw": actual_import,
                    "actual_export_kw": actual_export,
                }
            )
        dispatch_row = dispatch_by_step.get(step)
        if dispatch_row is not None:
            exchanges = [
                ("grid_import_kw", actual_import),
                ("grid_export_kw", actual_export),
            ]
            if requested_import is not None:
                exchanges.append(("requested_grid_import_kw", requested_import))
            if requested_export is not None:
                exchanges.append(("requested_grid_export_kw", requested_export))
            for field, ts_value in exchanges:
                dispatch_value = _number(dispatch_row.get(field))
                if dispatch_value is None or abs(dispatch_value - ts_value) > IDENTITY_TOLERANCE:
                    failures.append(
                        {
                            "kind": "timeseries_dispatch_grid_mismatch",
                            "step": step,
                            "field": field,
                            "timeseries": ts_value,
                            "dispatch": dispatch_value,
                        }
                    )
    energy = summary.get("energy_kwh") or {}
    for name, expected in (
        ("grid_import", total_import * dt),
        ("grid_export", total_export * dt),
    ):
        actual = _number(energy.get(name))
        if actual is None or abs(actual - expected) > IDENTITY_TOLERANCE:
            failures.append(
                {
                    "kind": "summary_grid_energy_mismatch",
                    "field": name,
                    "summary_kwh": actual,
                    "computed_kwh": expected,
                }
            )
    metrics = {
        "grid_import_limit_kw": _safe_metric_number(import_limit) if math.isfinite(import_limit) else None,
        "grid_export_limit_kw": _safe_metric_number(export_limit) if math.isfinite(export_limit) else None,
        "max_requested_import_kw": max_requested_import if timeseries else None,
        "max_requested_export_kw": max_requested_export if timeseries else None,
        "max_actual_import_kw": max_actual_import if timeseries else None,
        "max_actual_export_kw": max_actual_export if timeseries else None,
        "grid_import_kwh": total_import * dt,
        "grid_export_kwh": total_export * dt,
    }
    return _make_check(
        "grid_import_export_limits",
        "constraint",
        "Requested and realized grid import/export limits, availability, and energy totals.",
        failures=failures,
        metrics=metrics,
    )


def _aggregate_load_rows(
    rows: Sequence[dict[str, str]], field: str
) -> dict[int, float]:
    result: dict[int, float] = {}
    for row in rows:
        step = _step(row)
        value = _number(row.get(field))
        if step is None or value is None:
            continue
        result[step] = result.get(step, 0.0) + value
    return result


def _check_loads(
    config: SimulationConfig,
    summary: dict[str, Any],
    timeseries: Sequence[dict[str, str]],
    dispatch: Sequence[dict[str, str]],
    loads: Sequence[dict[str, str]],
) -> dict[str, Any]:
    failures: list[dict[str, Any]] = []
    dt = config.timestep_minutes / 60
    metrics: dict[str, Any] = {}
    ts_by_step = _rows_by_step(timeseries)
    dispatch_by_step = _rows_by_step(dispatch)
    per_load: dict[str, dict[str, float]] = {}
    for row in loads:
        step = _step(row)
        load_id = str(row.get("load_id", "")).strip()
        requested = _missing_or_invalid_number(
            row,
            "requested_active_power_kw",
            step=step,
            failures=failures,
            context="load_results",
        )
        reduction = _missing_or_invalid_number(
            row,
            "demand_response_reduction_kw",
            step=step,
            failures=failures,
            context="load_results",
        )
        demand_after = _missing_or_invalid_number(
            row,
            "demand_after_demand_response_kw",
            step=step,
            failures=failures,
            context="load_results",
        )
        served = _missing_or_invalid_number(
            row,
            "served_active_power_kw",
            step=step,
            failures=failures,
            context="load_results",
        )
        unserved = _missing_or_invalid_number(
            row,
            "unserved_active_power_kw",
            step=step,
            failures=failures,
            context="load_results",
        )
        fraction = _missing_or_invalid_number(
            row,
            "served_fraction",
            step=step,
            failures=failures,
            context="load_results",
        )
        energy = _missing_or_invalid_number(
            row,
            "involuntary_unserved_energy_kwh",
            step=step,
            failures=failures,
            context="load_results",
        )
        weighted = _missing_or_invalid_number(
            row,
            "weighted_unserved_energy_kwh",
            step=step,
            failures=failures,
            context="load_results",
        )
        weight = _missing_or_invalid_number(
            row,
            "priority_weight",
            step=step,
            failures=failures,
            context="load_results",
        )
        if not load_id:
            failures.append({"kind": "missing_load_id", "step": step})
        values = (
            requested,
            reduction,
            demand_after,
            served,
            unserved,
            fraction,
            energy,
            weighted,
            weight,
        )
        if any(value is None for value in values):
            continue
        assert all(value is not None for value in values)
        assert (
            requested is not None
            and reduction is not None
            and demand_after is not None
            and served is not None
            and unserved is not None
            and fraction is not None
            and energy is not None
            and weighted is not None
            and weight is not None
        )
        if reduction < -IDENTITY_TOLERANCE:
            failures.append(
                {
                    "kind": "negative_demand_response_reduction",
                    "step": step,
                    "load_id": load_id,
                    "reduction_kw": reduction,
                }
            )
        if abs(requested - reduction - demand_after) > IDENTITY_TOLERANCE:
            failures.append(
                {
                    "kind": "demand_after_demand_response_identity_mismatch",
                    "step": step,
                    "load_id": load_id,
                    "requested_minus_reduction_kw": requested - reduction,
                    "demand_after_kw": demand_after,
                }
            )
        if served < -IDENTITY_TOLERANCE or unserved < -IDENTITY_TOLERANCE:
            failures.append(
                {
                    "kind": "negative_served_or_unserved_power",
                    "step": step,
                    "load_id": load_id,
                    "served_kw": served,
                    "unserved_kw": unserved,
                }
            )
        if abs(served + unserved - demand_after) > IDENTITY_TOLERANCE:
            failures.append(
                {
                    "kind": "served_unserved_identity_mismatch",
                    "step": step,
                    "load_id": load_id,
                    "served_plus_unserved_kw": served + unserved,
                    "demand_after_kw": demand_after,
                }
            )
        if served > demand_after + IDENTITY_TOLERANCE:
            failures.append(
                {
                    "kind": "served_exceeds_demand_after",
                    "step": step,
                    "load_id": load_id,
                    "served_kw": served,
                    "demand_after_kw": demand_after,
                }
            )
        expected_fraction = (
            1.0 if demand_after <= 1e-12 else served / demand_after
        )
        if abs(fraction - expected_fraction) > IDENTITY_TOLERANCE:
            failures.append(
                {
                    "kind": "served_fraction_identity_mismatch",
                    "step": step,
                    "load_id": load_id,
                    "served_fraction": fraction,
                    "computed": expected_fraction,
                }
            )
        expected_energy = unserved * dt
        if abs(energy - expected_energy) > IDENTITY_TOLERANCE:
            failures.append(
                {
                    "kind": "involuntary_unserved_energy_identity_mismatch",
                    "step": step,
                    "load_id": load_id,
                    "energy_kwh": energy,
                    "computed_kwh": expected_energy,
                }
            )
        expected_weighted = energy * weight
        if abs(weighted - expected_weighted) > IDENTITY_TOLERANCE:
            failures.append(
                {
                    "kind": "weighted_unserved_energy_identity_mismatch",
                    "step": step,
                    "load_id": load_id,
                    "weighted_kwh": weighted,
                    "computed_kwh": expected_weighted,
                }
            )
        aggregate = per_load.setdefault(
            load_id,
            {
                "unserved_energy_kwh": 0.0,
                "weighted_unserved_energy_kwh": 0.0,
                "deferred_energy_kwh": 0.0,
                "recovered_energy_kwh": 0.0,
                "unrecovered_deferred_energy_kwh": 0.0,
                "demand_response_compensation_cost": 0.0,
                "actual_reduction_energy_kwh": 0.0,
                "priority_weight": weight,
            },
        )
        aggregate["unserved_energy_kwh"] += energy
        aggregate["weighted_unserved_energy_kwh"] += weighted
        aggregate["actual_reduction_energy_kwh"] += reduction * dt
        for source_field, target_field in (
            ("deferred_energy_kwh", "deferred_energy_kwh"),
            ("recovered_energy_kwh", "recovered_energy_kwh"),
            ("unrecovered_deferred_energy_kwh", "unrecovered_deferred_energy_kwh"),
            ("demand_response_compensation_cost", "demand_response_compensation_cost"),
        ):
            value = _number(row.get(source_field))
            if value is None:
                failures.append(
                    {
                        "kind": "missing_load_result_field",
                        "step": step,
                        "load_id": load_id,
                        "field": source_field,
                    }
                )
            else:
                aggregate[target_field] += value

    if not loads:
        for row in timeseries:
            step = _step(row)
            served = _number(row.get("served_load_kw"))
            unserved = _number(row.get("unserved_load_kw"))
            if served is None or unserved is None:
                failures.append(
                    {
                        "kind": "missing_aggregate_served_or_unserved",
                        "step": step,
                    }
                )
                continue
            if served < -IDENTITY_TOLERANCE or unserved < -IDENTITY_TOLERANCE:
                failures.append(
                    {
                        "kind": "negative_aggregate_served_or_unserved",
                        "step": step,
                        "served_kw": served,
                        "unserved_kw": unserved,
                    }
                )
    if loads:
        for step in sorted(set(ts_by_step) | set(dispatch_by_step)):
            ts_row = ts_by_step.get(step)
            dispatch_row = dispatch_by_step.get(step)
            if ts_row is None or dispatch_row is None:
                continue
            for field in ("served_load_kw", "unserved_load_kw"):
                ts_value = _number(ts_row.get(field))
                ds_value = _number(dispatch_row.get(field))
                if ts_value is None or ds_value is None or abs(ts_value - ds_value) > IDENTITY_TOLERANCE:
                    failures.append(
                        {
                            "kind": "timeseries_dispatch_load_mismatch",
                            "step": step,
                            "field": field,
                            "timeseries_kw": ts_value,
                            "dispatch_kw": ds_value,
                        }
                    )
            served_sum = _aggregate_load_rows(
                [row for row in loads if _step(row) == step], "served_active_power_kw"
            ).get(step, 0.0)
            unserved_sum = _aggregate_load_rows(
                [row for row in loads if _step(row) == step], "unserved_active_power_kw"
            ).get(step, 0.0)
            demand_after_sum = _aggregate_load_rows(
                [row for row in loads if _step(row) == step],
                "demand_after_demand_response_kw",
            ).get(step, 0.0)
            requested_sum = _aggregate_load_rows(
                [row for row in loads if _step(row) == step],
                "requested_active_power_kw",
            ).get(step, 0.0)
            reduction_sum = _aggregate_load_rows(
                [row for row in loads if _step(row) == step],
                "demand_response_reduction_kw",
            ).get(step, 0.0)
            for context, aggregate_value, ts_field, ds_field in (
                ("served", served_sum, "served_load_kw", "served_load_kw"),
                ("unserved", unserved_sum, "unserved_load_kw", "unserved_load_kw"),
                (
                    "demand_after",
                    demand_after_sum,
                    "load_kw",
                    "demand_after_demand_response_kw",
                ),
                ("requested", requested_sum, "load_kw", "requested_load_kw"),
            ):
                ts_value = _number(ts_row.get(ts_field))
                ds_value = _number(dispatch_row.get(ds_field))
                if ts_field == "load_kw" and context == "demand_after":
                    ts_value = _number(ts_row.get("load_kw"))
                    if ts_value is not None:
                        ts_value = ts_value - reduction_sum
                if (
                    ts_value is None
                    or abs(ts_value - aggregate_value) > IDENTITY_TOLERANCE
                ):
                    failures.append(
                        {
                            "kind": "load_per_load_matches_timeseries_failure",
                            "step": step,
                            "quantity": context,
                            "aggregate_kw": aggregate_value,
                            "timeseries_kw": ts_value,
                            "timeseries_field": ts_field,
                        }
                    )
                if ds_value is None or abs(ds_value - aggregate_value) > IDENTITY_TOLERANCE:
                    failures.append(
                        {
                            "kind": "load_per_load_matches_dispatch_failure",
                            "step": step,
                            "quantity": context,
                            "aggregate_kw": aggregate_value,
                            "dispatch_kw": ds_value,
                            "dispatch_field": ds_field,
                        }
                    )
    energy_summary = summary.get("energy_kwh") or {}
    total_requested = _aggregate_load_rows(loads, "requested_active_power_kw")
    total_served = _aggregate_load_rows(loads, "served_active_power_kw")
    total_unserved = _aggregate_load_rows(loads, "unserved_active_power_kw")
    timeseries_served = {
        step: _number(row.get("served_load_kw")) or 0.0
        for step, row in ts_by_step.items()
    }
    timeseries_unserved = {
        step: _number(row.get("unserved_load_kw")) or 0.0
        for step, row in ts_by_step.items()
    }
    timeseries_load = {
        step: _number(row.get("load_kw")) or 0.0
        for step, row in ts_by_step.items()
    }
    expected_energy = {
        "load_demand": sum(timeseries_load.values()) * dt,
        "served_load": (
            sum(total_served.values()) * dt
            if loads
            else sum(timeseries_served.values()) * dt
        ),
        "unserved": (
            sum(total_unserved.values()) * dt
            if loads
            else sum(timeseries_unserved.values()) * dt
        ),
        "involuntary_unserved": (
            sum(total_unserved.values()) * dt
            if loads
            else sum(timeseries_unserved.values()) * dt
        ),
    }
    for name, expected in expected_energy.items():
        actual = _number(energy_summary.get(name))
        if actual is None or abs(actual - expected) > IDENTITY_TOLERANCE:
            failures.append(
                {
                    "kind": "summary_load_energy_mismatch",
                    "field": name,
                    "summary_kwh": actual,
                    "computed_kwh": expected,
                }
            )
    if loads:
        if abs(
            sum(timeseries_served.values()) - sum(total_served.values())
        ) > IDENTITY_TOLERANCE:
            failures.append(
                {
                    "kind": "aggregate_served_energy_mismatch",
                    "timeseries_kwh": sum(timeseries_served.values()) * dt,
                    "per_load_kwh": sum(total_served.values()) * dt,
                }
            )
        if abs(
            sum(timeseries_unserved.values()) - sum(total_unserved.values())
        ) > IDENTITY_TOLERANCE:
            failures.append(
                {
                    "kind": "aggregate_unserved_energy_mismatch",
                    "timeseries_kwh": sum(timeseries_unserved.values()) * dt,
                    "per_load_kwh": sum(total_unserved.values()) * dt,
                }
            )
    load_priority = summary.get("load_priority") or {}
    total_unserved_kwh = sum(
        (value for value in total_unserved.values()), 0.0
    ) * dt if loads else sum(timeseries_unserved.values()) * dt
    weighted_total = (
        sum(item["weighted_unserved_energy_kwh"] for item in per_load.values())
        if loads
        else sum(timeseries_unserved.values()) * dt
    )
    for field, expected in (
        ("total_unserved_energy_kwh", total_unserved_kwh),
        ("weighted_unserved_energy_kwh", weighted_total),
    ):
        actual = _number(load_priority.get(field))
        if actual is None or abs(actual - expected) > IDENTITY_TOLERANCE:
            failures.append(
                {
                    "kind": "summary_load_priority_mismatch",
                    "field": field,
                    "summary": actual,
                    "computed": expected,
                }
            )
    if loads:
        summary_per_load = load_priority.get("per_load") or {}
        for load_id, aggregate in sorted(per_load.items()):
            entry = summary_per_load.get(load_id)
            if entry is None:
                failures.append(
                    {
                        "kind": "summary_missing_per_load_priority",
                        "load_id": load_id,
                    }
                )
                continue
            for field, expected in (
                ("unserved_energy_kwh", aggregate["unserved_energy_kwh"]),
                (
                    "weighted_unserved_energy_kwh",
                    aggregate["weighted_unserved_energy_kwh"],
                ),
                ("priority_weight", aggregate["priority_weight"]),
            ):
                actual = _number(entry.get(field))
                if actual is None or abs(actual - expected) > IDENTITY_TOLERANCE:
                    failures.append(
                        {
                            "kind": "summary_per_load_priority_mismatch",
                            "load_id": load_id,
                            "field": field,
                            "summary": actual,
                            "computed": expected,
                        }
                    )
        unallocated = max(
            0.0,
            total_unserved_kwh
            - sum(item["unserved_energy_kwh"] for item in per_load.values()),
        )
        actual_unallocated = _number(
            load_priority.get("unallocated_unserved_energy_kwh")
        )
        if (
            actual_unallocated is None
            or abs(actual_unallocated - unallocated) > IDENTITY_TOLERANCE
        ):
            failures.append(
                {
                    "kind": "summary_unallocated_unserved_mismatch",
                    "summary": actual_unallocated,
                    "computed": unallocated,
                }
            )
    demand_response = summary.get("demand_response") or {}
    dr_per_load = demand_response.get("per_load") or {}
    if loads:
        for load_id, aggregate in sorted(per_load.items()):
            entry = dr_per_load.get(load_id)
            for summary_field, computed_field in (
                ("actual_reduction_energy_kwh", "actual_reduction_energy_kwh"),
                ("deferred_energy_kwh", "deferred_energy_kwh"),
                ("recovered_energy_kwh", "recovered_energy_kwh"),
                ("unrecovered_energy_kwh", "unrecovered_deferred_energy_kwh"),
                ("compensation_cost", "demand_response_compensation_cost"),
            ):
                expected = aggregate[computed_field]
                actual = _number(entry.get(summary_field)) if entry is not None else None
                if entry is None and abs(expected) <= IDENTITY_TOLERANCE:
                    continue
                if actual is None or abs(actual - expected) > IDENTITY_TOLERANCE:
                    failures.append(
                        {
                            "kind": "summary_demand_response_per_load_mismatch",
                            "load_id": load_id,
                            "field": summary_field,
                            "summary": actual,
                            "computed": expected,
                        }
                    )
        totals = {
            "total_requested_reduction_energy_kwh": sum(
                (_number(item.get("requested_reduction_energy_kwh")) or 0.0)
                for item in dr_per_load.values()
            ),
            "total_actual_reduction_energy_kwh": sum(
                (_number(item.get("actual_reduction_energy_kwh")) or 0.0)
                for item in dr_per_load.values()
            ),
            "total_deferred_energy_kwh": sum(
                (_number(item.get("deferred_energy_kwh")) or 0.0)
                for item in dr_per_load.values()
            ),
            "total_recovered_energy_kwh": sum(
                (_number(item.get("recovered_energy_kwh")) or 0.0)
                for item in dr_per_load.values()
            ),
            "total_unrecovered_energy_kwh": sum(
                (_number(item.get("unrecovered_energy_kwh")) or 0.0)
                for item in dr_per_load.values()
            ),
            "total_compensation_cost": sum(
                (_number(item.get("compensation_cost")) or 0.0)
                for item in dr_per_load.values()
            ),
        }
        for name, expected in totals.items():
            actual = _number(demand_response.get(name))
            if actual is None or abs(actual - expected) > IDENTITY_TOLERANCE:
                failures.append(
                    {
                        "kind": "summary_demand_response_total_mismatch",
                        "field": name,
                        "summary": actual,
                        "computed": expected,
                    }
                )
    metrics.update(
        {
            "explicit_load_row_count": len(loads),
            "total_requested_kwh": (
                sum(total_requested.values()) * dt
                if loads
                else sum(timeseries_load.values()) * dt
            ),
            "total_served_kwh": expected_energy["served_load"],
            "total_unserved_kwh": expected_energy["unserved"],
            "total_weighted_unserved_kwh": weighted_total,
            "total_demand_response_reduction_kwh": (
                sum(item["actual_reduction_energy_kwh"] for item in per_load.values())
            ),
        }
    )
    return _make_check(
        "load_served_unserved_demand_response_weighted_shedding",
        "accounting",
        "Load demand, served/unserved energy, demand response, and priority-weighted shedding identities.",
        failures=failures,
        metrics=metrics,
    )


def _check_statcom(
    config: SimulationConfig,
    timeseries: Sequence[dict[str, str]],
    power_flow: Sequence[dict[str, str]],
) -> dict[str, Any]:
    if not config.statcoms:
        return _make_check(
            "statcom_reactive_power_limits",
            "constraint",
            "Configured STATCOM reactive output within device limits.",
            applicable=False,
            metrics={},
            note="No STATCOM configured in this run.",
        )
    failures: list[dict[str, Any]] = []
    specs = {item.id: item.component_spec() for item in config.statcoms}
    metrics: dict[str, Any] = {}
    for row in timeseries:
        step = _step(row)
        payload = _json_cell(row.get("statcom_reactive_kvar"), {})
        if not isinstance(payload, dict):
            failures.append(
                {
                    "kind": "invalid_statcom_reactive_export",
                    "step": step,
                }
            )
            continue
        for device_id, spec in specs.items():
            if device_id not in payload:
                failures.append(
                    {
                        "kind": "missing_statcom_device_output",
                        "step": step,
                        "device_id": device_id,
                    }
                )
                continue
            q_value = _number(payload.get(device_id))
            if q_value is None:
                failures.append(
                    {
                        "kind": "missing_statcom_reactive_value",
                        "step": step,
                        "device_id": device_id,
                    }
                )
                continue
            metrics.setdefault(device_id, {})["minimum_q_kvar"] = min(
                q_value,
                metrics.setdefault(device_id, {}).get("minimum_q_kvar", q_value),
            )
            metrics[device_id]["maximum_q_kvar"] = max(
                q_value,
                metrics[device_id].get("maximum_q_kvar", q_value),
            )
            if (
                q_value < spec.effective_min_q_kvar - BALANCE_TOLERANCE_KW
                or q_value > spec.effective_max_q_kvar + BALANCE_TOLERANCE_KW
            ):
                failures.append(
                    {
                        "kind": "statcom_reactive_limit_exceeded",
                        "step": step,
                        "device_id": device_id,
                        "q_kvar": q_value,
                        "limits_kvar": [
                            _safe_metric_number(spec.effective_min_q_kvar),
                            _safe_metric_number(spec.effective_max_q_kvar),
                        ],
                    }
                )
    for row in power_flow:
        if _boolean(row.get("converged")) is not True:
            continue
        step = _step(row)
        dispatch = _json_cell(row.get("reactive_dispatch"), [])
        if not isinstance(dispatch, list):
            failures.append(
                {
                    "kind": "invalid_reactive_dispatch_export",
                    "step": step,
                }
            )
            continue
        entries = {
            str(item.get("device_id")): item
            for item in dispatch
            if isinstance(item, dict) and item.get("device_kind") == "statcom"
        }
        for device_id, spec in specs.items():
            entry = entries.get(device_id)
            if entry is None:
                failures.append(
                    {
                        "kind": "missing_solved_statcom_dispatch",
                        "step": step,
                        "device_id": device_id,
                    }
                )
                continue
            q_value = _number(entry.get("applied_reactive_kvar"))
            if q_value is None:
                failures.append(
                    {
                        "kind": "missing_solved_statcom_q",
                        "step": step,
                        "device_id": device_id,
                    }
                )
                continue
            if (
                q_value < spec.effective_min_q_kvar - BALANCE_TOLERANCE_KW
                or q_value > spec.effective_max_q_kvar + BALANCE_TOLERANCE_KW
            ):
                failures.append(
                    {
                        "kind": "solved_statcom_reactive_limit_exceeded",
                        "step": step,
                        "device_id": device_id,
                        "q_kvar": q_value,
                        "limits_kvar": [
                            _safe_metric_number(spec.effective_min_q_kvar),
                            _safe_metric_number(spec.effective_max_q_kvar),
                        ],
                    }
                )
    return _make_check(
        "statcom_reactive_power_limits",
        "constraint",
        "Configured STATCOM reactive output within device limits.",
        failures=failures,
        metrics=metrics,
    )


def _check_voltage(
    config: SimulationConfig,
    summary: dict[str, Any],
    power_flow: Sequence[dict[str, str]],
    buses: Sequence[dict[str, str]],
) -> dict[str, Any]:
    if config.environment != "ieee33":
        return _make_check(
            "voltage_constraints",
            "constraint",
            "Active bus voltage magnitudes within configured limits on converged snapshots.",
            applicable=False,
            metrics={},
            note="AC voltage constraints are not applicable to standalone runs.",
        )
    failures: list[dict[str, Any]] = []
    dt = config.timestep_minutes / 60
    converged_steps = {
        _step(row)
        for row in power_flow
        if _boolean(row.get("converged")) is True
    }
    outside_steps: set[int] = set()
    outside_bus_intervals = 0
    voltage_values: list[float] = []
    voltage_deviations: list[float] = []
    for row in buses:
        step = _step(row)
        bus = _number(row.get("bus"))
        if step is None or bus is None:
            failures.append(
                {"kind": "invalid_bus_voltage_row", "step": step}
            )
            continue
        in_service = _boolean(row.get("in_service"))
        voltage = _number(row.get("voltage_pu"))
        if in_service is False:
            continue
        if in_service is None:
            failures.append(
                {
                    "kind": "missing_bus_in_service_flag",
                    "step": step,
                    "bus": int(bus),
                }
            )
            continue
        if step not in converged_steps:
            failures.append(
                {
                    "kind": "bus_voltage_present_for_nonconverged_step",
                    "step": step,
                    "bus": int(bus),
                }
            )
            continue
        if voltage is None:
            failures.append(
                {
                    "kind": "missing_bus_voltage",
                    "step": step,
                    "bus": int(bus),
                }
            )
            continue
        voltage_values.append(voltage)
        voltage_deviations.append(abs(voltage - 1.0))
        if (
            voltage < config.min_voltage_pu - VOLTAGE_TOLERANCE_PU
            or voltage > config.max_voltage_pu + VOLTAGE_TOLERANCE_PU
        ):
            outside_steps.add(step)
            outside_bus_intervals += 1
            failures.append(
                {
                    "kind": "voltage_limit_violation",
                    "step": step,
                    "bus": int(bus),
                    "voltage_pu": voltage,
                    "limits_pu": [config.min_voltage_pu, config.max_voltage_pu],
                }
            )
    summary_power_flow = summary.get("power_flow") or {}
    computed_violation_intervals = len(outside_steps)
    summary_violation_intervals = _number(
        summary_power_flow.get("voltage_violation_intervals")
    )
    if (
        summary_violation_intervals is None
        or int(summary_violation_intervals) != computed_violation_intervals
    ):
        failures.append(
            {
                "kind": "summary_voltage_violation_interval_mismatch",
                "summary": summary_violation_intervals,
                "computed": computed_violation_intervals,
            }
        )
    summary_violation_duration = _number(
        summary_power_flow.get("voltage_violation_duration_hours")
    )
    expected_duration = computed_violation_intervals * dt
    if (
        summary_violation_duration is None
        or abs(summary_violation_duration - expected_duration) > IDENTITY_TOLERANCE
    ):
        failures.append(
            {
                "kind": "summary_voltage_violation_duration_mismatch",
                "summary_hours": summary_violation_duration,
                "computed_hours": expected_duration,
            }
        )
    summary_min = _number(summary_power_flow.get("minimum_voltage_pu"))
    summary_max = _number(summary_power_flow.get("maximum_voltage_pu"))
    computed_min = min(voltage_values) if voltage_values else None
    computed_max = max(voltage_values) if voltage_values else None
    if computed_min is not None and (
        summary_min is None or abs(summary_min - computed_min) > 1e-6
    ):
        failures.append(
            {
                "kind": "summary_minimum_voltage_mismatch",
                "summary_pu": summary_min,
                "computed_pu": computed_min,
            }
        )
    if computed_max is not None and (
        summary_max is None or abs(summary_max - computed_max) > 1e-6
    ):
        failures.append(
            {
                "kind": "summary_maximum_voltage_mismatch",
                "summary_pu": summary_max,
                "computed_pu": computed_max,
            }
        )
    if buses:
        all_voltages = [
            value
            for row in buses
            if (value := _number(row.get("voltage_pu"))) is not None
        ]
        expected_deviation = (
            sum(abs(value - 1.0) for value in all_voltages) / len(buses)
            if buses and all_voltages
            else None
        )
        summary_deviation = _number(summary_power_flow.get("voltage_deviation_pu"))
        if expected_deviation is not None and (
            summary_deviation is None
            or abs(summary_deviation - expected_deviation) > 1e-6
        ):
            failures.append(
                {
                    "kind": "summary_voltage_deviation_mismatch",
                    "summary_pu": summary_deviation,
                    "computed_pu": expected_deviation,
                }
            )
    metrics = {
        "voltage_limit_violation_intervals": computed_violation_intervals,
        "voltage_limit_violation_bus_intervals": outside_bus_intervals,
        "minimum_voltage_pu": computed_min,
        "maximum_voltage_pu": computed_max,
        "limits_pu": [config.min_voltage_pu, config.max_voltage_pu],
    }
    return _make_check(
        "voltage_constraints",
        "constraint",
        "Active bus voltage magnitudes within configured limits on converged snapshots.",
        failures=failures,
        metrics=metrics,
    )


def _check_thermal(
    config: SimulationConfig,
    summary: dict[str, Any],
    metadata: dict[str, Any] | None,
    power_flow: Sequence[dict[str, str]],
    lines: Sequence[dict[str, str]],
) -> dict[str, Any]:
    if config.environment != "ieee33":
        return _make_check(
            "thermal_constraints_valid_ratings_only",
            "constraint",
            "Branch loading and thermal overloads are assessed only with valid current ratings.",
            applicable=False,
            metrics={},
            note="AC branch thermal constraints are not applicable to standalone runs.",
        )
    failures: list[dict[str, Any]] = []
    dt = config.timestep_minutes / 60
    power_flow_summary = summary.get("power_flow") or {}
    thermal_available = bool(
        power_flow_summary.get("thermal_limit_assessment_available")
    )
    if metadata is not None:
        metadata_flag = metadata.get("thermal_limit_assessment_available")
        if metadata_flag is not None and bool(metadata_flag) != thermal_available:
            failures.append(
                {
                    "kind": "thermal_assessment_metadata_mismatch",
                    "summary": thermal_available,
                    "metadata": bool(metadata_flag),
                }
            )
    valid_rating_count = 0
    loading_values: list[tuple[int | None, float]] = []
    for row in lines:
        step = _step(row)
        line_id = row.get("branch_id") or row.get("line")
        rated_current = _number(row.get("rated_current_a"))
        loading = _number(row.get("loading_percent"))
        current = _number(row.get("current_a"))
        if rated_current is not None:
            valid_rating_count += 1
            if rated_current <= 0:
                failures.append(
                    {
                        "kind": "nonpositive_branch_rating",
                        "step": step,
                        "branch": line_id,
                        "rated_current_a": rated_current,
                    }
                )
            if loading is None:
                failures.append(
                    {
                        "kind": "missing_loading_for_valid_rating",
                        "step": step,
                        "branch": line_id,
                    }
                )
            else:
                loading_values.append((step, loading))
                if current is not None:
                    expected_loading = abs(current) / rated_current * 100.0
                    if abs(expected_loading - loading) > 1e-3:
                        failures.append(
                            {
                                "kind": "branch_loading_identity_mismatch",
                                "step": step,
                                "branch": line_id,
                                "loading_percent": loading,
                                "computed_percent": expected_loading,
                            }
                        )
        elif loading is not None:
            failures.append(
                {
                    "kind": "loading_without_valid_rating",
                    "step": step,
                    "branch": line_id,
                    "loading_percent": loading,
                }
            )
    if not thermal_available:
        if valid_rating_count:
            failures.append(
                {
                    "kind": "valid_ratings_present_while_thermal_unavailable",
                    "valid_rating_row_count": valid_rating_count,
                }
            )
        for field in (
            "maximum_line_loading_percent",
            "line_overload_intervals",
            "line_overload_duration_hours",
            "thermal_overload_events",
            "thermal_overload_branches",
        ):
            if power_flow_summary.get(field) is not None:
                failures.append(
                    {
                        "kind": "thermal_claim_without_valid_ratings",
                        "field": field,
                        "value": power_flow_summary.get(field),
                    }
                )
        for item in power_flow_summary.get("branch_metrics") or []:
            if isinstance(item, dict) and (
                item.get("rated_current_a") is not None
                or item.get("loading_percent") is not None
            ):
                failures.append(
                    {
                        "kind": "branch_rating_or_loading_present_without_valid_ratings",
                        "branch": item.get("branch_id"),
                    }
                )
        summary_scope = str(power_flow_summary.get("constraint_assessment_scope") or "")
        if "unavailable" not in summary_scope.lower():
            failures.append(
                {
                    "kind": "thermal_assessment_scope_missing_unavailable_statement",
                    "constraint_assessment_scope": summary_scope,
                }
            )
        metrics = {
            "thermal_limit_assessment_available": False,
            "valid_rating_row_count": valid_rating_count,
            "loading_row_count": len(loading_values),
        }
        return _make_check(
            "thermal_constraints_valid_ratings_only",
            "constraint",
            "Branch loading and thermal overloads are assessed only with valid current ratings.",
            failures=failures,
            metrics=metrics,
            note=(
                "IEEE-33 placeholder 99999 kA ratings are treated as unavailable by the "
                "branch-metric layer; no thermal feasibility claim is made."
            ),
        )
    if not valid_rating_count:
        failures.append(
            {
                "kind": "thermal_assessment_claimed_without_valid_ratings",
                "valid_rating_row_count": 0,
            }
        )
    overload_rows = [
        (step, loading)
        for step, loading in loading_values
        if loading > config.max_line_loading_pct + 1e-9
    ]
    for step, loading in overload_rows[:MAX_FAILURE_EXAMPLES]:
        failures.append(
            {
                "kind": "branch_thermal_overload",
                "step": step,
                "loading_percent": loading,
                "limit_percent": config.max_line_loading_pct,
            }
        )
    overload_steps = {step for step, _ in overload_rows if step is not None}
    summary_max = _number(power_flow_summary.get("maximum_line_loading_percent"))
    computed_max = max((value for _, value in loading_values), default=None)
    if computed_max is not None and (
        summary_max is None or abs(summary_max - computed_max) > 1e-6
    ):
        failures.append(
            {
                "kind": "summary_maximum_line_loading_mismatch",
                "summary_percent": summary_max,
                "computed_percent": computed_max,
            }
        )
    summary_overload_events = _number(
        power_flow_summary.get("thermal_overload_events")
    )
    computed_overload_events = len(
        [value for _, value in loading_values if value > config.max_line_loading_pct + 1e-9]
    )
    if summary_overload_events is None or int(summary_overload_events) != computed_overload_events:
        failures.append(
            {
                "kind": "summary_thermal_overload_event_mismatch",
                "summary": summary_overload_events,
                "computed": computed_overload_events,
            }
        )
    summary_intervals = _number(power_flow_summary.get("line_overload_intervals"))
    if summary_intervals is None or int(summary_intervals) != len(overload_steps):
        failures.append(
            {
                "kind": "summary_line_overload_interval_mismatch",
                "summary": summary_intervals,
                "computed": len(overload_steps),
            }
        )
    summary_duration = _number(power_flow_summary.get("line_overload_duration_hours"))
    expected_duration = len(overload_steps) * dt
    if summary_duration is None or abs(summary_duration - expected_duration) > IDENTITY_TOLERANCE:
        failures.append(
            {
                "kind": "summary_line_overload_duration_mismatch",
                "summary_hours": summary_duration,
                "computed_hours": expected_duration,
            }
        )
    metrics = {
        "thermal_limit_assessment_available": True,
        "valid_rating_row_count": valid_rating_count,
        "loading_row_count": len(loading_values),
        "thermal_overload_row_count": len(overload_rows),
        "line_overload_intervals": len(overload_steps),
        "maximum_line_loading_percent": computed_max,
    }
    return _make_check(
        "thermal_constraints_valid_ratings_only",
        "constraint",
        "Branch loading and thermal overloads are assessed only with valid current ratings.",
        failures=failures,
        metrics=metrics,
    )


def _check_dispatch_network_consistency(
    config: SimulationConfig,
    summary: dict[str, Any],
    timeseries: Sequence[dict[str, str]],
    dispatch: Sequence[dict[str, str]],
    power_flow: Sequence[dict[str, str]],
    buses: Sequence[dict[str, str]],
    lines: Sequence[dict[str, str]],
    network_results: Sequence[dict[str, str]],
) -> dict[str, Any]:
    failures: list[dict[str, Any]] = []
    ts_by_step = _rows_by_step(timeseries)
    dispatch_by_step = _rows_by_step(dispatch)
    pf_by_step = _rows_by_step(power_flow)
    for step in sorted(set(ts_by_step) | set(dispatch_by_step)):
        ts_row = ts_by_step.get(step)
        dispatch_row = dispatch_by_step.get(step)
        if ts_row is None or dispatch_row is None:
            failures.append(
                {
                    "kind": "timeseries_dispatch_step_mismatch",
                    "step": step,
                    "timeseries_present": ts_row is not None,
                    "dispatch_present": dispatch_row is not None,
                }
            )
            continue
        comparisons = (
            ("pv_generation_kw", "pv_used_kw"),
            ("pv_curtailed_kw", "pv_curtailed_kw"),
            ("wind_generation_kw", "wind_used_kw"),
            ("wind_curtailed_kw", "wind_curtailed_kw"),
            ("battery_power_kw", "battery_power_kw"),
            ("battery_soc", "battery_soc"),
            ("grid_import_kw", "grid_import_kw"),
            ("grid_export_kw", "grid_export_kw"),
            ("served_load_kw", "served_load_kw"),
            ("unserved_load_kw", "unserved_load_kw"),
            ("active_network_losses_kw", "active_network_losses_kw"),
            ("reactive_network_losses_kvar", "reactive_network_losses_kvar"),
            ("ac_active_power_balance_residual_kw", "ac_active_power_balance_residual_kw"),
            ("ac_reactive_power_balance_residual_kvar", "ac_reactive_power_balance_residual_kvar"),
        )
        for ts_field, dispatch_field in comparisons:
            ts_value = _number(ts_row.get(ts_field))
            ds_value = _number(dispatch_row.get(dispatch_field))
            if ts_value is None and ds_value is None:
                continue
            if (
                ts_value is None
                or ds_value is None
                or abs(ts_value - ds_value) > IDENTITY_TOLERANCE
            ):
                failures.append(
                    {
                        "kind": "timeseries_source_dispatch_mismatch",
                        "step": step,
                        "field": ts_field,
                        "timeseries": ts_value,
                        "source_dispatch": ds_value,
                    }
                )
        ts_statcom = _json_cell(ts_row.get("statcom_reactive_kvar"), {})
        ds_statcom = _json_cell(dispatch_row.get("statcom_reactive_kvar"), {})
        if isinstance(ts_statcom, dict) and isinstance(ds_statcom, dict):
            for device_id in sorted(set(ts_statcom) | set(ds_statcom)):
                left = _number(ts_statcom.get(device_id))
                right = _number(ds_statcom.get(device_id))
                if left != right and not (
                    left is not None and right is not None and abs(left - right) <= MATCH_TOLERANCE
                ):
                    failures.append(
                        {
                            "kind": "timeseries_source_dispatch_statcom_mismatch",
                            "step": step,
                            "device_id": device_id,
                            "timeseries_kvar": left,
                            "source_dispatch_kvar": right,
                        }
                    )
        flow_row = pf_by_step.get(step)
        if flow_row is not None:
            for ts_field, flow_field in (
                ("requested_grid_import_kw", "requested_grid_import_kw"),
                ("requested_grid_export_kw", "requested_grid_export_kw"),
                ("active_network_losses_kw", "active_losses_kw"),
                ("reactive_network_losses_kvar", "reactive_losses_kvar"),
                ("ac_active_power_balance_residual_kw", "active_power_balance_residual_kw"),
                ("ac_reactive_power_balance_residual_kvar", "reactive_power_balance_residual_kvar"),
            ):
                ts_value = _number(ts_row.get(ts_field))
                flow_value = _number(flow_row.get(flow_field))
                if ts_value is None and flow_value is None:
                    continue
                if (
                    ts_value is None
                    or flow_value is None
                    or abs(ts_value - flow_value) > IDENTITY_TOLERANCE
                ):
                    failures.append(
                        {
                            "kind": "timeseries_power_flow_mismatch",
                            "step": step,
                            "field": ts_field,
                            "timeseries": ts_value,
                            "power_flow": flow_value,
                        }
                    )
            if _boolean(flow_row.get("converged")) is True:
                import_value = _number(ts_row.get("grid_import_kw"))
                export_value = _number(ts_row.get("grid_export_kw"))
                exchange = _number(flow_row.get("grid_active_exchange_kw"))
                if (
                    import_value is not None
                    and export_value is not None
                    and exchange is not None
                    and abs((import_value - export_value) - exchange) > IDENTITY_TOLERANCE
                ):
                    failures.append(
                        {
                            "kind": "grid_active_exchange_mismatch",
                            "step": step,
                            "net_import_kw": import_value - export_value,
                            "grid_active_exchange_kw": exchange,
                        }
                    )
    for step, flow_row in pf_by_step.items():
        if _boolean(flow_row.get("converged")) is not True:
            continue
        flow_active = _number(flow_row.get("active_losses_kw"))
        flow_reactive = _number(flow_row.get("reactive_losses_kvar"))
        step_lines = [row for row in lines if _step(row) == step]
        if not step_lines:
            failures.append(
                {
                    "kind": "missing_line_rows_for_converged_snapshot",
                    "step": step,
                }
            )
            continue
        active_values = [
            value
            for row in step_lines
            if (value := _number(row.get("active_loss_kw"))) is not None
        ]
        reactive_values = [
            value
            for row in step_lines
            if (value := _number(row.get("reactive_loss_kvar"))) is not None
        ]
        if flow_active is not None and active_values:
            aggregate = sum(active_values)
            if abs(aggregate - flow_active) > 1e-3:
                failures.append(
                    {
                        "kind": "line_active_loss_aggregation_mismatch",
                        "step": step,
                        "line_sum_kw": aggregate,
                        "power_flow_kw": flow_active,
                    }
                )
        if flow_reactive is not None and reactive_values:
            aggregate = sum(reactive_values)
            if abs(aggregate - flow_reactive) > 1e-3:
                failures.append(
                    {
                        "kind": "line_reactive_loss_aggregation_mismatch",
                        "step": step,
                        "line_sum_kvar": aggregate,
                        "power_flow_kvar": flow_reactive,
                    }
                )
    if config.environment == "ieee33":
        network_snapshots = [
            row for row in network_results if row.get("record_type") == "snapshot"
        ]
        network_buses = [
            row for row in network_results if row.get("record_type") == "bus"
        ]
        network_lines = [
            row for row in network_results if row.get("record_type") == "line"
        ]
        if len(network_snapshots) != len(power_flow):
            failures.append(
                {
                    "kind": "network_results_snapshot_count_mismatch",
                    "network_rows": len(network_snapshots),
                    "power_flow_rows": len(power_flow),
                }
            )
        else:
            pf_index = _rows_by_step(power_flow)
            for row in network_snapshots:
                step = _step(row)
                source = pf_index.get(step)
                if source is None:
                    failures.append(
                        {
                            "kind": "network_results_snapshot_step_mismatch",
                            "step": step,
                        }
                    )
                    continue
                for field in (
                    "converged",
                    "constraint_feasible",
                    "active_losses_kw",
                    "reactive_losses_kvar",
                    "active_power_balance_residual_kw",
                    "reactive_power_balance_residual_kvar",
                ):
                    left = _number(row.get(field))
                    right = _number(source.get(field))
                    if field in {"converged", "constraint_feasible"}:
                        if _boolean(row.get(field)) != _boolean(source.get(field)):
                            failures.append(
                                {
                                    "kind": "network_results_snapshot_field_mismatch",
                                    "step": step,
                                    "field": field,
                                }
                            )
                    elif left is None and right is None:
                        continue
                    elif left is None or right is None or abs(left - right) > MATCH_TOLERANCE:
                        failures.append(
                            {
                                "kind": "network_results_snapshot_field_mismatch",
                                "step": step,
                                "field": field,
                                "network_results": left,
                                "power_flow": right,
                            }
                        )
        if len(network_buses) != len(buses):
            failures.append(
                {
                    "kind": "network_results_bus_count_mismatch",
                    "network_rows": len(network_buses),
                    "bus_voltage_rows": len(buses),
                }
            )
        else:
            bus_lookup = {
                (_step(row), int(_number(row.get("bus")) or 0)): row for row in buses
            }
            for row in network_buses:
                step = _step(row)
                bus = _number(row.get("bus"))
                if step is None or bus is None:
                    continue
                source = bus_lookup.get((step, int(bus)))
                if source is None:
                    failures.append(
                        {
                            "kind": "network_results_bus_mismatch",
                            "step": step,
                            "bus": int(bus),
                        }
                    )
                    continue
                left = _number(row.get("voltage_pu"))
                right = _number(source.get("voltage_pu"))
                if left is None and right is None:
                    continue
                if left is None or right is None or abs(left - right) > MATCH_TOLERANCE:
                    failures.append(
                        {
                            "kind": "network_results_bus_voltage_mismatch",
                            "step": step,
                            "bus": int(bus),
                            "network_results_pu": left,
                            "bus_voltages_pu": right,
                        }
                    )
        if len(network_lines) != len(lines):
            failures.append(
                {
                    "kind": "network_results_line_count_mismatch",
                    "network_rows": len(network_lines),
                    "line_loading_rows": len(lines),
                }
            )
        else:
            line_lookup = {
                (
                    _step(row),
                    str(row.get("line")),
                ): row
                for row in lines
            }
            for row in network_lines:
                step = _step(row)
                line = str(row.get("line"))
                source = line_lookup.get((step, line))
                if source is None:
                    failures.append(
                        {
                            "kind": "network_results_line_mismatch",
                            "step": step,
                            "line": line,
                        }
                    )
                    continue
                for field in ("current_a", "active_loss_kw", "loading_percent"):
                    left = _number(row.get(field))
                    right = _number(source.get(field))
                    if left is None and right is None:
                        continue
                    if left is None or right is None or abs(left - right) > MATCH_TOLERANCE:
                        failures.append(
                            {
                                "kind": "network_results_line_field_mismatch",
                                "step": step,
                                "line": line,
                                "field": field,
                                "network_results": left,
                                "line_loadings": right,
                            }
                        )
    metrics = {
        "timeseries_steps": len(timeseries),
        "source_dispatch_steps": len(dispatch),
        "power_flow_steps": len(power_flow),
        "bus_voltage_rows": len(buses),
        "line_loading_rows": len(lines),
        "network_results_rows": len(network_results),
    }
    return _make_check(
        "dispatch_network_consistency",
        "consistency",
        "Consistency among time series, source dispatch, power flow, branch, bus, and combined network exports.",
        failures=failures,
        metrics=metrics,
    )


def _check_ac_status(
    config: SimulationConfig,
    summary: dict[str, Any],
    power_flow: Sequence[dict[str, str]],
    buses: Sequence[dict[str, str]],
    lines: Sequence[dict[str, str]],
) -> dict[str, Any]:
    if config.environment != "ieee33":
        return _make_check(
            "ac_status_classification",
            "consistency",
            "Converged/infeasible/failed AC snapshot classification and summary consistency.",
            applicable=False,
            metrics={},
            note="AC power-flow status classification is not applicable to standalone runs.",
        )
    failures: list[dict[str, Any]] = []
    flow_summary = summary.get("power_flow") or {}
    expected_steps = config.time_steps
    if len(power_flow) != expected_steps:
        failures.append(
            {
                "kind": "power_flow_row_count_mismatch",
                "rows": len(power_flow),
                "expected": expected_steps,
            }
        )
    status_counts: dict[str, int] = {}
    converged_steps: list[int] = []
    failed_steps: list[int] = []
    infeasible_steps: list[int] = []
    constraint_violation_count = 0
    constraint_feasible_values: list[bool] = []
    for row in power_flow:
        step = _step(row)
        converged = _boolean(row.get("converged"))
        status = str(row.get("network_solve_status") or "").strip()
        if status:
            status_counts[status] = status_counts.get(status, 0) + 1
        constraint_feasible = _boolean(row.get("constraint_feasible"))
        violations = _json_cell(row.get("constraint_violations"), [])
        if not isinstance(violations, list):
            failures.append(
                {
                    "kind": "invalid_constraint_violations_export",
                    "step": step,
                }
            )
            violations = []
        topology_valid = _boolean(row.get("topology_valid"))
        failure_reason = str(row.get("failure_reason") or "").strip()
        if converged is True:
            converged_steps.append(step) if step is not None else None
            constraint_violation_count += len(violations)
            if status not in {"CONVERGED_FEASIBLE", "CONVERGED_INFEASIBLE"}:
                failures.append(
                    {
                        "kind": "unexpected_converged_status",
                        "step": step,
                        "network_solve_status": status,
                    }
                )
            if constraint_feasible is None:
                failures.append(
                    {
                        "kind": "missing_converged_constraint_feasible",
                        "step": step,
                    }
                )
            else:
                constraint_feasible_values.append(constraint_feasible)
                expected_feasible = bool(topology_valid) and len(violations) == 0
                if topology_valid is not None and constraint_feasible != expected_feasible:
                    failures.append(
                        {
                            "kind": "constraint_feasible_classification_mismatch",
                            "step": step,
                            "constraint_feasible": constraint_feasible,
                            "topology_valid": topology_valid,
                            "violation_count": len(violations),
                        }
                    )
                expected_status = (
                    "CONVERGED_FEASIBLE"
                    if constraint_feasible
                    else "CONVERGED_INFEASIBLE"
                )
                if status and status != expected_status:
                    failures.append(
                        {
                            "kind": "solve_status_constraint_classification_mismatch",
                            "step": step,
                            "network_solve_status": status,
                            "expected": expected_status,
                        }
                    )
                if not constraint_feasible and status == "CONVERGED_INFEASIBLE":
                    infeasible_steps.append(step) if step is not None else None
                    if topology_valid is True and not violations:
                        failures.append(
                            {
                                "kind": "infeasible_status_without_recorded_violation",
                                "step": step,
                            }
                        )
            if failure_reason:
                failures.append(
                    {
                        "kind": "converged_snapshot_has_failure_reason",
                        "step": step,
                        "failure_reason": failure_reason,
                    }
                )
        elif converged is False:
            failed_steps.append(step) if step is not None else None
            if status != "NON_CONVERGED":
                failures.append(
                    {
                        "kind": "unexpected_nonconverged_status",
                        "step": step,
                        "network_solve_status": status,
                    }
                )
            if constraint_feasible is True:
                failures.append(
                    {
                        "kind": "failed_snapshot_marked_constraint_feasible",
                        "step": step,
                    }
                )
            if not failure_reason:
                failures.append(
                    {
                        "kind": "failed_snapshot_missing_failure_reason",
                        "step": step,
                    }
                )
            for field in (
                "active_losses_kw",
                "reactive_losses_kvar",
                "active_power_balance_residual_kw",
                "reactive_power_balance_residual_kvar",
                "maximum_line_loading_percent",
                "grid_active_exchange_kw",
                "grid_reactive_exchange_kvar",
            ):
                if _number(row.get(field)) is not None:
                    failures.append(
                        {
                            "kind": "failed_snapshot_has_solved_value",
                            "step": step,
                            "field": field,
                        }
                    )
            if violations:
                failures.append(
                    {
                        "kind": "failed_snapshot_has_final_violations",
                        "step": step,
                        "violation_count": len(violations),
                    }
                )
            if any(_step(item) == step for item in buses):
                failures.append(
                    {
                        "kind": "failed_snapshot_has_bus_voltage_rows",
                        "step": step,
                    }
                )
            if any(_step(item) == step for item in lines):
                failures.append(
                    {
                        "kind": "failed_snapshot_has_line_rows",
                        "step": step,
                    }
                )
        else:
            failures.append(
                {
                    "kind": "missing_or_invalid_converged_flag",
                    "step": step,
                }
            )
    summary_converged = _number(flow_summary.get("converged_intervals"))
    if summary_converged is None or int(summary_converged) != len(converged_steps):
        failures.append(
            {
                "kind": "summary_converged_intervals_mismatch",
                "summary": summary_converged,
                "computed": len(converged_steps),
            }
        )
    summary_failed = flow_summary.get("failed_intervals")
    if summary_failed != sorted(step for step in failed_steps if step is not None):
        failures.append(
            {
                "kind": "summary_failed_intervals_mismatch",
                "summary": summary_failed,
                "computed": sorted(step for step in failed_steps if step is not None),
            }
        )
    expected_rate = len(converged_steps) / expected_steps if expected_steps else None
    summary_rate = _number(flow_summary.get("convergence_rate"))
    if expected_rate is not None and (
        summary_rate is None or abs(summary_rate - expected_rate) > 1e-9
    ):
        failures.append(
            {
                "kind": "summary_convergence_rate_mismatch",
                "summary": summary_rate,
                "computed": expected_rate,
            }
        )
    if flow_summary.get("all_intervals_assessed") != (
        len(converged_steps) == expected_steps
    ):
        failures.append(
            {
                "kind": "summary_all_intervals_assessed_mismatch",
                "summary": flow_summary.get("all_intervals_assessed"),
                "computed": len(converged_steps) == expected_steps,
            }
        )
    if flow_summary.get("network_solve_status_counts") != status_counts:
        failures.append(
            {
                "kind": "summary_network_solve_status_counts_mismatch",
                "summary": flow_summary.get("network_solve_status_counts"),
                "computed": status_counts,
            }
        )
    if flow_summary.get("infeasible_steps") != sorted(
        step for step in infeasible_steps if step is not None
    ):
        failures.append(
            {
                "kind": "summary_infeasible_steps_mismatch",
                "summary": flow_summary.get("infeasible_steps"),
                "computed": sorted(step for step in infeasible_steps if step is not None),
            }
        )
    if flow_summary.get("non_converged_steps") != sorted(
        step for step in failed_steps if step is not None
    ):
        failures.append(
            {
                "kind": "summary_non_converged_steps_mismatch",
                "summary": flow_summary.get("non_converged_steps"),
                "computed": sorted(step for step in failed_steps if step is not None),
            }
        )
    summary_constraint_count = _number(flow_summary.get("constraint_violation_count"))
    if (
        summary_constraint_count is None
        or int(summary_constraint_count) != constraint_violation_count
    ):
        failures.append(
            {
                "kind": "summary_constraint_violation_count_mismatch",
                "summary": summary_constraint_count,
                "computed": constraint_violation_count,
            }
        )
    expected_feasible_all = (
        all(constraint_feasible_values) if constraint_feasible_values else None
    )
    if flow_summary.get("network_constraints_feasible_on_converged_intervals") != expected_feasible_all:
        failures.append(
            {
                "kind": "summary_network_constraint_feasibility_mismatch",
                "summary": flow_summary.get("network_constraints_feasible_on_converged_intervals"),
                "computed": expected_feasible_all,
            }
        )
    metrics = {
        "power_flow_steps": len(power_flow),
        "converged_intervals": len(converged_steps),
        "infeasible_converged_intervals": len(infeasible_steps),
        "non_converged_intervals": len(failed_steps),
        "network_solve_status_counts": status_counts,
        "constraint_violation_count": constraint_violation_count,
        "network_constraints_feasible_on_converged_intervals": expected_feasible_all,
    }
    return _make_check(
        "ac_status_classification",
        "consistency",
        "Converged/infeasible/failed AC snapshot classification and summary consistency.",
        failures=failures,
        metrics=metrics,
    )


def _check_operating_constraint_accounting(
    summary: dict[str, Any],
    timeseries: Sequence[dict[str, str]],
) -> dict[str, Any]:
    failures: list[dict[str, Any]] = []
    total = 0
    for row in timeseries:
        step = _step(row)
        payload = _json_cell(row.get("operating_constraint_violations"), [])
        if not isinstance(payload, list):
            failures.append(
                {
                    "kind": "invalid_operating_constraint_export",
                    "step": step,
                }
            )
            continue
        total += len(payload)
    summary_count = _number(summary.get("operating_constraint_violation_count"))
    if summary_count is None or int(summary_count) != total:
        failures.append(
            {
                "kind": "operating_constraint_count_mismatch",
                "summary": summary_count,
                "computed": total,
            }
        )
    return _make_check(
        "operating_constraint_accounting",
        "accounting",
        "Per-step operating-constraint violation records reconcile with the summary count.",
        failures=failures,
        metrics={
            "computed_violation_count": total,
            "summary_violation_count": summary_count,
        },
    )


def _check_optimization(optimization_file: Path) -> dict[str, Any]:
    if not optimization_file.is_file():
        return _make_check(
            "optimization_diagnostics_consistency",
            "consistency",
            "Optimization termination, convergence history, and generated candidate diagnostics are internally consistent.",
            applicable=False,
            metrics={},
            note="Run is not an optimization run or has no optimization records.",
        )
    records = _json_cell(optimization_file.read_text(encoding="utf-8"), [])
    if not isinstance(records, list):
        return _make_check(
            "optimization_diagnostics_consistency",
            "consistency",
            "Optimization termination, convergence history, and generated candidate diagnostics are internally consistent.",
            failures=[{"kind": "optimization_file_not_array"}],
            metrics={},
        )
    if not records:
        return _make_check(
            "optimization_diagnostics_consistency",
            "consistency",
            "Optimization termination, convergence history, and generated candidate diagnostics are internally consistent.",
            applicable=False,
            metrics={},
            note="No optimization records were produced.",
        )
    failures: list[dict[str, Any]] = []
    for record in records:
        if not isinstance(record, dict):
            failures.append({"kind": "optimization_record_not_object"})
            continue
        step = record.get("step")
        if record.get("algorithm") != "pso":
            continue
        reason = record.get("termination_reason")
        executed = record.get("iterations_executed")
        history = record.get("convergence_history")
        diagnostics = record.get("candidate_diagnostics")
        converged = record.get("converged")
        feasible_found = record.get("feasible_candidate_found")
        if reason not in {
            "convergence_tolerance_reached",
            "max_iterations",
            "max_iterations_no_feasible_candidate",
        }:
            failures.append(
                {
                    "kind": "unexpected_termination_reason",
                    "step": step,
                    "termination_reason": reason,
                }
            )
        if not isinstance(converged, bool):
            failures.append(
                {
                    "kind": "invalid_converged_flag",
                    "step": step,
                    "value": converged,
                }
            )
        elif converged != (reason == "convergence_tolerance_reached"):
            failures.append(
                {
                    "kind": "converged_flag_mismatch",
                    "step": step,
                    "converged": converged,
                    "termination_reason": reason,
                }
            )
        if not isinstance(feasible_found, bool):
            failures.append(
                {
                    "kind": "invalid_feasible_candidate_found_flag",
                    "step": step,
                    "value": feasible_found,
                }
            )
        elif reason == "max_iterations_no_feasible_candidate" and feasible_found:
            failures.append(
                {
                    "kind": "no_feasible_candidate_flag_mismatch",
                    "step": step,
                }
            )
        elif reason in {
            "max_iterations",
            "convergence_tolerance_reached",
        } and not feasible_found:
            failures.append(
                {
                    "kind": "feasible_candidate_flag_mismatch",
                    "step": step,
                    "termination_reason": reason,
                    "feasible_candidate_found": feasible_found,
                }
            )
        if not isinstance(executed, int) or isinstance(executed, bool) or executed < 0:
            failures.append(
                {
                    "kind": "invalid_iterations_executed",
                    "step": step,
                    "value": executed,
                }
            )
        if not isinstance(history, list) or not history:
            failures.append(
                {
                    "kind": "missing_or_invalid_convergence_history",
                    "step": step,
                }
            )
        elif isinstance(executed, int) and len(history) != executed + 1:
            failures.append(
                {
                    "kind": "convergence_history_length_mismatch",
                    "step": step,
                    "history_length": len(history),
                    "iterations_executed": executed,
                }
            )
        if not isinstance(diagnostics, dict):
            failures.append(
                {
                    "kind": "missing_or_invalid_candidate_diagnostics",
                    "step": step,
                }
            )
            continue
        per_generation = diagnostics.get("per_generation")
        if not isinstance(per_generation, list):
            failures.append(
                {
                    "kind": "missing_or_invalid_per_generation_diagnostics",
                    "step": step,
                }
            )
            continue
        if isinstance(executed, int) and len(per_generation) != executed + 1:
            failures.append(
                {
                    "kind": "per_generation_length_mismatch",
                    "step": step,
                    "generations": len(per_generation),
                    "iterations_executed": executed,
                }
            )
        no_feasible = diagnostics.get("no_feasible_candidate")
        if no_feasible is not False and no_feasible is not True:
            failures.append(
                {
                    "kind": "invalid_no_feasible_candidate_diagnostic",
                    "step": step,
                    "value": no_feasible,
                }
            )
        best_feasible = diagnostics.get("best_feasible_candidate")
        selected = diagnostics.get("selected_candidate")
        if no_feasible is True and best_feasible is not None:
            failures.append(
                {
                    "kind": "no_feasible_candidate_but_candidate_present",
                    "step": step,
                }
            )
        if isinstance(selected, dict):
            if no_feasible is False and selected.get("feasible") is not True:
                failures.append(
                    {
                        "kind": "selected_candidate_not_feasible_when_feasible_exists",
                        "step": step,
                    }
                )
            if best_feasible is not None and selected.get("repaired_candidate") != best_feasible:
                failures.append(
                    {
                        "kind": "selected_candidate_not_best_feasible",
                        "step": step,
                    }
                )
        for generation in per_generation:
            if not isinstance(generation, dict):
                failures.append(
                    {
                        "kind": "generation_diagnostic_not_object",
                        "step": step,
                    }
                )
                continue
            generation_id = generation.get("generation")
            candidate_count = _number(generation.get("candidate_count"))
            unique_raw = _number(generation.get("unique_raw_candidates"))
            unique_repaired = _number(generation.get("unique_repaired_candidates"))
            modified_fraction = _number(generation.get("repair_modified_fraction"))
            if (
                candidate_count is None
                or unique_raw is None
                or unique_repaired is None
                or candidate_count < 0
                or unique_raw < 0
                or unique_repaired < 0
                or unique_raw > candidate_count
                or unique_repaired > candidate_count
            ):
                failures.append(
                    {
                        "kind": "candidate_diversity_bounds_invalid",
                        "step": step,
                        "generation": generation_id,
                    }
                )
            if modified_fraction is None or not (0.0 <= modified_fraction <= 1.0):
                failures.append(
                    {
                        "kind": "repair_modified_fraction_invalid",
                        "step": step,
                        "generation": generation_id,
                        "value": modified_fraction,
                    }
                )
            feasible_before = _number(generation.get("feasible_before_repair"))
            feasible_after = _number(generation.get("feasible_after_repair"))
            if (
                candidate_count is not None
                and feasible_before is not None
                and feasible_after is not None
                and (
                    feasible_before < 0
                    or feasible_after < 0
                    or feasible_before > candidate_count
                    or feasible_after > candidate_count
                )
            ):
                failures.append(
                    {
                        "kind": "feasible_candidate_count_bounds_invalid",
                        "step": step,
                        "generation": generation_id,
                    }
                )
            collapse_count = _number(generation.get("repair_induced_collapse_count"))
            expected_collapse = (
                max(0.0, unique_raw - unique_repaired)
                if unique_raw is not None and unique_repaired is not None
                else None
            )
            if collapse_count is None or expected_collapse is None or abs(collapse_count - expected_collapse) > 1e-9:
                failures.append(
                    {
                        "kind": "repair_induced_collapse_count_mismatch",
                        "step": step,
                        "generation": generation_id,
                    }
                )
        last_generation = per_generation[-1] if per_generation else None
        if (
            isinstance(last_generation, dict)
            and isinstance(executed, int)
            and last_generation.get("generation") != executed
        ):
            failures.append(
                {
                    "kind": "last_generation_index_mismatch",
                    "step": step,
                    "last_generation": last_generation.get("generation"),
                    "iterations_executed": executed,
                }
            )
        if isinstance(history, list) and history and isinstance(executed, int):
            last_history = history[-1]
            if isinstance(last_history, dict) and last_history.get("generation") != executed:
                failures.append(
                    {
                        "kind": "last_history_generation_mismatch",
                        "step": step,
                        "last_history_generation": last_history.get("generation"),
                        "iterations_executed": executed,
                    }
                )
    metrics = {"optimization_record_count": len(records)}
    return _make_check(
        "optimization_diagnostics_consistency",
        "consistency",
        "Optimization termination, convergence history, and generated candidate diagnostics are internally consistent.",
        failures=failures,
        metrics=metrics,
    )


def validate_simulation_run(
    run_directory: str | Path,
    *,
    config: SimulationConfig | None = None,
) -> dict[str, Any]:
    """Validate persisted artifacts without modifying any exported result."""
    root = Path(run_directory)
    if config is None:
        config = SimulationConfig.model_validate(
            _read_json(root / "configuration.json")
        )
    summary = _read_json(root / "summary.json")
    metadata_path = root / "metadata.json"
    metadata = _read_json(metadata_path) if metadata_path.is_file() else None
    timeseries = _read_csv(root / "timeseries.csv")
    dispatch = _read_csv(root / "source_dispatch.csv")
    loads = _read_csv(root / "load_results.csv")
    power_flow = _read_csv(root / "power_flow.csv")
    buses = _read_csv(root / "bus_voltages.csv")
    lines = _read_csv(root / "line_loadings.csv")
    network_results = _read_csv(root / "network_results.csv")
    checks = [
        _check_required_artifacts(root),
        _check_active_balance(summary, timeseries, power_flow, dispatch),
        _check_reactive_balance(config, summary, timeseries, power_flow),
        _check_renewables(config, summary, timeseries, dispatch),
        _check_battery(config, summary, timeseries),
        _check_grid_limits(config, summary, timeseries, dispatch),
        _check_loads(config, summary, timeseries, dispatch, loads),
        _check_statcom(config, timeseries, power_flow),
        _check_voltage(config, summary, power_flow, buses),
        _check_thermal(config, summary, metadata, power_flow, lines),
        _check_dispatch_network_consistency(
            config,
            summary,
            timeseries,
            dispatch,
            power_flow,
            buses,
            lines,
            network_results,
        ),
        _check_ac_status(config, summary, power_flow, buses, lines),
        _check_operating_constraint_accounting(summary, timeseries),
        _check_optimization(root / "optimization.json"),
    ]
    failed_checks = [item["id"] for item in checks if item["status"] == "fail"]
    status = "fail" if failed_checks else "pass"
    return {
        "schema_version": VALIDATION_SCHEMA_VERSION,
        "run_directory": str(root),
        "configuration_environment": config.environment,
        "status": status,
        "failed_checks": failed_checks,
        "summary": {
            "check_count": len(checks),
            "passed_check_count": sum(item["status"] == "pass" for item in checks),
            "failed_check_count": len(failed_checks),
            "not_applicable_check_count": sum(
                item["status"] == "not_applicable" for item in checks
            ),
            "accounting_failed_check_count": sum(
                item["status"] == "fail" and item["category"] == "accounting"
                for item in checks
            ),
            "constraint_failed_check_count": sum(
                item["status"] == "fail" and item["category"] == "constraint"
                for item in checks
            ),
            "consistency_failed_check_count": sum(
                item["status"] == "fail" and item["category"] == "consistency"
                for item in checks
            ),
        },
        "checks": checks,
    }


def write_validation_report(
    run_directory: str | Path,
    *,
    config: SimulationConfig | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Compute and write ``validation.json`` for a persisted simulation run."""
    root = Path(run_directory)
    payload = validate_simulation_run(root, config=config)
    path = root / "validation.json"
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return path, payload


def summarize_validation_runs(
    entries: Iterable[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate persisted ``validation.json`` files across experiment runs."""
    runs: list[dict[str, Any]] = []
    check_failure_counts: dict[str, int] = {}
    failure_counts_by_check_category: dict[str, dict[str, int]] = {}
    status_counts: dict[str, int] = {"pass": 0, "fail": 0, "missing": 0}
    for entry in entries:
        run_directory = Path(str(entry.get("run_directory", "")))
        validation_path = run_directory / "validation.json"
        payload: dict[str, Any] | None = None
        if validation_path.is_file():
            payload = _read_json(validation_path)
        validation_status = str(payload.get("status")) if payload else "missing"
        failed_checks = list(payload.get("failed_checks", [])) if payload else []
        status_counts[validation_status if validation_status in status_counts else "missing"] += 1
        for check_id in failed_checks:
            check_failure_counts[check_id] = check_failure_counts.get(check_id, 0) + 1
        if payload:
            for check in payload.get("checks", []):
                if not isinstance(check, dict):
                    continue
                category = str(check.get("category", "unknown"))
                bucket = failure_counts_by_check_category.setdefault(category, {})
                if check.get("status") == "fail":
                    identifier = str(check.get("id", "unknown"))
                    bucket[identifier] = bucket.get(identifier, 0) + 1
        item = {
            key: value
            for key, value in entry.items()
            if key not in {"validation_payload"}
        }
        item["run_directory"] = str(run_directory)
        item["validation_status"] = validation_status
        item["failed_checks"] = failed_checks
        item["validation_summary"] = payload.get("summary") if payload else None
        runs.append(item)
    return {
        "schema_version": VALIDATION_SUMMARY_SCHEMA_VERSION,
        "run_count": len(runs),
        "validation_status_counts": status_counts,
        "failed_check_run_counts": dict(sorted(check_failure_counts.items())),
        "failed_check_run_counts_by_category": {
            category: dict(sorted(values.items()))
            for category, values in sorted(failure_counts_by_check_category.items())
        },
        "runs": runs,
    }
