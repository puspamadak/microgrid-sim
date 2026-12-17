from __future__ import annotations

from gridtwin.core.config import SimulationConfig
from gridtwin.evaluation.validation import _check_active_balance, _check_grid_limits


def test_active_balance_accepts_small_converged_ac_solver_residual() -> None:
    residual_kw = -4.300857003158853e-05
    check = _check_active_balance(
        {
            "power_flow": {
                "enabled": True,
                "maximum_active_balance_residual_kw": abs(residual_kw),
            },
            "power_balance_feasible": True,
            "maximum_absolute_power_balance_error_kw": abs(residual_kw),
        },
        [
            {
                "step": "0",
                "power_balance_error_kw": str(residual_kw),
                "pv_generation_kw": "500",
                "wind_generation_kw": "237.5",
                "conventional_generation_kw": "0",
                "battery_power_kw": "100",
                "grid_import_kw": "3848.3046527451847",
                "grid_export_kw": "0",
                "served_load_kw": "4500",
                "active_network_losses_kw": "185.80469575375432",
            }
        ],
        [
            {
                "step": "0",
                "converged": "true",
                "active_power_balance_residual_kw": str(residual_kw),
            }
        ],
        [],
    )

    assert check["status"] == "pass"
    assert check["metrics"]["maximum_abs_ems_balance_error_kw"] == abs(residual_kw)


def test_missing_requested_ac_exchange_does_not_skip_actual_grid_limit_check() -> None:
    config = SimulationConfig(
        environment="ieee33",
        duration_hours=1,
        timestep_minutes=60,
        random_seed=0,
        load_base_kw=10,
        grid_import_limit_kw=5,
        grid_export_limit_kw=5,
    )
    timeseries = [
        {
            "step": "0",
            "requested_grid_import_kw": "",
            "requested_grid_export_kw": "",
            "grid_import_kw": "6",
            "grid_export_kw": "0",
            "grid_available": "true",
        }
    ]

    check = _check_grid_limits(
        config,
        {"power_flow": {"enabled": True}},
        timeseries,
        [],
    )

    failure_kinds = {failure["kind"] for failure in check["failures"]}
    assert "missing_numeric_value" in failure_kinds
    assert "actual_grid_import_limit_exceeded" in failure_kinds
