from __future__ import annotations

from math import acos, sqrt, tan

import pytest
from pydantic import ValidationError

from gridtwin.components.battery import (
    BatteryDispatchError,
    BatterySpec,
    step_battery,
)
from gridtwin.components.inverter import InverterSpec, solve_inverter_operating_point
from gridtwin.components.reactive import (
    InverterReactiveDevice,
    STATCOMReactiveDevice,
)
from gridtwin.components.solar import SolarPVSpec
from gridtwin.components.statcom import STATCOMSpec, VoltVarCurve
from gridtwin.components.wind import WindSourceSpec
from gridtwin.core.types import MicrogridInput, ScheduledEnergyDispatch
from gridtwin.ems.optimizer_controller import EMSOptimizationInputs, EMSOptimizationProblem
from gridtwin.ems.reactive_power import RuleBasedReactivePowerManager
from gridtwin.simulation.engine import TimeSeriesMicrogridSimulator


def test_battery_energy_conservation_and_efficiencies() -> None:
    battery = BatterySpec(
        capacity_kwh=100.0,
        max_charge_power_kw=50.0,
        max_discharge_power_kw=50.0,
        charge_efficiency=0.90,
        discharge_efficiency=0.80,
        min_soc=0.1,
        max_soc=0.9,
        initial_soc=0.5,
        self_discharge_rate_per_hour=0.01,
        degradation_cost_per_kwh=0.05,
    )

    # Self-discharge applies only above the protected 10 kWh minimum reserve.
    charge_out = step_battery(
        battery,
        soc=0.5,
        requested_power_kw=-20.0,
        timestep_hours=0.5,
        step=0,
    )
    expected_e_sd = 10.0 + (50.0 - 10.0) * ((1.0 - 0.01) ** 0.5)
    expected_e_charge = expected_e_sd + 0.90 * 20.0 * 0.5
    assert charge_out.applied_power_kw == pytest.approx(-20.0)
    assert charge_out.charge_power_kw == pytest.approx(20.0)
    assert charge_out.discharge_power_kw == 0.0
    assert charge_out.energy_after_kwh == pytest.approx(expected_e_charge)
    assert charge_out.soc_after == pytest.approx(expected_e_charge / 100.0)
    assert charge_out.degradation_cost == pytest.approx(20.0 * 0.5 * 0.05)
    assert charge_out.intervention is None

    # Discharging uses the same reserve-protected self-discharge convention.
    discharge_out = step_battery(
        battery,
        soc=charge_out.soc_after,
        requested_power_kw=16.0,
        timestep_hours=0.5,
        step=1,
        previous_power_kw=charge_out.applied_power_kw,
    )
    expected_e_discharge = (
        10.0
        + (charge_out.energy_after_kwh - 10.0) * ((1.0 - 0.01) ** 0.5)
        - (16.0 * 0.5) / 0.80
    )
    assert discharge_out.applied_power_kw == pytest.approx(16.0)
    assert discharge_out.energy_after_kwh == pytest.approx(expected_e_discharge)
    # Exact energy conservation check: E_after - E_before = stored - removed - self_discharge
    assert (
        discharge_out.energy_after_kwh - discharge_out.energy_before_kwh
        == pytest.approx(-(16.0 * 0.5) / 0.80 - discharge_out.self_discharge_loss_kwh)
    )


def test_battery_self_discharge_protects_minimum_soc_under_both_policies() -> None:
    battery = BatterySpec(
        capacity_kwh=10.0,
        max_charge_power_kw=5.0,
        max_discharge_power_kw=5.0,
        charge_efficiency=1.0,
        discharge_efficiency=1.0,
        min_soc=0.2,
        max_soc=0.8,
        self_discharge_rate_per_hour=0.1,
    )
    for policy in ("clip", "reject"):
        at_minimum = step_battery(
            battery,
            soc=0.2,
            requested_power_kw=0.0,
            timestep_hours=1.0,
            policy=policy,
        )
        assert at_minimum.energy_after_kwh == pytest.approx(2.0)
        assert at_minimum.self_discharge_loss_kwh == pytest.approx(0.0)
        assert at_minimum.intervention is None

        near_minimum = step_battery(
            battery,
            soc=0.21,
            requested_power_kw=0.0,
            timestep_hours=1.0,
            policy=policy,
        )
        assert near_minimum.energy_after_kwh == pytest.approx(2.09)
        assert near_minimum.self_discharge_loss_kwh == pytest.approx(0.01)


@pytest.mark.parametrize("policy", ("clip", "reject"))
def test_battery_self_discharge_conserves_energy_with_charge_and_discharge(
    policy: str,
) -> None:
    battery = BatterySpec(
        capacity_kwh=10.0,
        max_charge_power_kw=2.0,
        max_discharge_power_kw=2.0,
        charge_efficiency=0.9,
        discharge_efficiency=0.8,
        min_soc=0.2,
        max_soc=0.8,
        self_discharge_rate_per_hour=0.1,
    )
    charged = step_battery(
        battery,
        soc=0.21,
        requested_power_kw=-1.0,
        timestep_hours=1.0,
        policy=policy,
    )
    assert charged.energy_after_kwh == pytest.approx(2.09 + 0.9)
    assert charged.self_discharge_loss_kwh == pytest.approx(0.01)
    assert charged.energy_after_kwh - charged.energy_before_kwh == pytest.approx(
        0.9 - charged.self_discharge_loss_kwh
    )

    discharged = step_battery(
        battery,
        soc=charged.soc_after,
        requested_power_kw=0.5,
        timestep_hours=1.0,
        policy=policy,
    )
    assert discharged.energy_after_kwh == pytest.approx(
        2.0 + (charged.energy_after_kwh - 2.0) * 0.9 - 0.5 / 0.8
    )
    assert discharged.energy_before_kwh - discharged.energy_after_kwh == pytest.approx(
        0.5 / 0.8 + discharged.self_discharge_loss_kwh
    )


def test_battery_self_discharge_is_consistent_across_consecutive_idle_steps() -> None:
    battery = BatterySpec(
        capacity_kwh=10.0,
        max_charge_power_kw=2.0,
        max_discharge_power_kw=2.0,
        charge_efficiency=1.0,
        discharge_efficiency=1.0,
        min_soc=0.2,
        max_soc=0.8,
        self_discharge_rate_per_hour=0.1,
    )
    soc = 0.5
    losses = 0.0
    for step in range(3):
        outcome = step_battery(
            battery,
            soc=soc,
            requested_power_kw=0.0,
            timestep_hours=1.0,
            step=step,
            policy="reject",
        )
        soc = outcome.soc_after
        losses += outcome.self_discharge_loss_kwh
    expected_energy = 2.0 + (5.0 - 2.0) * 0.9**3
    assert soc * battery.capacity_kwh == pytest.approx(expected_energy)
    assert losses == pytest.approx(5.0 - expected_energy)


def test_battery_soc_ramp_and_dispatch_policies_clip_and_reject() -> None:
    battery = BatterySpec(
        capacity_kwh=10.0,
        max_charge_power_kw=10.0,
        max_discharge_power_kw=10.0,
        charge_efficiency=1.0,
        discharge_efficiency=1.0,
        min_soc=0.2,
        max_soc=0.8,
        max_charge_ramp_kw_per_hour=4.0,
        max_discharge_ramp_kw_per_hour=4.0,
    )

    # Clip policy clips infeasible SOC overshoot and reports intervention
    schedule = ScheduledEnergyDispatch(
        pv_generation_kw=(0.0, 0.0),
        wind_generation_kw=(0.0, 0.0),
        battery_power_kw=(5.0, 5.0),
        battery_soc=(0.2, 0.2),
        grid_import_kw=(0.0, 0.0),
        grid_export_kw=(0.0, 0.0),
        unserved_load_kw=(0.0, 0.0),
    )
    inputs_clip = MicrogridInput(
        load_kw=(5.0, 5.0),
        renewable_generation_kw=(0.0, 0.0),
        timestep_hours=1.0,
        battery=battery,
        initial_soc=0.5,
        scheduled_dispatch=schedule,
        battery_dispatch_policy="clip",
    )
    res_clip = TimeSeriesMicrogridSimulator().simulate(inputs_clip)
    # Step 0 discharges 3 kW (0.5 -> 0.2, reaching min_soc); step 1 clips to 0 kW
    assert res_clip.battery_power_kw == pytest.approx((3.0, 0.0))
    assert res_clip.battery_soc == pytest.approx((0.2, 0.2))
    assert len(res_clip.battery_interventions) == 2
    assert "min_soc" in res_clip.battery_interventions[0].reason

    # Reject policy raises BatteryDispatchError
    inputs_reject = MicrogridInput(
        load_kw=(5.0, 5.0),
        renewable_generation_kw=(0.0, 0.0),
        timestep_hours=1.0,
        battery=battery,
        initial_soc=0.5,
        scheduled_dispatch=schedule,
        battery_dispatch_policy="reject",
    )
    with pytest.raises(BatteryDispatchError, match="rejected"):
        TimeSeriesMicrogridSimulator().simulate(inputs_reject)

    # Ramp rate enforcement (SOC 0.7 allows 5 kW discharge, so 4 kW ramp limit binds)
    ramp_clipped = step_battery(
        battery,
        soc=0.7,
        requested_power_kw=5.0,
        timestep_hours=1.0,
        step=1,
        previous_power_kw=0.0,
        policy="clip",
    )
    assert ramp_clipped.applied_power_kw == pytest.approx(4.0)
    assert ramp_clipped.intervention is not None
    assert "ramp" in ramp_clipped.intervention.reason


def test_inverter_apparent_power_pf_and_priority_modes() -> None:
    inv_p = InverterSpec(
        apparent_power_kva=100.0,
        min_power_factor=0.8,
        priority_mode="active_priority",
    )
    # P=80 kW -> Q_s_max = sqrt(100^2 - 80^2) = 60 kvar; Q_pf = 80*tan(acos(0.8)) = 60 kvar
    res_p = solve_inverter_operating_point(inv_p, available_active_kw=80.0, requested_reactive_kvar=80.0)
    assert res_p.active_power_kw == pytest.approx(80.0)
    assert res_p.reactive_power_kvar == pytest.approx(60.0)
    assert res_p.apparent_power_kva == pytest.approx(100.0)
    assert res_p.clipped_reactive

    # Reactive priority curtails active power so P^2 + Q^2 <= S^2
    inv_q = InverterSpec(
        apparent_power_kva=100.0,
        min_power_factor=0.6,
        priority_mode="reactive_priority",
    )
    res_q = solve_inverter_operating_point(inv_q, available_active_kw=90.0, requested_reactive_kvar=-80.0)
    assert res_q.reactive_power_kvar == pytest.approx(-80.0)
    assert res_q.active_power_kw == pytest.approx(60.0)
    assert res_q.curtailed_active_kw == pytest.approx(30.0)
    assert res_q.apparent_power_kva == pytest.approx(100.0)

    # Tight PF limit restricts Q even when apparent power headroom is larger
    inv_pf = InverterSpec(
        apparent_power_kva=100.0,
        min_power_factor=0.95,
        priority_mode="active_priority",
    )
    res_pf = solve_inverter_operating_point(inv_pf, available_active_kw=50.0, requested_reactive_kvar=60.0)
    expected_q_pf = 50.0 * tan(acos(0.95))
    assert res_pf.reactive_power_kvar == pytest.approx(expected_q_pf)
    assert sqrt(res_pf.active_power_kw**2 + res_pf.reactive_power_kvar**2) <= 100.0 + 1e-9

    # PV and wind specs without inverter do not allow unlimited Q
    pv_unity = SolarPVSpec(capacity_kw=50.0)
    pv_op = pv_unity.resolve_operating_point(40.0, requested_reactive_kvar=15.0)
    assert pv_op.active_power_kw == pytest.approx(40.0)
    assert pv_op.reactive_power_kvar == 0.0
    assert pv_op.clipped_reactive

    wind_inv = WindSourceSpec(
        capacity_kw=100.0,
        inverter=InverterSpec(apparent_power_kva=100.0, min_power_factor=0.85, priority_mode="reactive_priority"),
    )
    wind_op = wind_inv.resolve_operating_point(95.0, requested_reactive_kvar=50.0)
    assert wind_op.active_power_kw**2 + wind_op.reactive_power_kvar**2 <= 100.0**2 + 1e-9


def test_zero_active_reactive_permission_does_not_disable_nonzero_power_factor_limit() -> None:
    inverter = InverterSpec(
        apparent_power_kva=100.0,
        min_power_factor=1.0,
        allow_reactive_at_zero_active_power=True,
    )
    assert inverter.reactive_bounds_kvar(60.0) == (0.0, 0.0)
    assert inverter.reactive_bounds_kvar(0.0) == pytest.approx((-100.0, 100.0))


def test_statcom_validation_limits_and_ems_setpoint_control() -> None:
    with pytest.raises(ValidationError):
        STATCOMSpec(bus=18, rated_reactive_power_kvar=100.0, q_setpoint_kvar=120.0)
    with pytest.raises(ValidationError):
        STATCOMSpec(
            bus=18,
            rated_reactive_power_kvar=100.0,
            min_reactive_power_kvar=20.0,
            max_reactive_power_kvar=10.0,
        )

    statcom = STATCOMSpec(
        id="st1",
        bus=18,
        rated_reactive_power_kvar=100.0,
        min_reactive_power_kvar=-80.0,
        max_reactive_power_kvar=100.0,
        mode="fixed_q",
        max_ramp_rate_kvar_per_hour=60.0,
    )
    step_res = statcom.resolve_setpoint(
        requested_q_kvar=90.0,
        previous_q_kvar=0.0,
        timestep_hours=0.5,
    )
    assert step_res.applied_q_kvar == pytest.approx(30.0)
    assert step_res.clipped

    # EMS optimization controls STATCOM setpoint within bounds and ramp rate
    battery = BatterySpec(
        capacity_kwh=20.0,
        max_charge_power_kw=10.0,
        max_discharge_power_kw=10.0,
        charge_efficiency=0.95,
        discharge_efficiency=0.95,
        min_soc=0.1,
        max_soc=0.9,
        degradation_cost_per_kwh=0.02,
    )
    ems_inputs = EMSOptimizationInputs(
        load_by_priority_kw=((5.0, 5.0),),
        pv_available_kw=(5.0, 5.0),
        wind_available_kw=(0.0, 0.0),
        import_price_per_kwh=(0.2, 0.2),
        export_price_per_kwh=(0.05, 0.05),
        timestep_hours=1.0,
        initial_soc=0.5,
        battery=battery,
        grid_import_limit_kw=10.0,
        grid_export_limit_kw=10.0,
        statcoms=(statcom,),
    )
    problem = EMSOptimizationProblem(ems_inputs)
    # 6 vars per step + 1 statcom var per step = 14 variables
    assert problem.dimension == 14
    lower, upper = problem.bounds
    assert lower[6] == pytest.approx(-80.0)
    assert upper[6] == pytest.approx(100.0)

    # Violating STATCOM ramp rate (0 -> 90 > 60 kvar/h * 1h) is flagged infeasible
    decision_violate = (
        5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 90.0,
    )
    eval_violate = problem.evaluate(decision_violate)
    assert not eval_violate.feasible
    assert eval_violate.inequality_constraints[-1] == pytest.approx(30.0)

    decision_ok = (
        5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 50.0,
    )
    eval_ok = problem.evaluate(decision_ok)
    assert eval_ok.feasible
    assert problem.decode(decision_ok).statcom_q_kvar == ((0.0, 50.0),)


def test_common_reactive_interface_and_volt_var_control() -> None:
    curve = VoltVarCurve(v_min_pu=0.94, v_deadband_low_pu=0.98, v_deadband_high_pu=1.02, v_max_pu=1.06)
    devices = (
        InverterReactiveDevice(
            device_id="pv1",
            device_kind="pv",
            bus=18,
            inverter=InverterSpec(apparent_power_kva=100.0, min_power_factor=0.8),
            control_mode="volt_var",
            volt_var_curve=curve,
        ),
        InverterReactiveDevice(
            device_id="wind1",
            device_kind="wind",
            bus=25,
            inverter=InverterSpec(apparent_power_kva=100.0, min_power_factor=0.9),
            control_mode="volt_var",
            volt_var_curve=curve,
        ),
        InverterReactiveDevice(
            device_id="batt1",
            device_kind="battery",
            bus=30,
            inverter=InverterSpec(
                apparent_power_kva=60.0,
                min_power_factor=0.85,
                allow_reactive_at_zero_active_power=True,
            ),
            control_mode="volt_var",
            volt_var_curve=curve,
            allow_negative_active=True,
        ),
        STATCOMReactiveDevice(
            STATCOMSpec(
                id="st1",
                bus=18,
                rated_reactive_power_kvar=150.0,
                mode="volt_var_droop",
                volt_var_curve=curve,
            )
        ),
    )

    manager = RuleBasedReactivePowerManager()
    # Low voltage at bus 18 -> injection (>0); nominal at bus 25 -> deadband (0); high at bus 30 -> absorption (<0)
    results = manager.dispatch(
        devices,
        active_power_kw_by_id={"pv1": 80.0, "wind1": 80.0, "batt1": 0.0},
        bus_voltages_pu={18: 0.94, 25: 1.00, 30: 1.06},
    )
    by_id = {item.device_id: item for item in results}
    assert by_id["pv1"].applied_reactive_kvar == pytest.approx(60.0)
    assert by_id["wind1"].applied_reactive_kvar == pytest.approx(0.0)
    assert by_id["batt1"].applied_reactive_kvar == pytest.approx(-60.0)
    assert by_id["st1"].applied_reactive_kvar == pytest.approx(150.0)
    for item in results:
        assert item.q_min_kvar - 1e-9 <= item.applied_reactive_kvar <= item.q_max_kvar + 1e-9
