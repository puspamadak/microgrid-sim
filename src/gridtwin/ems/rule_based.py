"""Deterministic battery-first dispatch for renewable energy balance."""

from gridtwin.components.battery import step_battery
from gridtwin.ems.base import Dispatch, EnergyManagementInput


class RuleBasedEnergyManager:
    """Charge from renewable surplus and discharge to reduce load deficits."""

    def dispatch(self, inputs: EnergyManagementInput) -> Dispatch:
        soc = inputs.initial_soc
        previous_power_kw: float | None = None
        charge_profile = []
        discharge_profile = []

        for step, (load_kw, renewable_kw) in enumerate(
            zip(inputs.load_forecast_kw, inputs.renewable_forecast_kw)
        ):
            surplus_kw = max(0.0, renewable_kw - load_kw)
            deficit_kw = max(0.0, load_kw - renewable_kw)
            min_power_kw, max_power_kw = inputs.battery.feasible_power_bounds_kw(
                soc=soc,
                timestep_hours=inputs.timestep_hours,
                previous_power_kw=previous_power_kw,
            )
            if surplus_kw > 0.0:
                desired_power_kw = -surplus_kw
            elif deficit_kw > 0.0:
                desired_power_kw = deficit_kw
            else:
                desired_power_kw = 0.0
            bounded_power_kw = min(max_power_kw, max(min_power_kw, desired_power_kw))
            outcome = step_battery(
                inputs.battery,
                soc=soc,
                requested_power_kw=bounded_power_kw,
                timestep_hours=inputs.timestep_hours,
                step=step,
                previous_power_kw=previous_power_kw,
                policy="clip",
            )
            soc = outcome.soc_after
            previous_power_kw = outcome.applied_power_kw
            charge_profile.append(outcome.charge_power_kw)
            discharge_profile.append(outcome.discharge_power_kw)

        dispatch = Dispatch(tuple(charge_profile), tuple(discharge_profile))
        return dispatch.validate_for(inputs)