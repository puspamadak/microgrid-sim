"""Deterministic battery-first dispatch for renewable energy balance."""

from gridtwin.energy_management.interface import Dispatch, EnergyManagementInput


class RuleBasedEnergyManager:
    """Charge from renewable surplus and discharge to reduce load deficits."""

    def dispatch(self, inputs: EnergyManagementInput) -> Dispatch:
        soc = inputs.initial_soc
        charge_profile = []
        discharge_profile = []
        soc_profile = []

        for load_kw, renewable_kw in zip(inputs.load_forecast_kw, inputs.renewable_forecast_kw):
            surplus_kw = max(0.0, renewable_kw - load_kw)
            deficit_kw = max(0.0, load_kw - renewable_kw)
            charge_limit = min(
                inputs.battery.max_charge_power_kw,
                max(0.0, inputs.battery.max_soc - soc)
                * inputs.battery.capacity_kwh
                / (inputs.battery.charge_efficiency * inputs.timestep_hours),
            )
            charge_kw = min(surplus_kw, charge_limit)
            discharge_limit = min(
                inputs.battery.max_discharge_power_kw,
                max(0.0, soc - inputs.battery.min_soc)
                * inputs.battery.capacity_kwh
                * inputs.battery.discharge_efficiency
                / inputs.timestep_hours,
            )
            discharge_kw = min(deficit_kw, discharge_limit)
            soc += (
                charge_kw * inputs.battery.charge_efficiency
                - discharge_kw / inputs.battery.discharge_efficiency
            ) * inputs.timestep_hours / inputs.battery.capacity_kwh
            soc = min(inputs.battery.max_soc, max(inputs.battery.min_soc, soc))
            charge_profile.append(charge_kw)
            discharge_profile.append(discharge_kw)
            soc_profile.append(soc)

        dispatch = Dispatch(tuple(charge_profile), tuple(discharge_profile))
        return dispatch.validate_for(inputs)