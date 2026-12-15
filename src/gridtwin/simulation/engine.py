"""Time-series microgrid simulation using an injected energy-management policy."""

from typing import Protocol

from gridtwin.components.battery import BatterySpec
from gridtwin.ems.base import Dispatch, EnergyManagementInput, EnergyManager
from gridtwin.ems.rule_based import RuleBasedEnergyManager
from gridtwin.ems.load_priority import LoadPriorityManager
from gridtwin.core.types import MicrogridInput, SimulationResult
from gridtwin.simulation.power_balance import balance_error_kw


class MicrogridSimulator(Protocol):
    """Simulate a profile without exposing mutable implementation state."""

    def simulate(self, inputs: MicrogridInput) -> SimulationResult:
        """Return per-step power flows for the supplied profile."""


class TimeSeriesMicrogridSimulator:
    """Advance a power-balance model at each configured interval."""

    def __init__(self, energy_manager: EnergyManager | None = None) -> None:
        self.energy_manager = energy_manager or RuleBasedEnergyManager()

    def simulate(self, inputs: MicrogridInput) -> SimulationResult:
        pv_available = inputs.pv_generation_kw or inputs.renewable_generation_kw
        wind_available = inputs.wind_generation_kw or (0.0,) * len(inputs.load_kw)
        battery_dispatch = None
        battery_soc: tuple[float, ...] = ()

        if inputs.scheduled_dispatch is not None:
            battery_soc = inputs.scheduled_dispatch.battery_soc
        elif inputs.battery is not None:
            ems_inputs = EnergyManagementInput(
                load_forecast_kw=inputs.load_kw,
                renewable_forecast_kw=inputs.renewable_generation_kw,
                import_price_per_kwh=(0.0,) * len(inputs.load_kw),
                export_price_per_kwh=(0.0,) * len(inputs.load_kw),
                timestep_hours=inputs.timestep_hours,
                initial_soc=inputs.initial_soc,
                battery=inputs.battery,
            )
            battery_dispatch = self.energy_manager.dispatch(ems_inputs).validate_for(ems_inputs)
            battery_soc = self._soc_trajectory(inputs.battery, inputs.initial_soc, battery_dispatch, inputs.timestep_hours)

        imports = []
        exports = []
        unserved = []
        used_pv = []
        used_wind = []
        pv_curtailed = []
        wind_curtailed = []
        battery_power = []
        balance_errors = []
        load_shedding_kw = []
        load_served_fraction = []

        for step, load_kw in enumerate(inputs.load_kw):
            schedule = inputs.scheduled_dispatch
            step_shed_by_load: tuple[float, ...] = ()
            step_served_fraction: tuple[float, ...] = ()
            if schedule is None:
                charge_kw = battery_dispatch.charge_power_kw[step] if battery_dispatch else 0.0
                discharge_kw = battery_dispatch.discharge_power_kw[step] if battery_dispatch else 0.0
                battery_kw = discharge_kw - charge_kw
                pv_kw = pv_available[step]
                wind_kw = wind_available[step]
                net_load_kw = load_kw - pv_kw - wind_kw - battery_kw
                grid_import_kw = min(max(0.0, net_load_kw), inputs.grid_import_limit_kw)
                residual_kw = max(0.0, net_load_kw - grid_import_kw)
                if inputs.load_specs:
                    recommendations = LoadPriorityManager().recommend_shedding(
                        inputs.load_specs,
                        tuple(profile[step] for profile in inputs.load_profiles_kw),
                        residual_kw,
                    )
                    step_shed_by_load = tuple(item.shed_active_kw for item in recommendations)
                    step_served_fraction = tuple(item.served_fraction for item in recommendations)
                    shed_kw = sum(step_shed_by_load)
                    effective_load_kw = sum(
                        item.served_active_kw for item in recommendations
                    )
                else:
                    shed_kw = residual_kw
                    effective_load_kw = max(0.0, load_kw - shed_kw)
                unserved_kw = max(0.0, residual_kw - shed_kw)
                net_load_kw = effective_load_kw - pv_kw - wind_kw - battery_kw
                grid_import_kw = min(max(0.0, net_load_kw), inputs.grid_import_limit_kw)
                unserved_kw = max(0.0, unserved_kw + net_load_kw - grid_import_kw)
                grid_export_kw = min(max(0.0, -net_load_kw), inputs.grid_export_limit_kw)
                curtailment_kw = max(0.0, -net_load_kw - grid_export_kw)
                renewable_kw = pv_kw + wind_kw
                pv_curtailment_kw = curtailment_kw * pv_kw / renewable_kw if renewable_kw else 0.0
                wind_curtailment_kw = curtailment_kw - pv_curtailment_kw
                pv_used_kw = pv_kw - pv_curtailment_kw
                wind_used_kw = wind_kw - wind_curtailment_kw
                load_kw = effective_load_kw
            else:
                pv_used_kw = schedule.pv_generation_kw[step]
                wind_used_kw = schedule.wind_generation_kw[step]
                battery_kw = schedule.battery_power_kw[step]
                grid_import_kw = schedule.grid_import_kw[step]
                grid_export_kw = schedule.grid_export_kw[step]
                unserved_kw = schedule.unserved_load_kw[step]
                if inputs.load_specs:
                    recommendations = LoadPriorityManager().recommend_shedding(
                        inputs.load_specs,
                        tuple(profile[step] for profile in inputs.load_profiles_kw),
                        unserved_kw,
                    )
                    step_shed_by_load = tuple(item.shed_active_kw for item in recommendations)
                    step_served_fraction = tuple(item.served_fraction for item in recommendations)
                    shed_kw = sum(step_shed_by_load)
                    load_kw = sum(item.served_active_kw for item in recommendations)
                    unserved_kw = max(0.0, unserved_kw - shed_kw)
                pv_curtailment_kw = max(0.0, pv_available[step] - pv_used_kw)
                wind_curtailment_kw = max(0.0, wind_available[step] - wind_used_kw)
            balance_error = balance_error_kw(
                pv_generation_kw=pv_used_kw,
                wind_generation_kw=wind_used_kw,
                battery_power_kw=battery_kw,
                grid_import_kw=grid_import_kw,
                unserved_load_kw=unserved_kw,
                grid_export_kw=grid_export_kw,
                load_kw=load_kw,
            )

            imports.append(grid_import_kw)
            exports.append(grid_export_kw)
            unserved.append(unserved_kw)
            used_pv.append(pv_used_kw)
            used_wind.append(wind_used_kw)
            pv_curtailed.append(pv_curtailment_kw)
            wind_curtailed.append(wind_curtailment_kw)
            battery_power.append(battery_kw)
            balance_errors.append(balance_error)
            load_shedding_kw.append(step_shed_by_load)
            load_served_fraction.append(step_served_fraction)

        return SimulationResult(
            grid_import_kw=tuple(imports),
            grid_export_kw=tuple(exports),
            unserved_load_kw=tuple(unserved),
            load_kw=inputs.load_kw,
            pv_generation_kw=tuple(used_pv),
            wind_generation_kw=tuple(used_wind),
            battery_power_kw=tuple(battery_power),
            battery_soc=battery_soc,
            pv_curtailed_kw=tuple(pv_curtailed),
            wind_curtailed_kw=tuple(wind_curtailed),
            power_balance_error_kw=tuple(balance_errors),
            load_shedding_kw=tuple(load_shedding_kw),
            load_served_fraction=tuple(load_served_fraction),
        )

    @staticmethod
    def _soc_trajectory(
        battery: BatterySpec,
        initial_soc: float,
        dispatch: Dispatch,
        timestep_hours: float,
    ) -> tuple[float, ...]:
        soc = initial_soc
        trajectory = []
        for charge_kw, discharge_kw in zip(dispatch.charge_power_kw, dispatch.discharge_power_kw):
            soc += (
                charge_kw * battery.charge_efficiency
                - discharge_kw / battery.discharge_efficiency
            ) * timestep_hours / battery.capacity_kwh
            soc = min(battery.max_soc, max(battery.min_soc, soc))
            trajectory.append(soc)
        return tuple(trajectory)
