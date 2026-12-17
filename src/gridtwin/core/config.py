"""Validated, serializable configuration for GridTwin experiments."""

from __future__ import annotations

import re
from math import isfinite
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, model_validator

from gridtwin.components.battery import BatteryDispatchPolicy, BatterySpec
from gridtwin.components.generator import ConventionalGeneratorSpec
from gridtwin.components.inverter import InverterPriorityMode, InverterSpec
from gridtwin.components.load import PriorityLoadSpec
from gridtwin.core.operating import ReconnectionLimits
from gridtwin.components.statcom import STATCOMMode, STATCOMSpec, VoltVarCurve
from gridtwin.network.reactive_solver import validate_statcom_buses


class DERConfig(BaseModel):
    """One DER's network connection, active-power profile, and inverter capability."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    bus: int = Field(ge=1, le=33)
    capacity_kw: float = Field(gt=0)
    generation_profile_kw: tuple[float, ...] = ()
    grid_forming: bool = False
    profile_model: Literal["constant", "clear_sky", "rated_power_curve", "weibull"] | None = None
    latitude_deg: float = Field(default=22.0, ge=-90, le=90)
    day_of_year: int = Field(default=172, ge=1, le=366)
    panel_efficiency: float = Field(default=0.85, gt=0, le=1)
    wind_speed_mean_mps: float = Field(default=8.0, gt=0)
    cut_in_speed_mps: float = Field(default=3.0, ge=0)
    rated_speed_mps: float = Field(default=12.0, gt=0)
    cut_out_speed_mps: float = Field(default=25.0, gt=0)
    wind_efficiency: float = Field(default=0.95, gt=0, le=1)
    apparent_power_kva: float | None = Field(default=None, gt=0)
    min_power_factor: float = Field(default=1.0, gt=0, le=1)
    reactive_priority: InverterPriorityMode = "active_priority"
    reactive_control_mode: Literal["unity", "fixed_q", "constant_pf", "volt_var"] = "unity"
    q_setpoint_kvar: float = 0.0
    target_power_factor: float = Field(default=1.0, gt=0, le=1)
    reactive_injection_sign: Literal[-1, 1] = 1
    allow_reactive_at_zero_active_power: bool = False
    volt_var_deadband_low_pu: float = Field(default=0.98, gt=0)
    volt_var_deadband_high_pu: float = Field(default=1.02, gt=0)
    volt_var_min_pu: float = Field(default=0.94, gt=0)
    volt_var_max_pu: float = Field(default=1.06, gt=0)
    id: str | None = None
    availability_profile: tuple[StrictBool, ...] = ()

    @model_validator(mode="after")
    def validate_profile_limits(self) -> "DERConfig":
        if self.id is not None and not self.id.strip():
            raise ValueError("DER id must not be empty when provided")
        if any(not isinstance(value, bool) for value in self.availability_profile):
            raise ValueError("availability_profile must contain booleans")
        if any(
            not isfinite(value) or not 0 <= value <= self.capacity_kw
            for value in self.generation_profile_kw
        ):
            raise ValueError("generation_profile_kw must contain finite values within [0, capacity_kw]")
        if self.cut_in_speed_mps >= self.rated_speed_mps:
            raise ValueError("cut_in_speed_mps must be less than rated_speed_mps")
        if self.rated_speed_mps >= self.cut_out_speed_mps:
            raise ValueError("rated_speed_mps must be less than cut_out_speed_mps")
        if self.profile_model in ("rated_power_curve", "weibull") and self.cut_out_speed_mps <= 0:
            raise ValueError("cut_out_speed_mps must be positive")
        VoltVarCurve(
            v_min_pu=self.volt_var_min_pu,
            v_deadband_low_pu=self.volt_var_deadband_low_pu,
            v_deadband_high_pu=self.volt_var_deadband_high_pu,
            v_max_pu=self.volt_var_max_pu,
        )
        if self.reactive_control_mode != "unity" and self.apparent_power_kva is None:
            raise ValueError("non-unity reactive_control_mode requires apparent_power_kva")
        if self.reactive_control_mode == "unity" and abs(self.q_setpoint_kvar) > 1e-9:
            raise ValueError("nonzero q_setpoint_kvar requires reactive_control_mode != 'unity'")
        if self.apparent_power_kva is not None:
            self.inverter_spec()
        return self

    def inverter_spec(self) -> InverterSpec | None:
        if self.apparent_power_kva is None:
            return None
        return InverterSpec(
            apparent_power_kva=self.apparent_power_kva,
            min_power_factor=self.min_power_factor,
            priority_mode=self.reactive_priority,
            allow_reactive_at_zero_active_power=self.allow_reactive_at_zero_active_power,
        )

    def volt_var_curve(self) -> VoltVarCurve:
        return VoltVarCurve(
            v_min_pu=self.volt_var_min_pu,
            v_deadband_low_pu=self.volt_var_deadband_low_pu,
            v_deadband_high_pu=self.volt_var_deadband_high_pu,
            v_max_pu=self.volt_var_max_pu,
        )


class BatteryRunConfig(BaseModel):
    """Battery ratings and initial state used by an experiment run."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    bus: int = Field(ge=1, le=33)
    capacity_kwh: float = Field(gt=0)
    max_charge_power_kw: float = Field(gt=0)
    max_discharge_power_kw: float = Field(gt=0)
    charge_efficiency: float = Field(gt=0, le=1)
    discharge_efficiency: float = Field(gt=0, le=1)
    min_soc: float = Field(ge=0, lt=1)
    max_soc: float = Field(gt=0, le=1)
    initial_soc: float = Field(ge=0, le=1)
    grid_forming: bool = False
    self_discharge_rate_per_hour: float = Field(default=0.0, ge=0, lt=1)
    degradation_cost_per_kwh: float = Field(default=0.0, ge=0)
    max_charge_ramp_kw_per_hour: float | None = Field(default=None, gt=0)
    max_discharge_ramp_kw_per_hour: float | None = Field(default=None, gt=0)
    dispatch_policy: BatteryDispatchPolicy = "clip"
    apparent_power_kva: float | None = Field(default=None, gt=0)
    min_power_factor: float = Field(default=1.0, gt=0, le=1)
    reactive_priority: InverterPriorityMode = "active_priority"
    reactive_control_mode: Literal["unity", "fixed_q", "volt_var"] = "unity"
    q_setpoint_kvar: float = 0.0
    allow_reactive_at_zero_active_power: bool = True
    volt_var_deadband_low_pu: float = Field(default=0.98, gt=0)
    volt_var_deadband_high_pu: float = Field(default=1.02, gt=0)
    volt_var_min_pu: float = Field(default=0.94, gt=0)
    volt_var_max_pu: float = Field(default=1.06, gt=0)
    id: str | None = None

    @model_validator(mode="after")
    def validate_limits(self) -> BatteryRunConfig:
        if self.id is not None and not self.id.strip():
            raise ValueError("battery id must not be empty when provided")
        VoltVarCurve(
            v_min_pu=self.volt_var_min_pu,
            v_deadband_low_pu=self.volt_var_deadband_low_pu,
            v_deadband_high_pu=self.volt_var_deadband_high_pu,
            v_max_pu=self.volt_var_max_pu,
        )
        if self.reactive_control_mode != "unity" and self.apparent_power_kva is None:
            raise ValueError("battery non-unity reactive_control_mode requires apparent_power_kva")
        if self.reactive_control_mode == "unity" and abs(self.q_setpoint_kvar) > 1e-9:
            raise ValueError("battery nonzero q_setpoint_kvar requires reactive_control_mode != 'unity'")
        self.component_spec()
        return self

    def inverter_spec(self) -> InverterSpec | None:
        if self.apparent_power_kva is None:
            return None
        return InverterSpec(
            apparent_power_kva=self.apparent_power_kva,
            min_power_factor=self.min_power_factor,
            priority_mode=self.reactive_priority,
            allow_reactive_at_zero_active_power=self.allow_reactive_at_zero_active_power,
        )

    def volt_var_curve(self) -> VoltVarCurve:
        return VoltVarCurve(
            v_min_pu=self.volt_var_min_pu,
            v_deadband_low_pu=self.volt_var_deadband_low_pu,
            v_deadband_high_pu=self.volt_var_deadband_high_pu,
            v_max_pu=self.volt_var_max_pu,
        )

    def component_spec(self) -> BatterySpec:
        return BatterySpec(
            capacity_kwh=self.capacity_kwh,
            max_charge_power_kw=self.max_charge_power_kw,
            max_discharge_power_kw=self.max_discharge_power_kw,
            charge_efficiency=self.charge_efficiency,
            discharge_efficiency=self.discharge_efficiency,
            min_soc=self.min_soc,
            max_soc=self.max_soc,
            initial_soc=self.initial_soc,
            self_discharge_rate_per_hour=self.self_discharge_rate_per_hour,
            degradation_cost_per_kwh=self.degradation_cost_per_kwh,
            max_charge_ramp_kw_per_hour=self.max_charge_ramp_kw_per_hour,
            max_discharge_ramp_kw_per_hour=self.max_discharge_ramp_kw_per_hour,
            inverter=self.inverter_spec(),
        )


class STATCOMRunConfig(BaseModel):
    """STATCOM reactive compensator configuration for YAML experiment runs."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    id: str = "statcom"
    bus: int = Field(ge=1, le=33)
    rated_reactive_power_kvar: float = Field(gt=0)
    min_reactive_power_kvar: float | None = None
    max_reactive_power_kvar: float | None = None
    mode: STATCOMMode = "fixed_q"
    q_setpoint_kvar: float = 0.0
    voltage_setpoint_pu: float = Field(default=1.0, gt=0)
    max_ramp_rate_kvar_per_hour: float | None = Field(default=None, gt=0)
    volt_var_deadband_low_pu: float = Field(default=0.98, gt=0)
    volt_var_deadband_high_pu: float = Field(default=1.02, gt=0)
    volt_var_min_pu: float = Field(default=0.94, gt=0)
    volt_var_max_pu: float = Field(default=1.06, gt=0)

    @model_validator(mode="after")
    def validate_statcom(self) -> "STATCOMRunConfig":
        self.component_spec()
        return self

    def volt_var_curve(self) -> VoltVarCurve:
        return VoltVarCurve(
            v_min_pu=self.volt_var_min_pu,
            v_deadband_low_pu=self.volt_var_deadband_low_pu,
            v_deadband_high_pu=self.volt_var_deadband_high_pu,
            v_max_pu=self.volt_var_max_pu,
        )

    def component_spec(self) -> STATCOMSpec:
        return STATCOMSpec(
            id=self.id,
            bus=self.bus,
            rated_reactive_power_kvar=self.rated_reactive_power_kvar,
            min_reactive_power_kvar=self.min_reactive_power_kvar,
            max_reactive_power_kvar=self.max_reactive_power_kvar,
            mode=self.mode,
            q_setpoint_kvar=self.q_setpoint_kvar,
            voltage_setpoint_pu=self.voltage_setpoint_pu,
            max_ramp_rate_kvar_per_hour=self.max_ramp_rate_kvar_per_hour,
            volt_var_curve=self.volt_var_curve(),
        )


class SwitchingEventConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    time: str
    switch_id: str
    action: Literal["open", "close"]


class SwitchingRunConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    enabled: bool = False
    initial_topology: Literal["base_radial"] = "base_radial"
    permitted_topology: Literal["radial", "meshed", "any"] = "radial"
    require_connected: bool = True
    switching_policy: Literal["reject_invalid", "allow_invalid"] = "reject_invalid"
    operation_cost: float = Field(default=0.0, ge=0)
    optimize_network: bool = False
    candidate_switch_ids: tuple[str, ...] = (
        "tie_33", "tie_34", "tie_35", "tie_36", "tie_37", "sectionalizing_5_6"
    )
    start_time: str = "00:00"
    events: tuple[SwitchingEventConfig, ...] = ()

    @model_validator(mode="after")
    def validate_switch_times(self) -> "SwitchingRunConfig":
        for value in (self.start_time, *(event.time for event in self.events)):
            if re.fullmatch(r"\d{2}:\d{2}", value) is None:
                raise ValueError("switching times must use HH:MM")
            try:
                hour, minute = (int(part) for part in value.split(":"))
            except (ValueError, AttributeError) as error:
                raise ValueError("switching times must use HH:MM") from error
            if len(value.split(":")) != 2 or not 0 <= hour <= 23 or not 0 <= minute <= 59:
                raise ValueError("switching times must use valid 24-hour HH:MM values")
        switch_ids = {"tie_33", "tie_34", "tie_35", "tie_36", "tie_37", "sectionalizing_5_6"}
        unknown_candidates = set(self.candidate_switch_ids) - switch_ids
        if unknown_candidates:
            raise ValueError(f"unknown candidate switch ID(s): {', '.join(sorted(unknown_candidates))}")
        if len(self.candidate_switch_ids) != len(set(self.candidate_switch_ids)):
            raise ValueError("candidate_switch_ids must be unique")
        if self.optimize_network and not self.enabled:
            raise ValueError("optimize_network requires switching.enabled: true")
        if (
            self.optimize_network
            and self.permitted_topology == "radial"
            and self.switching_policy != "allow_invalid"
        ):
            raise ValueError(
                "radial network optimization uses make-before-break candidate sequences; "
                "set switching_policy: allow_invalid"
            )
        unknown = sorted({event.switch_id for event in self.events} - switch_ids)
        if unknown:
            raise ValueError(f"unknown switch ID(s): {', '.join(unknown)}")
        if self.events and not self.enabled:
            raise ValueError("switching events require switching.enabled: true")
        return self


class GridEventConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    time: str
    action: Literal["disconnect", "reconnect"]
    voltage_difference_pu: float | None = Field(default=None, ge=0)
    phase_angle_difference_degree: float | None = Field(default=None, ge=0)
    frequency_difference_hz: float | None = Field(default=None, ge=0)


class FaultEventConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    time: str
    kind: Literal["branch_outage", "generator_outage", "grid_outage", "bus_outage"]
    target_id: str


class GridSourceConfig(BaseModel):
    """One utility supply contract behind the microgrid's point of connection.

    Multiple contracts share the single steady-state AC slack used by the
    benchmark network. Limits are summed and prices/emissions are aggregated
    by import/export capacity when the simulator builds its effective tariff.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    id: str = "grid"
    bus: int = Field(default=1, ge=1, le=33)
    available_at_start: bool = True
    import_price_per_kwh: float = Field(default=0.2, ge=0)
    export_price_per_kwh: float = Field(default=0.05, ge=0)
    import_emissions_kg_per_kwh: float = Field(default=0.0, ge=0)
    carbon_price_per_kg: float = Field(default=0.0, ge=0)
    max_import_kw: float | None = Field(default=None, ge=0)
    max_export_kw: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def validate_source(self) -> "GridSourceConfig":
        if not self.id.strip():
            raise ValueError("grid source id must not be empty")
        return self


class GridRunConfig(BaseModel):
    """Utility interface availability, tariffs, events, and reconnect thresholds."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    available_at_start: bool = True
    import_price_per_kwh: float = Field(default=0.2, ge=0)
    export_price_per_kwh: float = Field(default=0.05, ge=0)
    import_emissions_kg_per_kwh: float = Field(
        default=0.0, ge=0,
        description="Configured average emissions factor for imported electricity (kg CO2e/kWh).",
    )
    carbon_price_per_kg: float = Field(
        default=0.0, ge=0,
        description="Optional carbon price used by economic dispatch (currency/kg CO2e).",
    )
    max_import_ramp_kw_per_hour: float | None = Field(default=None, gt=0)
    max_export_ramp_kw_per_hour: float | None = Field(default=None, gt=0)
    start_time: str = "00:00"
    events: tuple[GridEventConfig, ...] = ()
    faults: tuple[FaultEventConfig, ...] = ()
    sources: tuple[GridSourceConfig, ...] = ()
    max_reconnection_voltage_difference_pu: float = Field(default=0.05, gt=0)
    max_reconnection_phase_angle_difference_degree: float = Field(default=10.0, gt=0)
    max_reconnection_frequency_difference_hz: float = Field(default=0.1, gt=0)
    require_reconnection_measurements: bool = True

    @model_validator(mode="after")
    def validate_events(self) -> "GridRunConfig":
        source_ids = [source.id for source in self.sources]
        if len(source_ids) != len(set(source_ids)):
            raise ValueError("grid source ids must be unique")
        times = (self.start_time, *(event.time for event in self.events), *(fault.time for fault in self.faults))
        for value in times:
            if re.fullmatch(r"\d{2}:\d{2}", value) is None:
                raise ValueError("grid event times must use HH:MM")
            hour, minute = map(int, value.split(":"))
            if hour > 23 or minute > 59:
                raise ValueError("grid event times must be valid 24-hour times")
        for fault in self.faults:
            if fault.kind == "branch_outage" and fault.target_id not in {
                f"line_{line:02d}" for line in range(1, 38)
            }:
                raise ValueError(f"unknown IEEE-33 branch fault target: {fault.target_id}")
            if fault.kind == "bus_outage" and not re.fullmatch(r"[1-9]|[12]\d|3[0-3]", fault.target_id):
                raise ValueError("bus outage target_id must be an IEEE-33 bus from 1 to 33")
            if fault.kind == "grid_outage" and fault.target_id not in ("grid", "utility"):
                raise ValueError("grid outage target_id must be grid or utility")
        return self

    def reconnection_limits(self) -> ReconnectionLimits:
        return ReconnectionLimits(
            max_voltage_difference_pu=self.max_reconnection_voltage_difference_pu,
            max_phase_angle_difference_degree=self.max_reconnection_phase_angle_difference_degree,
            max_frequency_difference_hz=self.max_reconnection_frequency_difference_hz,
            require_measurements=self.require_reconnection_measurements,
        )
class RuleBasedEMSRunConfig(BaseModel):
    """Serializable policy thresholds for the common rule-based EMS."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    policy: Literal[
        "renewable_first",
        "battery_reserve_first",
        "cost_aware_grid",
        "islanded_emergency",
        "voltage_support",
    ] = "renewable_first"
    battery_reserve_soc: float = Field(default=0.0, ge=0, le=1)
    voltage_support_low_pu: float = Field(default=0.95, gt=0)
    voltage_support_high_pu: float = Field(default=1.05, gt=0)
    line_loading_limit_percent: float = Field(default=100.0, gt=0)
    restoration_fraction_per_step: float = Field(default=0.25, gt=0, le=1)
    emergency_curtailment_fraction: float = Field(default=0.1, gt=0, le=1)
    battery_wear_cost_per_kwh: float = Field(default=0.0, ge=0)

    @model_validator(mode="after")
    def validate_thresholds(self) -> "RuleBasedEMSRunConfig":
        if self.voltage_support_low_pu >= self.voltage_support_high_pu:
            raise ValueError("voltage support limits must be strictly ordered")
        return self


class SimulationConfig(BaseModel):
    """Validated, serializable settings for one reproducible simulation run."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    environment: Literal["standalone", "ieee33"]
    duration_hours: float = Field(gt=0)
    timestep_minutes: int = Field(gt=0)
    random_seed: int = Field(ge=0)
    profile: Literal["synthetic"] = "synthetic"
    profile_start_hour: float = Field(default=12.0, ge=0, lt=24)
    load_base_kw: float | None = Field(default=None, gt=0)
    load_model: Literal["constant", "residential", "commercial", "industrial", "agricultural"] = "residential"
    household_count: int = Field(default=1, ge=1)
    pv: DERConfig | None = None
    wind: DERConfig | None = None
    battery: BatteryRunConfig | None = None
    conventional_generator: ConventionalGeneratorSpec | None = None
    pvs: tuple[DERConfig, ...] = ()
    winds: tuple[DERConfig, ...] = ()
    batteries: tuple[BatteryRunConfig, ...] = ()
    statcoms: tuple[STATCOMRunConfig, ...] = ()
    loads: tuple[PriorityLoadSpec, ...] = ()
    ems: Literal["rule-based", "optimization"] = "rule-based"
    rule_based_ems: RuleBasedEMSRunConfig = Field(default_factory=RuleBasedEMSRunConfig)
    optimization_algorithm: Literal["pso", "ga", "gwo", "fa", "smo-fa", "nsga2"] | None = None
    optimization_population_size: int = Field(default=12, ge=4)
    optimization_iterations: int = Field(default=10, gt=0)
    optimization_horizon_steps: int = Field(default=3, gt=0)
    optimization_objective_mode: Literal["economic", "multi_objective"] = "economic"
    optimization_ac_network_constraints: bool = False
    optimization_objective_scales: tuple[float, float, float, float] = (1000.0, 100.0, 100.0, 100.0)
    optimization_objective_weights: tuple[float, float, float, float] = (0.4, 0.3, 0.2, 0.1)
    optimization_convergence_patience: int | None = Field(default=None, ge=1)
    optimization_convergence_tolerance: float = Field(default=0.0, ge=0)
    optimization_convergence_min_generations: int = Field(default=1, ge=1)
    optimization_objective_direction: Literal["min", "max"] = "min"
    optimization_diversity_tolerance: float = Field(default=1e-6, ge=0)
    grid_import_limit_kw: float = Field(default=10000.0, ge=0)
    grid_export_limit_kw: float = Field(default=10000.0, ge=0)
    unserved_energy_cost_per_kwh: float | None = Field(default=None, ge=0)
    grid: GridRunConfig = Field(default_factory=GridRunConfig)
    min_voltage_pu: float = Field(default=0.95, gt=0)
    max_voltage_pu: float = Field(default=1.05, gt=0)
    max_line_loading_pct: float = Field(default=100.0, gt=0)
    line_ratings_ka: tuple[tuple[StrictInt, float], ...] = ()
    switching: SwitchingRunConfig = Field(default_factory=SwitchingRunConfig)
    power_flow_algorithm: str = "nr"
    power_flow_max_iterations: int = Field(default=20, gt=0)
    power_flow_tolerance_mva: float = Field(default=1e-8, gt=0)
    output_directory: str = "results"

    @property
    def pv_devices(self) -> tuple[DERConfig, ...]:
        return ((self.pv,) if self.pv is not None else ()) + self.pvs

    @property
    def wind_devices(self) -> tuple[DERConfig, ...]:
        return ((self.wind,) if self.wind is not None else ()) + self.winds

    @property
    def battery_devices(self) -> tuple[BatteryRunConfig, ...]:
        return ((self.battery,) if self.battery is not None else ()) + self.batteries

    @property
    def pv_device_ids(self) -> tuple[str, ...]:
        return tuple(
            device.id or f"pv_{index + 1}" for index, device in enumerate(self.pv_devices)
        )

    @property
    def wind_device_ids(self) -> tuple[str, ...]:
        return tuple(
            device.id or f"wind_{index + 1}" for index, device in enumerate(self.wind_devices)
        )

    @property
    def battery_device_ids(self) -> tuple[str, ...]:
        return tuple(
            device.id or f"battery_{index + 1}"
            for index, device in enumerate(self.battery_devices)
        )

    @property
    def effective_grid_sources(self) -> tuple[GridSourceConfig, ...]:
        if self.grid.sources:
            return self.grid.sources
        return (
            GridSourceConfig(
                id="grid",
                bus=1,
                available_at_start=self.grid.available_at_start,
                import_price_per_kwh=self.grid.import_price_per_kwh,
                export_price_per_kwh=self.grid.export_price_per_kwh,
                import_emissions_kg_per_kwh=self.grid.import_emissions_kg_per_kwh,
                carbon_price_per_kg=self.grid.carbon_price_per_kg,
                max_import_kw=self.grid_import_limit_kw,
                max_export_kw=self.grid_export_limit_kw,
            ),
        )

    @property
    def effective_grid_available_at_start(self) -> bool:
        return any(source.available_at_start for source in self.effective_grid_sources)

    def _available_grid_sources(self) -> tuple[GridSourceConfig, ...]:
        available = tuple(
            source for source in self.effective_grid_sources if source.available_at_start
        )
        return available or self.effective_grid_sources

    @staticmethod
    def _finite_limit(limit: float | None) -> float:
        return float("inf") if limit is None else limit

    @property
    def effective_grid_import_limit_kw(self) -> float:
        if not self.grid.sources:
            return self.grid_import_limit_kw
        return sum(
            self._finite_limit(source.max_import_kw)
            for source in self._available_grid_sources()
        )

    @property
    def effective_grid_export_limit_kw(self) -> float:
        if not self.grid.sources:
            return self.grid_export_limit_kw
        return sum(
            self._finite_limit(source.max_export_kw)
            for source in self._available_grid_sources()
        )

    def _weighted_source_average(self, attribute: str, limit_attribute: str) -> float:
        sources = self._available_grid_sources()
        weights = [getattr(source, limit_attribute) for source in sources]
        if not sources:
            return 0.0
        if any(weight is None for weight in weights):
            return sum(getattr(source, attribute) for source in sources) / len(sources)
        total = sum(weights)
        if total <= 0:
            return sum(getattr(source, attribute) for source in sources) / len(sources)
        return sum(
            getattr(source, attribute) * weight
            for source, weight in zip(sources, weights)
        ) / total

    @property
    def effective_grid_import_price_per_kwh(self) -> float:
        if not self.grid.sources:
            return self.grid.import_price_per_kwh
        return self._weighted_source_average("import_price_per_kwh", "max_import_kw")

    @property
    def effective_grid_export_price_per_kwh(self) -> float:
        if not self.grid.sources:
            return self.grid.export_price_per_kwh
        return self._weighted_source_average("export_price_per_kwh", "max_export_kw")

    @property
    def effective_grid_import_emissions_kg_per_kwh(self) -> float:
        if not self.grid.sources:
            return self.grid.import_emissions_kg_per_kwh
        return self._weighted_source_average(
            "import_emissions_kg_per_kwh", "max_import_kw"
        )

    @property
    def effective_grid_carbon_price_per_kg(self) -> float:
        if not self.grid.sources:
            return self.grid.carbon_price_per_kg
        return self._weighted_source_average("carbon_price_per_kg", "max_import_kw")

    @model_validator(mode="after")
    def validate_time_grid(self) -> SimulationConfig:
        steps = self.duration_hours * 60 / self.timestep_minutes
        if abs(steps - round(steps)) > 1e-9:
            raise ValueError("duration_hours must be an integer number of time steps")
        if self.min_voltage_pu >= self.max_voltage_pu:
            raise ValueError("voltage limits must satisfy 0 < min_voltage_pu < max_voltage_pu")
        rating_lines = [line for line, _ in self.line_ratings_ka]
        if len(rating_lines) != len(set(rating_lines)):
            raise ValueError("line rating overrides must use unique line indices")
        if any(
            isinstance(line, bool) or not 1 <= line <= 37
            for line in rating_lines
        ):
            raise ValueError("line rating identifiers must be between 1 and 37")
        if any(not isfinite(rating) or rating <= 0 for _, rating in self.line_ratings_ka):
            raise ValueError("line ratings must be finite and positive kA")
        if self.environment != "ieee33" and self.switching.enabled:
            raise ValueError("network switching is supported only for the ieee33 environment")
        if self.switching.optimize_network and self.environment != "ieee33":
            raise ValueError("network switching optimization is supported only for ieee33")
        if self.optimization_ac_network_constraints and (
            self.environment != "ieee33" or self.ems != "optimization"
        ):
            raise ValueError("optimization_ac_network_constraints requires ieee33 optimization EMS")
        if self.environment != "ieee33" and (self.grid.faults or self.grid.events):
            raise ValueError("grid events and faults are currently supported only for ieee33")
        if self.environment != "ieee33" and not self.grid.available_at_start:
            raise ValueError("islanded starting mode is currently supported only for ieee33")
        if self.grid.events and len({event.time for event in self.grid.events}) != len(self.grid.events):
            raise ValueError("only one grid mode event may occur at each configured time")
        for label, ids in (
            ("PV", self.pv_device_ids),
            ("wind", self.wind_device_ids),
            ("battery", self.battery_device_ids),
        ):
            if len(ids) != len(set(ids)):
                raise ValueError(f"{label} device ids must be unique")
        timestep = self.timestep_minutes
        for label, profile in (
            *((f"load {load.id}", load.active_power_profile_kw) for load in self.loads),
            *((f"load {load.id} availability", load.availability_profile) for load in self.loads),
            *(
                (f"PV device {device_id} generation", device.generation_profile_kw)
                for device_id, device in zip(self.pv_device_ids, self.pv_devices)
            ),
            *(
                (f"PV device {device_id} availability", device.availability_profile)
                for device_id, device in zip(self.pv_device_ids, self.pv_devices)
            ),
            *(
                (f"wind device {device_id} generation", device.generation_profile_kw)
                for device_id, device in zip(self.wind_device_ids, self.wind_devices)
            ),
            *(
                (f"wind device {device_id} availability", device.availability_profile)
                for device_id, device in zip(self.wind_device_ids, self.wind_devices)
            ),
            (
                "conventional generator availability",
                self.conventional_generator.availability_profile
                if self.conventional_generator
                else (),
            ),
        ):
            if profile and len(profile) not in (1, self.time_steps):
                raise ValueError(f"{label} profile must have length 1 or match the simulation time steps")
        start = int(self.grid.start_time[:2]) * 60 + int(self.grid.start_time[3:])
        for event_time in (
            *(event.time for event in self.grid.events),
            *(fault.time for fault in self.grid.faults),
        ):
            event_minute = int(event_time[:2]) * 60 + int(event_time[3:])
            delta = (event_minute - start) % 1440
            if delta % timestep or delta // timestep >= self.time_steps:
                raise ValueError(f"grid/fault event time {event_time} must align and fall within the simulation")
        if not self.power_flow_algorithm.strip():
            raise ValueError("power_flow_algorithm must not be empty")
        if not self.output_directory.strip():
            raise ValueError("output_directory must not be empty")
        if self.ems == "rule-based" and self.optimization_algorithm is not None:
            raise ValueError("optimization_algorithm requires ems: optimization")
        if self.ems == "optimization" and self.optimization_algorithm is None:
            raise ValueError("optimization EMS requires optimization_algorithm")
        if self.ems == "optimization" and self.optimization_algorithm == "nsga2" and self.optimization_objective_mode != "multi_objective":
            raise ValueError("nsga2 requires optimization_objective_mode: multi_objective")
        if self.ems == "optimization" and self.optimization_objective_mode == "multi_objective" and self.optimization_algorithm != "nsga2":
            raise ValueError("multi_objective mode currently requires nsga2")
        if any(not isfinite(value) or value <= 0 for value in self.optimization_objective_scales):
            raise ValueError("optimization_objective_scales must contain four finite positive scales")
        if (
            any(not isfinite(value) or value < 0 for value in self.optimization_objective_weights)
            or abs(sum(self.optimization_objective_weights) - 1.0) > 1e-9
        ):
            raise ValueError("optimization_objective_weights must be nonnegative and sum to one")
        if self.ems == "optimization" and not self.battery_devices:
            raise ValueError("optimization EMS requires a configured battery")
        if (
            not isfinite(self.optimization_convergence_tolerance)
            or self.optimization_convergence_tolerance < 0
        ):
            raise ValueError("optimization_convergence_tolerance must be finite and nonnegative")
        if (
            not isfinite(self.optimization_diversity_tolerance)
            or self.optimization_diversity_tolerance < 0
        ):
            raise ValueError("optimization_diversity_tolerance must be finite and nonnegative")
        generator_ids = (
            {"pv", "wind", "battery"}
            | set(self.pv_device_ids)
            | set(self.wind_device_ids)
            | set(self.battery_device_ids)
            | (
                {self.conventional_generator.id}
                if self.conventional_generator is not None
                else set()
            )
        )
        for fault in self.grid.faults:
            if fault.kind == "generator_outage" and fault.target_id not in generator_ids:
                raise ValueError(f"unknown generator fault target: {fault.target_id}")
        if len({load.id for load in self.loads}) != len(self.loads):
            raise ValueError("load ids must be unique")
        if any(load.bus > 33 for load in self.loads):
            raise ValueError("configured load bus must be between 1 and 33")
        if len({item.id for item in self.statcoms}) != len(self.statcoms):
            raise ValueError("statcom ids must be unique")
        validate_statcom_buses(tuple(item.component_spec() for item in self.statcoms))
        if self.load_base_kw is None:
            object.__setattr__(
                self,
                "load_base_kw",
                3715.0 if self.environment == "ieee33" else 10.0,
            )
        return self

    @property
    def time_steps(self) -> int:
        return round(self.duration_hours * 60 / self.timestep_minutes)


_DURATION_PATTERN = re.compile(r"^(\d+(?:\.\d+)?)(m|h)$", re.IGNORECASE)


def parse_duration(value: str) -> float:
    """Convert a positive duration such as ``30m`` or ``1h`` to hours."""

    match = _DURATION_PATTERN.fullmatch(value.strip())
    if match is None:
        raise ValueError("duration must use a positive value followed by 'm' or 'h' (for example 30m, 1h)")
    magnitude = float(match.group(1))
    hours = magnitude / 60 if match.group(2).lower() == "m" else magnitude
    if not isfinite(hours) or hours <= 0:
        raise ValueError("duration must be positive")
    return hours


def parse_timestep(value: str) -> int:
    """Convert a time step such as ``5m`` or ``1h`` to whole minutes."""

    match = _DURATION_PATTERN.fullmatch(value.strip())
    if match is None:
        raise ValueError("time step must use a positive value followed by 'm' or 'h' (for example 5m, 1h)")
    magnitude = float(match.group(1))
    minutes = magnitude if match.group(2).lower() == "m" else magnitude * 60
    if not isfinite(minutes) or minutes <= 0 or not minutes.is_integer():
        raise ValueError("time step must resolve to a positive whole number of minutes")
    return int(minutes)


def load_config(path: str | Path) -> SimulationConfig:
    """Load and validate a YAML simulation configuration."""

    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as stream:
        payload = yaml.safe_load(stream)
    if not isinstance(payload, dict):
        raise ValueError("configuration root must be a YAML mapping")
    return SimulationConfig.model_validate(payload)
