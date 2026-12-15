"""Code-first construction of custom distribution networks and components."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import Literal, Sequence

from gridtwin.components.inverter import InverterSpec
from gridtwin.components.statcom import STATCOMMode, STATCOMSpec, VoltVarCurve


def _profile(values: float | Sequence[float], label: str, *, nonnegative: bool = False) -> tuple[float, ...]:
    profile = (float(values),) if isinstance(values, (int, float)) else tuple(float(value) for value in values)
    if not profile or any(not isfinite(value) for value in profile):
        raise ValueError(f"{label} must contain finite values")
    if nonnegative and any(value < 0 for value in profile):
        raise ValueError(f"{label} must be nonnegative")
    return profile


@dataclass(frozen=True)
class CustomBus:
    """Network node; identifiers are assigned consecutively from one."""

    bus_id: int
    name: str
    nominal_voltage_kv: float


@dataclass(frozen=True)
class CustomLine:
    """Line parameters in ohm/km, kA and km."""

    line_id: int
    from_bus: int
    to_bus: int
    length_km: float
    resistance_ohm_per_km: float
    reactance_ohm_per_km: float
    max_current_ka: float


@dataclass(frozen=True)
class CustomLoad:
    bus: int
    active_power_kw: tuple[float, ...]
    reactive_power_kvar: tuple[float, ...]
    name: str
    load_type: Literal["P", "R", "RL", "RLC"] = "P"
    resistance_ohm: float = 0.0
    inductance_h: float = 0.0
    capacitance_f: float = 0.0
    rated_voltage_kv: float | None = None
    frequency_hz: float = 50.0
    switching_profile: tuple[bool, ...] = (True,)


@dataclass(frozen=True)
class CustomGenerator:
    bus: int
    active_power_kw: tuple[float, ...]
    reactive_power_kvar: tuple[float, ...]
    name: str
    technology: str
    switching_profile: tuple[bool, ...] = (True,)
    inverter: InverterSpec | None = None
    reactive_control_mode: Literal["unity", "fixed_q", "constant_pf", "volt_var"] = "unity"
    target_power_factor: float = 1.0
    reactive_injection_sign: int = 1
    volt_var_curve: VoltVarCurve = field(default_factory=VoltVarCurve)


@dataclass(frozen=True)
class CustomPVSpec:
    """Named PV profile with optional reactive support and switching."""

    active_power_kw: float | Sequence[float]
    reactive_power_kvar: float | Sequence[float] = 0.0
    name: str = "pv"
    switching_profile: tuple[bool, ...] = (True,)
    inverter: InverterSpec | None = None
    reactive_control_mode: Literal["unity", "fixed_q", "constant_pf", "volt_var"] = "unity"
    target_power_factor: float = 1.0
    reactive_injection_sign: int = 1
    volt_var_curve: VoltVarCurve = field(default_factory=VoltVarCurve)


@dataclass(frozen=True)
class CustomWindSpec:
    """Named wind profile with optional reactive support and switching."""

    active_power_kw: float | Sequence[float]
    reactive_power_kvar: float | Sequence[float] = 0.0
    name: str = "wind"
    switching_profile: tuple[bool, ...] = (True,)
    inverter: InverterSpec | None = None
    reactive_control_mode: Literal["unity", "fixed_q", "constant_pf", "volt_var"] = "unity"
    target_power_factor: float = 1.0
    reactive_injection_sign: int = 1
    volt_var_curve: VoltVarCurve = field(default_factory=VoltVarCurve)


@dataclass(frozen=True)
class CustomBattery:
    bus: int
    injection_kw: tuple[float, ...]
    capacity_kwh: float
    initial_soc: float
    name: str
    reactive_power_kvar: tuple[float, ...] = (0.0,)
    inverter: InverterSpec | None = None
    reactive_control_mode: Literal["unity", "fixed_q", "volt_var"] = "unity"
    volt_var_curve: VoltVarCurve = field(default_factory=VoltVarCurve)


@dataclass(frozen=True)
class CustomSTATCOM:
    bus: int
    reactive_power_kvar: tuple[float, ...]
    name: str
    rated_reactive_power_kvar: float | None = None
    min_reactive_power_kvar: float | None = None
    max_reactive_power_kvar: float | None = None
    mode: STATCOMMode = "fixed_q"
    voltage_setpoint_pu: float = 1.0
    max_ramp_rate_kvar_per_hour: float | None = None
    volt_var_curve: VoltVarCurve = field(default_factory=VoltVarCurve)

    def to_spec(self) -> STATCOMSpec:
        """Build a validated ``STATCOMSpec`` for this custom STATCOM."""

        if self.rated_reactive_power_kvar is not None:
            rated = self.rated_reactive_power_kvar
        else:
            candidates = [abs(value) for value in self.reactive_power_kvar]
            if self.min_reactive_power_kvar is not None:
                candidates.append(abs(self.min_reactive_power_kvar))
            if self.max_reactive_power_kvar is not None:
                candidates.append(abs(self.max_reactive_power_kvar))
            rated = max(candidates, default=1.0)
            if rated <= 0.0:
                rated = 1.0
        q_min_est = -rated if self.min_reactive_power_kvar is None else self.min_reactive_power_kvar
        q_max_est = rated if self.max_reactive_power_kvar is None else self.max_reactive_power_kvar
        initial_q = self.reactive_power_kvar[0]
        if self.mode != "fixed_q" and not q_min_est <= initial_q <= q_max_est:
            initial_q = min(q_max_est, max(q_min_est, initial_q))
        return STATCOMSpec(
            id=self.name,
            bus=self.bus,
            rated_reactive_power_kvar=rated,
            min_reactive_power_kvar=self.min_reactive_power_kvar,
            max_reactive_power_kvar=self.max_reactive_power_kvar,
            mode=self.mode,
            q_setpoint_kvar=initial_q,
            voltage_setpoint_pu=self.voltage_setpoint_pu,
            max_ramp_rate_kvar_per_hour=self.max_ramp_rate_kvar_per_hour,
            volt_var_curve=self.volt_var_curve,
        )


@dataclass(frozen=True)
class CustomNetwork:
    """Immutable network topology, component profiles, and power-flow settings."""

    buses: tuple[CustomBus, ...]
    lines: tuple[CustomLine, ...]
    external_grid_bus: int
    loads: tuple[CustomLoad, ...]
    generators: tuple[CustomGenerator, ...]
    batteries: tuple[CustomBattery, ...]
    statcoms: tuple[CustomSTATCOM, ...]
    external_grid_voltage_pu: float = 1.0
    external_grid_angle_degree: float = 0.0
    min_voltage_pu: float = 0.95
    max_voltage_pu: float = 1.05
    max_line_loading_pct: float = 100.0
    algorithm: str = "nr"
    max_iterations: int = 20
    tolerance_mva: float = 1e-8
    base_power_mva: float = 1.0
    timestep_hours: float = 1.0

    @property
    def time_steps(self) -> int:
        profiles = [
            profile
            for component in (*self.loads, *self.generators)
            for profile in (component.active_power_kw, component.reactive_power_kvar)
        ]
        profiles.extend(load.switching_profile for load in self.loads)
        profiles.extend(generator.switching_profile for generator in self.generators)
        profiles.extend(battery.injection_kw for battery in self.batteries)
        profiles.extend(battery.reactive_power_kvar for battery in self.batteries)
        profiles.extend(statcom.reactive_power_kvar for statcom in self.statcoms)
        return max((len(profile) for profile in profiles), default=1)


class CustomNetworkBuilder:
    """Build an arbitrary AC distribution network from code.

    One external grid is required to establish the voltage reference. Bus IDs
    returned by :meth:`add_bus` are 1-based and may be used for every component.
    """

    def __init__(
        self,
        *,
        min_voltage_pu: float = 0.95,
        max_voltage_pu: float = 1.05,
        max_line_loading_pct: float = 100.0,
        algorithm: str = "nr",
        max_iterations: int = 20,
        tolerance_mva: float = 1e-8,
        base_power_mva: float = 1.0,
        timestep_hours: float = 1.0,
    ) -> None:
        if not (isfinite(min_voltage_pu) and 0 < min_voltage_pu < max_voltage_pu):
            raise ValueError("voltage limits must satisfy 0 < min < max")
        if not isfinite(max_voltage_pu):
            raise ValueError("max_voltage_pu must be finite")
        if not isfinite(max_line_loading_pct) or max_line_loading_pct <= 0:
            raise ValueError("max_line_loading_pct must be finite and positive")
        if not algorithm.strip():
            raise ValueError("algorithm must not be empty")
        if max_iterations <= 0:
            raise ValueError("max_iterations must be positive")
        for label, value in (("tolerance_mva", tolerance_mva), ("base_power_mva", base_power_mva), ("timestep_hours", timestep_hours)):
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{label} must be finite and positive")
        self._settings = {
            "min_voltage_pu": min_voltage_pu,
            "max_voltage_pu": max_voltage_pu,
            "max_line_loading_pct": max_line_loading_pct,
            "algorithm": algorithm,
            "max_iterations": max_iterations,
            "tolerance_mva": tolerance_mva,
            "base_power_mva": base_power_mva,
            "timestep_hours": timestep_hours,
        }
        self._buses: list[CustomBus] = []
        self._lines: list[CustomLine] = []
        self._loads: list[CustomLoad] = []
        self._generators: list[CustomGenerator] = []
        self._batteries: list[CustomBattery] = []
        self._statcoms: list[CustomSTATCOM] = []
        self._external_grid: tuple[int, float, float] | None = None

    def add_bus(self, name: str, nominal_voltage_kv: float) -> int:
        if not name.strip():
            raise ValueError("bus name must not be empty")
        if not isfinite(nominal_voltage_kv) or nominal_voltage_kv <= 0:
            raise ValueError("nominal_voltage_kv must be finite and positive")
        bus_id = len(self._buses) + 1
        self._buses.append(CustomBus(bus_id, name, nominal_voltage_kv))
        return bus_id

    def set_external_grid(
        self, bus: int, *, voltage_pu: float = 1.0, angle_degree: float = 0.0
    ) -> CustomNetworkBuilder:
        self._check_bus(bus)
        if self._external_grid is not None:
            raise ValueError("only one external grid may be configured")
        if not isfinite(voltage_pu) or voltage_pu <= 0 or not isfinite(angle_degree):
            raise ValueError("external-grid voltage and angle must be finite; voltage must be positive")
        self._external_grid = (bus, voltage_pu, angle_degree)
        return self

    def add_line(
        self,
        from_bus: int,
        to_bus: int,
        *,
        length_km: float,
        resistance_ohm_per_km: float,
        reactance_ohm_per_km: float,
        max_current_ka: float,
    ) -> int:
        self._check_bus(from_bus)
        self._check_bus(to_bus)
        if from_bus == to_bus:
            raise ValueError("line endpoints must be different buses")
        if not isfinite(length_km) or length_km <= 0:
            raise ValueError("length_km must be finite and positive")
        if not isfinite(resistance_ohm_per_km) or resistance_ohm_per_km <= 0:
            raise ValueError("resistance_ohm_per_km must be finite and positive")
        if not isfinite(reactance_ohm_per_km) or reactance_ohm_per_km < 0:
            raise ValueError("reactance_ohm_per_km must be finite and nonnegative")
        if not isfinite(max_current_ka) or max_current_ka <= 0:
            raise ValueError("max_current_ka must be finite and positive")
        line_id = len(self._lines) + 1
        self._lines.append(
            CustomLine(
                line_id,
                from_bus,
                to_bus,
                length_km,
                resistance_ohm_per_km,
                reactance_ohm_per_km,
                max_current_ka,
            )
        )
        return line_id

    def add_load(
        self,
        bus: int,
        active_power_kw: float | Sequence[float],
        *,
        reactive_power_kvar: float | Sequence[float] = 0.0,
        name: str = "load",
        load_type: Literal["P", "R", "RL", "RLC"] = "P",
        resistance_ohm: float = 0.0,
        inductance_h: float = 0.0,
        capacitance_f: float = 0.0,
        rated_voltage_kv: float | None = None,
        frequency_hz: float = 50.0,
        switching_profile: Sequence[bool] | bool = True,
    ) -> CustomNetworkBuilder:
        self._check_bus(bus)
        if not name.strip():
            raise ValueError("load name must not be empty")
        if load_type not in ("P", "R", "RL", "RLC"):
            raise ValueError("load_type must be P, R, RL, or RLC")
        p = _profile(active_power_kw, "active_power_kw", nonnegative=True)
        q = _profile(reactive_power_kvar, "reactive_power_kvar")
        switch = self._switch_profile(switching_profile)
        if load_type in ("R", "RL", "RLC"):
            if rated_voltage_kv is None or not isfinite(rated_voltage_kv) or rated_voltage_kv <= 0:
                raise ValueError("impedance loads require rated_voltage_kv")
            if resistance_ohm < 0 or inductance_h < 0 or capacitance_f < 0:
                raise ValueError("R, L, and C parameters must be nonnegative")
            if load_type == "R" and (inductance_h != 0 or capacitance_f != 0):
                raise ValueError("R load must not specify inductance or capacitance")
            if load_type == "RL" and capacitance_f != 0:
                raise ValueError("RL load must not specify capacitance")
            if load_type == "RLC" and (inductance_h <= 0 or capacitance_f <= 0):
                raise ValueError("RLC load requires positive inductance_h and capacitance_f")
            if load_type == "R" and resistance_ohm <= 0:
                raise ValueError("R load requires positive resistance_ohm")
            if load_type == "RL" and (resistance_ohm <= 0 or inductance_h <= 0):
                raise ValueError("RL load requires positive resistance_ohm and inductance_h")
            if not isfinite(frequency_hz) or frequency_hz <= 0:
                raise ValueError("frequency_hz must be finite and positive")
        self._loads.append(
            CustomLoad(
                bus,
                p,
                q,
                name,
                load_type,
                resistance_ohm,
                inductance_h,
                capacitance_f,
                rated_voltage_kv,
                frequency_hz,
                switch,
            )
        )
        return self

    def add_generator(
        self,
        bus: int,
        active_power_kw: float | Sequence[float],
        *,
        reactive_power_kvar: float | Sequence[float] = 0.0,
        name: str = "generator",
        technology: str = "generic",
        switching_profile: Sequence[bool] | bool = True,
        inverter: InverterSpec | None = None,
        reactive_control_mode: Literal["unity", "fixed_q", "constant_pf", "volt_var"] = "unity",
        target_power_factor: float = 1.0,
        reactive_injection_sign: int = 1,
        volt_var_curve: VoltVarCurve | None = None,
    ) -> CustomNetworkBuilder:
        self._check_bus(bus)
        if not name.strip() or not technology.strip():
            raise ValueError("generator name and technology must not be empty")
        p = _profile(active_power_kw, "active_power_kw", nonnegative=True)
        q = _profile(reactive_power_kvar, "reactive_power_kvar")
        switch = self._switch_profile(switching_profile)
        if reactive_control_mode != "unity" and inverter is None:
            raise ValueError("non-unity reactive_control_mode requires an inverter")
        if not isfinite(target_power_factor) or not 0 < target_power_factor <= 1:
            raise ValueError("target_power_factor must be in (0, 1]")
        if reactive_injection_sign not in (-1, 1):
            raise ValueError("reactive_injection_sign must be -1 or 1")
        if inverter is not None and any(abs(value) > 1e-9 for value in q) and reactive_control_mode == "unity":
            reactive_control_mode = "fixed_q"
        self._generators.append(
            CustomGenerator(
                bus,
                p,
                q,
                name,
                technology,
                switch,
                inverter=inverter,
                reactive_control_mode=reactive_control_mode,
                target_power_factor=target_power_factor,
                reactive_injection_sign=reactive_injection_sign,
                volt_var_curve=volt_var_curve or VoltVarCurve(),
            )
        )
        return self

    def add_pv(
        self,
        bus: int,
        active_power_kw: float | Sequence[float] | CustomPVSpec,
        *,
        reactive_power_kvar: float | Sequence[float] = 0.0,
        name: str = "pv",
        switching_profile: Sequence[bool] | bool = True,
        inverter: InverterSpec | None = None,
        reactive_control_mode: Literal["unity", "fixed_q", "constant_pf", "volt_var"] = "unity",
        target_power_factor: float = 1.0,
        reactive_injection_sign: int = 1,
        volt_var_curve: VoltVarCurve | None = None,
    ) -> CustomNetworkBuilder:
        if isinstance(active_power_kw, CustomPVSpec):
            spec = active_power_kw
            reactive_power_kvar = spec.reactive_power_kvar
            name = spec.name
            switching_profile = spec.switching_profile
            inverter = spec.inverter
            reactive_control_mode = spec.reactive_control_mode
            target_power_factor = spec.target_power_factor
            reactive_injection_sign = spec.reactive_injection_sign
            volt_var_curve = spec.volt_var_curve
            active_power_kw = spec.active_power_kw
        return self.add_generator(
            bus,
            active_power_kw,
            reactive_power_kvar=reactive_power_kvar,
            name=name,
            technology="pv",
            switching_profile=switching_profile,
            inverter=inverter,
            reactive_control_mode=reactive_control_mode,
            target_power_factor=target_power_factor,
            reactive_injection_sign=reactive_injection_sign,
            volt_var_curve=volt_var_curve,
        )

    def add_wind(
        self,
        bus: int,
        active_power_kw: float | Sequence[float] | CustomWindSpec,
        *,
        reactive_power_kvar: float | Sequence[float] = 0.0,
        name: str = "wind",
        switching_profile: Sequence[bool] | bool = True,
        inverter: InverterSpec | None = None,
        reactive_control_mode: Literal["unity", "fixed_q", "constant_pf", "volt_var"] = "unity",
        target_power_factor: float = 1.0,
        reactive_injection_sign: int = 1,
        volt_var_curve: VoltVarCurve | None = None,
    ) -> CustomNetworkBuilder:
        if isinstance(active_power_kw, CustomWindSpec):
            spec = active_power_kw
            reactive_power_kvar = spec.reactive_power_kvar
            name = spec.name
            switching_profile = spec.switching_profile
            inverter = spec.inverter
            reactive_control_mode = spec.reactive_control_mode
            target_power_factor = spec.target_power_factor
            reactive_injection_sign = spec.reactive_injection_sign
            volt_var_curve = spec.volt_var_curve
            active_power_kw = spec.active_power_kw
        return self.add_generator(
            bus,
            active_power_kw,
            reactive_power_kvar=reactive_power_kvar,
            name=name,
            technology="wind",
            switching_profile=switching_profile,
            inverter=inverter,
            reactive_control_mode=reactive_control_mode,
            target_power_factor=target_power_factor,
            reactive_injection_sign=reactive_injection_sign,
            volt_var_curve=volt_var_curve,
        )

    def add_battery(
        self,
        bus: int,
        injection_kw: float | Sequence[float],
        *,
        capacity_kwh: float,
        initial_soc: float = 0.5,
        name: str = "battery",
        reactive_power_kvar: float | Sequence[float] = 0.0,
        inverter: InverterSpec | None = None,
        reactive_control_mode: Literal["unity", "fixed_q", "volt_var"] = "unity",
        volt_var_curve: VoltVarCurve | None = None,
    ) -> CustomNetworkBuilder:
        self._check_bus(bus)
        if not isfinite(capacity_kwh) or capacity_kwh <= 0:
            raise ValueError("capacity_kwh must be finite and positive")
        if not isfinite(initial_soc) or not 0 <= initial_soc <= 1:
            raise ValueError("initial_soc must be between 0 and 1")
        if not name.strip():
            raise ValueError("battery name must not be empty")
        q = _profile(reactive_power_kvar, "reactive_power_kvar")
        if inverter is None:
            if reactive_control_mode != "unity":
                raise ValueError("battery non-unity reactive_control_mode requires an inverter")
            if any(abs(value) > 1e-9 for value in q):
                raise ValueError("battery nonzero reactive_power_kvar requires an inverter")
        elif any(abs(value) > 1e-9 for value in q) and reactive_control_mode == "unity":
            reactive_control_mode = "fixed_q"
        self._batteries.append(
            CustomBattery(
                bus,
                _profile(injection_kw, "injection_kw"),
                capacity_kwh,
                initial_soc,
                name,
                reactive_power_kvar=q,
                inverter=inverter,
                reactive_control_mode=reactive_control_mode,
                volt_var_curve=volt_var_curve or VoltVarCurve(),
            )
        )
        return self

    def add_statcom(
        self,
        bus: int,
        reactive_power_kvar: float | Sequence[float] = 0.0,
        *,
        name: str = "statcom",
        rated_reactive_power_kvar: float | None = None,
        min_reactive_power_kvar: float | None = None,
        max_reactive_power_kvar: float | None = None,
        mode: STATCOMMode = "fixed_q",
        voltage_setpoint_pu: float = 1.0,
        max_ramp_rate_kvar_per_hour: float | None = None,
        volt_var_curve: VoltVarCurve | None = None,
    ) -> CustomNetworkBuilder:
        self._check_bus(bus)
        if not name.strip():
            raise ValueError("STATCOM name must not be empty")
        q = _profile(reactive_power_kvar, "reactive_power_kvar")
        statcom = CustomSTATCOM(
            bus,
            q,
            name,
            rated_reactive_power_kvar=rated_reactive_power_kvar,
            min_reactive_power_kvar=min_reactive_power_kvar,
            max_reactive_power_kvar=max_reactive_power_kvar,
            mode=mode,
            voltage_setpoint_pu=voltage_setpoint_pu,
            max_ramp_rate_kvar_per_hour=max_ramp_rate_kvar_per_hour,
            volt_var_curve=volt_var_curve or VoltVarCurve(),
        )
        spec = statcom.to_spec()
        if mode == "fixed_q":
            q_min = spec.effective_min_q_kvar
            q_max = spec.effective_max_q_kvar
            if any(value < q_min - 1e-9 or value > q_max + 1e-9 for value in q):
                raise ValueError(f"STATCOM reactive_power_kvar must lie within [{q_min}, {q_max}] kvar")
        self._statcoms.append(statcom)
        return self

    def build(self) -> CustomNetwork:
        if not self._buses:
            raise ValueError("a custom network must contain at least one bus")
        if self._external_grid is None:
            raise ValueError("a custom network must define an external grid")
        profile_lengths = {
            len(profile)
            for component in (*self._loads, *self._generators)
            for profile in (component.active_power_kw, component.reactive_power_kvar)
        }
        profile_lengths.update(len(battery.injection_kw) for battery in self._batteries)
        profile_lengths.update(len(battery.reactive_power_kvar) for battery in self._batteries)
        profile_lengths.update(len(statcom.reactive_power_kvar) for statcom in self._statcoms)
        profile_lengths.update(len(load.switching_profile) for load in self._loads)
        profile_lengths.update(len(generator.switching_profile) for generator in self._generators)
        steps = max(profile_lengths, default=1)
        if any(length not in (1, steps) for length in profile_lengths):
            raise ValueError("component profiles must have length 1 or match the longest profile")
        external_bus, voltage_pu, angle_degree = self._external_grid
        return CustomNetwork(
            buses=tuple(self._buses),
            lines=tuple(self._lines),
            external_grid_bus=external_bus,
            loads=tuple(self._loads),
            generators=tuple(self._generators),
            batteries=tuple(self._batteries),
            statcoms=tuple(self._statcoms),
            external_grid_voltage_pu=voltage_pu,
            external_grid_angle_degree=angle_degree,
            **self._settings,
        )

    def _check_bus(self, bus: int) -> None:
        if isinstance(bus, bool) or not isinstance(bus, int) or not 1 <= bus <= len(self._buses):
            raise ValueError("component bus must be an existing 1-based bus ID")

    @staticmethod
    def _switch_profile(value: Sequence[bool] | bool) -> tuple[bool, ...]:
        if isinstance(value, bool):
            return (value,)
        profile = tuple(value)
        if not profile or any(not isinstance(item, bool) for item in profile):
            raise ValueError("switching_profile must contain booleans")
        return profile
