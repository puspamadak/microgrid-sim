"""Steady-state AC power flow for pandapower's unmodified IEEE 33-bus case.

External bus identifiers are 1-based; pandapower element indices are converted at
the boundary. Powers in the GridTwin API are kW/kvar. DER active and reactive
injections are positive into the network; pandapower storage active power uses
the opposite sign, so it is negated when assigned. This module performs separate
steady-state snapshots and does not model transient or dynamic stability.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from typing import Protocol

import yaml


def _validate_profile(values: tuple[float, ...], label: str, *, nonnegative: bool = False) -> None:
    if not values or any(not isfinite(value) for value in values):
        raise ValueError(f"{label} must contain finite values")
    if nonnegative and any(value < 0 for value in values):
        raise ValueError(f"{label} must be nonnegative")


def _validate_bus(bus: int) -> None:
    if isinstance(bus, bool) or not isinstance(bus, int) or not 1 <= bus <= 33:
        raise ValueError("bus indices must be between 1 and 33")


def _validate_profile_lengths(profiles: tuple[tuple[float, ...], ...]) -> None:
    lengths = {len(profile) for profile in profiles}
    steps = max(lengths, default=1)
    if any(length not in (1, steps) for length in lengths):
        raise ValueError("profiles must have length 1 or match the longest profile")


def _profile_value(profile: tuple[float, ...], step: int) -> float:
    return profile[0] if len(profile) == 1 else profile[step]


@dataclass(frozen=True)
class PVConfig:
    bus: int
    generation_kw: tuple[float, ...]

    def __post_init__(self) -> None:
        _validate_bus(self.bus)
        _validate_profile(self.generation_kw, "PV generation_kw", nonnegative=True)


@dataclass(frozen=True)
class WindConfig:
    bus: int
    generation_kw: tuple[float, ...]

    def __post_init__(self) -> None:
        _validate_bus(self.bus)
        _validate_profile(self.generation_kw, "wind generation_kw", nonnegative=True)


@dataclass(frozen=True)
class BatteryConfig:
    bus: int
    injection_kw: tuple[float, ...]
    capacity_kwh: float
    initial_soc: float = 0.5

    def __post_init__(self) -> None:
        _validate_bus(self.bus)
        _validate_profile(self.injection_kw, "battery injection_kw")
        if not isfinite(self.capacity_kwh) or self.capacity_kwh <= 0:
            raise ValueError("battery capacity_kwh must be finite and positive")
        if not 0 <= self.initial_soc <= 1:
            raise ValueError("battery initial_soc must be between 0 and 1")


@dataclass(frozen=True)
class STATCOMConfig:
    bus: int
    q_injection_kvar: tuple[float, ...]

    def __post_init__(self) -> None:
        _validate_bus(self.bus)
        _validate_profile(self.q_injection_kvar, "STATCOM q_injection_kvar")


@dataclass(frozen=True)
class IEEE33Config:
    """Power-flow settings and profiles; line identifiers are 1-based."""

    min_voltage_pu: float = 0.95
    max_voltage_pu: float = 1.05
    max_line_loading_pct: float = 100.0
    line_ratings_ka: tuple[tuple[int, float], ...] = ()
    load_scale: tuple[float, ...] = (1.0,)
    pv: tuple[PVConfig, ...] = ()
    wind: tuple[WindConfig, ...] = ()
    batteries: tuple[BatteryConfig, ...] = ()
    statcoms: tuple[STATCOMConfig, ...] = ()
    timestep_hours: float = 1.0
    algorithm: str = "nr"
    max_iterations: int = 20
    tolerance_mva: float = 1e-8

    def __post_init__(self) -> None:
        if not 0 < self.min_voltage_pu < self.max_voltage_pu:
            raise ValueError("voltage limits must satisfy 0 < min < max")
        if not isfinite(self.max_line_loading_pct) or self.max_line_loading_pct <= 0:
            raise ValueError("max_line_loading_pct must be finite and positive")
        rating_lines = [line for line, _ in self.line_ratings_ka]
        if len(rating_lines) != len(set(rating_lines)):
            raise ValueError("line rating overrides must use unique line indices")
        if any(
            isinstance(line, bool) or not isinstance(line, int) or not 1 <= line <= 37
            for line in rating_lines
        ):
            raise ValueError("line rating identifiers must be between 1 and 37")
        if any(not isfinite(rating) or rating <= 0 for _, rating in self.line_ratings_ka):
            raise ValueError("line ratings must be finite and positive kA")
        _validate_profile(self.load_scale, "load_scale", nonnegative=True)
        if not isfinite(self.timestep_hours) or self.timestep_hours <= 0:
            raise ValueError("timestep_hours must be finite and positive")
        if self.max_iterations <= 0 or not isfinite(self.tolerance_mva) or self.tolerance_mva <= 0:
            raise ValueError("solver iteration and tolerance settings must be positive")
        profiles = (self.load_scale,) + tuple(
            profile
            for asset in self.pv + self.wind
            for profile in (asset.generation_kw,)
        ) + tuple(asset.injection_kw for asset in self.batteries) + tuple(
            asset.q_injection_kvar for asset in self.statcoms
        )
        _validate_profile_lengths(profiles)

    @property
    def time_steps(self) -> int:
        return max(
            len(profile)
            for profile in (
                self.load_scale,
                *(asset.generation_kw for asset in self.pv),
                *(asset.generation_kw for asset in self.wind),
                *(asset.injection_kw for asset in self.batteries),
                *(asset.q_injection_kvar for asset in self.statcoms),
            )
        )


@dataclass(frozen=True)
class NetworkInput:
    """Optional constant additions to benchmark loads and active DER injections."""

    bus_load_kw: tuple[tuple[int, float], ...] = ()
    der_generation_kw: tuple[tuple[int, float], ...] = ()

    def __post_init__(self) -> None:
        for entries, label in ((self.bus_load_kw, "load"), (self.der_generation_kw, "DER")):
            buses = [bus for bus, _ in entries]
            if len(buses) != len(set(buses)):
                raise ValueError(f"{label} bus entries must be unique; aggregate same-bus devices")
            for bus in buses:
                _validate_bus(bus)
            if any(power_kw < 0 or not isfinite(power_kw) for _, power_kw in entries):
                raise ValueError(f"{label} powers must be finite and nonnegative kW")


@dataclass(frozen=True)
class BusResult:
    bus: int
    voltage_pu: float
    voltage_angle_degree: float


@dataclass(frozen=True)
class LineResult:
    line: int
    from_bus: int
    to_bus: int
    in_service: bool
    active_loss_kw: float
    reactive_loss_kvar: float
    loading_percent: float | None


@dataclass(frozen=True)
class ConstraintViolation:
    kind: str
    element: int
    measured: float
    limit: float
    excess: float


@dataclass(frozen=True)
class PowerFlowSnapshot:
    step: int
    buses: tuple[BusResult, ...]
    lines: tuple[LineResult, ...]
    total_active_losses_kw: float
    total_reactive_losses_kvar: float
    constraint_violations: tuple[ConstraintViolation, ...]

    @property
    def feasible(self) -> bool:
        return not self.constraint_violations


@dataclass(frozen=True)
class NetworkResult:
    """Time-series results; legacy summary fields describe the final snapshot."""

    bus_voltage_pu: tuple[float, ...]
    total_losses_kw: float
    constraint_violations: tuple[float, ...]
    snapshots: tuple[PowerFlowSnapshot, ...] = field(default_factory=tuple)
    converged: bool = True

    @property
    def feasible(self) -> bool:
        return self.converged and all(snapshot.feasible for snapshot in self.snapshots)


class PowerFlowConvergenceError(RuntimeError):
    """Raised with the failing profile step when an AC power flow does not converge."""

    def __init__(self, step: int, message: str) -> None:
        self.step = step
        super().__init__(f"AC power flow did not converge at step {step}: {message}")


def load_ieee33_config(path: str | Path) -> IEEE33Config:
    """Load a network configuration from an external YAML mapping."""

    with Path(path).open("r", encoding="utf-8") as stream:
        payload = yaml.safe_load(stream)
    if not isinstance(payload, dict):
        raise ValueError("IEEE-33 configuration root must be a YAML mapping")
    values = dict(payload)
    values["load_scale"] = tuple(values.get("load_scale", (1.0,)))
    values["line_ratings_ka"] = tuple(
        (line, rating) for line, rating in values.get("line_ratings_ka", ())
    )
    for key, record_type, profile_key in (
        ("pv", PVConfig, "generation_kw"),
        ("wind", WindConfig, "generation_kw"),
        ("batteries", BatteryConfig, "injection_kw"),
        ("statcoms", STATCOMConfig, "q_injection_kvar"),
    ):
        records = []
        for record in values.get(key, ()):
            item = dict(record)
            item[profile_key] = tuple(item[profile_key])
            records.append(record_type(**item))
        values[key] = tuple(records)
    return IEEE33Config(**values)


class DistributionNetworkSimulator(Protocol):
    def simulate(self, inputs: NetworkInput, config: IEEE33Config) -> NetworkResult:
        """Run the configured steady-state AC power-flow snapshots."""


class PandapowerIEEE33Simulator:
    """Run AC power flow against fresh copies of pandapower's standard case33bw."""

    def simulate(self, inputs: NetworkInput, config: IEEE33Config) -> NetworkResult:
        import pandapower as pp
        import pandapower.networks as pn
        from pandapower.powerflow import LoadflowNotConverged

        network = pn.case33bw()
        for line, rating_ka in config.line_ratings_ka:
            network.line.at[line - 1, "max_i_ka"] = rating_ka
        original_load_p_mw = network.load.p_mw.copy()
        original_load_q_mvar = network.load.q_mvar.copy()
        input_loads = []
        for bus, load_kw in inputs.bus_load_kw:
            input_loads.append(
                pp.create_load(network, bus=bus - 1, p_mw=load_kw / 1000, q_mvar=0.0)
            )
        for bus, power_kw in inputs.der_generation_kw:
            pp.create_sgen(network, bus=bus - 1, p_mw=power_kw / 1000, q_mvar=0.0)
        pv_generators = [
            pp.create_sgen(network, bus=asset.bus - 1, p_mw=0.0, q_mvar=0.0)
            for asset in config.pv
        ]
        wind_generators = [
            pp.create_sgen(network, bus=asset.bus - 1, p_mw=0.0, q_mvar=0.0)
            for asset in config.wind
        ]
        batteries = [
            pp.create_storage(
                network,
                bus=asset.bus - 1,
                p_mw=0.0,
                max_e_mwh=asset.capacity_kwh / 1000,
                soc_percent=asset.initial_soc * 100,
            )
            for asset in config.batteries
        ]
        statcoms = [
            pp.create_sgen(network, bus=asset.bus - 1, p_mw=0.0, q_mvar=0.0)
            for asset in config.statcoms
        ]

        snapshots = []
        for step in range(config.time_steps):
            scale = _profile_value(config.load_scale, step)
            network.load.loc[original_load_p_mw.index, "p_mw"] = original_load_p_mw * scale
            network.load.loc[original_load_q_mvar.index, "q_mvar"] = original_load_q_mvar * scale
            for index, (_, load_kw) in zip(input_loads, inputs.bus_load_kw):
                network.load.at[index, "p_mw"] = load_kw / 1000 * scale
            for index, asset in zip(pv_generators, config.pv):
                network.sgen.at[index, "p_mw"] = _profile_value(asset.generation_kw, step) / 1000
            for index, asset in zip(wind_generators, config.wind):
                network.sgen.at[index, "p_mw"] = _profile_value(asset.generation_kw, step) / 1000
            for index, asset in zip(batteries, config.batteries):
                network.storage.at[index, "p_mw"] = -_profile_value(asset.injection_kw, step) / 1000
            for index, asset in zip(statcoms, config.statcoms):
                network.sgen.at[index, "q_mvar"] = _profile_value(asset.q_injection_kvar, step) / 1000

            try:
                pp.runpp(
                    network,
                    algorithm=config.algorithm,
                    max_iteration=config.max_iterations,
                    tolerance_mva=config.tolerance_mva,
                    calculate_voltage_angles=True,
                    init="flat",
                )
            except LoadflowNotConverged as error:
                raise PowerFlowConvergenceError(step, str(error)) from error

            buses = tuple(
                BusResult(
                    bus=int(index) + 1,
                    voltage_pu=float(row.vm_pu),
                    voltage_angle_degree=float(row.va_degree),
                )
                for index, row in network.res_bus.iterrows()
            )
            lines = tuple(
                LineResult(
                    line=int(index) + 1,
                    from_bus=int(network.line.at[index, "from_bus"]) + 1,
                    to_bus=int(network.line.at[index, "to_bus"]) + 1,
                    in_service=bool(network.line.at[index, "in_service"]),
                    active_loss_kw=float(row.pl_mw) * 1000,
                    reactive_loss_kvar=float(row.ql_mvar) * 1000,
                    loading_percent=(
                        float(row.loading_percent) if isfinite(float(row.loading_percent)) else None
                    ),
                )
                for index, row in network.res_line.iterrows()
            )
            violations = []
            for bus in buses:
                if bus.voltage_pu < config.min_voltage_pu:
                    violations.append(
                        ConstraintViolation(
                            "undervoltage", bus.bus, bus.voltage_pu,
                            config.min_voltage_pu, config.min_voltage_pu - bus.voltage_pu,
                        )
                    )
                elif bus.voltage_pu > config.max_voltage_pu:
                    violations.append(
                        ConstraintViolation(
                            "overvoltage", bus.bus, bus.voltage_pu,
                            config.max_voltage_pu, bus.voltage_pu - config.max_voltage_pu,
                        )
                    )
            for line in lines:
                if line.loading_percent is not None and line.loading_percent > config.max_line_loading_pct:
                    violations.append(
                        ConstraintViolation(
                            "thermal_overload", line.line, line.loading_percent,
                            config.max_line_loading_pct,
                            line.loading_percent - config.max_line_loading_pct,
                        )
                    )
            snapshots.append(
                PowerFlowSnapshot(
                    step=step,
                    buses=buses,
                    lines=lines,
                    total_active_losses_kw=sum(line.active_loss_kw for line in lines),
                    total_reactive_losses_kvar=sum(line.reactive_loss_kvar for line in lines),
                    constraint_violations=tuple(violations),
                )
            )

        final = snapshots[-1]
        return NetworkResult(
            bus_voltage_pu=tuple(bus.voltage_pu for bus in final.buses),
            total_losses_kw=final.total_active_losses_kw,
            constraint_violations=tuple(item.excess for item in final.constraint_violations),
            snapshots=tuple(snapshots),
        )
