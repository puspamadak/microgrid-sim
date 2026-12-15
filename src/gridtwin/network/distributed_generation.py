"""Distributed renewable generation and reactive support inputs."""

from dataclasses import dataclass

from gridtwin.network.validation import _validate_bus, _validate_profile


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
class STATCOMConfig:
    bus: int
    q_injection_kvar: tuple[float, ...]

    def __post_init__(self) -> None:
        _validate_bus(self.bus)
        _validate_profile(self.q_injection_kvar, "STATCOM q_injection_kvar")
