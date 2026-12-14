"""Standalone microgrid simulator contract."""

from typing import Protocol

from gridtwin.simulation.types import MicrogridInput, SimulationResult


class MicrogridSimulator(Protocol):
    """Simulate a profile without exposing mutable implementation state."""

    def simulate(self, inputs: MicrogridInput) -> SimulationResult:
        """Return per-step power flows for the supplied profile."""
