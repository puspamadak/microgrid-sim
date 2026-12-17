"""Solver-independent distribution branch topology and switching controls.

All electrical quantities are in ohms and kA. Bus identifiers are 1-based.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite
from typing import Literal


@dataclass(frozen=True)
class Branch:
    branch_id: str
    from_bus_id: int
    to_bus_id: int
    resistance_ohm: float
    reactance_ohm: float
    thermal_rating_ka: float | None
    branch_type: str = "line"
    switch_id: str | None = None
    switchable: bool = False
    normally_closed: bool = True
    switch_closed: bool = True
    physical_exists: bool = True
    electrically_connected: bool = True

    def __post_init__(self) -> None:
        if not self.branch_id or self.from_bus_id < 1 or self.to_bus_id < 1:
            raise ValueError("branch ID and positive bus IDs are required")
        if self.from_bus_id == self.to_bus_id:
            raise ValueError("a branch cannot connect a bus to itself")
        if any(not isfinite(value) or value < 0 for value in (self.resistance_ohm, self.reactance_ohm)):
            raise ValueError("branch resistance and reactance must be finite and nonnegative")
        if self.thermal_rating_ka is not None and (
            not isfinite(self.thermal_rating_ka) or self.thermal_rating_ka <= 0
        ):
            raise ValueError("branch thermal rating must be finite and positive kA")
        if self.switchable != (self.switch_id is not None):
            raise ValueError("switchable branches must have exactly one switch_id")

    @property
    def operational(self) -> bool:
        return self.physical_exists and self.electrically_connected and (
            not self.switchable or self.switch_closed
        )


@dataclass(frozen=True)
class TopologyValidation:
    valid: bool
    errors: tuple[str, ...] = ()
    connected_buses: tuple[int, ...] = ()
    isolated_buses: tuple[int, ...] = ()
    island_count: int = 0
    radial: bool = False


@dataclass(frozen=True)
class SwitchAction:
    switch_id: str
    action: Literal["open", "close"]


@dataclass(frozen=True)
class SwitchRequestResult:
    accepted: bool
    validation: TopologyValidation
    action: SwitchAction
    operation_cost: float = 0.0


class SwitchingOperationError(RuntimeError):
    def __init__(self, step: int, action: SwitchAction, errors: tuple[str, ...], snapshots: tuple = ()) -> None:
        self.step = step
        self.action = action
        self.errors = errors
        self.snapshots = snapshots
        super().__init__(
            f"switching operation rejected at step {step} ({action.switch_id} {action.action}): "
            + "; ".join(errors)
        )


class SwitchingController:
    """Validates candidate operations before committing switch state changes."""

    def __init__(
        self,
        branches: tuple[Branch, ...],
        *,
        permitted_topology: Literal["radial", "meshed", "any"] = "radial",
        require_connected: bool = True,
        switching_policy: Literal["reject_invalid", "allow_invalid"] = "reject_invalid",
        operation_cost: float = 0.0,
    ) -> None:
        if len({item.branch_id for item in branches}) != len(branches):
            raise ValueError("branch IDs must be unique")
        switch_ids = [item.switch_id for item in branches if item.switchable]
        if len(set(switch_ids)) != len(switch_ids):
            raise ValueError("switch IDs must be unique")
        if not isfinite(operation_cost) or operation_cost < 0:
            raise ValueError("switch operation cost must be finite and nonnegative")
        self._branches = branches
        self.permitted_topology = permitted_topology
        self.require_connected = require_connected
        self.switching_policy = switching_policy
        self.operation_cost = operation_cost

    @property
    def branches(self) -> tuple[Branch, ...]:
        return self._branches

    def validate(self) -> TopologyValidation:
        buses = {bus for branch in self._branches for bus in (branch.from_bus_id, branch.to_bus_id)}
        active = [branch for branch in self._branches if branch.operational]
        errors: list[str] = []
        edge_keys: set[tuple[int, int]] = set()
        for branch in active:
            key = tuple(sorted((branch.from_bus_id, branch.to_bus_id)))
            if key in edge_keys:
                errors.append(f"parallel operational branch between buses {key[0]} and {key[1]}")
            edge_keys.add(key)
        adjacency = {bus: set() for bus in buses}
        for branch in active:
            adjacency[branch.from_bus_id].add(branch.to_bus_id)
            adjacency[branch.to_bus_id].add(branch.from_bus_id)
        seen: set[int] = set()
        components = 0
        for bus in sorted(buses):
            if bus in seen:
                continue
            components += 1
            stack = [bus]
            seen.add(bus)
            while stack:
                current = stack.pop()
                for neighbor in adjacency[current] - seen:
                    seen.add(neighbor)
                    stack.append(neighbor)
        source_component: set[int] = set()
        if buses:
            source = min(buses)
            source_component.add(source)
            stack = [source]
            while stack:
                current = stack.pop()
                for neighbor in adjacency[current] - source_component:
                    source_component.add(neighbor)
                    stack.append(neighbor)
        isolated = tuple(sorted(bus for bus, neighbors in adjacency.items() if not neighbors))
        radial = len(active) == len(buses) - components
        if self.require_connected and components > 1:
            errors.append(f"network has {components} islands")
        if isolated:
            errors.append(f"isolated buses: {', '.join(map(str, isolated))}")
        if self.permitted_topology == "radial" and not radial:
            errors.append("network topology is meshed but radial topology is required")
        return TopologyValidation(
            not errors, tuple(errors), tuple(sorted(source_component)), isolated, components, radial
        )

    def request(self, action: SwitchAction) -> SwitchRequestResult:
        result, candidate = self.validate_candidate(action)
        if result.accepted:
            self._branches = candidate
        return result

    def set_branch_fault(self, branch_id: str, *, faulted: bool) -> None:
        """Apply or clear a physical branch outage without changing switch state."""

        matching = [branch for branch in self._branches if branch.branch_id == branch_id]
        if not matching:
            raise ValueError(f"unknown branch ID: {branch_id}")
        self._branches = tuple(
            replace(branch, electrically_connected=not faulted)
            if branch.branch_id == branch_id else branch
            for branch in self._branches
        )

    def set_bus_fault(self, bus_id: int, *, faulted: bool) -> None:
        """Disconnect all incident physical branches for a bus outage."""

        if bus_id not in {
            bus for branch in self._branches for bus in (branch.from_bus_id, branch.to_bus_id)
        }:
            raise ValueError(f"unknown bus ID: {bus_id}")
        self._branches = tuple(
            replace(branch, electrically_connected=not faulted)
            if bus_id in (branch.from_bus_id, branch.to_bus_id) else branch
            for branch in self._branches
        )

    def validate_candidate(
        self, action: SwitchAction
    ) -> tuple[SwitchRequestResult, tuple[Branch, ...]]:
        matching = [branch for branch in self._branches if branch.switch_id == action.switch_id]
        if not matching:
            raise ValueError(f"unknown switch ID: {action.switch_id}")
        branch = matching[0]
        target = action.action == "close"
        if branch.switch_closed == target:
            state = "closed" if target else "open"
            invalid = TopologyValidation(False, (f"switch {action.switch_id} is already {state}",))
            return SwitchRequestResult(False, invalid, action), self._branches
        candidate = tuple(
            replace(item, switch_closed=target) if item.switch_id == action.switch_id else item
            for item in self._branches
        )
        checker = SwitchingController(
            candidate, permitted_topology=self.permitted_topology,
            require_connected=self.require_connected, switching_policy=self.switching_policy,
            operation_cost=self.operation_cost,
        )
        validation = checker.validate()
        accepted = validation.valid or self.switching_policy == "allow_invalid"
        return (
            SwitchRequestResult(accepted, validation, action, self.operation_cost if accepted else 0.0),
            candidate,
        )


def ieee33_topology(
    line_records: tuple[tuple[int, int, float, float, float | None, bool], ...]
) -> tuple[Branch, ...]:
    """Build the independent IEEE-33 topology from (bus,bus,r,x,rating,closed) records."""

    switches = {"tie_33": 33, "tie_34": 34, "tie_35": 35, "tie_36": 36, "tie_37": 37,
                "sectionalizing_5_6": 5}
    return tuple(
        Branch(
            branch_id=f"line_{index:02d}", from_bus_id=from_bus, to_bus_id=to_bus,
            resistance_ohm=resistance, reactance_ohm=reactance, thermal_rating_ka=rating,
            branch_type="tie" if index >= 33 else "feeder", switch_id=next(
                (name for name, line in switches.items() if line == index), None
            ), switchable=index in switches.values(), normally_closed=closed, switch_closed=closed,
        )
        for index, (from_bus, to_bus, resistance, reactance, rating, closed)
        in enumerate(line_records, start=1)
    )
