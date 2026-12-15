"""Rule-based reactive power control across DER inverters and STATCOMs."""

from __future__ import annotations

from typing import Mapping, Sequence

from gridtwin.components.reactive import ReactiveDispatchResult, ReactivePowerDevice


class RuleBasedReactivePowerManager:
    """Coordinate reactive power dispatches across PV, wind, battery, and STATCOM devices.

    Reactive power is always bounded by each device's physical capability
    (apparent power limit, power factor limit, STATCOM rating, and ramp rate).
    """

    def dispatch(
        self,
        devices: Sequence[ReactivePowerDevice],
        *,
        active_power_kw_by_id: Mapping[str, float] | None = None,
        bus_voltages_pu: Mapping[int, float] | None = None,
        requested_q_kvar_by_id: Mapping[str, float] | None = None,
        previous_q_kvar_by_id: Mapping[str, float] | None = None,
        timestep_hours: float = 1.0,
    ) -> tuple[ReactiveDispatchResult, ...]:
        """Compute bounded reactive dispatches for all configured devices at one step."""

        active_map = active_power_kw_by_id or {}
        voltage_map = bus_voltages_pu or {}
        requested_map = requested_q_kvar_by_id or {}
        previous_map = previous_q_kvar_by_id or {}

        results: list[ReactiveDispatchResult] = []
        for device in devices:
            results.append(
                device.dispatch_reactive(
                    active_power_kw=active_map.get(device.device_id, 0.0),
                    requested_q_kvar=requested_map.get(device.device_id),
                    bus_voltage_pu=voltage_map.get(device.bus),
                    previous_q_kvar=previous_map.get(device.device_id),
                    timestep_hours=timestep_hours,
                )
            )
        return tuple(results)
