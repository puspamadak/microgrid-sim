"""Reduced-order frequency dynamics, separate from quasi-static AC simulation.

Frequency is represented as deviation ``df_hz`` from nominal frequency. The
aggregate swing convention is

    M * d(df_hz)/dt = imbalance_kw + control_kw - D * df_hz

where ``M`` is in kW*s/Hz, ``D`` in kW/Hz, and power is in kW. Synchronous
inertia is supplied only by explicitly configured synchronous machines. An
inverter contributes inertia only through an explicit virtual-inertia setting.
This model is a reduced-order frequency-response study, not an EMT, protection,
or validated transient-stability model.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Literal, Protocol

DynamicResourceKind = Literal[
    "synchronous_generator", "grid_forming_inverter", "grid_following_inverter", "battery"
]
DynamicEventKind = Literal[
    "load_increase", "load_decrease", "renewable_drop", "generator_outage",
    "grid_disconnection", "grid_reconnection",
]


class DynamicSimulationError(RuntimeError):
    """Dynamic execution could not continue under the configured physical model."""

    def __init__(self, time_seconds: float, reason: str) -> None:
        self.time_seconds = time_seconds
        self.reason = reason
        super().__init__(f"dynamic simulation failed at t={time_seconds:g}s: {reason}")


@dataclass(frozen=True)
class DynamicResource:
    """Aggregate controllable resource; powers are changes from its initial output.

    ``droop_kw_per_hz`` multiplies frequency deviation in Hz. Response is a
    first-order lag with ``time_constant_s``, delayed by ``delay_s`` and clipped
    by response, ramp, and active-power limits. The synchronous inertia field is
    valid only for a synchronous generator; virtual inertia is explicit for a
    grid-forming inverter or grid-forming battery.
    """

    resource_id: str
    kind: DynamicResourceKind
    initial_output_kw: float = 0.0
    droop_kw_per_hz: float = 0.0
    max_up_response_kw: float = 0.0
    max_down_response_kw: float = 0.0
    ramp_rate_kw_per_s: float = 1e9
    time_constant_s: float = 0.1
    delay_s: float = 0.0
    synchronous_inertia_kw_s_per_hz: float = 0.0
    virtual_inertia_kw_s_per_hz: float = 0.0
    grid_forming: bool = False

    def __post_init__(self) -> None:
        if not self.resource_id:
            raise ValueError("resource_id must not be empty")
        if self.kind not in (
            "synchronous_generator", "grid_forming_inverter", "grid_following_inverter", "battery"
        ):
            raise ValueError(f"unsupported dynamic resource kind: {self.kind}")
        if self.kind == "grid_forming_inverter" and not self.grid_forming:
            raise ValueError("grid_forming_inverter resource must declare grid_forming=True")
        if self.kind == "grid_following_inverter" and self.grid_forming:
            raise ValueError("grid_following_inverter cannot be grid-forming")
        for name in (
            "initial_output_kw", "droop_kw_per_hz", "max_up_response_kw",
            "max_down_response_kw", "ramp_rate_kw_per_s", "time_constant_s",
            "delay_s", "synchronous_inertia_kw_s_per_hz", "virtual_inertia_kw_s_per_hz",
        ):
            value = getattr(self, name)
            if not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.ramp_rate_kw_per_s <= 0 or self.time_constant_s <= 0:
            raise ValueError("ramp_rate_kw_per_s and time_constant_s must be positive")
        if self.kind != "synchronous_generator" and self.synchronous_inertia_kw_s_per_hz:
            raise ValueError("synchronous inertia may only be assigned to synchronous generators")
        if self.virtual_inertia_kw_s_per_hz and not (
            self.kind == "grid_forming_inverter" or (self.kind == "battery" and self.grid_forming)
        ):
            raise ValueError(
                "virtual inertia requires an explicitly grid-forming inverter or battery"
            )

    @property
    def inertia_kw_s_per_hz(self) -> float:
        return self.synchronous_inertia_kw_s_per_hz + self.virtual_inertia_kw_s_per_hz


@dataclass(frozen=True)
class DynamicEvent:
    """A disturbance at an aligned simulation time, with powers in kW."""

    time_seconds: float
    kind: DynamicEventKind
    target_id: str = ""
    delta_power_kw: float = 0.0

    def __post_init__(self) -> None:
        if self.kind not in (
            "load_increase", "load_decrease", "renewable_drop", "generator_outage",
            "grid_disconnection", "grid_reconnection",
        ):
            raise ValueError(f"unsupported dynamic event kind: {self.kind}")
        if not isfinite(self.time_seconds) or self.time_seconds < 0:
            raise ValueError("event time_seconds must be finite and nonnegative")
        if not isfinite(self.delta_power_kw) or self.delta_power_kw < 0:
            raise ValueError("delta_power_kw must be finite and nonnegative")
        if self.kind in ("renewable_drop", "generator_outage") and not self.target_id:
            raise ValueError(f"{self.kind} requires target_id")
        if self.kind in ("load_increase", "load_decrease") and self.delta_power_kw <= 0:
            raise ValueError("load events require positive delta_power_kw")


@dataclass(frozen=True)
class FrequencyLoadSheddingStage:
    """One-shot under-frequency load-shedding threshold and amount."""

    trigger_frequency_hz: float
    shed_power_kw: float

    def __post_init__(self) -> None:
        if not isfinite(self.trigger_frequency_hz) or self.trigger_frequency_hz <= 0:
            raise ValueError("trigger_frequency_hz must be finite and positive")
        if not isfinite(self.shed_power_kw) or self.shed_power_kw <= 0:
            raise ValueError("shed_power_kw must be finite and positive")


@dataclass(frozen=True)
class DynamicSimulationInput:
    """Validated input for an independent dynamic frequency simulation.

    Initial load and generation define the pre-event operating point. A mismatch
    (including missing initial grid import while connected) intentionally starts
    a frequency transient at time zero.
    """

    duration_seconds: float
    timestep_seconds: float
    nominal_frequency_hz: float
    initial_load_kw: float
    initial_generation_kw: float
    resources: tuple[DynamicResource, ...]
    events: tuple[DynamicEvent, ...] = ()
    initial_grid_connected: bool = False
    initial_grid_import_kw: float = 0.0
    damping_kw_per_hz: float = 0.0
    frequency_sensitive_load_kw_per_hz: float = 0.0
    grid_strength_kw_per_hz: float = 0.0
    grid_response_time_constant_s: float = 0.05
    secondary_gain_kw_per_hz_s: float = 0.0
    secondary_limit_kw: float = 0.0
    secondary_ramp_kw_per_s: float = 1e9
    secondary_delay_s: float = 1.0
    frequency_min_hz: float = 49.0
    frequency_max_hz: float = 51.0
    settling_band_hz: float = 0.02
    reconnection_max_frequency_difference_hz: float = 0.1
    load_shedding_stages: tuple[FrequencyLoadSheddingStage, ...] = ()
    random_seed: int = 0
    integration_substeps: int = 1

    def __post_init__(self) -> None:
        for name in (
            "duration_seconds", "timestep_seconds", "nominal_frequency_hz",
            "initial_load_kw", "initial_generation_kw", "initial_grid_import_kw",
            "damping_kw_per_hz", "frequency_sensitive_load_kw_per_hz",
            "grid_strength_kw_per_hz", "grid_response_time_constant_s",
            "secondary_gain_kw_per_hz_s", "secondary_limit_kw", "secondary_ramp_kw_per_s",
            "secondary_delay_s",
            "frequency_min_hz", "frequency_max_hz", "settling_band_hz",
            "reconnection_max_frequency_difference_hz",
        ):
            value = getattr(self, name)
            if not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if (
            self.duration_seconds <= 0
            or self.timestep_seconds <= 0
            or self.nominal_frequency_hz <= 0
        ):
            raise ValueError("duration, timestep and nominal frequency must be positive")
        intervals = self.duration_seconds / self.timestep_seconds
        if abs(intervals - round(intervals)) > 1e-9:
            raise ValueError("duration_seconds must be an integer number of timesteps")
        if self.grid_response_time_constant_s <= 0 or self.secondary_ramp_kw_per_s <= 0:
            raise ValueError("grid response time constant and secondary ramp must be positive")
        if self.frequency_min_hz >= self.frequency_max_hz:
            raise ValueError("frequency limits must be ordered")
        if not self.resources:
            raise ValueError("at least one resource with explicitly modeled inertia is required")
        if len({item.resource_id for item in self.resources}) != len(self.resources):
            raise ValueError("dynamic resource ids must be unique")
        if sum(item.inertia_kw_s_per_hz for item in self.resources) <= 0:
            raise ValueError(
                "dynamic simulation requires synchronous inertia or explicit "
                "grid-forming virtual inertia"
            )
        if not self.initial_grid_connected and not any(
            item.grid_forming or item.kind == "synchronous_generator" for item in self.resources
        ):
            raise ValueError(
                "initial islanded mode requires a synchronous or explicitly grid-forming source"
            )
        if self.initial_grid_import_kw > 0 and not self.initial_grid_connected:
            raise ValueError("initial_grid_import_kw requires initial_grid_connected=True")
        if any(event.time_seconds > self.duration_seconds for event in self.events):
            raise ValueError("dynamic events must fall within the simulation duration")
        for event in self.events:
            interval = event.time_seconds / self.timestep_seconds
            if abs(interval - round(interval)) > 1e-9:
                raise ValueError("dynamic event times must align with timestep_seconds")
            if event.kind in ("generator_outage", "renewable_drop") and event.target_id not in {
                resource.resource_id for resource in self.resources
            }:
                raise ValueError(f"unknown dynamic resource id: {event.target_id}")
            if event.kind == "generator_outage" and next(
                item for item in self.resources if item.resource_id == event.target_id
            ).kind != "synchronous_generator":
                raise ValueError("generator_outage target must be a synchronous_generator")
            if event.kind == "renewable_drop" and next(
                item for item in self.resources if item.resource_id == event.target_id
            ).kind != "grid_following_inverter":
                raise ValueError("renewable_drop target must be a grid_following_inverter")
        ordered = tuple(sorted(self.events, key=lambda event: event.time_seconds))
        if ordered != self.events:
            raise ValueError("dynamic events must be ordered by time_seconds")
        if any(a.time_seconds == b.time_seconds for a, b in zip(ordered, ordered[1:])):
            raise ValueError("only one dynamic event is supported per time step")
        if self.random_seed < 0:
            raise ValueError("random_seed must be nonnegative")
        if self.integration_substeps <= 0:
            raise ValueError("integration_substeps must be positive")


@dataclass(frozen=True)
class DynamicStepResult:
    time_seconds: float
    frequency_hz: float
    frequency_deviation_hz: float
    rocof_hz_per_s: float
    resource_response_kw: tuple[tuple[str, float], ...]
    grid_response_kw: float
    secondary_response_kw: float
    load_shed_kw: float
    grid_connected: bool
    online_inertia_kw_s_per_hz: float


@dataclass(frozen=True)
class DynamicSimulationResult:
    steps: tuple[DynamicStepResult, ...]
    maximum_frequency_deviation_hz: float
    minimum_frequency_hz: float
    maximum_frequency_hz: float
    maximum_absolute_rocof_hz_per_s: float
    frequency_nadir_hz: float
    nadir_time_seconds: float
    settling_time_seconds: float | None
    time_outside_frequency_limits_seconds: float
    load_shed_energy_kwh: float
    events: tuple[tuple[float, str, str], ...]
    reconnection_rejections: tuple[tuple[float, float], ...]
    inertia_kw_s_per_hz: float
    random_seed: int


class DynamicSimulator(Protocol):
    """Solver-neutral interface for differential-equation simulation."""

    def simulate(self, inputs: DynamicSimulationInput) -> DynamicSimulationResult:
        """Integrate dynamic state and return sampled frequency metrics."""


class ReducedOrderFrequencySimulator:
    """RK4 solver for aggregated swing dynamics and first-order resource controls.

    Modeled: aggregate frequency inertia/damping, droop response, response lag,
    delay/ramp/saturation, grid frequency stiffness, a bounded secondary
    integrator, outages, reconnection frequency checks, and staged shedding.
    Omitted: voltage/angle dynamics, network electromechanical modes, governor
    valve/turbine stages, converter inner loops, current limits, relays and
    electromagnetic transients. Grid frequency stiffness is a reduced-order
    coupling, not an infinite slack source or synchronizer.
    """

    def simulate(self, inputs: DynamicSimulationInput) -> DynamicSimulationResult:
        count = round(inputs.duration_seconds / inputs.timestep_seconds)
        resources = inputs.resources
        inertia = sum(item.inertia_kw_s_per_hz for item in resources)
        damping = inputs.damping_kw_per_hz + inputs.frequency_sensitive_load_kw_per_hz
        event_by_step = {
            round(event.time_seconds / inputs.timestep_seconds): event for event in inputs.events
        }
        # State is [frequency deviation, each resource response, grid response, secondary response].
        state = [0.0, *([0.0] * len(resources)), 0.0, 0.0]
        active = [True] * len(resources)
        base_output = [item.initial_output_kw for item in resources]
        disturbance = inputs.initial_generation_kw - inputs.initial_load_kw
        if inputs.initial_grid_connected:
            disturbance += inputs.initial_grid_import_kw
        grid_connected = inputs.initial_grid_connected
        response_since = [float("inf")] * len(resources)
        secondary_since = (
            inputs.secondary_delay_s if abs(disturbance) > 1e-12 else float("inf")
        )
        load_shed_kw = 0.0
        shed_stages = sorted(
            inputs.load_shedding_stages,
            key=lambda item: item.trigger_frequency_hz,
            reverse=True,
        )
        shed_done: set[int] = set()
        applied_events: list[tuple[float, str, str]] = []
        reconnect_rejections: list[tuple[float, float]] = []
        step_results: list[DynamicStepResult] = []
        last_disturbance_time = 0.0 if abs(disturbance) > 1e-12 else float("inf")
        if last_disturbance_time == 0.0:
            response_since = [0.0] * len(resources)

        def derivative(time_s: float, x: list[float]) -> list[float]:
            frequency = x[0]
            resource_power = x[1:1 + len(resources)]
            grid_power = x[-2]
            secondary_power = x[-1]
            derivatives: list[float] = [0.0] * len(x)
            net = (
                disturbance + load_shed_kw + sum(resource_power) + grid_power
                + secondary_power - damping * frequency
            )
            active_inertia = sum(
                resource.inertia_kw_s_per_hz
                for index, resource in enumerate(resources)
                if active[index]
            )
            if active_inertia <= 0:
                raise DynamicSimulationError(time_s, "no synchronous or virtual inertia remains online")
            derivatives[0] = net / active_inertia
            for index, resource in enumerate(resources):
                target = 0.0
                # Strict comparison avoids assigning a finite RK4 endpoint
                # weight to a response that begins exactly at the interval end.
                if active[index] and time_s > response_since[index] + resource.delay_s + 1e-12:
                    target = min(
                        resource.max_up_response_kw,
                        max(-resource.max_down_response_kw, -resource.droop_kw_per_hz * frequency),
                    )
                raw = (target - resource_power[index]) / resource.time_constant_s
                derivatives[index + 1] = min(
                    resource.ramp_rate_kw_per_s,
                    max(-resource.ramp_rate_kw_per_s, raw),
                )
            if grid_connected:
                grid_target = -inputs.grid_strength_kw_per_hz * frequency
                derivatives[-2] = (grid_target - grid_power) / inputs.grid_response_time_constant_s
            else:
                derivatives[-2] = 0.0
            secondary_active = time_s > secondary_since + 1e-12
            secondary_rate = (
                -inputs.secondary_gain_kw_per_hz_s * frequency if secondary_active else 0.0
            )
            secondary_rate = min(
                inputs.secondary_ramp_kw_per_s,
                max(-inputs.secondary_ramp_kw_per_s, secondary_rate),
            )
            if (secondary_power >= inputs.secondary_limit_kw and secondary_rate > 0) or (
                secondary_power <= -inputs.secondary_limit_kw and secondary_rate < 0
            ):
                secondary_rate = 0.0
            derivatives[-1] = secondary_rate
            return derivatives

        def rk4(time_s: float, x: list[float], dt: float) -> list[float]:
            k1 = derivative(time_s, x)
            x2 = [v + 0.5 * dt * k for v, k in zip(x, k1)]
            k2 = derivative(time_s + 0.5 * dt, x2)
            x3 = [v + 0.5 * dt * k for v, k in zip(x, k2)]
            k3 = derivative(time_s + 0.5 * dt, x3)
            x4 = [v + dt * k for v, k in zip(x, k3)]
            k4 = derivative(time_s + dt, x4)
            return [
                v + dt * (a + 2 * b + 2 * c + d) / 6
                for v, a, b, c, d in zip(x, k1, k2, k3, k4)
            ]

        for step in range(count + 1):
            time_s = step * inputs.timestep_seconds
            event = event_by_step.get(step)
            if event is not None:
                applied_events.append((time_s, event.kind, event.target_id))
                last_disturbance_time = time_s
                response_since = [min(old, time_s) for old in response_since]
                secondary_since = min(secondary_since, time_s + inputs.secondary_delay_s)
                if event.kind == "load_increase":
                    disturbance -= event.delta_power_kw
                elif event.kind == "load_decrease":
                    disturbance += event.delta_power_kw
                elif event.kind == "renewable_drop":
                    index = next(
                        i for i, resource in enumerate(resources)
                        if resource.resource_id == event.target_id
                    )
                    drop = min(event.delta_power_kw or base_output[index], base_output[index])
                    disturbance -= drop
                    base_output[index] -= drop
                elif event.kind == "generator_outage":
                    index = next(
                        i for i, resource in enumerate(resources)
                        if resource.resource_id == event.target_id
                    )
                    disturbance -= base_output[index] + state[index + 1]
                    base_output[index] = 0.0
                    state[index + 1] = 0.0
                    active[index] = False
                elif event.kind == "grid_disconnection":
                    if grid_connected:
                        if not any(
                            active[index]
                            and (resource.grid_forming or resource.kind == "synchronous_generator")
                            for index, resource in enumerate(resources)
                        ):
                            raise DynamicSimulationError(
                                time_s, "grid disconnection has no available grid-forming source"
                            )
                        disturbance -= inputs.initial_grid_import_kw + state[-2]
                    grid_connected = False
                    state[-2] = 0.0
                elif event.kind == "grid_reconnection":
                    frequency_difference = abs(state[0])
                    if frequency_difference <= inputs.reconnection_max_frequency_difference_hz:
                        grid_connected = True
                    else:
                        reconnect_rejections.append((time_s, frequency_difference))

            frequency = inputs.nominal_frequency_hz + state[0]
            for index, stage in enumerate(shed_stages):
                if index not in shed_done and frequency <= stage.trigger_frequency_hz:
                    shed_amount = min(
                        stage.shed_power_kw,
                        max(0.0, inputs.initial_load_kw - load_shed_kw),
                    )
                    load_shed_kw += shed_amount
                    shed_done.add(index)
            slope = derivative(time_s, state)[0]
            step_results.append(DynamicStepResult(
                time_seconds=time_s,
                frequency_hz=frequency,
                frequency_deviation_hz=state[0],
                rocof_hz_per_s=slope,
                resource_response_kw=tuple(
                    (item.resource_id, state[i + 1])
                    for i, item in enumerate(resources)
                ),
                grid_response_kw=state[-2],
                secondary_response_kw=state[-1],
                load_shed_kw=load_shed_kw,
                grid_connected=grid_connected,
                online_inertia_kw_s_per_hz=sum(
                    resource.inertia_kw_s_per_hz
                    for index, resource in enumerate(resources) if active[index]
                ),
            ))
            if step < count:
                internal_dt = inputs.timestep_seconds / inputs.integration_substeps
                for substep in range(inputs.integration_substeps):
                    state = rk4(time_s + substep * internal_dt, state, internal_dt)
                    for index, resource in enumerate(resources):
                        state[index + 1] = min(
                            resource.max_up_response_kw,
                            max(-resource.max_down_response_kw, state[index + 1]),
                        )
                    state[-1] = min(
                        inputs.secondary_limit_kw,
                        max(-inputs.secondary_limit_kw, state[-1]),
                    )

        frequencies = [item.frequency_hz for item in step_results]
        deviations = [abs(item.frequency_deviation_hz) for item in step_results]
        rocofs = [abs(item.rocof_hz_per_s) for item in step_results]
        nadir_index = min(range(len(frequencies)), key=frequencies.__getitem__)
        outside_time = 0.0
        for left, right in zip(frequencies, frequencies[1:]):
            delta = right - left
            crossings = [0.0, 1.0]
            if abs(delta) > 1e-15:
                for boundary in (inputs.frequency_min_hz, inputs.frequency_max_hz):
                    fraction = (boundary - left) / delta
                    if 0.0 < fraction < 1.0:
                        crossings.append(fraction)
            crossings.sort()
            for start, end in zip(crossings, crossings[1:]):
                midpoint_frequency = left + 0.5 * (start + end) * delta
                if (
                    midpoint_frequency < inputs.frequency_min_hz
                    or midpoint_frequency > inputs.frequency_max_hz
                ):
                    outside_time += (end - start) * inputs.timestep_seconds

        settle_time: float | None = None
        for index, item in enumerate(step_results):
            if (
                item.time_seconds < last_disturbance_time
                or abs(item.frequency_deviation_hz) > inputs.settling_band_hz
            ):
                continue
            if all(
                abs(next_item.frequency_deviation_hz) <= inputs.settling_band_hz
                for next_item in step_results[index:]
            ):
                settle_time = item.time_seconds - last_disturbance_time
                break
        # Shedding is a discrete setpoint held over the interval following
        # each sample, so use left-endpoint (zero-order-hold) integration.
        shed_energy = sum(
            left.load_shed_kw * inputs.timestep_seconds / 3600
            for left in step_results[:-1]
        )
        return DynamicSimulationResult(
            steps=tuple(step_results),
            maximum_frequency_deviation_hz=max(deviations),
            minimum_frequency_hz=min(frequencies),
            maximum_frequency_hz=max(frequencies),
            maximum_absolute_rocof_hz_per_s=max(rocofs),
            frequency_nadir_hz=frequencies[nadir_index],
            nadir_time_seconds=step_results[nadir_index].time_seconds,
            settling_time_seconds=settle_time,
            time_outside_frequency_limits_seconds=outside_time,
            load_shed_energy_kwh=shed_energy,
            events=tuple(applied_events),
            reconnection_rejections=tuple(reconnect_rejections),
            inertia_kw_s_per_hz=inertia,
            random_seed=inputs.random_seed,
        )
