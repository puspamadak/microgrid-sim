# GridTwin

GridTwin is a Python research framework for renewable microgrid energy management and distributed-energy-resource studies on the IEEE 33-bus network. It includes a steady-state AC power-flow simulator backed by pandapower's standard `case33bw` network.

## Install

Requires Python 3.12 or newer.

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
source .venv/bin/activate
.venv/bin/gridtwin --help
.venv/bin/gridtwin validate-config examples/standalone.yaml
```

The installation declares NumPy, SciPy, Pandas, pandapower, Pyomo, HiGHS, pymoo, Matplotlib, Pydantic, PyYAML, and pytest (development extra). Solver/network backends are intentionally not imported by the interface or CLI path.

## Initial scope

The `src/gridtwin/` package separates shared contracts and records (`core/`), component data (`components/`), time-series energy-balance simulation (`simulation/`), IEEE 33-bus AC network models (`network/`), optimization problems and algorithms (`optimization/`), dispatch policies (`ems/`), experiment execution (`experiments/`), metrics and comparisons (`evaluation/`), and exports and plots (`reporting/`). The time-series simulator applies rule-based or optimizer-produced dispatch. The IEEE 33-bus module performs steady-state AC power flow independently at each requested interval.

## Capability coverage and current boundaries

| Capability | Current implementation | Boundary |
| --- | --- | --- |
| Solar, wind, conventional generator, battery and utility dispatch | Rule-based and optimization EMS paths | Conventional generation uses continuous dispatch with linear marginal cost. |
| Load shedding and prioritization | Weighted per-load shedding, partial service bounds, restoration and demand response | A saturated positive grid-import limit triggers the global all-load-shed policy; network relief is also checked through quasi-static AC snapshots and coordinated adjustments. |
| Power quality and power flow | AC bus voltage, angles, active/reactive balance, branch flow, losses and thermal/voltage checks | AC results are steady-state snapshots; they do not establish dynamic stability. |
| Battery operation | SOC, power/ramp limits, efficiency, self-discharge, throughput and linear degradation proxy | No electrochemical aging, temperature or lifetime model. |
| Voltage/reactive control | Bounded inverter dispatch, STATCOM control and AC validation | Control dynamics are outside quasi-static simulation. |
| Switching, faults and operating modes | Scheduled switching, AC-scored optimizer-driven reconfiguration, fault availability changes, isolation/restoration checks, grid islanding and reconnection events | No protection coordination or transient switching analysis. |
| Frequency response | Separate reduced-order dynamic frequency simulator with response limits and metrics | Aggregate model only; no network transient stability or electromagnetic transient analysis. |
| EMS comparison | Repeated matched-scenario runs, seeds, feasibility, runtime and network/energy metrics | Conclusions depend on selected scenarios and model assumptions. |
| Emissions and carbon cost | Configurable utility and conventional-generator emissions factors and carbon price, included in EMS costs and reports | Exports receive no inferred emissions credit. |

Emissions use configured average kg CO2e/kWh factors and
`grid.carbon_price_per_kg` (currency/kg CO2e). Neither value is inferred from
external data. Optimization dispatches configured PV, wind, conventional generation,
battery, utility exchange, load service and reactive devices, and can optionally
optimize network switching against AC feasibility.

An optional dispatchable conventional unit can be configured in standalone simulation
YAML:

```yaml
conventional_generator:
  id: backup-generator
  bus: 18
  capacity_kw: 250
  initial_power_kw: 0
  reactive_power_kvar: 0
  min_reactive_power_kvar: -100
  max_reactive_power_kvar: 100
  marginal_cost_per_kwh: 0.35
  emissions_kg_per_kwh: 0.7
  grid_forming: false
```

Its active output is continuous between zero and available capacity; cost and
emissions are linear in generated energy. Commitment/start-up costs, minimum
up/down times, fuel inventory, and transient ramp behavior are not modeled.

## Model conventions

Power and energy are represented in kW and kWh; reactive power is in kvar and apparent power in kVA; time-series step sizes are in hours internally; SOC is a fraction. Battery power uses generator convention: positive `battery_power_kw` discharges into the microgrid/network and negative power charges. With optional hourly self-discharge rate $r_{\text{sd}} \in [0, 1)$, the energy update over $\Delta t$ hours is:

- Retention after self-discharge: $E_{\text{sd}} = E_t (1 - r_{\text{sd}})^{\Delta t}$
- Discharging ($P_t \ge 0$): $E_{t+1} = E_{\text{sd}} - \frac{P_t \Delta t}{\eta_d}$
- Charging ($P_t < 0$): $E_{t+1} = E_{\text{sd}} + \eta_c |P_t| \Delta t$

`step_battery` enforces power ratings, SOC bounds, and optional charge/discharge ramp rates according to `dispatch_policy` (`clip` or `reject`), reporting every intervention explicitly. AC power flow instead solves bus voltage magnitudes and angles, branch flows, and losses for each snapshot, subject to the supplied network and injection data. The IEEE 33-bus implementation does not model transient or dynamic stability.

## Inverter Capability, STATCOMs, and Reactive Power Control

PV, wind, and battery inverters accept optional `InverterSpec` ratings (`apparent_power_kva`, `min_power_factor`, `priority_mode` in `active_priority` or `reactive_priority`, and reactive bounds) enforcing $P^2 + Q^2 \le S_{\text{rated}}^2$. STATCOMs (`STATCOMSpec` / `STATCOMConfig`) support `fixed_q`, `voltage_regulation`, and `volt_var_droop` modes with rated/min/max kvar limits and optional ramp-rate constraints. Reactive power is never treated as unlimited; all devices expose bounded dispatch through `ReactivePowerDevice` and `RuleBasedReactivePowerManager`, including optional voltage-dependent `volt_var` droop control.

In pandapower AC simulations:
- `fixed_q` and `volt_var_droop` STATCOMs are represented as controllable shunts (`pp.create_shunt`, `q_mvar = -q_kvar / 1000`). Because a pandapower shunt is a constant-impedance element at nominal voltage, actual delivered reactive power scales with $V_{\text{pu}}^2$ rather than remaining current-limited.
- `voltage_regulation` STATCOMs are represented as steady-state PV-bus `pp.create_gen` elements (`p_mw = 0`, `enforce_q_lims=True`), which saturate to PQ buses at ramp- and rating-clamped `[min_q_mvar, max_q_mvar]` limits and do not model transient converter dynamics.

See `examples/ieee33-reactive.yaml` for a full YAML configuration:

```bash
gridtwin validate-config examples/ieee33-reactive.yaml
gridtwin simulate --config examples/ieee33-reactive.yaml
```

## PV, Wind, and Household Load Profiles

Standalone and IEEE 33-bus simulations can use deterministic component profiles:

- PV supports `clear_sky` and `constant` generation. `clear_sky` uses latitude, day of year, panel efficiency, and solar elevation.
- Wind supports `rated_power_curve`, `weibull`, and `constant` generation. The turbine curve uses cut-in, rated, and cut-out wind speeds.
- Loads support `constant`, `residential`, `commercial`, `industrial`, and `agricultural` models. Profiles are normalized around `load_base_kw`, and `household_count` scales an aggregate household demand.

Example:

```yaml
load_base_kw: 20
household_count: 4
load_model: commercial
pv:
  bus: 18
  capacity_kw: 30
  profile_model: clear_sky
  latitude_deg: 22
  day_of_year: 172
  panel_efficiency: 0.85
wind:
  bus: 25
  capacity_kw: 40
  profile_model: rated_power_curve
  wind_speed_mean_mps: 8
  cut_in_speed_mps: 3
  rated_speed_mps: 12
  cut_out_speed_mps: 25
```

All profile values are synthetic and deterministic for a run seed/configuration; they are not treated as measured weather or survey data.

PV and wind can also use explicit per-interval `generation_profile_kw` arrays in simulation
YAML. Each value must be nonnegative and no greater than the source nameplate. Named loads
accept `active_power_profile_kw`, which overrides the constant `active_power_kw` for each
interval, and `availability_profile`, which schedules a load in or out of service. Availability
is applied before EMS dispatch; AC results and `timeseries.csv` reflect the switched load state.
The load's reactive power factor and priority remain configured when it is available. One-value
profiles repeat for the full run; otherwise their length must equal the time-step count.

## Prioritized Loads and Demand Response

Optional named loads can be declared with active/reactive demand, numerical priority weights,
served-fraction bounds, interruptibility, and demand-response metadata:

```yaml
loads:
  - id: hospital
    bus: 18
    active_power_kw: 150
    reactive_power_kvar: 45
    priority_weight: 100
    min_served_fraction: 1.0
    interruptible: false
  - id: residential
    bus: 22
    active_power_kw: 200
    reactive_power_kvar: 70
    priority_weight: 20
    min_served_fraction: 0.2
    interruptible: true
  - id: industrial_flexible
    bus: 25
    active_power_kw: 300
    reactive_power_kvar: 100
    priority_weight: 5
    min_served_fraction: 0.0
    interruptible: true
    max_interruption_duration_hours: 2.0
```

The rule-based EMS sheds lower numerical weights first and supports partial shedding within
the configured minimum and maximum served fractions. Non-interruptible loads cannot be shed.
Simulation results include per-load shed power and served fractions in `timeseries.csv`. The
optimizer uses the same weighted continuous shedding variables and exposes weighted unserved
energy in kWh. Demand-response shifting is tracked separately; shifted energy must be recovered
or explicitly cancelled. A maximum interruption duration applies to continuous time below the
load's `max_served_fraction` and resets when that fraction is restored. At the limit, both EMS
controllers request restoration through the shared coordinator; any remaining supply or network
infeasibility is reported rather than hidden. An unset duration disables this constraint; zero
is invalid.

## Coordinated Dispatch

`CoordinatedDispatchPipeline` provides a solver-independent execution pipeline for PV, wind,
conventional generation, battery, grid, STATCOM, load, switch, and network constraints. A request/result pair preserves
the original EMS decision and reports accepted and physically adjusted setpoints separately.
The pipeline enforces active and reactive balance residuals, applies supply and equipment
limits, performs lower-priority shedding first, and accepts an optional network-validator
callback for voltage, thermal, and topology violations. Demand-response reductions are tracked
separately from involuntary shedding.

Reactive and network constraints do not imply dynamic frequency stability; network constraints
refer only to independent steady-state AC power-flow snapshots.
Demand-response schedules can be declared per load as time-bounded actions:

```yaml
demand_response_actions:
  - action: temporary_limit
    start_hour: 12
    end_hour: 14
    active_power_limit_kw: 160
```

Supported actions are `load_reduction`, `temporary_limit`, `load_shifting`, and `recovery`.
For `recovery`, `active_power_limit_kw` caps the additional pickup used to recover deferred
energy during each step; when omitted, the current nominal load is the recovery-power cap.
For an IEEE-33 run, voltage and thermal violations trigger repeated steady-state coordinated
load-scale revalidation; the resulting intervention scale is recorded in `power_flow.csv`.

## Common EMS Controllers

The `EMSController` contract accepts an immutable `EMSContext` with simulation time, operating
mode, per-load priorities and demand, DER availability, battery SOC and ratings, grid limits and
prices, optional network measurements, previous dispatch history, and STATCOM specs. Controllers
return an immutable coordinated dispatch request and a rule trace; they never access or mutate
pandapower objects. The CLI's rule-based controller is configurable in YAML:

```yaml
rule_based_ems:
  policy: renewable_first
  battery_reserve_soc: 0.2
  voltage_support_low_pu: 0.95
  voltage_support_high_pu: 1.05
  line_loading_limit_percent: 100
  restoration_fraction_per_step: 0.25
  battery_wear_cost_per_kwh: 0.05
```

Available policies are `renewable_first`, `battery_reserve_first`, `cost_aware_grid`,
`islanded_emergency`, and `voltage_support`. Execution order is safety limits, measured-network
response, renewable dispatch, policy-specific battery/grid balancing, coordinated weighted
shedding or incremental restoration, and bounded reactive support. `ems_rules_applied` in
`timeseries.csv` records the rule sequence for each interval. Network measurements are optional
inputs to the controller; without supplied measurements, reactive/network actions are limited to
configured device setpoints and post-simulation power-flow validation.

## IEEE 33-Bus AC Power Flow

Network settings and DER profiles are external YAML files. `examples/ieee33-base.yaml` runs the unmodified benchmark. `examples/ieee33-network.yaml` shows time-varying load scaling, PV, wind, battery dispatch, fixed-Q STATCOM injections, and a per-line thermal-rating overlay. Load a file with `load_ieee33_config(path)` and run it with `PandapowerIEEE33Simulator().simulate(NetworkInput(), config)`. Bus identifiers and configured line identifiers are 1-based; powers are kW/kvar. PV and wind values are nonnegative generation. Battery `injection_kw` is positive when discharging into the network and negative when charging. STATCOM `q_injection_kvar` is positive for reactive injection; the simplified representation is a fixed-Q generator, not a voltage-regulating or dynamic device. A singleton profile value is held constant across all time steps. Conventional-generator outputs from standalone simulation are mapped into the AC network with their configured bus, reactive limits, availability and grid-forming status.

The base reference below was reproduced with pandapower 3.5.6, the standard `case33bw` network (10 MVA, 12.66 kV), Newton-Raphson, flat start, 20 iterations maximum, and a $10^{-8}$ MVA tolerance. Voltage angles are in degrees; losses are summed from pandapower line results.

| Quantity | Base-case result |
| --- | ---: |
| Benchmark load | 3,715 kW + 2,300 kvar |
| Active line losses | 202.6771 kW |
| Reactive line losses | 135.1410 kvar |
| Minimum voltage | 0.913090 pu at bus 18, -0.495063 degrees |
| Maximum voltage | 1.000000 pu at bus 1, 0 degrees |
| Bus angle range | -0.495063 to +0.495586 degrees |
| Branch records | 37 total; 32 in service and 5 normally open |
| Maximum reported line loading | 0.0002104% on line 1-2 |

The benchmark supplies `max_i_ka = 99999` for its lines, so its reported loading percentages are not meaningful thermal ratings. The base file preserves those values. A study may provide `line_ratings_ka` overrides in YAML; these are applied only to the fresh simulation copy, never written back to `case33bw`. The modified example intentionally assigns line 1 a 0.20 kA rating to exercise thermal-overload reporting. Voltage and thermal violations are returned in each snapshot; a nonconvergent snapshot raises `PowerFlowConvergenceError` with its step index. Battery profiles here are AC power setpoints: storage SOC is not advanced between snapshots, and no energy-balance or transient model is implied.

### Dynamic topology and switching

The solver-independent `Branch` records capture physical existence, electrical connection,
switchability, normal switch state, current switch state, endpoints, impedance (ohms), and rating
(kA). The IEEE-33 adapter maps pandapower `case33bw` branches to these records once per simulation
and updates `in_service` before each power-flow solve. `SwitchingController.validate_candidate()`
checks a proposed `SwitchAction` without committing it; `request()` validates and commits accepted
actions. Connectivity, isolated buses, islands, parallel branches, and radiality are checked. Set
`permitted_topology` to `radial`, `meshed`, or `any`; `switching_policy: reject_invalid` rejects
invalid candidate operations, while `allow_invalid` commits them and preserves validation status
in each result snapshot. A make-before-break transition can permit meshed topology during the
sequence and finish radial.

For `case33bw`, physical branches are `line_01` through `line_37`. Lines 1–32 are normally closed
feeder branches. Lines 33–37 are normally open ties:

| Switch ID | Branch | From bus | To bus | Normal state |
| --- | ---: | ---: | ---: | --- |
| `tie_33` | 33 | 21 | 8 | open |
| `tie_34` | 34 | 9 | 15 | open |
| `tie_35` | 35 | 12 | 22 | open |
| `tie_36` | 36 | 18 | 33 | open |
| `tie_37` | 37 | 25 | 29 | open |
| `sectionalizing_5_6` | 5 | 5 | 6 | closed |

Switch IDs are checked against this network catalog. Times are local simulation clock values in
`HH:MM`; `start_time` defines the clock at step 0 and events execute before the solve at their
matching timestep. Operation costs are recorded per operation in `power_flow.csv`. The included
make-before-break example closes `tie_33` at 06:00 and opens `sectionalizing_5_6` at 06:05:

```bash
gridtwin validate-config examples/ieee33-switching.yaml
gridtwin simulate --config examples/ieee33-switching.yaml
```

The pandapower model supports the closed-loop meshed interval in this example. Optional
optimizer-driven reconfiguration is configured with `switching.optimize_network: true` (see
the capability section above). Topology switching does not implement protection coordination,
transient switching behavior, or dynamic frequency stability.

## Code-Built Custom Networks

Use `CustomNetworkBuilder` to create a network without the IEEE-33 benchmark. Bus IDs are assigned starting at 1. Add lines using ohm/km, km and kA, define one external-grid voltage reference, and attach constant or time-varying loads, PV/wind generators, battery injections, and STATCOM reactive injections. Component profiles must have length one or a common time-series length. The simulator returns the same bus, line, loss, convergence and constraint-result records as the IEEE-33 simulator.

```python
from gridtwin.network import CustomNetworkBuilder, CustomNetworkSimulator

builder = CustomNetworkBuilder(min_voltage_pu=0.90)
source = builder.add_bus("source", nominal_voltage_kv=12.66)
load_bus = builder.add_bus("residential-feeder", nominal_voltage_kv=12.66)
builder.set_external_grid(source)
builder.add_line(
    source, load_bus, length_km=1.2, resistance_ohm_per_km=0.4,
    reactance_ohm_per_km=0.3, max_current_ka=0.2,
)
builder.add_load(load_bus, (100.0, 130.0), reactive_power_kvar=40.0, name="homes")
builder.add_pv(load_bus, (0.0, 35.0), name="rooftop-pv")
network = builder.build()
result = CustomNetworkSimulator().simulate(network)
```

Battery injection is positive when discharging into the network and negative when charging. PV/wind active power is positive generation; generator and STATCOM reactive power is positive injection. Battery SOC is metadata only in this network snapshot model; this does not advance storage energy between snapshots or represent dynamic/transient behavior.

PV and wind components can also be declared with named specs and independent timestep switching:

```python
from gridtwin.network import CustomPVSpec, CustomWindSpec

builder.add_pv(
    load_bus,
    CustomPVSpec(
        active_power_kw=(30.0, 50.0),
        reactive_power_kvar=(0.0, 5.0),
        switching_profile=(True, False),
        name="rooftop-pv",
    ),
)
builder.add_wind(
    source,
    CustomWindSpec(
        active_power_kw=(20.0, 40.0),
        switching_profile=(False, True),
        name="north-wind",
    ),
)
```

Loads support P, R, RL, and RLC representations:

```python
builder.add_load(
    load_bus,
    0.0,
    name="heater",
    load_type="R",
    resistance_ohm=100.0,
    rated_voltage_kv=12.66,
    switching_profile=(True, False),
)
builder.add_load(
    load_bus,
    0.0,
    name="motor",
    load_type="RL",
    resistance_ohm=20.0,
    inductance_h=0.08,
    rated_voltage_kv=12.66,
    frequency_hz=50.0,
)
builder.add_load(
    load_bus,
    0.0,
    name="office-load",
    load_type="RLC",
    resistance_ohm=30.0,
    inductance_h=0.05,
    capacitance_f=50e-6,
    rated_voltage_kv=12.66,
    frequency_hz=50.0,
)
```

R, RL, and RLC loads are balanced three-phase admittance models converted from rated line-line voltage and `R`, `L`, `C` parameters. These and P/Q loads accept a singleton or time-varying `switching_profile`; an off step removes the component for that snapshot. These are steady-state AC models, not switching transient or dynamic-load models.

## CLI Simulation Workflow

The one-hour smoke case uses the existing pandapower IEEE 33-bus model, deterministic synthetic load/PV/wind profiles, configurable DERs, a battery, rule-based EMS, and five-minute steps:

```bash
gridtwin network list
gridtwin network validate --case ieee33
gridtwin scenario list
gridtwin validate-config examples/ieee33-smoke.yaml
gridtwin simulate --config examples/ieee33-smoke.yaml
gridtwin visualize --run latest
gridtwin results summary --run latest
```

Simulation durations accept values such as `30m`, `1h`, `6h`, and `24h`; time steps accept `5m` or `1h`. CLI overrides are available for the network, duration, time step, EMS, optimizer, seed, and output root. An optimization run requires a configured battery and both `--ems optimization` and an algorithm, for example:

```bash
gridtwin simulate --config examples/ieee33-smoke.yaml --duration 1h --timestep 5m --ems optimization --algorithm pso --seed 1729
```

The CLI optimizers reuse GridTwin's existing PSO, GA, GWO, FA, and experimental SMO-FA implementations. Their current run defaults are a population of 12 and 10 iterations. Infeasible optimizer dispatches are retained and reported; they are not silently replaced with a feasible result.

Every simulation creates a unique directory under `results/` (or the configured output directory), for example:

```text
results/<run-id>/
	configuration.json
	metadata.json
	timeseries.csv
	bus_voltages.csv
	line_loadings.csv
	power_flow.csv
	summary.json
	execution.log
	plots/
		power_balance.png
		battery_soc.png
		bus_voltage_profiles.png
		bus_voltage_heatmap.png
		network_losses.png
		maximum_line_loading.png
		curtailment_unserved.png
		grid_import_export.png
		per_load_served_fraction.png
		per_load_unserved_energy.png
		branch_loading.png
		reactive_power_dispatch.png
		topology_changes.png
```

Simulation runs generate these plots from their saved CSV and JSON artifacts; `visualize` can
regenerate them without rerunning the model. Failed AC intervals remain in `power_flow.csv` and the
summary, while their missing values appear as gaps in plots. Metadata includes schema version
`gridtwin.simulation.v2`, resolved configuration, seed, EMS/optimizer parameters, execution timing,
software versions, network benchmark, solver settings, and model scope.

Successful AC power-flow convergence is reported separately from voltage and thermal constraint feasibility. The IEEE 33-bus network is used for independent steady-state AC snapshots only; this workflow does not claim transient stability or electromagnetic transient simulation.

Run checks with:

```bash
.venv/bin/python -m pytest
```

## Population-based optimization

GridTwin exposes `ParticleSwarmOptimizer`, `GeneticAlgorithm`, `GreyWolfOptimizer`, `FireflyAlgorithm`, `ExperimentalSMOFA`, and `NSGAII` through the common `Optimizer.optimize(problem, random_seed)` interface. The optimizers receive only `OptimizationProblem`; they do not import or mutate simulator state. Uniform initialization and all moves respect problem bounds. Inequality constraint values use the convention `value <= 0` for feasible.

- **PSO:** $v_i^{t+1}=w v_i^t+c_1 r_1(p_i-x_i^t)+c_2 r_2(g-x_i^t)$ and $x_i^{t+1}=x_i^t+v_i^{t+1}$. Parameters are `inertia`, `cognitive`, `social`, and optional `velocity_clamp`.
- **GA:** tournament selection, simulated-binary crossover $c_1=(p_a+p_b-\beta(p_b-p_a))/2$ and $c_2=(p_a+p_b+\beta(p_b-p_a))/2$, and bounded polynomial mutation. Parameters are `crossover_probability`, `mutation_probability`, `tournament_size`, `eta_c`, `eta_m`, and `elitism`.
- **GWO:** $a=2(1-t/T)$, $A=2a r_1-a$, $C=2r_2$, $X_1=X_\alpha-A|C X_\alpha-X|$, with the same equations for beta and delta, and $X(t+1)=(X_1+X_2+X_3)/3$.
- **FA:** $\beta=\beta_0e^{-\gamma r^2}$ and $x_i=x_i+\beta(x_j-x_i)+\alpha\epsilon$, where $\epsilon$ is uniform on $[-0.5,0.5]$. Parameters are `beta0`, `gamma`, `alpha`, and `alpha_decay`.
- **ExperimentalSMOFA:** no referenced SMO-FA paper was included with this project, so this is explicitly an experimental hybrid, not a reproduction of a published method. Each generation randomly partitions candidates into groups and selects each group's best by feasibility, constraint violation, then lexicographic objectives. For candidate $x$, the update is $x'=x+c r_1(l-x)+\beta(f-x)+\alpha\epsilon$, where $l$ is its group leader, $r_1$ is uniform on $[0,1]$, $f$ is a randomly selected better-ranked firefly when one exists, $\beta=\beta_0e^{-\gamma\|x-f\|^2}$, and $\epsilon$ is uniform on $[-0.5,0.5]^d$. The Firefly term is omitted when no better-ranked candidate exists. Parameters are `group_count`, `leader_influence` ($c$), `beta0`, `gamma`, `alpha`, and `alpha_decay`.
- **NSGAII:** uses pymoo's NSGA-II implementation, including non-dominated sorting and crowding-distance survival, with its standard SBX crossover and polynomial mutation. Configure `population_size`, `generations`, and optionally a minimization `reference_point`. Returned candidates are the constrained non-dominated front, not one selected winner.

The original single-objective optimizers (including `ExperimentalSMOFA`) return a ranked population and use lexicographic objective ordering after feasibility and positive constraint violation. That ordering does not represent a Pareto trade-off. Multi-objective optimization has no unique best candidate: `NSGAII` returns multiple non-dominated trade-offs, preferring feasible candidates and otherwise minimizing summed positive constraint violation. Its generation records include feasible count, front size, objective means, and (when configured) hypervolume. The standalone `non_dominated_solutions` utility extracts a constrained Pareto front; `hypervolume` requires an explicit reference point and evaluates only feasible solutions inside that reference region. A fixed seed reproduces the search and candidate set; runtime is measured after completion.

`MultiObjectiveEMSOptimizationProblem` exposes four minimization objectives in order: operating cost, active losses in kWh over the horizon, voltage deviation in pu-hours, and renewable curtailment in kWh. Since EMS dispatch inputs alone cannot determine AC network losses or bus voltages, construction requires a caller-supplied network-metrics evaluator. It should calculate losses as $\sum_t P_{loss,t}\Delta t$ and voltage deviation as $\sum_t (\Delta t/N_b)\sum_b|V_{b,t}-1|$, and may return additional signed network constraints through `EMSNetworkMetrics`. GridTwin does not silently approximate these network objectives. This adapter can be optimized with `NSGAII`; the ZDT1 benchmark and this four-objective EMS path have reproducibility and constraint-tracking tests.

### Coordinated optimization EMS and receding horizon

The simulation CLI's optimization EMS now uses `OptimizationEMSController`, implementing the same
`EMSController` contract as the rule-based EMS. At each interval it optimizes a configurable
horizon, executes the first interval only, then solves again using the newly simulated battery SOC
and operating mode. Future demand, renewable availability, and tariffs use a persistence assumption
from the current interval. This is an assumed-profile experiment, not forecasting or perfect
information. Candidate constraints include active balance, battery SOC and power, grid limits,
load served bounds, STATCOM limits, and battery inverter P/Q capability when configured. The
same deterministic feasibility repair is applied after every algorithm: it clips sequential battery
power to SOC/ramp bounds, enforces one-way grid exchange, balances with grid import/export, sheds
interruptible demand by lowest priority, and curtails renewable surplus. Any residual infeasibility
is retained in the EMS trace and optimization record. The physical dispatch pipeline and AC
power-flow validation still run after each setpoint.

For online IEEE-33 candidate checks, set `optimization_ac_network_constraints: true`. Every
optimizer candidate is passed through a one-snapshot AC solve for its executed first-step
dispatch. Convergence, topology, voltage, branch thermal loading, and grid exchange limits
enter the common candidate feasibility ranking, and their values are retained in
`optimization.json`. Candidate power-flow failures count as infeasible and are logged. The
future persistence horizon still uses dispatch-model balance and equipment constraints; only
the first action is checked by AC power flow, matching receding-horizon execution. AC checks add
solver work proportional to candidate evaluations.

Network reconfiguration can be enabled with `switching.optimize_network: true`. It evaluates
single-switch actions and make-before-break tie/sectionalizer pairs against AC feasibility,
losses, and voltage deviation at each interval, then commits only the best improving feasible
plan. For radial topology, set `switching.switching_policy: allow_invalid` to permit the
temporary meshed state during the make-before-break sequence; the final topology must still
pass configured radiality and connectivity checks. Candidate switch IDs default to all
IEEE-33 switches and can be narrowed with `switching.candidate_switch_ids`.

Runnable examples are `examples/ieee33-ac-aware-optimization.yaml` and
`examples/ieee33-switch-optimization.yaml`:

```bash
gridtwin simulate --config examples/ieee33-ac-aware-optimization.yaml
gridtwin simulate --config examples/ieee33-switch-optimization.yaml
```

PSO, GA, GWO, FA, experimental SMO-FA, and NSGA-II receive the same EMS decision variables and
physical constraints; single-objective runs use `EMSOptimizationProblem`, and Pareto runs wrap it
with normalized objective components. The population size, iteration budget, and lookahead length are YAML
settings. NSGA-II requires `optimization_objective_mode: multi_objective`; it returns trade-offs
for normalized economic cost, weighted unserved energy, renewable curtailment, and battery
throughput. The four `optimization_objective_scales` are positive reference magnitudes in those
respective units; `optimization_objective_weights` must sum to one and select the dispatch to
execute from the Pareto front. Single-objective mode minimizes the existing economic objective,
which prices imports/exports, degradation, curtailment, and weighted shedding in currency units.
No mixed engineering units are added without normalization. Per-step candidate count, feasibility
rate, selected objective values, positive constraint violations, runtime, seed, and convergence
history are written to `optimization.json`; run-level parameters and assumptions are in
`metadata.json`. `MultiObjectiveEMSOptimizationProblem` remains available for callers to supply
AC losses and voltage deviation. The optional online check adds AC feasibility constraints to
the common EMS problem without treating steady-state AC results as dynamic stability evidence.

Example configuration:

```yaml
ems: optimization
optimization_algorithm: pso
optimization_population_size: 16
optimization_iterations: 20
optimization_horizon_steps: 4
optimization_objective_mode: economic
```

For a Pareto run, set `optimization_algorithm: nsga2` and
`optimization_objective_mode: multi_objective`. To compare rule-based and optimization EMS fairly,
run the same scenario YAML and random seed twice, changing only the EMS and optimizer settings;
both executions use the same deterministic profiles and physical model.

## Grid-connected, islanded, and fault operation

The time-series state explicitly records `grid_connected` or `islanded`. Grid availability events set utility import and export to zero while islanded. Import/export tariffs and optional grid ramp rates are configurable under `grid`. A DER must set `grid_forming: true` to establish an island; ordinary grid-following PV/wind inverters do not count. Grid-forming battery power is checked against configured battery ratings in the AC results. Weighted shedding uses configured named loads and priorities, and unserved power is reported when available supply cannot meet the required minimum service.

Reconnection events require voltage magnitude, phase angle, and frequency difference measurements by default. These are checked against configured thresholds. The current model does not simulate frequency or synchronisation; measurements are explicit event inputs for a simplified compatibility check. Branch and bus faults change topology/availability; generator faults disable the selected PV, wind, or battery resource. Tie-switch restoration is committed only after connectivity/radiality validation. Power-flow voltage, thermal, and grid-forming-source limit violations remain in the results.

Runnable examples:

```bash
gridtwin validate-config examples/ieee33-islanding.yaml
gridtwin simulate --config examples/ieee33-islanding.yaml
gridtwin validate-config examples/ieee33-fault-restoration.yaml
gridtwin simulate --config examples/ieee33-fault-restoration.yaml
```

## Dynamic frequency simulation

`gridtwin simulate` remains the quasi-static workflow: it advances energy dispatch and can perform
independent steady-state AC power flows. `gridtwin dynamic-simulate` is a separate differential
equation workflow and does not call or replace pandapower. It uses an aggregated frequency
deviation in Hz and the swing convention

```text
M * d(df_hz)/dt = power_imbalance_kw + control_power_kw - D * df_hz
```

Here `M` is kW*s/Hz and `D` is kW/Hz. Resource inertia is summed from
`synchronous_inertia_kw_s_per_hz` for synchronous generators and explicit
`virtual_inertia_kw_s_per_hz` for grid-forming inverters or batteries. Grid-following inverters
may have delayed/ramped droop active-power response but cannot be assigned inertia. Islanded runs
require an online synchronous or explicitly grid-forming source. Primary droop, finite grid
frequency stiffness, a bounded slower secondary integrator with configurable delay, frequency-sensitive
load damping, and one-shot under-frequency shedding are supported. Disturbances include load steps, renewable drops,
generator outages, grid disconnection, and frequency-threshold grid reconnection checks.

This reduced-order model omits voltage and phase-angle dynamics, electrical network modes, detailed
turbine/governor stages, inverter inner controls, battery SOC/energy depletion, relay/protection
coordination, electromagnetic transients, and synchronization physics. A reconnection event checks
frequency difference only; it does not claim synchronization capability. `summary.json` reports
nadir, RoCoF, settling time when observed, time outside frequency bounds, and shedding. Returning
inside the frequency limits at the final sample is reported as a metric only and is not labeled
stability.

Run the bundled dynamic event sequence with:

```bash
.venv/bin/gridtwin dynamic-simulate --config examples/dynamic-frequency-islanding.yaml
```

The run writes `frequency.csv`, `summary.json`, `metadata.json`, `execution.log`, and
`plots/frequency_response.png` under `results/dynamic/<run-id>/`. `integration_substeps` selects
RK4 substeps per reported interval; smaller output time steps should be compared to establish
time-step sensitivity for a study.

## Scenario experiments and EMS benchmarks

`gridtwin scenario list` lists the curated YAML scenarios in `configs/experiments/scenarios/`.
Quasi-static scenarios define deterministic load/renewable profiles through the configured
profile models, initial component states, event schedules, and operating limits. The
`dynamic-frequency-disturbance` case is a separate reduced-order frequency scenario; run it with
`dynamic-simulate`, never as part of a quasi-static EMS comparison.

Run the same IEEE-33 scenario under the available EMS algorithms with independent seeds:

```bash
gridtwin scenario list
gridtwin simulate --config configs/experiments/ieee33-islanded.yaml
gridtwin benchmark --config configs/experiments/benchmark-smoke.yaml --runs 1
gridtwin benchmark --config configs/experiments/ems-comparison.yaml --runs 30
gridtwin visualize --run latest
gridtwin results summary --run latest
gridtwin results compare <benchmark-run-a> <benchmark-run-b>
```

Benchmark strategies are `rule-based`, `pso`, `ga`, `gwo`, `fa` (Firefly), and `nsga2` when
multi-objective optimization is applicable. Each strategy receives the same scenario,
component state, generated profiles, network, events, timestep, and constraints; the configured
seed sequence is shared across strategies. Benchmark runs use unique directories and preserve
resolved configurations, seeds, scenario fingerprints, optimizer parameters, raw per-run
metrics, aggregated statistics, logs, and plots. The IEEE-33 metadata records the case33bw
reference, pandapower version, 10 MVA / 12.66 kV bases, and power-flow solver settings.

Summaries include best/worst/mean/median/sample standard deviation, feasibility rate, execution
time, per-load weighted and unweighted unserved energy, interruption and restoration metrics,
network violations/losses, renewable utilization, grid exchange, battery throughput/SOC,
demand-response accounting, and operating cost. For at least ten paired seed runs, benchmark
comparisons apply two-sided paired Wilcoxon signed-rank tests to total cost and weighted
unserved energy with Holm correction; smaller samples are descriptive only. No deterministic
LP/MILP reference is currently implemented. A configured value of lost load can be set with
`value_of_lost_load_per_kwh` in the benchmark YAML; otherwise unserved-energy cost is not
invented.

Each quasi-static trial's plots include generation/demand, SOC, imports/exports, per-load service
and cumulative unserved energy, bus voltage profiles/heatmap with limits, active/reactive network
losses, branch loading with thermal thresholds, reactive dispatch, and topology changes.
Optimization runs add convergence plots; NSGA-II runs also save Pareto candidate plots. Dynamic
frequency summaries and `frequency_response.png` report nadir, maximum deviation, RoCoF, settling
time, time outside limits, and frequency-related load shedding under a distinct analysis mode.
These metrics are not merged with steady-state AC power-flow results.

### Unified six-scenario experiment suite

The CLI can execute the six curated IEEE-33 scenarios with matched rule-based and
optimization-based EMS inputs, repeated seeds, per-run results, comparison plots, and an
offline HTML report:

```bash
.venv/bin/gridtwin experiment-suite --config configs/experiments/full-suite.yaml
.venv/bin/gridtwin experiment-suite \
  --config configs/experiments/full-suite.yaml \
  --scenario ieee33-network-constraints
.venv/bin/gridtwin experiment-suite \
  --config configs/experiments/full-suite.yaml \
  --resume <suite-id>
```

The manifest includes `ieee33-normal`, `ieee33-excess-renewable`,
`ieee33-high-demand`, `ieee33-grid-outage-islanding`, `ieee33-battery-depletion`,
and `ieee33-network-constraints`. Each run is stored below a unique suite directory
under `results/experiment_suite/`; prior runs are not overwritten. The latest report
and machine-readable summary are published at
`results/experiment_suite/report.html` and
`results/experiment_suite/suite_summary.json`. Resume requires an unchanged
configuration fingerprint and skips completed run artifacts; failed attempts are kept
in the run manifest and retried.

The suite config runs two seeds with a small PSO budget as a reproducible integration
example, not as evidence of optimizer convergence or statistical significance. Increase
`runs`, `seed_start`, `optimization_population_size`, `optimization_iterations`, and
`optimization_horizon_steps` in the scenario YAMLs for a research study. All successful,
infeasible, unassessed, and failed runs remain visible in `run_manifest.json`.

Each per-run directory retains the existing `timeseries.csv`, `power_flow.csv`,
`bus_voltages.csv`, and `line_loadings.csv`, and adds normalized
`source_dispatch.csv`, `load_results.csv`, `network_results.csv`, `violations.csv`,
and `simulation.log`. Times are elapsed from the simulation start (`T+HH:MM`); no
absolute calendar timestamp is inferred. `network_results.csv` includes bus voltages
and angles, branch active/reactive flows and current at both ends when supplied by the
AC solver, losses, topology, convergence, and constraint status. Measurements unavailable
from a model remain blank rather than being fabricated.

The unmodified pandapower case33bw has placeholder `99999 kA` branch ratings.
Runs without documented valid `line_ratings_ka` assess voltage, topology, and grid
exchange but do not claim thermal feasibility; thermal loading is exported as unavailable.
Actual branch current remains available from the AC result at both line terminals; the
reported branch magnitude is the larger terminal current in A. When a supported rating
exists, thermal loading is calculated as `current_a / rated_current_a * 100`. Missing,
non-finite, non-positive, and benchmark sentinel ratings are not used to calculate
loading or overload constraints.

The optional **Relative Current Utilization (%)** is each branch current normalized
against the maximum measured branch current in the same snapshot. It compares current
distribution only; it is not thermal loading, equipment capacity, or an overload test.
The run plots distinguish branch current, relative current utilization, and rated
thermal loading, and include a bus-voltage/branch-current topology map. Configure
`line_ratings_ka` only from documented equipment data, using 1-based line IDs and kA;
do not treat the `ieee33-network-constraints` scenario's 0.15 kA screening assumptions
as verified conductor ampacities.
The per-run `branch_currents.png`, `relative_current_utilization.png`,
`branch_loading.png`, and `network_branch_current_map.png` plots keep those measures
separate; the offline suite report includes network summaries and final-snapshot branch
details.

The independent dynamic-frequency scenario is included in the suite report when
configured, but its reduced-order results remain separate from AC power-flow analysis.
The cases use unity-power-factor DER defaults except for the grid-forming battery's
volt-var inverter in the islanding scenario; no STATCOM is configured. Load reactive
demand follows configured load power factors.
