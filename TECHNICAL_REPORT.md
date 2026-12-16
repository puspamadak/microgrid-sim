# GridTwin — Technical Codebase Report

**Repository:** `/home/puspam/Projects/microgrid-sim`  
**Commit inspected:** `6bbc4c9` (`Add optimizer-driven switching and AC-constrained online EMS`)  
**Package version:** `0.1.0`  
**Python requirement:** `>=3.12`  
**Source size:** ~14,300 lines under `src/gridtwin/` (~3,200 lines of tests)  
**Current test status:** `173 passed` (163 test functions, with parametrization) via `.venv/bin/python -m pytest -q`

---

## 1. Purpose and Scope

GridTwin is a reproducible Python research framework for:

- Time-series microgrid energy-management simulation.
- Rule-based and optimizer-based EMS dispatch.
- IEEE 33-bus steady-state AC power-flow studies via pandapower.
- User-defined distribution networks built in code.
- Dynamic topology switching and fault/outage events.
- PV, wind, battery, inverter, and STATCOM models.
- Prioritized load shedding and demand-response accounting.
- Population-based single- and multi-objective optimization.
- Optional online AC feasibility constraints inside optimizer candidate evaluation.
- Finite-candidate network reconfiguration scored by AC feasibility, losses, and voltage deviation.
- Per-interval configurable load demand/availability and explicit PV/wind generation profiles.
- Seeded benchmarking, statistical aggregation, reporting, and plots.
- A separate reduced-order dynamic frequency response simulator.

The project explicitly distinguishes:

1. **Quasi-static EMS simulation** (`simulate`): energy balance in time steps, optionally followed by independent steady-state AC snapshots.
2. **Dynamic frequency simulation** (`dynamic-simulate`): an aggregated swing-equation model that does not call pandapower and does not model voltage/phase dynamics.
3. **Network snapshot tools** (`network validate`): direct AC power-flow validation of network cases.

---

## 2. Repository Structure

```text
src/gridtwin/
├── __init__.py
├── cli.py
├── core/
│   ├── config.py              # Pydantic YAML configuration schema
│   ├── types.py               # Simulation input/result records
│   ├── interfaces.py          # Optimization and simulator protocols
│   ├── objectives.py          # Objective definitions
│   ├── constraints.py         # Constraint definitions
│   ├── operating.py           # Operating modes, faults, reconnection checks
│   └── random.py              # Seed validation/helpers
├── components/
│   ├── battery.py             # Battery ratings, SOC/efficiency/ramp/self-discharge
│   ├── inverter.py            # P/Q/S and power-factor capability
│   ├── load.py                # Household profiles, priority loads, DR schedules
│   ├── solar.py               # PV clear-sky/constant models
│   ├── wind.py                # Wind turbine curve/Weibull/constant models
│   ├── reactive.py            # Reactive device protocol and inverter/STATCOM wrappers
│   └── statcom.py             # STATCOM modes, Volt-Var curve, ramp constraints
├── simulation/
│   ├── engine.py              # Time-series microgrid simulator
│   ├── profiles.py            # Deterministic aligned load/PV/wind profiles
│   ├── state.py               # Simulation state/history structures
│   ├── operating.py           # Operating-state transitions
│   ├── power_balance.py       # Power-balance residual helpers
│   ├── dynamics.py            # Reduced-order frequency simulator
│   └── dynamic_config.py      # Dynamic simulation YAML schema
├── network/
│   ├── ieee33.py              # IEEE-33 configuration and pandapower adapter
│   ├── power_flow.py          # PandapowerIEEE33Simulator
│   ├── topology.py            # Branch/switch records and SwitchingController
│   ├── reactive_solver.py     # Reactive-control-aware AC solve helper
│   ├── custom.py              # CustomNetwork and CustomNetworkBuilder
│   ├── custom_power_flow.py   # AC simulator for custom networks
│   ├── distributed_generation.py
│   ├── storage.py
│   ├── validation.py
│   └── base.py                # Network result records/protocols
├── ems/
│   ├── base.py                # EMSContext, EMSDecision, Dispatch, EMSController
│   ├── rule_based_controller.py
│   ├── rule_based.py
│   ├── coordinated_dispatch.py
│   ├── load_priority.py       # Priority shedding and demand response
│   ├── reactive_power.py      # Rule-based reactive power manager
│   ├── optimizer_controller.py # EMS optimization problem definitions
│   └── optimization_controller.py # Receding-horizon optimizer EMS
├── optimization/
│   ├── base.py
│   ├── problem.py
│   ├── framework.py
│   ├── common.py
│   ├── pso.py
│   ├── ga.py
│   ├── gwo.py
│   ├── firefly.py
│   ├── hybrid_smo_fa.py
│   ├── nsga2.py
│   └── multiobjective.py
├── experiments/
│   ├── simulation.py          # CLI simulation orchestration and result persistence
│   ├── benchmark.py           # Multi-EMS seeded benchmarking
│   ├── dynamic.py             # Dynamic-frequency run persistence
│   ├── runner.py              # Generic experiment runner and records
│   ├── batch.py
│   ├── scenarios.py
│   └── reproducibility.py
├── evaluation/
│   ├── energy_metrics.py
│   ├── network_metrics.py
│   ├── statistics.py
│   ├── comparison.py
│   └── convergence.py
└── reporting/
    ├── report.py              # Simulation summary schema v2
    ├── export.py              # JSON/CSV/Parquet export
    ├── plots.py               # Optimization/convergence/Pareto plots
    ├── simulation_plots.py    # Static quasi-static run plots
    ├── benchmark_plots.py
    └── dynamic_plots.py
```

Supporting directories:

- `examples/`: runnable simulation configurations.
- `configs/experiments/`: benchmark manifests and 13 curated scenario YAMLs.
- `tests/`: unit, integration, benchmark, and CLI tests.

---

## 3. Core Architecture and Data Flow

### 3.1 Separation of concerns

- **`core/`** defines immutable records, configuration schemas, protocols, and operating-mode rules.
- **`components/`** contains physical component models and validation.
- **`simulation/`** advances time-series state and enforces power balance.
- **`network/`** performs independent AC power-flow snapshots and topology validation.
- **`ems/`** decides dispatch through a common `EMSController` contract.
- **`optimization/`** solves generic `OptimizationProblem` instances and has no simulator access.
- **`experiments/`** orchestrates runs and persists artifacts.
- **`evaluation/`** computes metrics and comparisons.
- **`reporting/`** generates summaries, exports, and plots.

The CLI uses lazy imports for heavy backends such as pandapower and optimization dependencies, keeping the interface path lightweight.

### 3.2 Quasi-static simulation flow

1. YAML configuration is loaded and validated into a frozen `SimulationConfig`.
2. `synthetic_profiles()` creates deterministic load, PV, and wind profiles.
3. Component specifications (`BatterySpec`, `SolarPVSpec`, `WindSourceSpec`, STATCOMs, loads) are constructed.
4. A controller is selected:
   - `RuleBasedEMS`, or
   - `OptimizationEMSController`.
5. `TimeSeriesMicrogridSimulator` steps through each interval:
   - updates operating mode from grid/fault events,
   - receives an EMS dispatch request,
   - passes it through `CoordinatedDispatchPipeline`,
   - updates battery energy/SOC,
   - computes power balance and operating constraints,
   - advances reactive-power dispatch and state history.
6. For IEEE-33 runs, each interval is optionally solved as an AC power-flow snapshot using the dispatched injections and network state.
7. Results are written to a unique run directory with configuration, metadata, CSVs, summary JSON, logs, and plots.

### 3.3 Generic optimization contract

All optimizers implement:

```python
optimize(problem: OptimizationProblem, random_seed: int) -> OptimizationResult
```

Optimizers receive only the problem interface and return candidate solutions. They cannot import or mutate simulator state. Constraint feasibility uses the convention `constraint_value <= 0`.

---

## 4. Component Models

### 4.1 Battery

`BatterySpec` validates capacity, charge/discharge limits, efficiencies, SOC bounds, initial SOC, optional self-discharge, degradation cost, ramp rates, and inverter limits.

Generator convention:

- Positive `battery_power_kw` = discharging into the microgrid/network.
- Negative power = charging.

Energy update over timestep $\Delta t$ hours:

```text
E_sd = E_t * (1 - r_sd)^Δt
Discharging: E_{t+1} = E_sd - P_t * Δt / η_d
Charging:    E_{t+1} = E_sd + η_c * |P_t| * Δt
```

Enforced constraints:

- Max charge/discharge power.
- SOC bounds converted to energy bounds.
- Optional charge/discharge ramp limits.
- Optional self-discharge.
- Optional degradation cost proportional to throughput.
- Dispatch policy:
  - `clip`: adjust request to feasible bounds and record an intervention.
  - `reject`: raise `BatteryDispatchError`.

### 4.2 Inverter capability

`InverterSpec` enforces apparent-power and power-factor limits:

```text
P² + Q² ≤ S_rated²
```

Supported priority modes:

- `active_priority`
- `reactive_priority`

Additional behavior controls whether reactive power is allowed at zero active power. `solve_inverter_operating_point()` and `resolve_generator_operating_point()` compute bounded P/Q dispatches.

### 4.3 Solar PV

`SolarPVSpec` supports:

- `clear_sky`: latitude, day-of-year, panel efficiency, solar elevation.
- `constant`: fixed capacity output.

The model returns deterministic nonnegative generation profiles in kW.

### 4.4 Wind

`WindSourceSpec` supports:

- `rated_power_curve`: cut-in, rated, and cut-out wind speeds.
- `weibull`: stochastic/deterministic seeded wind-speed model.
- `constant`: fixed capacity output.

Efficiency is configurable.

### 4.5 Loads and demand response

`PriorityLoadSpec` defines:

- ID, bus, active/reactive demand.
- Numerical priority weight.
- Minimum/maximum served fraction.
- Interruptibility.
- Demand-response metadata.

`HouseholdLoadSpec` supports:

- `constant`
- `residential`
- `commercial`
- `industrial`
- `agricultural`

Profiles are normalized around `load_base_kw`; `household_count` scales aggregate household demand.

Demand-response actions:

- `load_reduction`
- `temporary_limit`
- `load_shifting`
- `recovery`

`DemandResponseManager` tracks deferred, recovered, and unrecovered energy separately from involuntary shedding.

### 4.6 STATCOM

`STATCOMSpec` supports:

- `fixed_q`
- `voltage_regulation`
- `volt_var_droop`

Features include rated/min/max kvar bounds, optional ramp limits, voltage setpoints, and `VoltVarCurve` parameters:

- `v_min_pu`
- `v_deadband_low_pu`
- `v_deadband_high_pu`
- `v_max_pu`

In pandapower simulations:

- `fixed_q` and `volt_var_droop` use a shunt with `q_mvar = -q_kvar / 1000`.
- `voltage_regulation` uses a PV-bus `pp.create_gen` with `enforce_q_lims=True`.
- Shunt reactive output scales with $V_{\text{pu}}^2$, not strict current-limited constant Q.

---

## 5. Network Models

### 5.1 IEEE 33-bus pandapower network

`PandapowerIEEE33Simulator` uses pandapower's standard `case33bw`:

- Base: 10 MVA, 12.66 kV.
- Solver: Newton-Raphson (`nr`), flat start, default max 20 iterations, tolerance `1e-8` MVA.
- Bus IDs and line identifiers are 1-based in configuration.
- Supports time-varying load scaling, PV, wind, battery injections, STATCOM reactive injections, and line-rating overrides.

Documented base-case reference:

| Quantity | Value |
|---|---:|
| Benchmark load | 3,715 kW + 2,300 kvar |
| Active losses | 202.6771 kW |
| Reactive losses | 135.1410 kvar |
| Minimum voltage | 0.913090 pu at bus 18 |
| Maximum voltage | 1.000000 pu at bus 1 |
| Branch records | 37 total, 32 in service, 5 normally open |
| Maximum reported line loading | 0.0002104% |

The base case uses `max_i_ka = 99999`, so line loading percentages are not meaningful thermal limits unless `line_ratings_ka` overrides are supplied.

### 5.2 Topology and switching

`Branch` records capture:

- Physical existence and electrical connection.
- Switchability.
- Normal/current switch state.
- Endpoints.
- Impedance.
- Current rating.

`SwitchingController` validates proposed actions and checks:

- Connectivity.
- Isolated buses.
- Islands.
- Parallel branches.
- Radiality/meshed constraints.

Configuration supports:

- `permitted_topology`: `radial`, `meshed`, or `any`.
- `switching_policy`: `reject_invalid` or `allow_invalid`.
- Make-before-break sequences.
- Operation costs per switching action.
- Optional `optimize_network` finite-candidate reconfiguration.

`NetworkReconfigurationOptimizer` (`gridtwin.optimization.reconfiguration`) enumerates
single-switch and make-before-break candidate plans supplied by the caller and ranks them by
feasibility, positive constraint violation, then objective (AC losses, voltage deviation, and
switching cost). It does not own topology or AC state: the caller supplies validated plans and
an evaluator. When enabled from the simulation CLI, the baseline plan is retained unless a
candidate is strictly better. Radial configurations require `switching_policy: allow_invalid`
for the temporary meshed make-before-break interval; the final topology must still pass
radiality and connectivity checks.

Named IEEE-33 switches:

| Switch ID | Branch | From | To | Normal |
|---|---:|---:|---:|---|
| `tie_33` | 33 | 21 | 8 | open |
| `tie_34` | 34 | 9 | 15 | open |
| `tie_35` | 35 | 12 | 22 | open |
| `tie_36` | 36 | 18 | 33 | open |
| `tie_37` | 37 | 25 | 29 | open |
| `sectionalizing_5_6` | 5 | 5 | 6 | closed |

### 5.3 Custom networks

`CustomNetworkBuilder` enables code-defined networks without the IEEE-33 benchmark:

- Buses assigned from 1.
- Lines defined by `ohm/km`, length `km`, and `kA`.
- One external-grid slack reference.
- Constant or time-varying loads.
- PV/wind generators with optional switching profiles.
- Battery injections.
- STATCOM reactive injections.
- Balanced three-phase P, R, RL, and RLC loads converted using rated line-line voltage, frequency, and R/L/C parameters.

Returns the same bus, line, loss, convergence, and constraint records as the IEEE-33 simulator.

Limitations of custom network snapshots:

- Battery SOC is metadata only and not advanced between snapshots.
- R/RL/RLC loads are steady-state admittance models, not dynamic or switching-transient models.
- No transient or electromagnetic dynamics.

---

## 6. Simulation Engine and Operating Modes

### 6.1 Time-series engine

`TimeSeriesMicrogridSimulator` is driven by an injected `EMSController`.

At each interval it:

1. Applies operating-mode events.
2. Builds `EMSContext` with:
   - time and timestep,
   - operating mode,
   - loads/priorities/demand,
   - DER availability,
   - battery SOC and ratings,
   - grid limits, prices, and availability,
   - optional network measurements,
   - previous dispatch,
   - STATCOM specs.
3. Receives `EMSDecision` and rule trace.
4. Executes the request through `CoordinatedDispatchPipeline`, which:
   - accepts original requested setpoints and returns physically adjusted setpoints,
   - enforces active/reactive balance residuals,
   - bounds supply and equipment,
   - sheds lower-priority loads first,
   - tracks demand-response reductions separately,
   - accepts an optional network-validator callback.
5. Updates battery SOC via `step_battery`.
6. Records energy balance, intervention, curtailment, shedding, reactive dispatch, constraint violations, and topology/network results.

The simulator reports a power balance error and feasible status independently of optimizer success.

### 6.2 Operating modes

Explicit modes:

- `grid_connected`
- `islanded`

Grid availability events force utility import/export to zero while islanded.

Fault events:

- `branch_outage`
- `generator_outage`
- `grid_outage`
- `bus_outage`

Grid-forming sources:

- A DER must set `grid_forming: true` to establish an island.
- Ordinary grid-following PV/wind inverters do not count.
- Grid-forming battery power is checked against configured ratings.

Reconnection:

- Requires explicit voltage magnitude, phase-angle, and frequency-difference measurements by default.
- Checked against configured thresholds.
- The quasi-static model does not simulate synchronization or frequency; measurements are explicit inputs for a simplified compatibility check.
- Tie-switch restoration is committed only after topology validation.

### 6.3 Deterministic synthetic profiles

`synthetic_profiles()` produces aligned load, PV, and wind profiles:

- Time steps use midpoint hours: `(profile_start_hour + (step + 0.5) * timestep_hours) mod 24`.
- If named `loads` are configured, they replace the aggregate household profile and total load is the sum of their constant active power.
- Missing PV/wind yields zero profiles.
- Seed and configuration are recorded, but profile models are deterministic and not calibrated weather/survey data.

---

## 7. EMS Controllers

### 7.1 Common EMS contract

`EMSController` receives immutable `EMSContext` and returns:

- A coordinated dispatch request.
- A rule trace.

Controllers do not access or mutate pandapower objects.

`CoordinatedDispatchPipeline` is solver-independent and handles PV, wind, battery, grid, STATCOM, load, switch, and network constraints.

### 7.2 Rule-based EMS

`RuleBasedEMS` supports five policies:

- `renewable_first`
- `battery_reserve_first`
- `cost_aware_grid`
- `islanded_emergency`
- `voltage_support`

Execution order:

1. Safety limits.
2. Measured-network response.
3. Renewable dispatch.
4. Policy-specific battery/grid balancing.
5. Coordinated weighted shedding or incremental restoration.
6. Bounded reactive support.

Configurable thresholds:

- Battery reserve SOC.
- Voltage support low/high pu.
- Line loading limit percent.
- Restoration fraction per step.
- Emergency curtailment fraction.
- Battery wear cost per kWh.

Without supplied network measurements, reactive/network actions are limited to configured device setpoints and post-simulation validation.

`RuleBasedReactivePowerManager` coordinates bounded reactive dispatches across PV, wind, battery, and STATCOM devices using apparent-power, power-factor, STATCOM rating, and ramp bounds.

### 7.3 Optimization EMS

`OptimizationEMSController` implements the same `EMSController` contract using receding-horizon optimization:

- At each simulation interval, it optimizes a configurable horizon.
- Only the first interval is executed.
- Subsequent solves use updated simulated battery SOC and operating mode.
- Future demand, renewable availability, and tariffs use a **persistence assumption** from the current interval.
- This is explicitly not a forecast model.

Decision and constraint handling includes:

- Active power balance.
- Battery SOC and power bounds.
- Grid import/export limits and one-way exchange.
- Load served bounds and priority-order shedding.
- STATCOM limits.
- Battery inverter P/Q capability when configured.

A deterministic feasibility repair runs after every optimizer:

1. Clips sequential battery power to SOC/ramp bounds.
2. Enforces one-way grid exchange.
3. Balances with grid import/export.
4. Sheds interruptible demand lowest priority first.
5. Curtails renewable surplus.
6. Preserves residual infeasibility visibly in the EMS trace and optimization record.

The physical dispatch pipeline and AC power-flow validation still execute afterward.

#### Objective modes

Single-objective economic mode minimizes:

- Import/export cost.
- Battery degradation.
- Curtailment penalty.
- Weighted unserved energy penalty.

Multi-objective mode (`nsga2` only) uses four normalized components:

1. Economic cost.
2. Weighted unserved energy.
3. Renewable curtailment.
4. Battery throughput.

`optimization_objective_scales` are positive reference magnitudes; `optimization_objective_weights` must sum to one and select one dispatch from the Pareto front.

Per-step records written to `optimization.json` include:

- Candidate count.
- Feasibility rate.
- Selected objective values.
- Positive constraint violations.
- Runtime.
- Seed.
- Convergence history.
- Repair counts.

### 7.4 `MultiObjectiveEMSOptimizationProblem`

An additional problem adapter exposes four minimization objectives:

1. Operating cost.
2. Active losses in kWh over the horizon.
3. Voltage deviation in pu-hours.
4. Renewable curtailment in kWh.

Because EMS dispatch inputs alone cannot determine AC losses or bus voltages, construction requires a caller-supplied network-metrics evaluator. GridTwin does not fabricate these candidate-dependent AC objectives in the persistence-profile controller.

---

## 8. Optimization Algorithms

All population methods use NumPy `Generator` seeded per run, respect problem bounds, and return candidate solutions under the common `OptimizationProblem` interface.

### 8.1 PSO

```text
v_i^{t+1} = w v_i^t + c1 r1 (p_i - x_i^t) + c2 r2 (g - x_i^t)
x_i^{t+1} = x_i^t + v_i^{t+1}
```

Parameters: `inertia`, `cognitive`, `social`, optional `velocity_clamp`.

### 8.2 Genetic Algorithm

Features:

- Tournament selection.
- Simulated-binary crossover:
  ```text
  c1 = (p_a + p_b - β(p_b - p_a)) / 2
  c2 = (p_a + p_b + β(p_b - p_a)) / 2
  ```
- Bounded polynomial mutation.
- Elitism.

Parameters: `crossover_probability`, `mutation_probability`, `tournament_size`, `eta_c`, `eta_m`, `elitism`.

### 8.3 Grey Wolf Optimizer

```text
a = 2(1 - t/T)
A = 2a r1 - a
C = 2r2
X1 = X_α - A |C X_α - X|
```

Equivalent equations for beta and delta; update is `(X1 + X2 + X3) / 3`.

### 8.4 Firefly Algorithm

```text
β = β0 exp(-γ r²)
x_i = x_i + β(x_j - x_i) + α ε
```

`ε` is uniform on `[-0.5, 0.5]`; `α` decays by `alpha_decay`.

### 8.5 Experimental SMO-FA

Explicitly labeled experimental hybrid, not a reproduction of a published method:

```text
x' = x + c r1 (l - x) + β(f - x) + α ε
```

- Candidates are randomly partitioned into groups.
- Each group leader `l` is selected by feasibility, violation, then lexicographic objectives.
- `f` is a randomly selected better-ranked firefly if one exists.
- Firefly term omitted when none exists.

Parameters: `group_count`, `leader_influence`, `beta0`, `gamma`, `alpha`, `alpha_decay`.

### 8.6 NSGA-II

Uses pymoo's NSGA-II implementation with non-dominated sorting, crowding-distance survival, SBX crossover, and polynomial mutation. Returns the constrained non-dominated front rather than one winner. Optional reference point enables hypervolume reporting.

### 8.7 Ranking and feasibility

Single-objective optimizers rank by:

1. Feasibility.
2. Positive constraint violation.
3. Lexicographic objectives.

Feasible means all inequality constraints are `<= 0`.

Multi-objective results preserve a Pareto front and prefer feasible candidates, otherwise minimizing summed positive constraint violation.

---

## 9. Dynamic Frequency Simulation

`dynamic-simulate` is a separate reduced-order differential-equation workflow. It does not call pandapower and does not replace steady-state AC simulation.

### 9.1 Swing equation

```text
M * d(df_hz)/dt = power_imbalance_kw + control_power_kw - D * df_hz
```

- `M`: kW·s/Hz.
- `D`: kW/Hz.
- `df_hz`: frequency deviation from nominal.

Inertia is supplied only by:

- `synchronous_inertia_kw_s_per_hz` on synchronous generators.
- Explicit `virtual_inertia_kw_s_per_hz` on grid-forming inverters or batteries.

Grid-following inverters may have delayed/ramped droop response but cannot be assigned inertia.

### 9.2 Supported features

- Primary droop response.
- Finite grid frequency stiffness.
- Bounded slower secondary integrator with configurable delay.
- Frequency-sensitive load damping.
- One-shot under-frequency load shedding stages.
- Disturbances:
  - Load increase/decrease.
  - Renewable drop.
  - Generator outage.
  - Grid disconnection.
  - Grid reconnection with frequency-difference check.
- Classic RK4 integration with configurable `integration_substeps` per output step.

### 9.3 Outputs

Written under `results/dynamic/<run-id>/`:

- `frequency.csv`
- `summary.json`
- `metadata.json`
- `execution.log`
- `plots/frequency_response.png`

Summary metrics:

- Maximum deviation.
- Minimum/maximum frequency.
- Frequency nadir and time.
- Maximum absolute RoCoF.
- Settling time when observed.
- Time outside frequency limits.
- Load shedding energy/peak.
- Reconnection rejections.
- Inertia.
- `stability_claim: false` (returning inside limits is reported only as a metric).

### 9.4 Explicit omissions

This model does not include:

- Voltage or phase-angle dynamics.
- Electrical network modes.
- Detailed turbine/governor stages.
- Inverter inner controls.
- Battery SOC/energy depletion.
- Protection/relay coordination.
- Electromagnetic transients.
- Synchronization physics.

---

## 10. CLI Reference

Entry point: `gridtwin = gridtwin.cli:main`

```text
gridtwin --version
gridtwin network list
gridtwin network validate --case ieee33
gridtwin scenario list
gridtwin validate-config <path>
gridtwin simulate --config <yaml> [overrides]
gridtwin dynamic-simulate --config <yaml>
gridtwin benchmark --config <benchmark-yaml> [--runs N]
gridtwin visualize --run <run-id|path|latest> [--results-dir results]
gridtwin results summary --run <run-id|path|latest> [--results-dir results]
gridtwin results compare <run-a> <run-b> [--results-dir results]
```

### 10.1 `simulate` overrides

- `--network ieee33|standalone`
- `--duration` (`30m`, `1h`, `6h`, `24h`)
- `--timestep` (`5m`, `1h`)
- `--ems rule-based|optimization`
- `--algorithm pso|ga|gwo|fa|smo-fa|nsga2`
- `--objective-mode economic|multi_objective`
- `--population-size`
- `--iterations`
- `--horizon-steps`
- `--seed`
- `--output-dir`

Optimization requires a configured battery and both an optimization EMS and algorithm. `nsga2` requires `multi_objective`; multi-objective currently requires `nsga2`.

### 10.2 Exit behavior

Most command failures print an error and return exit code `2`. Successful commands print run/benchmark/dynamic directory paths or JSON.

`visualize` detects run analysis mode from `metadata.json`:

- Dynamic frequency → dynamic plot generator.
- Benchmark comparison → benchmark plots.
- Otherwise → quasi-static simulation plots.

---

## 11. Configuration Reference

Configuration is Pydantic-based, frozen, `extra="forbid"`, `allow_inf_nan=False`, loaded from YAML.

### 11.1 `SimulationConfig`

Top-level fields:

- `environment`: `standalone` or `ieee33`
- `duration_hours`
- `timestep_minutes`
- `random_seed`
- `profile`: `synthetic`
- `profile_start_hour`
- `load_base_kw`: defaults to 3715 kW for IEEE-33, 10 kW for standalone
- `load_model`: constant/residential/commercial/industrial/agricultural
- `household_count`
- `pv`: `DERConfig | None`
- `wind`: `DERConfig | None`
- `battery`: `BatteryRunConfig | None`
- `statcoms`: tuple of `STATCOMRunConfig`
- `loads`: tuple of `PriorityLoadSpec`
- `ems`: `rule-based` or `optimization`
- `rule_based_ems`: `RuleBasedEMSRunConfig`
- `optimization_algorithm`, `optimization_population_size` (default 12), `optimization_iterations` (default 10), `optimization_horizon_steps` (default 3)
- `optimization_objective_mode`
- `optimization_objective_scales`: four positive values, default `(1000, 100, 100, 100)`
- `optimization_objective_weights`: four nonnegative values summing to one, default `(0.4, 0.3, 0.2, 0.1)`
- `grid_import_limit_kw`, `grid_export_limit_kw`
- `unserved_energy_cost_per_kwh` (optional)
- `grid`: `GridRunConfig`
- `min_voltage_pu`, `max_voltage_pu`, `max_line_loading_pct`
- `switching`: `SwitchingRunConfig`
- `power_flow_algorithm` (default `nr`)
- `power_flow_max_iterations` (default 20)
- `power_flow_tolerance_mva` (default `1e-8`)
- `output_directory` (default `results`)

Key validators:

- Duration must be an integer number of timesteps.
- `0 < min_voltage_pu < max_voltage_pu`.
- Switching/grid events/faults/islanded start require `ieee33`.
- Only one grid mode event per time.
- Grid/fault event times must align to timestep grid and lie within simulation.
- Load IDs unique; load bus ≤ 33.
- STATCOM IDs unique; conflicting voltage-regulation setpoints rejected.
- Optimization EMS requires battery.
- `nsga2` ↔ `multi_objective` consistency.
- Rule-based EMS forbids an optimization algorithm.

### 11.2 `DERConfig`

Fields include:

- `bus` (1–33), `capacity_kw`, `grid_forming`
- Profile model and parameters:
  - constant/clear_sky/rated_power_curve/weibull
  - latitude, day-of-year, panel efficiency
  - mean wind speed, cut-in/rated/cut-out speeds, wind efficiency
- Inverter capability:
  - `apparent_power_kva`, `min_power_factor`, `reactive_priority`
  - `reactive_control_mode`: `unity`, `fixed_q`, `constant_pf`, `volt_var`
  - `q_setpoint_kvar`, `target_power_factor`, `reactive_injection_sign`
  - zero-active-power reactive allowance
  - Volt-Var deadband and endpoint voltages

Validators enforce ordered wind speeds, valid Volt-Var curve, apparent power required for non-unity control, and consistency between `unity` mode and `q_setpoint_kvar`.

### 11.3 `BatteryRunConfig`

Fields:

- Bus/capacity/power limits/efficiencies/SOC bounds/initial SOC.
- `grid_forming`.
- Self-discharge rate per hour.
- Degradation cost per kWh.
- Charge/discharge ramp rates.
- `dispatch_policy`: `clip` or `reject`.
- Inverter apparent power, power factor, priority mode.
- Reactive control mode and Volt-Var settings.

### 11.4 `STATCOMRunConfig`

Fields:

- ID, bus, rated/min/max kvar.
- Mode: `fixed_q`, `voltage_regulation`, `volt_var_droop`.
- Q setpoint, voltage setpoint.
- Ramp rate.
- Volt-Var curve parameters.

### 11.5 Grid, switching, and faults

`GridRunConfig`:

- Availability at start.
- Import/export prices.
- Import/export ramp limits.
- Start time (`HH:MM`).
- Grid events: disconnect/reconnect with optional voltage/angle/frequency differences.
- Fault events: branch/generator/grid/bus outage targets.
- Reconnection limits and whether measurements are required.

`SwitchingRunConfig`:

- Enabled flag.
- Initial topology `base_radial`.
- Permitted topology `radial|meshed|any`.
- Connectivity requirement.
- Policy `reject_invalid|allow_invalid`.
- Operation cost.
- Start time and switching events.
- Validates switch IDs against the IEEE-33 catalog and `HH:MM` times.

### 11.6 `RuleBasedEMSRunConfig`

Fields:

- Policy.
- `battery_reserve_soc`
- `voltage_support_low_pu`, `voltage_support_high_pu`
- `line_loading_limit_percent`
- `restoration_fraction_per_step`
- `emergency_curtailment_fraction`
- `battery_wear_cost_per_kwh`

Voltage low must be strictly less than high.

### 11.7 Dynamic config

`DynamicSimulationConfig` fields:

- Duration/timestep/substeps, nominal frequency.
- Initial load/generation, grid-connected state and import.
- Damping and frequency-sensitive load.
- Grid stiffness and response time constant.
- Secondary gain/limit/ramp/delay.
- Frequency limits, settling band, reconnection threshold.
- Resources, events, load shedding stages.
- Seed and output directory.

`DynamicResourceConfig` includes resource kind, initial output, droop, up/down response limits, ramp, time constant, delay, synchronous/virtual inertia, and grid-forming flag.

---

## 12. Experiments, Benchmarks, and Outputs

### 12.1 Simulation run artifacts

Each quasi-static run creates a unique directory under `results/`:

```text
results/<run-id>/
├── configuration.json
├── metadata.json
├── timeseries.csv
├── bus_voltages.csv
├── line_loadings.csv
├── power_flow.csv
├── summary.json
├── execution.log
├── optimization.json        # optimization EMS runs
└── plots/
    ├── power_balance.png
    ├── battery_soc.png
    ├── bus_voltage_profiles.png
    ├── bus_voltage_heatmap.png
    ├── network_losses.png
    ├── maximum_line_loading.png
    ├── curtailment_unserved.png
    ├── grid_import_export.png
    ├── per_load_served_fraction.png
    ├── per_load_unserved_energy.png
    ├── branch_loading.png
    ├── reactive_power_dispatch.png
    └── topology_changes.png
```

`summary.json` uses schema `gridtwin.simulation.v2` and includes:

- Energy totals: load demand, PV/wind used, grid import/export, curtailment, unserved, renewable available/utilization, battery throughput.
- Per-load priority metrics:
  - unserved and weighted unserved energy,
  - shedding duration,
  - interruption count/duration,
  - restored energy.
- Demand-response accounting per load.
- Reactive dispatch energy.
- Battery throughput/SOC/degradation/interventions/self-discharge.
- Maximum absolute power balance error and feasibility.
- Operating cost components.
- Operating mode counts.
- Fault events and reconnection checks.
- Network metrics, convergence, constraint violations, and switching costs.

Metadata records:

- Schema version, resolved configuration, seed.
- EMS/optimizer parameters.
- Execution timing.
- Software versions.
- Network benchmark and solver settings.
- Model scope/assumptions.

Failed AC intervals are retained in `power_flow.csv` and summary; plots show gaps. Successful AC convergence is reported separately from constraint feasibility.

### 12.2 Benchmark runs

Benchmark manifest:

```yaml
scenario_config: ../../examples/ieee33-smoke.yaml
strategies: [rule-based, pso, ga, gwo, fa, nsga2]
runs: 30
seed_start: 1729
output_directory: results
value_of_lost_load_per_kwh: 1.0
```

Benchmark artifacts include:

- `configuration.json`
- `execution.log`
- `metrics.json` (raw per-run metrics)
- `summary.json` (schema `gridtwin.benchmark.v1`)
- `runs/<strategy>/...`
- plots under `plots/`

Features:

- Shared seed sequence across strategies.
- Scenario fingerprint excludes EMS, optimizer, seed, and output directory, proving identical underlying scenario inputs.
- Failed runs write `failure.json` and abort with context.
- Aggregated statistics: best/worst/mean/median/sample standard deviation.
- Feasibility rate and execution time.
- Per-load interruption/restoration metrics.
- Network metrics.
- Paired two-sided Wilcoxon signed-rank tests for total cost and weighted unserved energy with Holm correction when at least 10 paired runs are available.
- Smaller samples are descriptive only.

Code-supported benchmark strategies: `rule-based`, `pso`, `ga`, `gwo`, `fa`, `nsga2`. The curated `ems-comparison.yaml` uses 30 runs with `value_of_lost_load_per_kwh: 1.0`.

### 12.3 Evaluation metrics

- `PerformanceMetrics`: cost, renewable fraction, unserved energy, runtime.
- `NetworkPerformanceMetrics`:
  - active/reactive losses,
  - min/max voltage,
  - mean absolute voltage deviation from 1 pu,
  - maximum line loading,
  - renewable penetration when load and renewable profiles are supplied.
- `SummaryStatistics`: mean and sample standard deviation.
- `compare_experiments`: grouped per-scenario/per-algorithm objective statistics, feasibility rate, convergence characteristics, network metrics.
- `ConvergenceCharacteristics`: initial/final/change objective and generations to final best.

### 12.4 Reporting and exports

- `export_json`, `export_csv`, `export_parquet`, `export_batch`.
- Plots:
  - convergence,
  - algorithm comparison,
  - voltage profiles,
  - power losses,
  - dispatch,
  - Pareto front,
  - quasi-static simulation plots,
  - benchmark plots,
  - dynamic frequency response.

---

## 13. Bundled Examples and Curated Scenarios

`examples/` contains runnable configurations for:

- Standalone microgrid.
- IEEE-33 base, generic, smoke, network study, switching, reactive support, islanding, fault restoration.
- IEEE-33 AC-constrained optimization (`ieee33-ac-aware-optimization.yaml`) and optimizer-driven switching (`ieee33-switch-optimization.yaml`).
- Dynamic frequency islanding.

`configs/experiments/scenarios/` contains 13 curated scenarios:

- IEEE-33 normal, high demand, low renewable, excess renewable, voltage violations, reactive support.
- IEEE-33 grid outage/islanding, load restoration, branch fault, generator outage.
- IEEE-33 network reconfiguration.
- Standalone battery depletion.
- Dynamic frequency disturbance.

`configs/experiments/` contains benchmark manifests:

- `benchmark-smoke.yaml`: rule-based vs PSO, 1 run.
- `ems-comparison.yaml`: six strategies, 30 runs.
- `ieee33-islanded.yaml`: islanded/reconnection scenario.

---

## 14. Test Coverage and Validation

Test structure:

- `tests/unit/`: 110 test functions.
- `tests/integration/`: 40 test functions.
- `tests/benchmark/`: 13 test functions.
- Total 163 test functions; 173 collected/passed due to parametrization.

Coverage areas include:

- Configuration validation and CLI behavior.
- Battery/inverter/reactive/component profiles.
- IEEE-33 base case and topology/switching.
- Simulation engine and coordinated dispatch.
- Operating modes, faults, and reconnection.
- Load priorities and demand response.
- Rule-based EMS and optimization EMS.
- Optimization algorithms and multi-objective utilities.
- Dynamic frequency behavior.
- Custom networks and reactive power network solve.
- Benchmark reproducibility, metrics, and outputs.

Validation documentation discrepancy:

- `VALIDATION_REPORT.md` is a **Dec 14 snapshot** reporting 44 tests and earlier limitations. It is stale relative to the current `6bbc4c9` codebase and the current 173-test run.
- `README.md` and this report are the primary current sources of usage and architecture documentation.

---

## 15. Current Limitations and Caveats

### 15.1 Modeling limitations

- **Steady-state only for IEEE-33:** AC power flow is solved independently per interval; no transient stability or electromagnetic transients.
- **Optimization EMS network coupling:** Optional `optimization_ac_network_constraints` evaluates each candidate's executed first step through a one-snapshot AC solve and adds convergence, topology, voltage, thermal, and grid-exchange violations to common feasibility. Future horizon steps still use persistence assumptions; AC results remain steady-state, not dynamic stability evidence.
- **Persistence forecasts:** Future horizon demand, renewable availability, and tariffs repeat current values; this is not forecasting or perfect information.
- **No LP/MILP reference:** No deterministic optimal reference solver is implemented.
- **Main optimization EMS variables are limited:** It optimizes can-dispatch setpoints and load shedding; network reconfiguration is a separate finite-candidate optimizer, and conventional generator dispatch variables are absent.
- **Direct network battery storage:** In `PandapowerIEEE33Simulator` and custom network snapshots, battery injection is an AC setpoint; SOC is not advanced between snapshots.
- **STATCOM shunt behavior:** Fixed-Q and Volt-Var shunts scale with $V^2$; voltage-regulation mode is a steady-state PV bus with Q saturation, not converter dynamics.
- **Reconnection logic:** Quasi-static reconnection is a simplified threshold check on explicit measurements; no frequency or synchronization dynamics.
- **Fault modeling:** Branch/bus faults change topology/availability; generator faults disable PV/wind/battery resources; detailed protection and transient behavior are absent.
- **Dynamic frequency model is reduced-order:** Omits voltage/phase-angle dynamics, electrical modes, turbine/governor detail, inverter inner loops, SOC depletion, protection coordination, EMT, and synchronization physics.
- **Synthetic profiles:** Deterministic but not calibrated measured weather, survey, or demand data.
- **Switch reconfiguration:** Scheduled events and an optional finite-candidate optimizer are supported; there is no continuous/hybrid reconfiguration solver, and protection coordination remains absent.
- **Custom network scope:** R/RL/RLC loads and switching profiles are steady-state snapshots, not transient models.
- **Optimizer candidate feasibility:** Infeasible candidates are retained and reported, not silently replaced.
- **SMO-FA:** Explicitly experimental; no referenced published method is bundled.

### 15.2 Engineering constraints

- Python `>=3.12`, with project virtual environment required per repository conventions.
- Heavy backends are dependencies but lazy-imported in CLI paths.
- Benchmark statistics should use repeated independent seeds; paired significance tests require at least 10 paired runs.
- Benchmark metadata records pandapower version, base quantities, and solver settings to support reproducibility claims.
- IEEE-33 line loading is meaningless for the base case unless ratings are overridden because the benchmark uses `max_i_ka = 99999`.

### 15.3 Repository hygiene

- Worktree was clean at commit `6bbc4c9` after this report refresh.
- The earlier `TECHNICAL_REPORT.md` snapshot described `5793379`; this revision updates the header, capabilities, tests, and limitations to the current tree.
