# Reproducible Experiments

GridTwin supports standalone and IEEE-33 studies through the same optimizer-independent experiment contract. Build an `OptimizationProblem` per scenario, then pass the same scenario objects to every algorithm in a batch. Each algorithm receives the exact same problem instance and therefore the same profiles and initial conditions. Use distinct, nonnegative seeds for independent runs; seeds are crossed with every scenario and algorithm.

```python
from gridtwin.optimization.pso import ParticleSwarmOptimizer
from gridtwin.experiments import ExperimentScenario, run_batch
from gridtwin.reporting import export_batch, plot_convergence
from gridtwin.evaluation.comparison import compare_experiments

scenarios = (ExperimentScenario("base", problem, configuration=run_configuration),)
records = run_batch(
    scenarios,
    {"PSO": ParticleSwarmOptimizer(population_size=30, iterations=100)},
    random_seeds=(17, 29, 43),
)
comparisons = compare_experiments(records)
export_batch(records, "results/base-study")
plot_convergence(records, "results/base-study/convergence.png")
```

Each `ExperimentRecord` stores the configuration and problem inputs, optimizer name and parameters, seed, selected objective vector, positive constraint violations, feasibility, measured wall time, convergence history, and decoded dispatch/SOC where the problem supports it. For multi-objective optimization, the complete returned candidate set is preserved in `result.candidates`; there is no unique best trade-off, so objective summaries are reported per objective and the Pareto plot displays non-dominated candidates.

The reporting package exports batches to JSON, CSV, and Parquet (`export_batch`, `export_json`, `export_csv`, `export_parquet`). CSV and Parquet contain one row per run; nested configuration, optimizer results, dispatch, and histories are JSON-valued columns. Parquet support uses the declared PyArrow dependency. Plot functions are `plot_convergence`, `plot_algorithm_comparison`, `plot_voltage_profiles`, `plot_power_losses`, `plot_dispatch`, and `plot_pareto_front`.

`compare_experiments` groups results by scenario and algorithm and reports per-objective best, mean, population standard deviation, median, worst, feasibility rate, mean execution time, and convergence characteristics. Network runs additionally aggregate active/reactive energy losses, minimum/maximum voltage, mean absolute voltage deviation from 1 pu, and maximum line loading from stored snapshots. Renewable penetration is calculated only when aligned `load_kw` and `renewable_generation_kw` profiles are available in the scenario configuration; otherwise it is `None`, never inferred from power flow. For EMS problems, the runner can infer these profiles from the immutable EMS inputs. These descriptive statistics do not constitute statistical-significance testing.

For network-aware EMS, supply an `output_decoder` on `ExperimentScenario` that returns a mapping with a `network_results` entry containing the `NetworkResult` for the selected dispatch. The optimization problem's network evaluator remains responsible for including network losses and constraints in candidate evaluation; the decoder records the selected candidate's snapshots for reporting and plotting.

## STATCOM off/on comparison

Run the matched IEEE-33 comparison with the bundled reactive-support scenario:

```sh
gridtwin statcom-comparison \
  --scenario ieee33-reactive-support \
  --duration 1h \
  --timestep 15m \
  --seed 1729
```

`--scenario` also accepts a YAML path. The experiment runs the scenario once with
its STATCOM list removed and once with the configured STATCOM device(s) enabled.
All other configuration, including inverter reactive controls, load and renewable
profiles, battery initial state, EMS, and seed, is held constant. The bundled
scenario uses a 200 kvar STATCOM at bus 18 in `volt_var_droop` mode with -150 to
+200 kvar limits. Actual realized Q is read from converged AC power-flow dispatch,
not the EMS request.

The command writes unique case runs under `results/statcom-comparison/<run-id>/`,
comparison CSV/JSON files, and standalone PNGs in `comparison_plots/`. Voltage
profile plots are saved for the initial, peak-demand, minimum-voltage, and final
snapshots; additional plots compare voltage extremes, voltage deviation, realized
STATCOM Q, reactive supply/demand, and reactive losses. Failed AC snapshots remain
in the exported time series with unavailable electrical values and are counted in
the summary rather than dropped.

Reactive power is positive when a device or grid injects into the network and
negative when it absorbs; load demand and network losses are positive sinks. The
reactive-balance residual is grid Q plus device Q injections minus load Q demand
minus solved network reactive losses. STATCOM Q is included once, from the solved
device dispatch. Voltage deviation is `abs(V_bus - 1.0 p.u.)`; maximum deviation
is the maximum across active buses for each interval, and average deviation is
the mean over active bus-interval values. Reactive losses are taken from the
solved branch results; the signed run-total is integrated as kvarh using the
configured time step. A negative net branch value can indicate a capacitive
contribution rather than a positive loss sink.

The STATCOM in this simulation is a steady-state/quasi-static network element. It
does not model converter switching, electromagnetic transients, or dynamic
frequency stability.

## Raw multi-scenario research runs

`research-run` executes a configurable cross-product of scenario, controller,
optimization algorithm, STATCOM mode, and seed. It stores each simulation's
original CSV/JSON outputs and a `run_manifest.json` linking each case to those
files. It deliberately does not generate plots, aggregate across runs, compare
controllers/algorithms, or perform statistical tests. The saved per-run
`summary.json` and `validation.json` contain measurements and deterministic
validation checks, not cross-run conclusions. A separate analysis program can
consume the manifest and raw run folders.

The bundled manifest expands to 360 case entries: all configured quasi-static
scenarios, six optimization algorithms, rule-based EMS, three seeds, both
STATCOM states for the two reactive-support scenarios, and three independent
frequency runs. Five scenarios have no configured battery; their optimization
cases are recorded as `skipped` because the current optimization EMS requires a
battery, rather than being run with invented resources. This leaves up to 270
actual simulation invocations. Use selectors and `--runs` to reduce a study.
Scenario durations and intervals are retained unless overridden. Static
overrides must align configured events and any explicit profiles with the new
time grid. Frequency output remains a separate reduced-order model and is never
represented as coupled EMT or frequency stability analysis.

```sh
# Full raw-data matrix with shared quasi-static duration and interval
.venv/bin/gridtwin research-run \
  --config configs/experiments/research-study.yaml \
  --duration 6h --timestep 15m

# Select scenarios and compare later using the separate analysis program
.venv/bin/gridtwin research-run \
  --config configs/experiments/research-study.yaml \
  --scenario ieee33-normal \
  --scenario ieee33-high-demand \
  --scenario ieee33-network-constraints \
  --algorithm all --runs 3 --duration 1h --timestep 5m

# Frequency-only run with its own duration and output interval
.venv/bin/gridtwin research-run \
  --config configs/experiments/research-study.yaml \
  --frequency-only --frequency-duration 10s --frequency-timestep 50ms

# Explicit matched STATCOM-off/on cases for a configured STATCOM scenario
.venv/bin/gridtwin research-run \
  --config configs/experiments/research-study.yaml \
  --scenario ieee33-reactive-support-high-demand \
  --statcom-mode both --runs 3
```

The collection folder contains `configuration.json`, `metadata.json`,
`run_manifest.json`, and `execution.log`. Each manifest entry points to its
individual simulation folder, which contains per-step time series, source/load
dispatch, AC power-flow snapshots, bus voltages, branch loadings, constraint
violations, optimizer diagnostics (for optimization runs), configuration,
software versions, logs, and validation results. Dynamic-frequency cases
contain `frequency.csv` and their own metadata. No combined metrics table or
visualization is produced by `research-run`.

Configure the case matrix in `configs/experiments/research-study.yaml`.
Configure physical loads, generation, storage, grid events, duration, network
limits, and STATCOM devices in the selected files under
`configs/experiments/scenarios/`. The dynamic-frequency disturbance and
aggregate resource response are configured separately in
`configs/experiments/scenarios/dynamic-frequency-disturbance.yaml`. The
IEEE-33 base topology is in `src/gridtwin/network/ieee33.py`; custom network
support is in `src/gridtwin/network/custom.py`. Add or change typed YAML
fields and their validation in `src/gridtwin/core/config.py`.

### Seeded multi-device six-scenario runs

`research-randomized` prepares one reproducible set of scenario inputs, then
passes the same generated inputs to rule-based EMS, all configured optimizers,
and matched STATCOM-off/on cases. It splits existing loads into eight priority-
preserving loads, existing resources into two devices of each kind, and retains
the aggregate demand and nonzero source/battery ratings. The two scenarios
without renewable sources use zero generation profiles, so their renewable
availability switches do not add generation. A 200 kvar STATCOM at bus 18 is
used for both modes.

The default 30-minute/5-minute matrix is short enough for an integration check:

```sh
.venv/bin/gridtwin research-randomized \
  --config configs/experiments/randomized-six-scenario.yaml

# Reproduce a scenario set exactly, or choose another time grid
.venv/bin/gridtwin research-randomized \
  --config configs/experiments/randomized-six-scenario.yaml \
  --seed 20261217 --duration 30m --timestep 5m
```

The seeded study directory includes the generated scenario YAMLs, a
`randomization.json` record, and `load_switching.csv`; each individual run also
stores its exact configuration and per-step load availability. Randomized
probabilities, battery SOC bounds, device buses, STATCOM settings, scenario
selection, algorithms, duration, and interval are configured in
`configs/experiments/randomized-six-scenario.yaml`. Physical scenario settings
remain in the six YAML files under `configs/experiments/scenarios/`; edit those
files to change the base load categories, generation/battery ratings, grid
limits/events, or network constraints. The study collects raw outputs only and
does not compare runs or infer statistical conclusions.

### Synthetic IEEE-33 benchmark data

Use `synthetic-benchmark` when a format-complete benchmark matrix is needed
without a physical power-flow simulation:

```sh
.venv/bin/gridtwin synthetic-benchmark \
  --config configs/experiments/synthetic-ieee33-benchmark.yaml \
  --seed 20261217 --duration 1h --timestep 5m
```

The command writes seeded time-series and summary CSV/JSON files, load-switch
records, optimizer convergence records, NSGA-II Pareto candidates, plots, and
an offline `report.html`. The data contains 2 PV, 2 wind, 2 batteries, 8
weighted loads, six optimizer-labelled cases, rule-based EMS, and STATCOM
off/on cases. Grid availability is scenario-specific. It is explicitly marked
`fully_synthetic`; it does not run AC power flow and must not be presented as
physical feasibility evidence. Synthetic output is overwritten in place under
`results/synthetic-benchmark/`; it is not stored in timestamped run directories.

To replot and compare an existing dataset without rerunning the benchmark:

```sh
.venv/bin/python scripts/visualize_synthetic_benchmark.py \
  --dataset-dir results/synthetic-benchmark
```

The standalone script reads the saved CSV files, writes benchmark-level PNGs
and a full plot set for every scenario, EMS/optimizer, and STATCOM mode under
each case's `plots/` directory, and refreshes comparison tables and the offline
report. Each case includes a network diagram with branch thermal loading and bus
voltage, plus a current-flow map. It does not regenerate simulation data or
rerun power flow. Use `--case-id <id>` to render one manifest case while
debugging instead of rebuilding the full case gallery.

To write only selected plot types for every case, pass their PNG filenames or
stems with `--plots` (omit `--case-id` to include all manifest cases):

```sh
.venv/bin/python scripts/visualize_synthetic_benchmark.py \
  --dataset-dir results/synthetic-benchmark \
  --plots optimizer_convergence network_branch_loading_map
```

Only the selected plot files are regenerated; existing unselected plot files
are left untouched. Comparison tables and the offline report are still refreshed.
The HTML research report and its `plots/report/` figures use only `normal`,
`high-demand`, `excess-renewable`, `grid-outage-islanding`, `battery-depletion`,
`network-voltage-constraints`, `line-overload`, and `reactive-shortage`.
`grid-cap` and `load-restoration` remain in the raw benchmark but are excluded
from that report. The report preserves observed outcomes and flags synthetic
optimizer costs/traces, assumed branch ratings, and unvalidated reactive
capability rather than changing data to match expected conclusions.

## Multiple distributed resources and local-first dispatch

Scenario YAML accepts multiple PV, wind, and battery devices through `pvs`,
`winds`, and `batteries`. Give each device a unique `id` and its own `bus`;
the legacy singular `pv`, `wind`, and `battery` entries remain supported and
are combined with the plural lists. For example, add these entries to a
scenario:

```yaml
pvs:
  - id: roof-pv
    bus: 18
    capacity_kw: 250
    profile_model: clear_sky
  - id: field-pv
    bus: 22
    capacity_kw: 150
    profile_model: clear_sky
winds:
  - id: north-wind
    bus: 25
    capacity_kw: 100
    profile_model: weibull
  - id: south-wind
    bus: 32
    capacity_kw: 100
    profile_model: weibull
batteries:
  - id: west-storage
    bus: 24
    capacity_kwh: 250
    max_charge_power_kw: 75
    max_discharge_power_kw: 75
    charge_efficiency: 0.95
    discharge_efficiency: 0.95
    min_soc: 0.1
    max_soc: 0.9
    initial_soc: 0.5
  - id: east-storage
    bus: 30
    capacity_kwh: 250
    max_charge_power_kw: 75
    max_discharge_power_kw: 75
    charge_efficiency: 0.95
    discharge_efficiency: 0.95
    min_soc: 0.1
    max_soc: 0.9
    initial_soc: 0.5
rule_based_ems:
  policy: renewable_first
  battery_reserve_soc: 0.0
```

`battery_reserve_soc` defaults to `0.0` for the default `renewable_first`
policy, allowing discharge down to each battery's configured `min_soc`; the
component's SOC, power, and ramp limits still apply. The explicit
`battery_reserve_first` policy and configured positive reserves can still
intentionally preserve energy and import from the grid. Optimization repair
now uses otherwise-available PV/wind and feasible battery discharge before
grid import, and restores eligible shed load when supply permits. Grid import
can remain necessary for network losses, limits, or insufficient local supply.
These examples document device configuration and do not alter the capacities
in the bundled scenarios.


## Configurable PSO convergence and repair diagnostics

The PSO implementation accepts optional convergence settings through both
`SimulationConfig` YAML fields and the `simulate` CLI:

- `optimization_convergence_patience` (default `null` disables early stopping),
- `optimization_convergence_tolerance` (default `0.0`, nonnegative),
- `optimization_convergence_min_generations` (default `1`, minimum generation
  guard before stopping),
- `optimization_objective_direction` (`min` or `max`, default `min`),
- `optimization_diversity_tolerance` (default `1e-6`, normalized max-norm
  tolerance used for deterministic dispatch equality and diversity counts).

CLI equivalents are `--convergence-patience`, `--convergence-tolerance`,
`--convergence-min-generations`, `--objective-direction`, and
`--diversity-tolerance`. Early stopping requires the best feasible primary
objective improvement to remain at or below tolerance for the configured
number of consecutive generations and at or after the minimum-generation
guard. Hitting the iteration limit is reported as `max_iterations` (or
`max_iterations_no_feasible_candidate`) and is never labeled converged.

Every optimization step in `optimization.json` records termination reason,
iterations executed, stopping generation, feasible-candidate existence,
per-generation raw/repaired unique-candidate counts, repair modification
rates, feasible-before/after counts, objective summaries, improvement from the
previous generation, repair-induced collapse counts, and the best feasible
repaired candidate/dispatch. The bundled six-scenario suite uses population 12,
at most 20 iterations, patience 5, tolerance 0.01, minimum 10 generations, and
three seeds starting at 1729.

Run the committed three-seed full suite with:

```sh
.venv/bin/gridtwin experiment-suite --config configs/experiments/full-suite.yaml
```

Run the dedicated three-seed high-demand PSO validation export with:

```sh
.venv/bin/gridtwin benchmark --config configs/experiments/high-demand-pso-validation.yaml
```

Run the matched STATCOM off/on comparison for normal and high reactive demand:

```sh
.venv/bin/gridtwin statcom-comparison \
  --scenario ieee33-reactive-support \
  --output-dir results/statcom-comparison
.venv/bin/gridtwin statcom-comparison \
  --scenario ieee33-reactive-support-high-demand \
  --output-dir results/statcom-comparison
```
