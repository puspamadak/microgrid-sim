# GridTwin Scientific and Software Validation Report

Date: 2026-12-16

## Scope

This report validates the repository implementation against its documented model conventions and regression suite. It covers the standalone EMS optimization model, population-based optimizers, NSGA-II multi-objective optimization, experiment/result aggregation, and the IEEE 33-bus pandapower integration.

## Environment and Benchmark Assumptions

- Python package installed editable in `.venv`.
- Validation command: `.venv/bin/pytest -q`.
- Pre-change baseline on `fa809e0`: 215 tests passed in 509.73 seconds. Final
  post-change validation is recorded in the experiment-suite section below.
- The IEEE model uses pandapower's standard `case33bw` network with a fresh network instance per simulation.
- Base reference: 10 MVA, 12.66 kV, Newton-Raphson, flat start, 20 iterations, `1e-8` MVA tolerance.
- Unit conventions: kW/kvar/kWh/kV-arh; SOC is a fraction in `[0, 1]`; timestep values are hours.
- Battery sign convention: positive `battery_power_kw` discharges and negative power charges.
- Network battery sign convention: positive GridTwin injection is represented in pandapower as negative storage `p_mw`, as pandapower storage positive power is consumption.
- AC power flow is steady-state and is evaluated independently at each configured snapshot.

## Initial Capability Audit

| Capability | State before this task |
|---|---|
| Component models, deterministic simulation engine, EMS controllers, optimizer algorithms | Implemented and covered by existing tests |
| IEEE-33 AC snapshots and voltage/thermal reporting | Implemented and tested; source benchmark line ratings are placeholders |
| Single-scenario simulation and matched-controller benchmark | Implemented; failures preserved, but no multi-scenario suite/resume orchestration |
| Existing result summaries, CSV/JSON exports and per-run plots | Implemented; useful but not a common experiment-suite schema |
| Frequency response | Separate reduced-order simulator and plots; not validated by steady-state AC results |
| Six standardized scenarios and full-suite manifest | Partial; no complete standardized IEEE-33 scenario set or suite manifest |
| Reusable six-scenario orchestration, safe resume, and cross-controller aggregation | Missing |
| Normalized per-run network/load/dispatch exports and offline suite report | Missing |
| Islanded AC power-flow operation, dynamic frequency stability from AC snapshots, validated conductor ratings | Outside current model scope / scientifically unsupported |

## Experiment Suite Validation

The committed one-seed smoke manifest ran all six scenarios with both EMS controllers
using `.venv/bin/gridtwin experiment-suite --config
/tmp/gridtwin-suite-smoke-043x15td/full-suite.yaml`. It produced 12 run records with
zero execution failures, eight physically/network-infeasible runs, and four runs whose
thermal assessment is incomplete because they use the benchmark's placeholder branch
ratings. The suite report included the separate reduced-order frequency run, which
completed with a 49.8234 Hz nadir and no frequency-limit violation. All required
per-run artifacts were present; all 23 per-run plots were generated, and the HTML
report embedded its images without external URLs.

The battery-depletion scenario was reconfigured so a non-interruptible 200 kW load
exceeds the 180 kW grid import cap. In its dedicated one-seed run, both controllers
reached the 0.20 minimum SOC; unmet demand remained recorded (63.08 kWh for rule-based
and 72.30 kWh for optimization). This verifies reserve depletion but also records the
resulting infeasibility rather than hiding it.

The islanding scenario's EMS grid-availability events and grid-forming battery are
represented, but its AC snapshots remain diagnostic: the IEEE-33 solver does not
reconfigure the slack bus for islanded operation. Islanding runs report active/reactive
shortages and cannot be interpreted as validated islanded AC solutions. The network
constraints scenario reports undervoltage against its explicit 0.95 pu sensitivity
bound; its 0.15 kA branch values are screening assumptions, not validated ampacities.

Validation commands completed so far:

- `.venv/bin/pytest -q`: 219 passed, 0 failed, 0 skipped in 715.49 seconds.
- `.venv/bin/pytest -q tests/integration/test_experiment_suite.py tests/integration/test_simulation_cli.py`:
  17 passed in 415.11 seconds.
- `.venv/bin/pytest -q tests/integration/test_benchmark_cli.py tests/integration/test_dispatch_network_consistency.py tests/integration/test_reactive_power_network.py`:
  15 passed in 332.80 seconds.
- `.venv/bin/pytest -q tests/integration/test_simulation_cli.py tests/benchmark/test_ieee33.py tests/integration/test_custom_network.py`:
  33 passed in 265.59 seconds.
- `.venv/bin/pytest -q tests/integration/test_experiment_suite.py::test_suite_preserves_failures_and_retries_them_on_resume`:
  1 passed in 65.08 seconds after extending failure capture to `TypeError`/`KeyError`.
- `.venv/bin/python -m compileall -q src/gridtwin tests` and `git diff --check`: passed.
- Ruff was unavailable at `.venv/bin/ruff`.

The committed two-seed configuration was executed with
`.venv/bin/gridtwin experiment-suite --config configs/experiments/full-suite.yaml`.
Suite `20261216T175620504734Z-71cae8ae` completed in 1,055.7 seconds and produced all
24 scenario/controller/seed run records plus the frequency run. Execution failures:
0. Feasibility classifications: 16 physically/network-infeasible and 8
assessment-incomplete because those runs do not have valid thermal ratings.
`completed_run_count` is 0 because that count means feasible and fully assessed, not
that run execution failed. All AC power-flow
snapshots converged (100%); minimum observed voltage was 0.85450 pu. The four runs with
explicit branch ratings had a maximum loading of 74.69% and no thermal overload; the
network-constraints scenarios were infeasible on voltage limits. The islanding runs
remain diagnostic for the AC-model reason described above.

| Scenario | Rule-based (2 seeds) | Optimization (2 seeds) |
|---|---|---|
| `ieee33-normal` | Assessment incomplete | Infeasible |
| `ieee33-excess-renewable` | Assessment incomplete | Assessment incomplete |
| `ieee33-high-demand` | Assessment incomplete | Infeasible |
| `ieee33-grid-outage-islanding` | Infeasible | Infeasible |
| `ieee33-battery-depletion` | Infeasible | Infeasible |
| `ieee33-network-constraints` | Infeasible | Infeasible |

All four battery-depletion runs (two seeds, two controllers) reached the configured
0.20 minimum SOC. Unserved energy was 63.08 kWh for each rule-based run and 72.30–72.63
kWh for optimization runs. The separate frequency result completed with a 49.8234 Hz
nadir, maximum absolute RoCoF of 0.03918 Hz/s, and no time outside its 49.5–50.5 Hz
limits; no settling time was reported.

The final suite report is at `results/experiment_suite/report.html`, with
`results/experiment_suite/suite_summary.json` as the latest machine-readable summary.
The unique raw run is under
`results/experiment_suite/20261216T175620504734Z-71cae8ae/`. The report is 45,533,724
bytes with 568 embedded images and no external resource URLs; all 24 runs contain the
12 required result artifacts and 23 per-run plots. The source-dispatch active balance
identity, including network losses, was checked across 288 exported timesteps with
maximum identity error below `5e-13` kW. Suite metadata records engine commit
`cd9bf78e0d8790f2dc39890077bda47d915bf61d`; later commits only clarified report
assumptions and convergence-plot legends.

The final convergence plot was regenerated after limiting its legend to one entry per
scenario, avoiding an overcrowded legend in the repeated-seed report.

## Confirmed Results

### Power balance

The EMS balance is evaluated in kW at every timestep before network losses are added:

`PV used + wind used + conventional generation + battery power + grid import - grid export - served load = 0`

with permitted absolute residual bounded by `balance_tolerance_kw`. The decoded battery sign and load-shedding demand are consistent with this equation.

At an AC snapshot, the exported physical balance also includes active network losses:

`PV + wind + conventional generation + battery + grid exchange - served load - P_loss = residual`

The reactive snapshot residual similarly includes reactive DER/STATCOM output, served
load reactive demand, and `Q_loss`. The active identity was independently checked
against all exported suite timesteps.

### Battery SOC dynamics

For interval length `dt` in hours and capacity `C` in kWh:

- Charging: `SOC[t+1] = SOC[t] - P_charge * dt * eta_charge / C`.
- Discharging: `SOC[t+1] = SOC[t] - P_discharge * dt / (eta_discharge * C)`.

These equations match the documented README convention and pass efficiency, bound, and trajectory tests. Independent checks with 10 kWh capacity, 1-hour timestep, 2 kW charge/discharge, and efficiencies 0.90/0.80 produced SOC values of 0.68 and 0.25 from an initial 0.50 SOC.

### Charge/discharge efficiency

Charging stores less than the grid-side charge power according to charge efficiency. Discharging removes grid-deliverable kWh at a larger capacity loss according to discharge efficiency. Simultaneous charge and discharge is excluded by the signed battery variable and by its physical decode.

### Renewable generation limits

PV and wind used powers are bounded to their available profiles. Curtailment is computed as availability minus usage and contributes to cost and the multi-objective curtailment kWh objective.

### Grid operating limits

Grid import and export values have configured nonnegative bounds. Islanded EMS mode sets both grid bounds and variables to zero. Import and export cannot be simultaneously positive.

### Battery and load constraints

Battery power is bounded by separate charge/discharge limits. SOC is constrained after every timestep. Load shedding is bounded by priority demand, and priority fractions enforce no greater shedding fraction for lower-priority loads.

### IEEE-33 AC power flow

The base case converged and reproduced the repository's documented reference values:

- 33 buses.
- 37 line records; 32 in service and 5 normally open.
- Active losses: 202.6771 kW.
- Reactive losses: 135.1410 kvar.
- Minimum voltage: 0.913090 pu.
- Maximum voltage: 1.000000 pu.
- The benchmark's `99999 kA` branch values are placeholders; the resulting loading
  percentages are not physical thermal evidence and are not reported as feasibility.

The historical 44-test count in the prior version of this report is superseded by the
current full-suite results recorded below.

### Optimization feasibility

GridTwin uses `<= 0` inequality constraints. Feasibility is true exactly when all constraint values are nonpositive. Aggregated positive constraint violations are summed for ranking and Pareto dominance. Bounds are validated before problem evaluation. No infeasible run is filtered out by the experiment runner: every optimizer run is returned as an `ExperimentRecord`, and the record retains the selected candidate, signed violations, and the feasible flag.

For multi-objective problems, feasible candidates dominate infeasible candidates. If no candidate is feasible, constrained Pareto/front logic selects the minimum summed violation and then non-dominated objective trade-offs.

### Algorithm reproducibility

Algorithms use NumPy's `default_rng(seed)` or pymoo's seeded NSGA-II implementation. Regression tests verify identical candidate sets for repeated fixed seeds, deterministic benchmark results, and repeated EMS and NSGA-II runs.

Runtime is wall-clock data and is not reproducible; candidate decisions, objectives, constraints, histories, and seed fields are.

### Result consistency

Experiment records preserve configuration, problem inputs, algorithm parameters, seed, objective values, positive constraint violations, feasibility, runtime, convergence history, dispatch/SOC, and network data when supplied. Network summaries use stored snapshots and require aligned profiles for renewable penetration. JSON/CSV/Parquet exports and plots are covered by the regression suite.

## Limitation and Finding Audit

No confirmed incorrect sign convention, battery energy update, double-counting defect, objective formula defect, invalid basic penalty convention, or benchmark data modification was found in the reviewed implementation.

The following unresolved limitations require caller or future-model validation:

1. **Standalone simulator implementation.** `MicrogridInput`, `SimulationResult`, and `MicrogridSimulator` define an interface, but no concrete standalone `MicrogridSimulator` implementation is present in the current package. The EMS optimizer is the implemented standalone energy-management path.

2. **Reactive power constraints.** STATCOM devices are modeled as fixed-Q positive injections. The network implementation does not enforce STATCOM or bus reactive-generation ratings and does not model voltage-regulated or dynamic STATCOM behavior. Explicit reactive constraints and hardware ratings are therefore unresolved.

3. **Islanded AC operation.** EMS mode can set grid exchange bounds to zero. The IEEE pandapower module has no islanded-network operating mode, slack-generator disconnection, island reconfiguration, or islanded post-fault stability model.

4. **Network battery SOC.** IEEE network battery profiles are steady-state AC injections. SOC is not advanced between network snapshots and battery efficiency is not applied in pandapower's network model. Any network optimization combining dispatch, SOC, and AC power flow must supply a documented coupled evaluator.

5. **Renewable DER limits.** PV and wind profiles are applied as positive active sags/generation bounds. The implementation does not model inverter P/Q capability curves, curtailment ramp rates, or per-inverter apparent-power limits.

6. **Voltage and thermal constraints.** Voltage violations are returned at snapshot level. Branch currents are taken from the solved AC results at both terminals; the reported magnitude is the larger terminal current. Thermal loading uses the measured current divided by a validated rating, and overloads are emitted only where that rating is available. The original case33bw benchmark supplies `99999` kA placeholders, so they cannot support thermal feasibility claims. Missing, non-finite, non-positive, and sentinel ratings leave loading unavailable and do not classify a line as safe or overloaded. A line-rating override is copied to the fresh network instance and never written back to the benchmark source. Explicit screening values remain assumptions unless supported by documented equipment data.

7. **Grid active import/export.** The standalone EMS interface has grid limits. The IEEE network module has no explicit active grid-import/export objective or substation thermal/reactive limit; its unconverged and snapshot-violation behavior is the available operating validation.

8. **Network losses and objective use.** Line losses are counted once in snapshot totals, then summed with timestep duration for kWh summaries. EMS operating cost does not simultaneously add network losses unless the caller-supplied multi-objective evaluator does so explicitly. This separation prevents silent loss double counting, but the caller remains responsible for linking network loss to cost where required.

9. **Penalty and priority semantics.** EMS shedding penalties are caller-specified, and priority constraints establish proportional shedding order, not a validated emergency policy. Penalty scale and load-criticality economics require a case-specific review.

10. **Steady-state scope.** No transient stability, frequency/droop dynamics, switching transients, protection coordination, harmonic, inertia, converter, or short-circuit behavior is modeled.

11. **AC power-flow coverage.** Convergence is checked separately for each snapshot. Pandapower converged on all tested benchmark snapshots. A converged solution can still violate voltage or thermal constraints. Other line outages, weak buses, ill-conditioned settings, or larger perturbations may require sensitivity, continuation, or alternative-solver validation.

12. **Statistical claims.** Experiment summaries report feasibility rates and descriptive population statistics. They do not establish statistical significance or convergence to a global optimum. Benchmark performance is not an industrial benchmark or hardware guarantee.

## Areas Requiring Experimental or Hardware Validation

- Battery efficiency at operating temperature, C-rate, aging state, and partial charge/discharge states.
- Battery SOC sensor calibration and coulombic-counting error accumulation.
- Grid import/export metering sign conventions and anti-islanding protection.
- Actual PV/wind forecast uncertainty and inverter reactive capability.
- STATCOM dynamic response, Q limits, and voltage-control droop.
- Real line conductor ampacity, ambient derating, cable configuration, and protection settings.
- Field bus voltage and branch thermal limits under actual load and DER profiles.
- Island formation, black start, frequency stability, unbalanced operation, and inverter synchronization.
- Protection selectivity and loss of communication behavior.
- Solver/measurement uncertainty and end-to-end closed-loop dispatch behavior.

## Benchmark Data Modification Statement

No IEEE benchmark network data was modified. The base case used the unmodified pandapower `case33bw` network. Thermal line-rating overrides from `IEEE33Config.line_ratings_ka` are applied only to the fresh per-simulation network copy and are not written back to the benchmark source.
