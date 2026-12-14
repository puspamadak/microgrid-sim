# GridTwin Scientific and Software Validation Report

Date: 2026-12-14

## Scope

This report validates the repository implementation against its documented model conventions and regression suite. It covers the standalone EMS optimization model, population-based optimizers, NSGA-II multi-objective optimization, experiment/result aggregation, and the IEEE 33-bus pandapower integration.

## Environment and Benchmark Assumptions

- Python package installed editable in `.venv`.
- Validation command: `.venv/bin/python -m pytest -q`.
- Result: 44 tests passed.
- The IEEE model uses pandapower's standard `case33bw` network with a fresh network instance per simulation.
- Base reference: 10 MVA, 12.66 kV, Newton-Raphson, flat start, 20 iterations, `1e-8` MVA tolerance.
- Unit conventions: kW/kvar/kWh/kV-arh; SOC is a fraction in `[0, 1]`; timestep values are hours.
- Battery sign convention: positive `battery_power_kw` discharges and negative power charges.
- Network battery sign convention: positive GridTwin injection is represented in pandapower as negative storage `p_mw`, as pandapower storage positive power is consumption.
- AC power flow is steady-state and is evaluated independently at each configured snapshot.

## Confirmed Results

### Power balance

The EMS balance is evaluated in kW at every timestep:

`PV used + wind used + battery power + grid import - grid export - net load = 0`

with permitted absolute residual bounded by `balance_tolerance_kw`. The decoded battery sign and load-shedding demand are consistent with this equation.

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
- Minimum/maximum reported loading: 0.000000% and 0.000210366%.

All 44 pytest tests passed, including base-case power flow, three-snapshot DER simulation, voltage/thermal violation reporting, nonconvergence step reporting, reproducible optimizers, EMS constraints, exports, and plots.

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

6. **Voltage and thermal constraints.** Voltage violations and line loading violations are returned at snapshot level. Thermal checks rely on pandapower line `loading_percent` and `max_i_ka`; the original case33bw benchmark supplies `99999` kA, so base loading percentages are not meaningful physical thermal ratings. A line-rating override is copied to the fresh network instance and never written back to the benchmark source.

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
