# Recommended Report for the Actual IEEE-33 Simulation Suite

## Purpose and evidence boundary

This report plan is based on the suite at
`results/actual-simulation/20261219T052819759570Z-954bcbba/` and the requested
research questions: compare EMS strategies across the eight scenarios, quantify
STATCOM impact, examine source usage, and assess whether shedding is
priority-aware.

The current run is a useful first physical-simulation result, but it does not yet
cover the full requested comparison:

| Item | Available in this run |
|---|---|
| Scenarios | Eight configured scenarios |
| EMS cases | Rule-based and one optimization configuration, using PSO |
| STATCOM | Enabled in the physical template; no matched STATCOM-off runs |
| Random seeds | One seed (`20261217`) |
| Run attempts | 16: 8 completed, 7 infeasible, 1 failed |
| Failure | Optimization run in grid-outage/islanding failed with `wind generation_kw must be nonnegative` |
| Report artifacts | 16 suite-level plots and 419 per-run plots; the HTML report embeds 435 images |

Consequently, the current output can support a **rule-based versus PSO**
comparison for this seed, with infeasible and failed outcomes reported
explicitly. It cannot support claims comparing GA, FA, GWO, NSGA-II, or SMO-FA,
nor can it quantify STATCOM's on/off effect. Do not treat absent runs as zero or
quietly omit infeasible/failed attempts.

The suite's source profiles and branch ratings originate from the synthetic
dataset. Describe the results as physical-model simulations driven by those
inputs, not as measured field data. IEEE-33 AC results are steady-state
snapshots; islanding results do not establish frequency stability or validated
islanded dynamics.

## Main research questions

1. How do EMS strategies trade off cost, served load, renewable use, battery
   energy, and network feasibility in each operating scenario?
2. How much does enabling a STATCOM change voltage quality, reactive losses,
   violations, and load service for the *same* scenario and EMS?
3. Does the EMS protect higher-priority loads during involuntary shedding?

Keep the scenario as an explicit comparison dimension. Avoid a single grand
average across normal operation, islanding, battery depletion, and network
stress: these conditions are not interchangeable.

## Recommended figures

Use multi-panel figures and small multiples to keep the main report readable.
Target roughly 25–30 main figures; place full-resolution per-run plots,
additional time steps, and detailed branch/load tables in supplementary
material.

### Cross-scenario figures

| Figure | Recommended content | Why it matters |
|---|---|---|
| Run-status and feasibility matrix | Scenario × EMS × STATCOM mode, with completed, infeasible, failed, and assessment-incomplete states distinguished | Makes data completeness and feasibility visible before ranking performance |
| Scenario performance dashboard | Separate heatmaps/panels for cost, weighted unserved energy, renewable utilization, grid import, battery throughput, voltage deviation, and network losses | Reveals scenario-specific trade-offs without combining incompatible units |
| Source-energy comparison | Per-scenario stacked bars for PV used, wind used, grid import, battery discharge, and served load; show export, charging, curtailment, and losses separately | Answers where energy came from and how it was used; prevents charging/export from being hidden in a net total |
| Cost versus service trade-off | Cost against unserved and weighted-unserved energy, faceted by scenario; identify EMS, algorithm, and STATCOM mode | Shows whether lower cost was obtained by sacrificing service |
| Feasibility and constraint summary | Voltage and thermal violation intervals/durations, AC convergence, balance residuals, and run status by case | Separates “low objective” from physically feasible operation |
| Priority-aware shedding | Per-load priority weight versus involuntary shed fraction, plus ranked demand/unserved-energy bars | Directly tests whether low-priority loads were shed more |
| Paired STATCOM impact | Heatmap of on-minus-off change by scenario and EMS for voltage deviation, losses, violations, and unserved energy | Quantifies the STATCOM effect rather than comparing unmatched runs |
| Optimization efficiency | Runtime, evaluations, feasible-candidate rate, final objective, and convergence for each optimizer | Compares computational effort and solution quality together |

For source use, show both time-series dispatch in selected scenarios and a
scenario-level energy summary. Integrate power over each time step to obtain
kWh. Keep grid import/export and battery charge/discharge as distinct
directions; avoid presenting a net source total that hides them.

### Scenario-specific figures

| Scenario | Main figures to include | Existing run-level artifacts to reuse |
|---|---|---|
| **Normal** | Dispatch/source mix over time; battery SOC; 33-bus voltage profile with acceptable range | `source_generation_mix.png`, `grid_import_export.png`, `battery_soc.png`, `bus_voltage_profiles.png` |
| **High demand** | Demand versus available supply; served/unserved load by priority; battery SOC and recovery trajectory | `demand_served.png`, `per_load_shedding.png`, `weighted_unserved_by_load.png`, `battery_soc.png`, `demand_response_recovery.png` |
| **Excess renewable** | PV/wind availability versus use and curtailment; battery charging/SOC; voltage during surplus | `renewable_availability_utilization.png`, `curtailment_unserved.png`, `battery_charge_discharge.png`, `bus_voltage_profiles.png` |
| **Grid outage / islanding** | Grid-availability transition with grid exchange and source dispatch; per-load served/unserved energy; battery SOC and balance/violation timeline | `grid_import_export.png`, `source_generation_mix.png`, `per_load_shedding.png`, `power_balance.png`, `constraint_violations.png` |
| **Battery depletion** | SOC and charge/discharge limits; supply-demand deficit with involuntary shedding; grid import | `battery_soc.png`, `battery_charge_discharge.png`, `per_load_shedding.png`, `grid_import_export.png` |
| **Network voltage constraints** | Bus-voltage heatmap/profile with limits; min/max voltage and violation duration over time; STATCOM reactive output in a paired comparison | `bus_voltage_heatmap.png`, `bus_voltage_profiles.png`, `voltage_selected_snapshots.png`, `reactive_power_dispatch.png`, `constraint_violations.png` |
| **Line overload** | Branch-by-time loading heatmap using valid ratings; maximum current/loading and overload duration; losses before/after dispatch intervention | `branch_loading.png`, `branch_currents.png`, `maximum_line_loading.png`, `network_losses.png` |
| **Reactive shortage** | Reactive demand/supply and residual; STATCOM Q output against rating; voltage and active load service | `reactive_power_dispatch.png`, `bus_voltage_profiles.png`, `constraint_violations.png`, `per_load_served_fraction.png` |

Use the *same axes, limits, and color scales* when comparing EMSs or STATCOM
modes. Show voltage limits and branch ratings on the figures. Do not interpret
branch loading percentages for branches without valid ratings; the ratings in
this dataset are study assumptions, not verified conductor ampacities.

### Priority-load evidence

Make load priority a primary result, not a single aggregate footnote:

1. Plot each load's priority weight against its involuntary unserved-energy
   fraction, with one panel per scenario and separate markers for EMS/mode.
2. Add a ranked horizontal bar chart of demanded, served, and involuntarily
   unserved energy for each load. Label the priority weight and load category.
3. Include a compact table with requested energy, served energy, involuntary
   unserved energy, shed fraction, weighted unserved energy, and interruption
   duration per load.
4. Report demand-response reduction, deferred/recovered/unrecovered energy, and
   compensation separately from involuntary load shedding.
5. Summarize the trend across seeds and scenarios; show exceptions rather than
   implying strict monotonicity if the data do not support it.

For the present run, nonzero shedding appears in the rule-based
grid-outage/islanding case. The observed involuntary shed fractions are about
35% for the two priority-12 hospitals, 42–57% for priority-6–7 industrial
loads, 68% for the priority-4.5 commercial load, and 59–66% for the
priority-2–2.5 residential loads. This supports broad protection of critical
loads, but not a strict ordering at every priority: the priority-4.5 commercial
load was shed slightly more than one residential load, and the lowest-priority
residential load was shed less than the commercial load. Present this as
scenario-specific evidence, not proof of a universal monotonic rule. The
islanding AC results also carry the model limitations above.

Use the run-level `load_results.csv` fields for this analysis, especially
`priority_weight`, `requested_active_power_kw`,
`involuntary_unserved_energy_kwh`, `weighted_unserved_energy_kwh`, and the
demand-response/deferred-energy fields. The framework's weighted unserved
energy is priority-weighted; give its unit/definition in the methods and do not
label it as ordinary unweighted kWh.

## Recommended tables

1. Scenario definitions, source-data mapping, disturbance interval, and
   operating limits.
2. EMS/optimizer configuration, objective, search budget, seed, and STATCOM
   mode.
3. Run inventory/status and feasibility by scenario, EMS, and mode.
4. Per-scenario energy-management results: demand, served/unserved energy,
   weighted unserved energy, renewable use/curtailment, grid import/export,
   battery charge/discharge/SOC, and cost.
5. Per-scenario network results: minimum/maximum voltage, mean voltage
   deviation, active/reactive losses, maximum current, maximum valid loading,
   voltage/thermal violations, balance residuals, and AC convergence.
6. Per-load priority and shedding results, with demand response separated.
7. Paired STATCOM deltas by scenario and EMS, including the metric direction
   and whether a change is beneficial.
8. Optimization performance: runtime, evaluation count, feasibility rate,
   constraint violations, and termination/convergence information.
9. NSGA-II Pareto summary: front size and hypervolume, only after actual
   NSGA-II runs are available; explain its multi-objective formulation
   separately from single-objective optimizers.
10. Multi-seed uncertainty and paired statistical comparisons once repeated
    runs are available.

In the STATCOM table use
`Delta M = M_on - M_off` for matched cases. A negative delta is favorable for
lower-is-better metrics such as voltage deviation, losses, and unserved energy;
a positive delta is favorable for higher-is-better metrics such as served
energy and renewable utilization. Report reactive power output/capability
alongside the impacts. Do not assume STATCOM directly reduces active-energy
shortage or battery throughput.

## Minimum additional runs for the intended comparison

The requested design is eight scenarios × seven strategies (rule-based plus
six optimizers) × two STATCOM modes = 112 matched cases per seed. The current
suite provides only 16 attempts for one seed, with one optimizer configured
(PSO) and STATCOM on. Before making algorithm or STATCOM claims:

- Add matched STATCOM-off cases while preserving the same scenario profiles,
  load priorities, ratings, seed, and solver settings.
- Run all requested algorithms under the same budgets where objectives are
  comparable. Document NSGA-II's multi-objective objective separately.
- Use repeated independent seeds; report means and uncertainty (for example,
  confidence intervals) and paired on/off differences. A single seed is
  descriptive, not evidence of statistical significance.
- Resolve or explicitly retain the islanding optimization failure; do not
  convert the failed result into a zero-valued metric.
- Keep infeasible cases in the feasibility accounting and explain their
  constraint violations. Do not rank only the completed cases without
  disclosing exclusions.
- Only report Pareto-front size and hypervolume for runs that actually produce
  NSGA-II front data; do not transfer synthetic-benchmark values to this
  physical-model result.

## Suggested report flow

1. Research questions, model boundary, input provenance, and caveats.
2. Scenario and EMS configuration table; run-status matrix.
3. Scenario-wise dispatch and service evidence, emphasizing each scenario's
   distinct purpose.
4. Cross-scenario trade-offs, keeping results separated by scenario.
5. Priority-aware shedding and demand-response results.
6. Paired STATCOM on/off results and reactive support evidence.
7. Optimization convergence, runtime, feasibility, and Pareto results where
   available.
8. Limitations, reproducibility details, and supplementary plots/tables.

Use the existing HTML report's aggregate comparisons as a starting point, not
as a substitute for the missing STATCOM-off and additional-algorithm cases.
The full per-run plot collection is best placed in an appendix or companion
artifact; select the figures above for the main narrative.
