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
