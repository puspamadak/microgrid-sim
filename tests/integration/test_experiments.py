from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Sequence

import pytest

from gridtwin.optimization.base import Optimizer
from gridtwin.experiments import ExperimentScenario, run_batch
from gridtwin.experiments.runner import ExperimentRecord, run_experiment
from gridtwin.evaluation.network_metrics import summarize_network_result
from gridtwin.network.ieee33 import (
    BusResult,
    LineResult,
    NetworkResult,
    PowerFlowSnapshot,
)
from gridtwin.optimization.problem import (
    CandidateSolution,
    ConvergenceRecord,
    Evaluation,
    OptimizationProblem,
    OptimizationResult,
)
from gridtwin.reporting.export import export_batch
from gridtwin.reporting.plots import (
    plot_algorithm_comparison,
    plot_convergence,
    plot_dispatch,
    plot_pareto_front,
    plot_power_losses,
    plot_voltage_profiles,
)
from gridtwin.evaluation.comparison import compare_experiments


@dataclass(frozen=True)
class ScalarProblem:
    @property
    def dimension(self) -> int:
        return 1

    @property
    def bounds(self) -> tuple[tuple[float, ...], tuple[float, ...]]:
        return ((0.0,), (1.0,))

    def evaluate(self, decision: Sequence[float]) -> Evaluation:
        return Evaluation((decision[0],), (decision[0] - 0.8,))


@dataclass(frozen=True)
class FixedOptimizer:
    decision: float
    seen_problems: list[OptimizationProblem]

    def optimize(self, problem: OptimizationProblem, random_seed: int) -> OptimizationResult:
        self.seen_problems.append(problem)
        decision = (self.decision,)
        candidate = CandidateSolution(decision, problem.evaluate(decision))
        history = (
            ConvergenceRecord(0, 1, 1, int(candidate.evaluation.feasible), (self.decision,), 0.0),
            ConvergenceRecord(1, 2, 1, int(candidate.evaluation.feasible), (self.decision,), 0.0),
        )
        return OptimizationResult((candidate,), 2, 0.01, random_seed, history)


def test_batch_crosses_scenarios_algorithms_and_unique_seeds() -> None:
    scenario_problem = ScalarProblem()
    scenario = ExperimentScenario("base", scenario_problem, {"profile": [1, 2]})
    seen: list[OptimizationProblem] = []
    algorithms: dict[str, Optimizer] = {
        "left": FixedOptimizer(0.2, seen),
        "right": FixedOptimizer(0.3, seen),
    }

    records = run_batch((scenario,), algorithms, (7, 11))

    assert len(records) == 4
    assert all(problem is scenario_problem for problem in seen)
    assert {(record.algorithm, record.random_seed) for record in records} == {
        (algorithm, seed) for algorithm in algorithms for seed in (7, 11)
    }
    assert all(
        record.configuration == {"profile": [1, 2], "problem_type": "ScalarProblem"}
        for record in records
    )
    assert all(record.algorithm_parameters["decision"] in (0.2, 0.3) for record in records)
    assert records[0].constraint_violations == ()
    assert records[0].feasible
    assert records[0].execution_time_seconds >= 0
    assert len(records[0].convergence_history) == 2


def test_comparison_reports_per_objective_statistics_and_convergence() -> None:
    optimizer = FixedOptimizer(0.2, [])
    records = [
        run_experiment("scenario", ScalarProblem(), optimizer, seed)
        for seed in (1, 2, 3)
    ]
    values = (0.2, 0.4, 0.6)
    records = [
        ExperimentRecord(
            name=record.name,
            random_seed=record.random_seed,
            result=record.result,
            algorithm="fixed",
            objective_values=(values[index],),
            feasible=True,
            execution_time_seconds=0.5,
            convergence_history=record.convergence_history,
        )
        for index, record in enumerate(records)
    ]

    comparison = compare_experiments(records)[0]

    assert comparison.run_count == 3
    assert comparison.objectives[0].best == 0.2
    assert comparison.objectives[0].median == 0.4
    assert comparison.objectives[0].worst == 0.6
    assert comparison.objectives[0].standard_deviation == pytest.approx(0.1632993162)
    assert comparison.feasibility_rate == 1.0
    assert comparison.mean_execution_time_seconds == 0.5
    assert comparison.convergence.mean_generation_to_final_best == 0


def test_network_metrics_require_profiles_for_renewable_penetration() -> None:
    network = NetworkResult(
        bus_voltage_pu=(0.98,),
        total_losses_kw=3.0,
        constraint_violations=(),
        snapshots=(
            PowerFlowSnapshot(
                step=0,
                buses=(BusResult(1, 0.98, 0.0), BusResult(2, 1.02, 0.0)),
                lines=(LineResult(1, 1, 2, True, 3.0, 1.0, 70.0),),
                total_active_losses_kw=3.0,
                total_reactive_losses_kvar=1.0,
                constraint_violations=(),
            ),
            PowerFlowSnapshot(
                step=1,
                buses=(BusResult(1, 0.97, 0.0), BusResult(2, 1.01, 0.0)),
                lines=(LineResult(1, 1, 2, True, 2.0, 0.5, 80.0),),
                total_active_losses_kw=2.0,
                total_reactive_losses_kvar=0.5,
                constraint_violations=(),
            ),
        ),
    )

    metrics = summarize_network_result(
        network,
        0.5,
        load_kw=(10.0, 10.0),
        renewable_generation_kw=(4.0, 6.0),
    )

    assert metrics.active_power_losses_kwh == 2.5
    assert metrics.reactive_power_losses_kvarh == 0.75
    assert metrics.minimum_voltage_pu == 0.97
    assert metrics.maximum_voltage_pu == 1.02
    assert metrics.voltage_deviation_pu == pytest.approx(0.02)
    assert metrics.maximum_line_loading_percent == 80.0
    assert metrics.renewable_penetration == pytest.approx(0.5)
    assert summarize_network_result(network, 0.5).renewable_penetration is None

    record = run_experiment(
        "network-case",
        ScalarProblem(),
        FixedOptimizer(0.2, []),
        3,
        configuration={
            "timestep_hours": 0.5,
            "load_kw": (10.0, 10.0),
            "renewable_generation_kw": (4.0, 6.0),
        },
        output_decoder=lambda _: {"network_results": network},
    )
    assert record.network_metrics["active_power_losses_kwh"] == 2.5
    assert record.network_metrics["renewable_penetration"] == pytest.approx(0.5)


def test_batch_export_writes_json_csv_and_parquet(tmp_path: Path) -> None:
    record = run_experiment("scenario", ScalarProblem(), FixedOptimizer(0.2, []), 9)

    paths = export_batch((record,), tmp_path)

    assert set(paths) == {"json", "csv", "parquet"}
    assert all(path.is_file() for path in paths.values())
    assert '"random_seed": 9' in paths["json"].read_text(encoding="utf-8")


def test_experiment_plots_accept_recorded_outputs() -> None:
    import matplotlib.pyplot as plt

    base = run_experiment("scenario", ScalarProblem(), FixedOptimizer(0.2, []), 9)
    network = NetworkResult(
        bus_voltage_pu=(0.98,),
        total_losses_kw=3.0,
        constraint_violations=(),
        snapshots=(
            PowerFlowSnapshot(
                0,
                (BusResult(1, 0.98, 0.0), BusResult(2, 1.02, 0.0)),
                (LineResult(1, 1, 2, True, 3.0, 1.0, 70.0),),
                3.0,
                1.0,
                (),
            ),
        ),
    )
    network_record = run_experiment(
        "network",
        ScalarProblem(),
        FixedOptimizer(0.2, []),
        9,
        output_decoder=lambda _: {"network_results": network},
    )
    dispatch_record = replace(
        base,
        energy_dispatch={"pv_used_kw": (1.0, 2.0), "battery_power_kw": (0.0, -1.0)},
        battery_soc_history=(0.5, 0.55, 0.6),
    )
    pareto_candidates = tuple(
        CandidateSolution((float(index),), Evaluation(objectives))
        for index, objectives in enumerate(((1.0, 3.0), (2.0, 2.0), (3.0, 1.0)))
    )
    pareto_record = replace(
        base,
        result=OptimizationResult(pareto_candidates, 3, 0.01, 9),
        algorithm="pareto",
    )

    figures = (
        plot_convergence((base,)),
        plot_algorithm_comparison((base,)),
        plot_voltage_profiles((network_record,)),
        plot_power_losses((network_record,)),
        plot_dispatch(dispatch_record),
        plot_pareto_front((pareto_record,)),
    )
    assert all(figure.axes for figure in figures)
    for figure in figures:
        plt.close(figure)
