from __future__ import annotations

import math

import numpy as np
import pytest

from gridtwin.optimization import (
    ExperimentalSMOFA,
    FireflyAlgorithm,
    GeneticAlgorithm,
    GreyWolfOptimizer,
    NSGAII,
    ParticleSwarmOptimizer,
)
from gridtwin.optimization.firefly import firefly_update
from gridtwin.optimization.ga import polynomial_mutation, sbx_crossover
from gridtwin.optimization.gwo import gwo_leader_position
from gridtwin.optimization.pso import update_pso_velocity
from gridtwin.ems.optimizer_controller import (
    EMSNetworkMetrics,
    EMSOptimizationInputs,
    EMSOptimizationProblem,
    MultiObjectiveEMSOptimizationProblem,
)
from gridtwin.components.battery import BatterySpec
from gridtwin.optimization.framework import (
    DecisionVariable,
    FunctionalConstraint,
    FunctionalObjective,
    VectorOptimizationProblem,
)


def benchmark_problem(name: str, bounds: tuple[float, float] = (-5.0, 5.0), dimension: int = 2):
    if name == "sphere":
        objective = lambda decision: sum(value * value for value in decision)
    elif name == "rastrigin":
        objective = lambda decision: 10.0 * len(decision) + sum(
            value * value - 10.0 * math.cos(2.0 * math.pi * value) for value in decision
        )
    elif name == "rosenbrock":
        objective = lambda decision: sum(
            100.0 * (decision[i + 1] - decision[i] ** 2) ** 2 + (1.0 - decision[i]) ** 2
            for i in range(len(decision) - 1)
        )
    elif name == "ackley":
        objective = lambda decision: (
            -20.0 * math.exp(-0.2 * math.sqrt(sum(value * value for value in decision) / len(decision)))
            - math.exp(sum(math.cos(2.0 * math.pi * value) for value in decision) / len(decision))
            + 20.0
            + math.e
        )
    else:
        raise ValueError("unknown benchmark")
    variables = tuple(DecisionVariable(f"x{i}", *bounds) for i in range(dimension))
    return VectorOptimizationProblem(
        variables=variables,
        objectives=(FunctionalObjective(name, objective),),
        constraints=(FunctionalConstraint("sum_bound", lambda decision: abs(sum(decision)) - 100.0),),
    )


def optimizers() -> tuple[object, ...]:
    return (
        ParticleSwarmOptimizer(population_size=24, iterations=40),
        GeneticAlgorithm(population_size=24, iterations=40),
        GreyWolfOptimizer(population_size=24, iterations=40),
        FireflyAlgorithm(population_size=24, iterations=40),
        ExperimentalSMOFA(population_size=24, iterations=40, group_count=4),
    )


def test_pso_velocity_update_equation() -> None:
    velocity = np.array([1.0, -1.0])
    position = np.array([2.0, 1.0])
    personal = np.array([1.0, 0.0])
    global_best = np.array([0.0, 0.0])
    updated = update_pso_velocity(
        velocity, position, personal, global_best,
        inertia=0.5, cognitive=1.5, social=2.0,
        r1=np.array([0.5, 0.25]), r2=np.array([0.25, 0.5]),
    )
    expected = 0.5 * velocity + 1.5 * np.array([0.5, 0.25]) * (personal - position)
    expected += 2.0 * np.array([0.25, 0.5]) * (global_best - position)
    assert updated == pytest.approx(expected)


def test_gwo_leader_update_equation() -> None:
    leader = np.array([1.0, -1.0])
    position = np.array([0.5, 0.5])
    r1 = np.array([0.5, 0.25])
    r2 = np.array([0.25, 0.75])
    a = 2.0 * r1 - 1.0
    c = 2.0 * r2
    expected = leader - a * np.abs(c * leader - position)
    assert gwo_leader_position(leader, position, 1.0, r1, r2) == pytest.approx(expected)


def test_firefly_update_equation() -> None:
    position = np.array([1.0, 2.0])
    brighter = np.array([3.0, 1.0])
    random_step = np.array([0.1, -0.2])
    expected = position + 0.4 * (brighter - position) + 0.2 * random_step
    assert firefly_update(position, brighter, 0.4, 0.2, random_step) == pytest.approx(expected)


def test_ga_crossover_and_mutation_are_bounded() -> None:
    rng = np.random.default_rng(7)
    child_a, child_b = sbx_crossover(np.array([0.2, 0.8]), np.array([0.4, 1.0]), rng, 20.0)
    assert np.isfinite(child_a).all() and np.isfinite(child_b).all()
    lower = np.array([0.0, 0.0])
    upper = np.array([1.0, 1.0])
    mutated = polynomial_mutation(np.array([0.5, 0.5]), lower, upper, rng, 20.0, 1.0)
    assert mutated == pytest.approx(np.clip(mutated, lower, upper))


@pytest.mark.parametrize("name", ("sphere", "rastrigin", "rosenbrock", "ackley"))
def test_all_algorithms_run_reproducibly_on_benchmarks(name: str) -> None:
    problem = benchmark_problem(name)
    for optimizer in optimizers():
        first = optimizer.optimize(problem, 123)
        second = optimizer.optimize(problem, 123)
        assert first.random_seed == 123
        assert first.candidates == second.candidates
        assert len(first.convergence_history) == 41
        assert first.evaluations > 0
        assert first.runtime_seconds >= 0.0
        assert all(record.population_size == 24 for record in first.convergence_history)
        assert math.isfinite(first.candidates[0].evaluation.objectives[0])


def ems_problem() -> EMSOptimizationProblem:
    battery = BatterySpec(
        capacity_kwh=10.0,
        max_charge_power_kw=5.0,
        max_discharge_power_kw=5.0,
        charge_efficiency=1.0,
        discharge_efficiency=1.0,
        min_soc=0.1,
        max_soc=0.9,
    )
    inputs = EMSOptimizationInputs(
        load_by_priority_kw=((3.0,), (2.0,)),
        pv_available_kw=(2.0,),
        wind_available_kw=(1.0,),
        import_price_per_kwh=(0.2,),
        export_price_per_kwh=(0.05,),
        timestep_hours=0.5,
        initial_soc=0.5,
        battery=battery,
        grid_import_limit_kw=5.0,
        grid_export_limit_kw=5.0,
        battery_degradation_per_kwh=0.01,
        curtailment_penalty_per_kwh=0.03,
        unserved_energy_penalty_per_kwh=100.0,
    )
    return EMSOptimizationProblem(inputs)


@pytest.mark.parametrize("optimizer", (
    ParticleSwarmOptimizer(24, 40),
    GeneticAlgorithm(24, 40),
    GreyWolfOptimizer(24, 40),
    FireflyAlgorithm(24, 40),
    ExperimentalSMOFA(24, 40, group_count=4),
))
def test_all_algorithms_optimize_same_ems_problem(optimizer: object) -> None:
    problem = ems_problem()
    first = optimizer.optimize(problem, 321)
    second = optimizer.optimize(problem, 321)
    assert first.candidates == second.candidates
    assert first.convergence_history[-1].evaluations == first.evaluations
    assert len(first.candidates) == 24
    assert first.candidates[0].evaluation.objectives
    lower, upper = problem.bounds
    assert all(
        lower[i] <= candidate.decision[i] <= upper[i]
        for candidate in first.candidates
        for i in range(problem.dimension)
    )


def test_nsga2_is_reproducible_on_zdt1_and_records_generations() -> None:
    problem = VectorOptimizationProblem(
        variables=(DecisionVariable("x0", 0.0, 1.0), DecisionVariable("x1", 0.0, 1.0)),
        objectives=(
            FunctionalObjective("f1", lambda decision: decision[0]),
            FunctionalObjective(
                "f2",
                lambda decision: (1.0 + 9.0 * decision[1])
                * (1.0 - math.sqrt(decision[0] / (1.0 + 9.0 * decision[1]))),
            ),
        ),
    )
    optimizer = NSGAII(population_size=32, generations=12, reference_point=(1.1, 10.5))

    first = optimizer.optimize(problem, 765)
    second = optimizer.optimize(problem, 765)

    assert first.candidates == second.candidates
    assert len(first.candidates) > 1
    assert len(first.convergence_history) == 12
    assert all(record.pareto_front_size and record.hypervolume is not None for record in first.convergence_history)
    assert all(candidate.evaluation.feasible for candidate in first.candidates)


def test_nsga2_optimizes_four_objective_ems_problem() -> None:
    ems = ems_problem()

    def network_metrics(dispatch: object) -> EMSNetworkMetrics:
        losses = 0.001 * sum(
            (pv + wind) ** 2
            for pv, wind in zip(dispatch.pv_used_kw, dispatch.wind_used_kw)  # type: ignore[attr-defined]
        )
        voltage_deviation = 0.001 * sum(dispatch.grid_import_kw)  # type: ignore[attr-defined]
        return EMSNetworkMetrics(losses, voltage_deviation, (-1.0,))

    problem = MultiObjectiveEMSOptimizationProblem(ems.inputs, network_metrics)
    result = NSGAII(16, 5, (10000.0, 10.0, 10.0, 10.0)).optimize(problem, 42)

    assert result.candidates
    assert all(len(candidate.evaluation.objectives) == 4 for candidate in result.candidates)
    assert all(candidate.evaluation.inequality_constraints[-1] == -1.0 for candidate in result.candidates)
    assert len(result.convergence_history) == 5
    assert all(record.pareto_front_size is not None for record in result.convergence_history)


def _constant_problem(constraint_value: float = -1.0) -> VectorOptimizationProblem:
    return VectorOptimizationProblem(
        variables=(DecisionVariable("x", -1.0, 1.0),),
        objectives=(FunctionalObjective("constant", lambda decision: 3.0),),
        constraints=(
            FunctionalConstraint("bound", lambda decision: constraint_value),
        ),
    )


def test_pso_early_stopping_uses_patience_tolerance_and_min_generations() -> None:
    optimizer = ParticleSwarmOptimizer(
        population_size=4,
        iterations=10,
        convergence_patience=2,
        convergence_tolerance=0.0,
        convergence_min_generations=3,
    )
    result = optimizer.optimize(_constant_problem(), 7)
    assert result.termination_reason == "convergence_tolerance_reached"
    assert result.converged is True
    assert result.feasible_candidate_found is True
    assert result.stopping_generation == 3
    assert result.iterations_executed == 3
    assert result.max_iterations == 10
    assert len(result.convergence_history) == 4
    assert all(
        record.objective_improvement in {None, 0.0}
        for record in result.convergence_history[1:]
    )


def test_pso_max_iterations_is_not_labeled_convergence() -> None:
    optimizer = ParticleSwarmOptimizer(
        population_size=4,
        iterations=3,
        convergence_patience=5,
        convergence_tolerance=0.0,
    )
    result = optimizer.optimize(benchmark_problem("sphere"), 11)
    assert result.termination_reason == "max_iterations"
    assert result.converged is False
    assert result.feasible_candidate_found is True
    assert result.iterations_executed == 3
    assert result.stopping_generation == 3


def test_pso_explicitly_reports_no_feasible_candidate() -> None:
    optimizer = ParticleSwarmOptimizer(
        population_size=4,
        iterations=3,
        convergence_patience=1,
        convergence_tolerance=1.0,
    )
    result = optimizer.optimize(_constant_problem(constraint_value=1.0), 13)
    assert result.termination_reason == "max_iterations_no_feasible_candidate"
    assert result.feasible_candidate_found is False
    assert result.converged is False
    assert all(
        record.best_feasible_objectives is None
        for record in result.convergence_history
    )
    assert all(record.feasible_count == 0 for record in result.convergence_history)


def test_pso_supports_max_objective_direction() -> None:
    variables = (DecisionVariable("x", 0.0, 1.0),)
    problem = VectorOptimizationProblem(
        variables=variables,
        objectives=(FunctionalObjective("x", lambda decision: decision[0]),),
    )
    maximizer = ParticleSwarmOptimizer(population_size=8, iterations=8, objective_direction="max")
    minimizer = ParticleSwarmOptimizer(population_size=8, iterations=8, objective_direction="min")
    maximum = maximizer.optimize(problem, 21)
    minimum = minimizer.optimize(problem, 21)
    assert maximum.candidates[0].evaluation.objectives[0] > minimum.candidates[0].evaluation.objectives[0]


def test_normalised_diversity_tolerance_is_scale_independent() -> None:
    from gridtwin.optimization.common import count_unique_decisions

    bounds = ((0.0, 0.0), (100.0, 1.0))
    decisions = ((0.0, 0.0), (0.00001, 0.0), (50.0, 0.5), (50.001, 0.5))
    assert count_unique_decisions(decisions, bounds, tolerance=1e-4) == 2
    assert count_unique_decisions(decisions, bounds, tolerance=1e-12) == 4
