from __future__ import annotations

import numpy as np
import pytest

from gridtwin.components.battery import BatterySpec
from gridtwin.ems.optimizer_controller import (
    EMSNetworkMetrics,
    EMSOptimizationInputs,
    EMSOptimizationProblem,
    MultiObjectiveEMSOptimizationProblem,
)
from gridtwin.optimization.framework import (
    ConvergenceHistory,
    DecisionVariable,
    Fitness,
    FunctionalConstraint,
    FunctionalObjective,
    TerminationCriteria,
    UniformPopulationInitializer,
    VectorOptimizationProblem,
    constraint_violation,
    evaluate_fitness,
)
from gridtwin.optimization.problem import CandidateSolution, ConvergenceRecord, Evaluation
from gridtwin.optimization.multiobjective import hypervolume, non_dominated_solutions


def battery() -> BatterySpec:
    return BatterySpec(
        capacity_kwh=10,
        max_charge_power_kw=5,
        max_discharge_power_kw=5,
        charge_efficiency=1,
        discharge_efficiency=1,
        min_soc=0.1,
        max_soc=0.9,
    )


def ems_inputs(**overrides: object) -> EMSOptimizationInputs:
    values: dict[str, object] = {
        "load_by_priority_kw": ((3.0,), (2.0,)),
        "pv_available_kw": (2.0,),
        "wind_available_kw": (1.0,),
        "import_price_per_kwh": (0.2,),
        "export_price_per_kwh": (0.05,),
        "timestep_hours": 0.5,
        "initial_soc": 0.5,
        "battery": battery(),
        "grid_import_limit_kw": 5.0,
        "grid_export_limit_kw": 5.0,
        "battery_degradation_per_kwh": 0.01,
        "curtailment_penalty_per_kwh": 0.03,
        "unserved_energy_penalty_per_kwh": 100.0,
    }
    values.update(overrides)
    return EMSOptimizationInputs(**values)  # type: ignore[arg-type]


def test_vector_problem_supports_multiobjective_fitness_and_constraints() -> None:
    problem = VectorOptimizationProblem(
        variables=(DecisionVariable("x", 0.0, 1.0), DecisionVariable("y", 0.0, 1.0)),
        objectives=(
            FunctionalObjective("x", lambda decision: decision[0]),
            FunctionalObjective("y", lambda decision: decision[1]),
        ),
        constraints=(FunctionalConstraint("sum", lambda decision: sum(decision) - 1.0),),
    )

    candidate, fitness = evaluate_fitness(problem, (0.2, 0.3))
    assert candidate.evaluation.objectives == (0.2, 0.3)
    assert fitness.feasible
    assert Fitness((0.1, 0.2), 0.0).dominates(fitness)
    assert constraint_violation(problem.evaluate((0.8, 0.8))) == pytest.approx(0.6)


def test_pareto_extraction_constraints_and_hypervolume() -> None:
    front = (
        CandidateSolution((1.0,), Evaluation((1.0, 4.0))),
        CandidateSolution((2.0,), Evaluation((2.0, 2.0))),
        CandidateSolution((3.0,), Evaluation((4.0, 1.0))),
        CandidateSolution((4.0,), Evaluation((3.0, 3.0))),
        CandidateSolution((5.0,), Evaluation((0.0, 0.0), (1.0,))),
    )

    assert non_dominated_solutions(front) == front[:3]
    assert hypervolume(front, (5.0, 5.0)) == pytest.approx(11.0)


def test_infeasible_pareto_front_keeps_minimum_violation() -> None:
    candidates = (
        CandidateSolution((1.0,), Evaluation((0.0, 0.0), (0.5,))),
        CandidateSolution((2.0,), Evaluation((1.0, 1.0), (0.1,))),
        CandidateSolution((3.0,), Evaluation((2.0, 0.0), (0.1,))),
    )
    assert non_dominated_solutions(candidates) == candidates[1:]


def test_population_initialization_is_seeded_and_respects_bounds() -> None:
    problem = VectorOptimizationProblem(
        variables=(DecisionVariable("x", -2.0, 3.0),),
        objectives=(FunctionalObjective("square", lambda decision: decision[0] ** 2),),
    )
    initializer = UniformPopulationInitializer()
    first = initializer.initialize(problem, 8, np.random.default_rng(42))
    second = initializer.initialize(problem, 8, np.random.default_rng(42))
    assert first == second
    assert all(-2.0 <= candidate[0] <= 3.0 for candidate in first)
    assert TerminationCriteria(max_generations=4, max_evaluations=20).reached(4, 8)


def test_convergence_history_is_typed_immutable_and_ordered() -> None:
    history = ConvergenceHistory()
    history.append(ConvergenceRecord(0, 4, 4, 2, (1.0, 2.0), 0.0))
    assert len(history.records) == 1
    with pytest.raises(ValueError, match="strictly increasing"):
        history.append(ConvergenceRecord(0, 8, 4, 3, (0.5, 1.0), 0.0))


def test_ems_evaluation_is_deterministic_and_cost_uses_timestep_hours() -> None:
    problem = EMSOptimizationProblem(ems_inputs())
    decision = (2.0, 1.0, 0.0, 2.0, 0.0, 0.0, 0.0)

    first = problem.evaluate(decision)
    second = problem.evaluate(decision)
    assert first == second
    assert first.feasible
    assert first.objectives == pytest.approx((0.2,))
    dispatch = problem.decode(decision)
    assert dispatch.state_of_charge == (0.5,)
    assert dispatch.battery_charge_kw == (0.0,)
    assert dispatch.battery_discharge_kw == (0.0,)
    assert dispatch.pv_curtailed_kw == (0.0,)
    assert dispatch.wind_curtailed_kw == (0.0,)
    assert problem.inputs.horizon_hours == 0.5


def test_multiobjective_ems_uses_energy_metrics_and_network_constraints() -> None:
    calls = 0

    def metrics(dispatch):
        nonlocal calls
        calls += 1
        return EMSNetworkMetrics(0.12, 0.03, (0.25,))

    problem = MultiObjectiveEMSOptimizationProblem(
        ems_inputs(),
        metrics,
    )

    decision = (1.0, 1.0, 0.0, 3.0, 0.0, 0.0, 0.0)
    evaluation = problem.evaluate(decision)
    assert problem.evaluate(decision) == evaluation
    assert calls == 1

    assert evaluation.objectives == pytest.approx((0.315, 0.12, 0.03, 0.5))
    assert evaluation.inequality_constraints[-1] == 0.25


def test_ems_exposes_power_balance_soc_grid_and_priority_violations() -> None:
    priority_problem = EMSOptimizationProblem(ems_inputs())
    priority_violation = priority_problem.evaluate((2.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0))
    assert priority_violation.inequality_constraints[-1] > 0
    imbalance = priority_problem.evaluate((2.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0))
    assert any(value > 0 for value in imbalance.inequality_constraints[:2])

    soc_inputs = ems_inputs(
        load_by_priority_kw=((5.0,),),
        pv_available_kw=(0.0,),
        wind_available_kw=(0.0,),
        import_price_per_kwh=(0.2,),
        export_price_per_kwh=(0.05,),
        timestep_hours=1.0,
    )
    soc_problem = EMSOptimizationProblem(soc_inputs)
    soc_violation = soc_problem.evaluate((0.0, 0.0, 5.0, 0.0, 0.0, 0.0))
    assert soc_violation.inequality_constraints[2] == pytest.approx(0.1)

    islanded = EMSOptimizationProblem(ems_inputs(islanded=True))
    lower, upper = islanded.bounds
    assert upper[3:5] == (0.0, 0.0)
    assert lower[3:5] == (0.0, 0.0)


def test_ems_decodes_battery_charging_with_interval_efficiency() -> None:
    problem = EMSOptimizationProblem(
        ems_inputs(
            load_by_priority_kw=((1.0,),),
            pv_available_kw=(2.0,),
            wind_available_kw=(0.0,),
        )
    )
    dispatch = problem.decode((2.0, 0.0, -1.0, 0.0, 0.0, 0.0))
    assert dispatch.battery_power_kw == (-1.0,)
    assert dispatch.battery_charge_kw == (1.0,)
    assert dispatch.battery_discharge_kw == (0.0,)
    assert dispatch.state_of_charge == pytest.approx((0.55,))


def test_ems_objective_includes_degradation_curtailment_export_and_unserved_costs() -> None:
    degradation_problem = EMSOptimizationProblem(
        ems_inputs(
            load_by_priority_kw=((1.0,),),
            pv_available_kw=(0.0,),
            wind_available_kw=(0.0,),
            battery_degradation_per_kwh=0.01,
        )
    )
    degradation_cost = degradation_problem.evaluate((0.0, 0.0, 1.0, 0.0, 0.0, 0.0))
    assert degradation_cost.feasible
    assert degradation_cost.objectives == pytest.approx((0.005,))

    export_problem = EMSOptimizationProblem(
        ems_inputs(
            load_by_priority_kw=((0.0,),),
            pv_available_kw=(2.0,),
            wind_available_kw=(0.0,),
            curtailment_penalty_per_kwh=0.03,
        )
    )
    export_and_curtail = export_problem.evaluate((1.0, 0.0, 0.0, 0.0, 1.0, 0.0))
    assert export_and_curtail.feasible
    assert export_and_curtail.objectives == pytest.approx((-0.01,))

    unserved_problem = EMSOptimizationProblem(
        ems_inputs(
            load_by_priority_kw=((1.0,),),
            pv_available_kw=(0.0,),
            wind_available_kw=(0.0,),
            unserved_energy_penalty_per_kwh=100.0,
        )
    )
    unserved = unserved_problem.evaluate((0.0, 0.0, 0.0, 0.0, 0.0, 1.0))
    assert unserved.feasible
    assert unserved.objectives == pytest.approx((50.0,))


def test_ems_rejects_simultaneous_grid_import_and_export() -> None:
    problem = EMSOptimizationProblem(
        ems_inputs(
            load_by_priority_kw=((0.0,),),
            pv_available_kw=(0.0,),
            wind_available_kw=(0.0,),
        )
    )
    evaluation = problem.evaluate((0.0, 0.0, 0.0, 1.0, 1.0, 0.0))
    assert not evaluation.feasible
    assert any(value > 0 for value in evaluation.inequality_constraints)
