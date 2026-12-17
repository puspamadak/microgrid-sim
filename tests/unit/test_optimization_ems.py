from dataclasses import replace

import pytest

from gridtwin.components.battery import BatterySpec
from gridtwin.components.inverter import InverterSpec
from gridtwin.components.load import PriorityLoadSpec
from gridtwin.core.config import SimulationConfig
from gridtwin.core.operating import OperatingMode
from gridtwin.core.types import MicrogridInput
from gridtwin.ems.base import EMSContext
from gridtwin.ems.coordinated_dispatch import LoadDispatchSetpoint
from gridtwin.ems.optimization_controller import OptimizationEMSController, make_optimizer
from gridtwin.ems.optimizer_controller import (
    EMSOptimizationInputs,
    EMSOptimizationProblem,
    ParetoEMSOptimizationProblem,
)
from gridtwin.ems.rule_based_controller import RuleBasedEMS
from gridtwin.optimization.problem import evaluate_candidate
from gridtwin.simulation.engine import TimeSeriesMicrogridSimulator


def battery() -> BatterySpec:
    return BatterySpec(
        capacity_kwh=20, max_charge_power_kw=5, max_discharge_power_kw=5,
        charge_efficiency=0.95, discharge_efficiency=0.95, min_soc=0.1,
        max_soc=0.9, initial_soc=0.5,
    )


def ems_context(time_hours: float = 0.0) -> EMSContext:
    spec = PriorityLoadSpec(
        id="load", bus=2, active_power_kw=4, reactive_power_kvar=0,
        priority_weight=3, min_served_fraction=0.25, interruptible=True,
    )
    return EMSContext(
        time_hours=time_hours, timestep_hours=1, operating_mode=OperatingMode.GRID_CONNECTED,
        loads=(LoadDispatchSetpoint("load", 4, 0),), load_specs=(spec,),
        pv_available_kw=2, pv_available_reactive_kvar=0,
        wind_available_kw=0, wind_available_reactive_kvar=0,
        battery=battery(), battery_soc=0.5, battery_requested_reactive_kvar=0,
        grid_available=True, grid_import_limit_kw=10, grid_export_limit_kw=10,
        grid_import_price_per_kwh=0.2, grid_export_price_per_kwh=0.05,
    )


def test_algorithm_factories_share_the_same_problem_contract() -> None:
    inputs = EMSOptimizationInputs(
        load_by_priority_kw=((4.0,),), pv_available_kw=(2.0,), wind_available_kw=(0.0,),
        import_price_per_kwh=(0.2,), export_price_per_kwh=(0.05,), timestep_hours=1,
        initial_soc=0.5, battery=battery(), grid_import_limit_kw=10, grid_export_limit_kw=10,
    )
    problem = EMSOptimizationProblem(inputs)
    factories = ("pso", "ga", "gwo", "fa", "smo-fa")
    optimizers = [make_optimizer(name, population_size=4, iterations=1) for name in factories]
    assert all(callable(optimizer.optimize) for optimizer in optimizers)
    assert all(optimizer.optimize(problem, 7).candidates for optimizer in optimizers)
    assert problem.evaluate(problem.bounds[0]).objectives == problem.evaluate(problem.bounds[0]).objectives


def test_optimizer_ems_uses_persistence_horizon_and_receding_solves() -> None:
    controller = OptimizationEMSController(
        algorithm="pso", random_seed=19, population_size=4, iterations=1, horizon_steps=2,
    )
    first = controller.dispatch(ems_context(0))
    second = controller.dispatch(ems_context(1))

    assert "assumed_profile:persistence:horizon=2" in first.rules_applied
    assert first.dispatch.loads[0].served_fraction >= 0.25
    assert second.dispatch.loads[0].served_fraction >= 0.25
    assert len(controller.records) == 2
    assert [record.result.random_seed for record in controller.records] == [19, 20]
    assert all(record.result.runtime_seconds >= 0 for record in controller.records)
    assert len(controller.records_as_dicts()) == 2


def test_optimizer_enforces_expired_interruption_floor() -> None:
    base = ems_context()
    spec = base.load_specs[0].model_copy(update={
        "min_served_fraction": 0.0,
        "max_interruption_duration_hours": 0.5,
    })
    expired = replace(
        base,
        loads=(LoadDispatchSetpoint("load", 4.0, 0.0, 0.0),),
        load_specs=(spec,),
        pv_available_kw=4.0,
        grid_import_limit_kw=0.0,
        interruption_duration_hours_by_load=(("load", 0.5),),
    )
    inputs = OptimizationEMSController._problem(expired, 1)
    problem = EMSOptimizationProblem(inputs)
    shed_index = next(
        index for index, variable in enumerate(problem.variables)
        if variable.name == "load_shed_priority_0[0]"
    )
    assert problem.variables[shed_index].upper_bound == 0.0

    controller = OptimizationEMSController(
        algorithm="pso",
        random_seed=29,
        population_size=4,
        iterations=1,
        horizon_steps=1,
    )
    decision = controller.dispatch(expired)
    assert decision.dispatch.loads[0].served_fraction == pytest.approx(1.0)


def test_optimizer_reports_infeasibility_when_expired_load_cannot_be_restored() -> None:
    base = ems_context()
    spec = base.load_specs[0].model_copy(update={
        "active_power_kw": 1000.0,
        "min_served_fraction": 0.0,
        "max_interruption_duration_hours": 0.5,
    })
    expired = replace(
        base,
        operating_mode=OperatingMode.ISLANDED,
        grid_available=False,
        grid_import_limit_kw=0.0,
        grid_export_limit_kw=0.0,
        loads=(LoadDispatchSetpoint("load", 1000.0, 0.0, 0.0),),
        load_specs=(spec,),
        pv_available_kw=0.0,
        interruption_duration_hours_by_load=(("load", 0.5),),
    )
    controller = OptimizationEMSController(
        algorithm="pso",
        random_seed=31,
        population_size=4,
        iterations=1,
        horizon_steps=1,
    )

    decision = controller.dispatch(expired)

    assert any(item.startswith("infeasible_candidate:") for item in decision.rules_applied)


def test_unavoidable_infeasibility_is_returned_in_trace_and_record() -> None:
    current = ems_context()
    island = replace(
        current,
        operating_mode=OperatingMode.ISLANDED,
        grid_available=False,
        grid_import_limit_kw=0,
        grid_export_limit_kw=0,
        loads=(LoadDispatchSetpoint("load", 1000, 0),),
    )
    controller = OptimizationEMSController(
        algorithm="pso", random_seed=23, population_size=4, iterations=1, horizon_steps=1,
    )
    decision = controller.dispatch(island)
    assert any(item.startswith("infeasible_candidate:") for item in decision.rules_applied)
    record = controller.records_as_dicts()[0]
    assert record["feasibility_rate"] == 0.0
    assert record["constraint_violations"]


def test_ac_network_evaluator_constraints_enter_the_common_ems_problem() -> None:
    context = replace(
        ems_context(),
        network_constraint_evaluator=lambda request: (0.125, 0.0),
    )
    inputs = OptimizationEMSController._problem(context, 1)
    problem = EMSOptimizationProblem(inputs)
    evaluation = problem.evaluate(problem.bounds[0])

    assert evaluation.inequality_constraints[-2:] == (0.125, 0.0)
    assert not evaluation.feasible


def test_optimizer_repairs_candidates_before_scoring_and_preserves_selected_dispatch() -> None:
    load = PriorityLoadSpec(
        id="industrial",
        bus=25,
        active_power_kw=4500.0,
        priority_weight=5.0,
        min_served_fraction=0.0,
        interruptible=True,
    )
    context = replace(
        ems_context(),
        loads=(LoadDispatchSetpoint("industrial", 4500.0, 0.0),),
        load_specs=(load,),
        pv_available_kw=500.0,
        wind_available_kw=250.0,
        grid_import_limit_kw=10000.0,
        grid_export_limit_kw=10000.0,
    )
    controller = OptimizationEMSController(
        algorithm="pso",
        random_seed=83,
        population_size=6,
        iterations=2,
        horizon_steps=1,
    )

    decision = controller.dispatch(context)

    record = controller.records[0]
    diagnostics = controller.records_as_dicts()[0]["candidate_diagnostics"]
    base = EMSOptimizationProblem(OptimizationEMSController._problem(context, 1))
    assert diagnostics["total_candidates_evaluated"] == record.result.evaluations
    assert diagnostics["feasible_before_repair"] < diagnostics["feasible_after_repair"]
    assert diagnostics["modified_by_repair"] > 0
    assert diagnostics["selected_candidate"]["repaired_candidate"] == list(
        record.selected_candidate.decision
    )
    assert diagnostics["selected_candidate"]["feasible"]
    assert decision.dispatch.loads[0].served_fraction == pytest.approx(1.0)
    assert all(
        candidate.evaluation == base.evaluate(candidate.decision)
        for candidate in record.result.candidates
    )


def test_repair_reduces_battery_charging_and_discharges_before_shedding() -> None:
    context = replace(
        ems_context(),
        operating_mode=OperatingMode.ISLANDED,
        loads=(LoadDispatchSetpoint("load", 4.0, 0.0),),
        grid_available=False,
        grid_import_limit_kw=0.0,
        grid_export_limit_kw=0.0,
        pv_available_kw=0.0,
        wind_available_kw=0.0,
    )
    problem = EMSOptimizationProblem(OptimizationEMSController._problem(context, 1))
    candidate = list(problem.bounds[0])
    battery_index = next(
        index for index, variable in enumerate(problem.variables)
        if variable.name == "battery_power[0]"
    )
    candidate[battery_index] = -5.0

    repaired = problem.repair(candidate)
    dispatch = problem.decode(repaired)

    assert dispatch.battery_power_kw[0] == pytest.approx(4.0)
    assert sum(
        profile[0] for profile in dispatch.load_shed_by_priority_kw
    ) == pytest.approx(0.0)


def test_repair_clamps_floating_point_load_shedding_to_its_bound() -> None:
    load_kw = 20.0 / 3.0
    inputs = EMSOptimizationInputs(
        load_by_priority_kw=((load_kw,),),
        pv_available_kw=(0.0,),
        wind_available_kw=(0.0,),
        import_price_per_kwh=(0.2,),
        export_price_per_kwh=(0.05,),
        timestep_hours=1 / 12,
        initial_soc=0.1,
        battery=BatterySpec(
            capacity_kwh=20,
            max_charge_power_kw=5,
            max_discharge_power_kw=5,
            charge_efficiency=0.95,
            discharge_efficiency=0.95,
            min_soc=0.1,
            max_soc=0.9,
            initial_soc=0.1,
        ),
        grid_import_limit_kw=0.0,
        grid_export_limit_kw=0.0,
        islanded=True,
        load_min_served_fractions=(0.0,),
        load_max_served_fractions=(1.0,),
        load_interruptible=(True,),
    )
    problem = EMSOptimizationProblem(inputs)
    candidate = list(problem.bounds[0])
    battery_index = next(
        index
        for index, variable in enumerate(problem.variables)
        if variable.name == "battery_power[0]"
    )
    shed_index = next(
        index
        for index, variable in enumerate(problem.variables)
        if variable.name == "load_shed_priority_0[0]"
    )
    candidate[battery_index] = 0.0
    candidate[shed_index] = 2.6001641658752948

    repaired = problem.repair(candidate)

    assert repaired[shed_index] == problem.variables[shed_index].upper_bound
    assert evaluate_candidate(problem, repaired).evaluation.feasible


def test_optimizer_uses_available_renewables_and_battery_before_grid_import() -> None:
    base = ems_context()
    load = base.load_specs[0].model_copy(update={
        "active_power_kw": 10.0,
        "min_served_fraction": 0.0,
    })
    context = replace(
        base,
        loads=(LoadDispatchSetpoint("load", 10.0, 0.0),),
        load_specs=(load,),
        pv_available_kw=6.0,
        wind_available_kw=1.0,
        grid_import_limit_kw=20.0,
    )
    controller = OptimizationEMSController(
        algorithm="pso",
        random_seed=61,
        population_size=6,
        iterations=2,
        horizon_steps=1,
    )

    decision = controller.dispatch(context).dispatch

    assert decision.loads[0].served_fraction == pytest.approx(1.0)
    assert decision.pv_active_kw == pytest.approx(6.0)
    assert decision.wind_active_kw == pytest.approx(1.0)
    assert decision.battery_active_kw == pytest.approx(3.0)
    assert decision.grid_import_kw == 0.0


def test_repair_restores_shed_load_from_unused_local_resources() -> None:
    base = ems_context()
    load = base.load_specs[0].model_copy(update={
        "active_power_kw": 10.0,
        "min_served_fraction": 0.0,
    })
    context = replace(
        base,
        operating_mode=OperatingMode.ISLANDED,
        loads=(LoadDispatchSetpoint("load", 10.0, 0.0),),
        load_specs=(load,),
        pv_available_kw=6.0,
        wind_available_kw=1.0,
        grid_available=False,
        grid_import_limit_kw=0.0,
        grid_export_limit_kw=0.0,
    )
    problem = EMSOptimizationProblem(OptimizationEMSController._problem(context, 1))
    candidate = list(problem.bounds[0])
    shed_index = next(
        index for index, variable in enumerate(problem.variables)
        if variable.name == "load_shed_priority_0[0]"
    )
    candidate[shed_index] = 4.0

    dispatch = problem.decode(problem.repair(candidate))

    assert sum(
        profile[0] for profile in dispatch.load_shed_by_priority_kw
    ) == pytest.approx(0.0)
    assert dispatch.pv_used_kw[0] == pytest.approx(6.0)
    assert dispatch.wind_used_kw[0] == pytest.approx(1.0)
    assert dispatch.battery_power_kw[0] == pytest.approx(3.0)
    assert dispatch.grid_import_kw[0] == 0.0


def test_optimization_controller_integrates_with_physical_simulation() -> None:
    controller = OptimizationEMSController(
        algorithm="pso", random_seed=3, population_size=4, iterations=1, horizon_steps=2,
    )
    result = TimeSeriesMicrogridSimulator(ems_controller=controller).simulate(MicrogridInput(
        load_kw=(4.0, 4.0), renewable_generation_kw=(2.0, 2.0),
        pv_generation_kw=(2.0, 2.0), wind_generation_kw=(0.0, 0.0),
        timestep_hours=1.0, battery=battery(), initial_soc=0.5,
    ))
    assert len(result.battery_power_kw) == 2
    assert len(controller.records) == 2


def test_optimization_controller_restores_expired_load_in_simulation() -> None:
    load = PriorityLoadSpec(
        id="clinic",
        bus=5,
        active_power_kw=100.0,
        priority_weight=100.0,
        min_served_fraction=0.0,
        max_interruption_duration_hours=0.5,
    )
    controller = OptimizationEMSController(
        algorithm="pso",
        random_seed=37,
        population_size=4,
        iterations=1,
        horizon_steps=1,
    )
    result = TimeSeriesMicrogridSimulator(ems_controller=controller).simulate(
        MicrogridInput(
            load_kw=(100.0, 100.0),
            renewable_generation_kw=(0.0, 100.0),
            pv_generation_kw=(0.0, 100.0),
            timestep_hours=0.5,
            battery=battery(),
            initial_soc=0.1,
            grid_import_limit_kw=0.0,
            load_specs=(load,),
            load_profiles_kw=((100.0, 100.0),),
        )
    )

    assert result.load_served_fraction[0][0] < 1.0
    assert result.load_served_fraction[1][0] == pytest.approx(1.0)
    assert result.unserved_load_kw[1] == pytest.approx(0.0)


@pytest.mark.parametrize("strategy", ("rule-based", "optimization"))
def test_unavailable_supply_reports_expired_interruption_for_both_ems(
    strategy: str,
) -> None:
    load = PriorityLoadSpec(
        id="clinic",
        bus=5,
        active_power_kw=100.0,
        priority_weight=100.0,
        min_served_fraction=0.0,
        max_interruption_duration_hours=0.5,
    )
    controller = (
        RuleBasedEMS()
        if strategy == "rule-based"
        else OptimizationEMSController(
            algorithm="pso",
            random_seed=41,
            population_size=4,
            iterations=1,
            horizon_steps=1,
        )
    )
    unavailable_battery = battery().model_copy(update={
        "max_charge_power_kw": 1e-9,
        "max_discharge_power_kw": 1e-9,
    })
    result = TimeSeriesMicrogridSimulator(ems_controller=controller).simulate(
        MicrogridInput(
            load_kw=(100.0, 100.0),
            renewable_generation_kw=(0.0, 0.0),
            timestep_hours=0.5,
            battery=unavailable_battery,
            initial_soc=0.1,
            grid_import_limit_kw=0.0,
            load_specs=(load,),
            load_profiles_kw=((100.0, 100.0),),
        )
    )
    violations = [
        item
        for item in result.operating_constraint_violations
        if item.kind == "maximum_interruption_duration"
    ]

    assert result.load_served_fraction[0][0] == 0.0
    assert result.load_served_fraction[1][0] < 1e-6
    assert all(abs(power) < 1e-6 for power in result.battery_power_kw)
    assert len(violations) == 1
    assert violations[0].step == 1
    assert violations[0].measured == pytest.approx(1.0)
    assert violations[0].limit == pytest.approx(0.5)
    assert violations[0].excess == pytest.approx(0.5)


def test_nsga2_requires_multiobjective_and_scales_are_validated() -> None:
    base = {
        "environment": "standalone", "duration_hours": 1, "timestep_minutes": 60,
        "random_seed": 1, "ems": "optimization", "optimization_algorithm": "nsga2",
        "battery": {
            "bus": 1, "capacity_kwh": 10, "max_charge_power_kw": 2,
            "max_discharge_power_kw": 2, "charge_efficiency": 1,
            "discharge_efficiency": 1, "min_soc": 0.1, "max_soc": 0.9,
            "initial_soc": 0.5,
        },
    }
    with pytest.raises(ValueError, match="requires optimization_objective_mode"):
        SimulationConfig.model_validate(base)
    valid = SimulationConfig.model_validate({
        **base, "optimization_objective_mode": "multi_objective",
    })
    assert valid.optimization_horizon_steps == 3
    with pytest.raises(ValueError, match="four finite positive"):
        OptimizationEMSController(
            algorithm="nsga2", random_seed=1, objective_mode="multi_objective",
            objective_scales=(1.0, 0.0, 1.0, 1.0),
        ).dispatch(ems_context())


def test_nsga2_returns_normalized_pareto_dispatch() -> None:
    context = ems_context()
    ems_inputs = OptimizationEMSController._problem(context, 1)
    scalar_problem = EMSOptimizationProblem(ems_inputs)
    pareto_problem = ParetoEMSOptimizationProblem(ems_inputs, (100.0, 10.0, 10.0, 10.0))
    assert pareto_problem.dimension == scalar_problem.dimension
    assert pareto_problem.bounds == scalar_problem.bounds
    assert len(pareto_problem.evaluate(pareto_problem.bounds[0]).inequality_constraints) == len(
        scalar_problem.evaluate(scalar_problem.bounds[0]).inequality_constraints
    )
    controller = OptimizationEMSController(
        algorithm="nsga2", random_seed=5, population_size=4, iterations=1,
        horizon_steps=1, objective_mode="multi_objective",
        objective_scales=(100.0, 10.0, 10.0, 10.0),
    )
    decision = controller.dispatch(ems_context())
    assert decision.dispatch.grid_import_kw >= 0
    assert len(controller.records[0].selected_candidate.evaluation.objectives) == 4
    assert controller.records[0].result.convergence_history


def test_battery_reactive_power_is_decision_with_inverter_constraints() -> None:
    configured_battery = battery().model_copy(update={
        "inverter": InverterSpec(
            apparent_power_kva=6, min_power_factor=0.8,
            allow_reactive_at_zero_active_power=True,
        ),
    })
    inputs = EMSOptimizationInputs(
        load_by_priority_kw=((2.0,),), pv_available_kw=(0.0,), wind_available_kw=(0.0,),
        import_price_per_kwh=(0.2,), export_price_per_kwh=(0.05,), timestep_hours=1,
        initial_soc=0.5, battery=configured_battery, grid_import_limit_kw=5,
        grid_export_limit_kw=5,
    )
    problem = EMSOptimizationProblem(inputs)
    q_index = next(index for index, variable in enumerate(problem.variables) if variable.name == "battery_q[0]")
    assert problem.variables[q_index].unit == "kvar"
    decision = [0.0] * problem.dimension
    decision[2] = 1.0  # battery active discharge
    decision[q_index] = 5.0  # violates minimum power-factor capability at 1 kW
    assert any(value > 0 for value in problem.evaluate(decision).inequality_constraints)


def test_optimization_records_per_generation_diagnostics_and_termination_fields() -> None:
    controller = OptimizationEMSController(
        algorithm="pso",
        random_seed=83,
        population_size=5,
        iterations=3,
        horizon_steps=1,
        convergence_patience=2,
        convergence_tolerance=1e6,
        convergence_min_generations=2,
        diversity_tolerance=1e-6,
    )
    controller.dispatch(ems_context())
    record = controller.records_as_dicts()[0]
    diagnostics = record["candidate_diagnostics"]
    generations = diagnostics["per_generation"]
    assert [item["generation"] for item in generations] == [0, 1, 2]
    assert all(
        item["candidate_count"] == 5
        and 0 <= item["unique_raw_candidates"] <= item["candidate_count"]
        and 0 <= item["unique_repaired_candidates"] <= item["candidate_count"]
        and 0.0 <= item["repair_modified_fraction"] <= 1.0
        and 0 <= item["feasible_before_repair"] <= item["candidate_count"]
        and 0 <= item["feasible_after_repair"] <= item["candidate_count"]
        and item["best_objective_after_repair"] is not None
        and item["mean_objective_after_repair"] is not None
        and item["worst_objective_after_repair"] is not None
        and (
            item["objective_improvement"] is None
            if item["generation"] == 0
            else item["objective_improvement"] is not None
        )
        and item["repair_induced_collapse_count"]
        == max(0, item["unique_raw_candidates"] - item["unique_repaired_candidates"])
        for item in generations
    )
    assert record["iterations_executed"] == len(generations) - 1
    assert record["termination_reason"] in {
        "convergence_tolerance_reached",
        "max_iterations",
        "max_iterations_no_feasible_candidate",
    }
    assert record["converged"] is (
        record["termination_reason"] == "convergence_tolerance_reached"
    )
    assert record["optimizer_parameters"]["convergence_patience"] == 2
    assert record["optimizer_parameters"]["convergence_min_generations"] == 2
    assert diagnostics["best_feasible_candidate"] == diagnostics[
        "selected_candidate"
    ]["repaired_candidate"]
    assert diagnostics["best_feasible_candidate_details"]["decision"] == diagnostics[
        "best_feasible_candidate"
    ]
