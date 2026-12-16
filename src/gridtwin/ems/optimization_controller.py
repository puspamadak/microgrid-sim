"""Receding-horizon optimizer implementation of the common EMS contract."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import isfinite
from typing import Any

from gridtwin.ems.base import EMSContext, EMSDecision
from gridtwin.ems.coordinated_dispatch import CoordinatedDispatchRequest, LoadDispatchSetpoint
from gridtwin.ems.optimizer_controller import (
    EMSNetworkMetrics,
    EMSOptimizationInputs,
    EMSOptimizationProblem,
    ParetoEMSOptimizationProblem,
)
from gridtwin.optimization.problem import CandidateSolution, OptimizationProblem, OptimizationResult


def _evaluate_network_candidate(context: EMSContext, dispatch: object) -> EMSNetworkMetrics:
    """Evaluate the executed first-step setpoints through the supplied AC model."""
    evaluator = context.network_constraint_evaluator
    if evaluator is None:
        return EMSNetworkMetrics(0.0, 0.0)
    from gridtwin.ems.optimizer_controller import EMSDispatch

    if not isinstance(dispatch, EMSDispatch):
        raise TypeError("network candidate must be a decoded EMSDispatch")
    loads = []
    for index, load in enumerate(context.loads):
        shed = dispatch.load_shed_by_priority_kw[index][0]
        served_fraction = (
            1.0 if load.demand_active_kw <= 1e-12
            else max(0.0, min(1.0, (load.demand_active_kw - shed) / load.demand_active_kw))
        )
        loads.append(LoadDispatchSetpoint(
            load.load_id, load.demand_active_kw, load.demand_reactive_kvar, served_fraction
        ))
    request = CoordinatedDispatchRequest(
        pv_active_kw=dispatch.pv_used_kw[0],
        pv_available_kw=context.pv_available_kw,
        pv_reactive_kvar=context.pv_available_reactive_kvar,
        wind_active_kw=dispatch.wind_used_kw[0],
        wind_available_kw=context.wind_available_kw,
        wind_reactive_kvar=context.wind_available_reactive_kvar,
        battery_active_kw=dispatch.battery_power_kw[0],
        battery_reactive_kvar=(
            dispatch.battery_reactive_kvar[0]
            if dispatch.battery_reactive_kvar else context.battery_requested_reactive_kvar
        ),
        battery_available_discharge_kw=max(0.0, dispatch.battery_power_kw[0]),
        battery_available_charge_kw=max(0.0, -dispatch.battery_power_kw[0]),
        conventional_generator_kw=(
            dispatch.conventional_generation_kw[0]
            if dispatch.conventional_generation_kw
            else 0.0
        ),
        conventional_generator_available_kw=context.generator_available_kw,
        conventional_generator_reactive_kvar=(
            context.conventional_generator.reactive_power_kvar
            if context.conventional_generator is not None
            and dispatch.conventional_generation_kw
            and dispatch.conventional_generation_kw[0] > 0
            else 0.0
        ),
        grid_import_kw=dispatch.grid_import_kw[0],
        grid_export_kw=dispatch.grid_export_kw[0],
        grid_import_limit_kw=context.grid_import_limit_kw if context.grid_available else 0.0,
        grid_export_limit_kw=context.grid_export_limit_kw if context.grid_available else 0.0,
        statcom_reactive_kvar=sum(
            profile[0] for profile in dispatch.statcom_q_kvar
        ),
        loads=tuple(loads),
    )
    return EMSNetworkMetrics(0.0, 0.0, evaluator(request))


@dataclass(frozen=True)
class OptimizationStepRecord:
    """Auditable outcome of one MPC solve, including infeasible candidates."""

    step: int
    result: OptimizationResult
    selected_candidate: CandidateSolution
    feasibility_rate: float
    algorithm: str
    constraint_names: tuple[str, ...] = ()
    repaired_candidate_count: int = 0


def make_optimizer(
    algorithm: str,
    *,
    population_size: int,
    iterations: int,
) -> Any:
    """Build an existing optimizer with explicit common computational limits."""
    if algorithm == "pso":
        from gridtwin.optimization.pso import ParticleSwarmOptimizer
        return ParticleSwarmOptimizer(population_size=population_size, iterations=iterations)
    if algorithm == "ga":
        from gridtwin.optimization.ga import GeneticAlgorithm
        return GeneticAlgorithm(population_size=population_size, iterations=iterations)
    if algorithm == "gwo":
        from gridtwin.optimization.gwo import GreyWolfOptimizer
        return GreyWolfOptimizer(population_size=population_size, iterations=iterations)
    if algorithm == "fa":
        from gridtwin.optimization.firefly import FireflyAlgorithm
        return FireflyAlgorithm(population_size=population_size, iterations=iterations)
    if algorithm == "smo-fa":
        from gridtwin.optimization.hybrid_smo_fa import ExperimentalSMOFA
        return ExperimentalSMOFA(population_size=population_size, iterations=iterations)
    if algorithm == "nsga2":
        from gridtwin.optimization.nsga2 import NSGAII
        return NSGAII(population_size=max(4, population_size), generations=iterations)
    raise ValueError(f"unsupported optimization algorithm: {algorithm}")


class OptimizationEMSController:
    """Optimize an assumed-profile horizon and execute only its first interval.

    Future values use persistence of the current measurements. This is an
    explicit assumed-profile experiment, not a forecast. Optimizer state is not
    shared with the physical simulator; each call receives an immutable EMS
    context and returns a dispatch request.
    """

    def __init__(
        self,
        *,
        algorithm: str,
        random_seed: int,
        population_size: int = 12,
        iterations: int = 10,
        horizon_steps: int = 3,
        objective_mode: str = "economic",
        objective_scales: tuple[float, float, float, float] = (1000.0, 100.0, 100.0, 100.0),
        objective_weights: tuple[float, float, float, float] = (0.4, 0.3, 0.2, 0.1),
    ) -> None:
        if population_size < 2 or iterations <= 0 or horizon_steps <= 0:
            raise ValueError("population_size, iterations and horizon_steps must be positive")
        if objective_mode not in ("economic", "multi_objective"):
            raise ValueError("objective_mode must be economic or multi_objective")
        if objective_mode == "multi_objective" and algorithm != "nsga2":
            raise ValueError("multi_objective mode requires nsga2")
        if len(objective_weights) != 4 or any(not isfinite(v) or v < 0 for v in objective_weights):
            raise ValueError("objective_weights must contain four finite nonnegative values")
        if abs(sum(objective_weights) - 1.0) > 1e-9:
            raise ValueError("objective_weights must sum to one")
        if random_seed < 0:
            raise ValueError("random_seed must be nonnegative")
        self.algorithm = algorithm
        self.random_seed = random_seed
        self.population_size = population_size
        self.iterations = iterations
        self.horizon_steps = horizon_steps
        self.objective_mode = objective_mode
        self.objective_scales = objective_scales
        self.objective_weights = objective_weights
        self.records: list[OptimizationStepRecord] = []

    @staticmethod
    def _problem(context: EMSContext, horizon_steps: int) -> EMSOptimizationInputs:
        if context.battery is None:
            raise ValueError("optimization EMS currently requires a configured battery")
        loads = context.loads or (LoadDispatchSetpoint("aggregate", 0.0, 0.0),)
        profiles = tuple((load.demand_active_kw,) * horizon_steps for load in loads)
        finite_import_bound = (
            sum(load.demand_active_kw for load in loads)
            + context.battery.max_charge_power_kw
            + context.pv_available_kw
            + context.wind_available_kw
        )
        finite_export_bound = (
            context.pv_available_kw
            + context.wind_available_kw
            + context.battery.max_charge_power_kw
        )
        import_limit = context.grid_import_limit_kw
        export_limit = context.grid_export_limit_kw
        if not isfinite(import_limit):
            import_limit = finite_import_bound
        if not isfinite(export_limit):
            export_limit = finite_export_bound
        load_specs_by_id = {spec.id: spec for spec in context.load_specs}
        ordered_specs = tuple(
            load_specs_by_id[load.load_id]
            for load in loads
            if load.load_id in load_specs_by_id
        )
        elapsed_by_id = dict(context.interruption_duration_hours_by_load)
        first_step_minimums = tuple(
            (
                spec.max_served_fraction
                if (
                    spec.max_interruption_duration_hours is not None
                    and elapsed_by_id.get(spec.id, 0.0) + 1e-9
                    >= spec.max_interruption_duration_hours
                )
                else spec.min_served_fraction
            )
            for spec in ordered_specs
        )
        return EMSOptimizationInputs(
            load_by_priority_kw=profiles,
            pv_available_kw=(context.pv_available_kw,) * horizon_steps,
            wind_available_kw=(context.wind_available_kw,) * horizon_steps,
            import_price_per_kwh=(context.grid_import_price_per_kwh,) * horizon_steps,
            export_price_per_kwh=(context.grid_export_price_per_kwh,) * horizon_steps,
            timestep_hours=context.timestep_hours,
            initial_soc=context.battery_soc if context.battery_soc is not None else context.battery.initial_soc,
            battery=context.battery,
            grid_import_limit_kw=import_limit if context.grid_available else 0.0,
            grid_export_limit_kw=export_limit if context.grid_available else 0.0,
            islanded=not context.grid_available,
            load_priority_weights=tuple(
                spec.priority_weight for spec in ordered_specs
            ) if ordered_specs else (),
            load_first_step_min_served_fractions=(
                first_step_minimums if ordered_specs else ()
            ),
            load_specs=ordered_specs,
            statcoms=context.statcoms,
            conventional_generator=context.conventional_generator,
            generator_available_kw=(
                (context.generator_available_kw,) * horizon_steps
                if context.conventional_generator is not None
                else ()
            ),
            carbon_price_per_kg=context.carbon_price_per_kg,
            initial_generator_power_kw=(
                context.previous_dispatch.conventional_generator_kw
                if context.previous_dispatch is not None
                else (
                    context.conventional_generator.initial_power_kw
                    if context.conventional_generator is not None
                    else 0.0
                )
            ),
            initial_battery_power_kw=(
                context.previous_dispatch.battery_active_kw
                if context.previous_dispatch is not None
                else 0.0
            ),
            network_constraint_evaluator=(
                (lambda candidate: _evaluate_network_candidate(context, candidate).inequality_constraints)
                if context.network_constraint_evaluator is not None
                else None
            ),
        )

    @staticmethod
    def _rank(candidate: CandidateSolution) -> tuple[float, ...]:
        violation = sum(max(0.0, value) for value in candidate.evaluation.inequality_constraints)
        return (0.0 if violation <= 1e-9 else 1.0, violation, *candidate.evaluation.objectives)

    def dispatch(self, context: EMSContext) -> EMSDecision:
        inputs = self._problem(context, self.horizon_steps)
        base = EMSOptimizationProblem(inputs)
        problem: OptimizationProblem
        if self.objective_mode == "multi_objective":
            problem = ParetoEMSOptimizationProblem(inputs, self.objective_scales)
        else:
            problem = base
        optimizer = make_optimizer(
            self.algorithm,
            population_size=self.population_size,
            iterations=self.iterations,
        )
        step = len(self.records)
        seed = self.random_seed + step
        result: OptimizationResult = optimizer.optimize(problem, seed)
        if not result.candidates:
            raise RuntimeError(f"{self.algorithm} returned no candidates at simulation step {step}")
        repaired_candidates: list[CandidateSolution] = []
        repaired_count = 0
        repair = getattr(problem, "repair", None)
        for candidate in result.candidates:
            decision = tuple(repair(candidate.decision)) if callable(repair) else candidate.decision
            repaired_count += decision != candidate.decision
            repaired_candidates.append(CandidateSolution(decision, problem.evaluate(decision)))
        selected = min(
            repaired_candidates,
            key=lambda candidate: (
                self._rank(candidate)[:2],
                sum(
                    weight * value
                    for weight, value in zip(self.objective_weights, candidate.evaluation.objectives)
                ) if len(candidate.evaluation.objectives) == 4 else candidate.evaluation.objectives,
            ),
        )
        violation = sum(max(0.0, value) for value in selected.evaluation.inequality_constraints)
        feasibility_rate = sum(item.evaluation.feasible for item in repaired_candidates) / len(repaired_candidates)
        self.records.append(
            OptimizationStepRecord(
                step, result, selected, feasibility_rate, self.algorithm,
                (
                    tuple(item.name for item in base.constraints)
                    + (
                        (
                            "ac_power_flow_convergence",
                            "ac_topology_valid",
                            "ac_undervoltage_pu",
                            "ac_overvoltage_pu",
                            "ac_thermal_overload_fraction",
                            "ac_grid_exchange_overload_fraction",
                        )
                        if context.network_constraint_evaluator is not None
                        else ()
                    )
                ),
                repaired_count,
            )
        )
        dispatch = base.decode(selected.decision)

        loads: list[LoadDispatchSetpoint] = []
        for index, load in enumerate(context.loads):
            requested = load.demand_active_kw
            shed = dispatch.load_shed_by_priority_kw[index][0]
            served_fraction = 1.0 if requested <= 1e-12 else max(0.0, min(1.0, (requested - shed) / requested))
            loads.append(LoadDispatchSetpoint(
                load.load_id, requested, load.demand_reactive_kvar, served_fraction
            ))
        q_by_device = {
            spec.id: dispatch.statcom_q_kvar[index][0]
            for index, spec in enumerate(context.statcoms)
            if index < len(dispatch.statcom_q_kvar)
        }
        request = CoordinatedDispatchRequest(
            pv_active_kw=dispatch.pv_used_kw[0],
            pv_available_kw=context.pv_available_kw,
            pv_reactive_kvar=context.pv_available_reactive_kvar,
            wind_active_kw=dispatch.wind_used_kw[0],
            wind_available_kw=context.wind_available_kw,
            wind_reactive_kvar=context.wind_available_reactive_kvar,
            battery_active_kw=dispatch.battery_power_kw[0],
            battery_reactive_kvar=(
                dispatch.battery_reactive_kvar[0]
                if dispatch.battery_reactive_kvar
                else context.battery_requested_reactive_kvar
            ),
            battery_available_discharge_kw=max(0.0, dispatch.battery_power_kw[0]),
            battery_available_charge_kw=max(0.0, -dispatch.battery_power_kw[0]),
            conventional_generator_kw=(
                dispatch.conventional_generation_kw[0]
                if dispatch.conventional_generation_kw
                else 0.0
            ),
            conventional_generator_available_kw=context.generator_available_kw,
            conventional_generator_reactive_kvar=(
                context.conventional_generator.reactive_power_kvar
                if context.conventional_generator is not None
                and dispatch.conventional_generation_kw
                and dispatch.conventional_generation_kw[0] > 0
                else 0.0
            ),
            grid_import_kw=dispatch.grid_import_kw[0],
            grid_export_kw=dispatch.grid_export_kw[0],
            grid_import_limit_kw=context.grid_import_limit_kw if context.grid_available else 0.0,
            grid_export_limit_kw=context.grid_export_limit_kw if context.grid_available else 0.0,
            statcom_reactive_kvar=sum(q_by_device.values()),
            loads=tuple(loads),
        )
        trace = [f"optimization:{self.algorithm}", f"assumed_profile:persistence:horizon={self.horizon_steps}"]
        if repaired_count:
            trace.append(f"feasibility_repair:candidates={repaired_count}")
        if violation > 1e-9:
            trace.append(f"infeasible_candidate:constraint_violation={violation:.12g}")
        return EMSDecision(request, tuple(trace))

    def records_as_dicts(self) -> tuple[dict[str, Any], ...]:
        """Return JSON-friendly per-step optimization diagnostics."""
        return tuple({
            "step": item.step,
            "algorithm": item.algorithm,
            "algorithm_parameters": {
                "population_size": self.population_size,
                "iterations": self.iterations,
                "horizon_steps": self.horizon_steps,
                "objective_mode": self.objective_mode,
                "objective_scales": list(self.objective_scales),
                "objective_weights": list(self.objective_weights),
            },
            "optimizer_parameters": asdict(
                make_optimizer(
                    self.algorithm,
                    population_size=self.population_size,
                    iterations=self.iterations,
                )
            ),
            "seed": item.result.random_seed,
            "runtime_seconds": item.result.runtime_seconds,
            "evaluations": item.result.evaluations,
            "feasibility_rate": item.feasibility_rate,
            "repaired_candidate_count": item.repaired_candidate_count,
            "objectives": list(item.selected_candidate.evaluation.objectives),
            "objective_names": (
                ["economic_cost", "weighted_unserved_energy", "renewable_curtailment", "battery_throughput"]
                if len(item.selected_candidate.evaluation.objectives) == 4
                else ["economic_cost"]
            ),
            "constraint_names": list(item.constraint_names),
            "constraint_values": list(item.selected_candidate.evaluation.inequality_constraints),
            "constraint_violations": [
                {"constraint": name, "excess": value}
                for name, value in zip(item.constraint_names, item.selected_candidate.evaluation.inequality_constraints)
                if value > 0
            ],
            "candidate_objectives": [
                {
                    "objectives": list(candidate.evaluation.objectives),
                    "feasible": candidate.evaluation.feasible,
                }
                for candidate in item.result.candidates
            ],
            "convergence_history": [asdict(record) for record in item.result.convergence_history],
        } for item in self.records)
