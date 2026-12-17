"""Receding-horizon optimizer implementation of the common EMS contract."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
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
from gridtwin.optimization.common import (
    count_unique_decisions,
    normalised_distance,
)
from gridtwin.optimization.problem import (
    CandidateSolution,
    Evaluation,
    OptimizationProblem,
    OptimizationResult,
    evaluate_candidate,
)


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
    candidate_diagnostics: dict[str, Any] | None = None


@dataclass(frozen=True)
class _CandidateEvaluation:
    original_decision: tuple[float, ...]
    original_evaluation: Evaluation
    repaired_decision: tuple[float, ...]
    repaired_evaluation: Evaluation
    generation: int = 0


class _RepairingOptimizationProblem:
    """Evaluate every optimizer position through the EMS repair projection."""

    def __init__(self, problem: OptimizationProblem) -> None:
        self.problem = problem
        self.dimension = problem.dimension
        self.bounds = problem.bounds
        self._repair = getattr(problem, "repair", None)
        self.evaluations: list[_CandidateEvaluation] = []
        self.repair_failure_count = 0
        self.invalid_candidate_count = 0
        self.current_generation = 0
        self._by_original: dict[tuple[float, ...], _CandidateEvaluation] = {}

    def begin_generation(self, generation: int) -> None:
        """Record the optimizer generation that subsequent evaluations belong to."""
        if generation < 0:
            raise ValueError("generation must be nonnegative")
        self.current_generation = generation

    def evaluate(self, decision: tuple[float, ...]) -> Evaluation:
        original = tuple(float(value) for value in decision)
        try:
            original_evaluation = evaluate_candidate(self.problem, original).evaluation
        except (TypeError, ValueError):
            self.invalid_candidate_count += 1
            raise

        try:
            repaired = (
                tuple(float(value) for value in self._repair(original))
                if callable(self._repair)
                else original
            )
            repaired_evaluation = evaluate_candidate(
                self.problem, repaired
            ).evaluation
        except (ArithmeticError, TypeError, ValueError) as error:
            self.repair_failure_count += 1
            raise RuntimeError(
                f"candidate repair or repaired evaluation failed for {original!r}"
            ) from error

        evaluated = _CandidateEvaluation(
            original,
            original_evaluation,
            repaired,
            repaired_evaluation,
            self.current_generation,
        )
        self.evaluations.append(evaluated)
        self._by_original[original] = evaluated
        return repaired_evaluation


def make_optimizer(
    algorithm: str,
    *,
    population_size: int,
    iterations: int,
    convergence_patience: int | None = None,
    convergence_tolerance: float = 0.0,
    convergence_min_generations: int = 1,
    objective_direction: str = "min",
    diversity_tolerance: float = 1e-6,
) -> Any:
    """Build an optimizer with explicit computational and convergence limits."""
    if algorithm == "pso":
        from gridtwin.optimization.pso import ParticleSwarmOptimizer
        return ParticleSwarmOptimizer(
            population_size=population_size,
            iterations=iterations,
            convergence_patience=convergence_patience,
            convergence_tolerance=convergence_tolerance,
            convergence_min_generations=convergence_min_generations,
            objective_direction=objective_direction,
            diversity_tolerance=diversity_tolerance,
        )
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
        convergence_patience: int | None = None,
        convergence_tolerance: float = 0.0,
        convergence_min_generations: int = 1,
        objective_direction: str = "min",
        diversity_tolerance: float = 1e-6,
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
        if convergence_patience is not None and convergence_patience < 1:
            raise ValueError("convergence_patience must be at least one generation")
        if not isfinite(convergence_tolerance) or convergence_tolerance < 0:
            raise ValueError("convergence_tolerance must be finite and nonnegative")
        if convergence_min_generations < 1:
            raise ValueError("convergence_min_generations must be at least one")
        if objective_direction not in ("min", "max"):
            raise ValueError("objective_direction must be 'min' or 'max'")
        if not isfinite(diversity_tolerance) or diversity_tolerance < 0:
            raise ValueError("diversity_tolerance must be finite and nonnegative")
        self.algorithm = algorithm
        self.random_seed = random_seed
        self.population_size = population_size
        self.iterations = iterations
        self.horizon_steps = horizon_steps
        self.objective_mode = objective_mode
        self.objective_scales = objective_scales
        self.objective_weights = objective_weights
        self.convergence_patience = convergence_patience
        self.convergence_tolerance = convergence_tolerance
        self.convergence_min_generations = convergence_min_generations
        self.objective_direction = objective_direction
        self.diversity_tolerance = diversity_tolerance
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
    def _rank(
        candidate: CandidateSolution,
        objective_direction: str = "min",
    ) -> tuple[float, ...]:
        violation = sum(
            max(0.0, value) for value in candidate.evaluation.inequality_constraints
        )
        sign = 1.0 if objective_direction == "min" else -1.0
        return (
            0.0 if violation <= 1e-9 else 1.0,
            violation,
            *(sign * value for value in candidate.evaluation.objectives),
        )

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
            convergence_patience=self.convergence_patience,
            convergence_tolerance=self.convergence_tolerance,
            convergence_min_generations=self.convergence_min_generations,
            objective_direction=self.objective_direction,
            diversity_tolerance=self.diversity_tolerance,
        )
        step = len(self.records)
        seed = self.random_seed + step
        repairing_problem = _RepairingOptimizationProblem(problem)
        result: OptimizationResult = optimizer.optimize(repairing_problem, seed)
        if not result.candidates:
            raise RuntimeError(
                f"{self.algorithm} returned no candidates at simulation step {step}"
            )
        repaired_candidates: list[CandidateSolution] = []
        for candidate in result.candidates:
            evaluated = repairing_problem._by_original.get(candidate.decision)
            if evaluated is None:
                raise RuntimeError(
                    "optimizer returned a candidate without a matching repaired evaluation"
                )
            repaired_candidates.append(
                CandidateSolution(
                    evaluated.repaired_decision,
                    evaluated.repaired_evaluation,
                )
            )
        sign = 1.0 if self.objective_direction == "min" else -1.0

        def raw_objective_score(candidate: CandidateSolution) -> float:
            objectives = candidate.evaluation.objectives
            if len(objectives) == 4:
                return float(
                    sum(
                        weight * value
                        for weight, value in zip(
                            self.objective_weights, objectives
                        )
                    )
                )
            return float(objectives[0]) if objectives else 0.0

        def selection_key(candidate: CandidateSolution) -> tuple[Any, ...]:
            return (
                self._rank(candidate, self.objective_direction)[:2],
                sign * raw_objective_score(candidate),
            )

        evaluated_candidates = repairing_problem.evaluations

        def candidate_for(item: _CandidateEvaluation) -> CandidateSolution:
            return CandidateSolution(
                item.repaired_decision, item.repaired_evaluation
            )

        best_feasible_item: _CandidateEvaluation | None = None
        for item in evaluated_candidates:
            candidate = candidate_for(item)
            if not candidate.evaluation.feasible:
                continue
            if (
                best_feasible_item is None
                or selection_key(candidate)
                < selection_key(candidate_for(best_feasible_item))
            ):
                best_feasible_item = item

        if best_feasible_item is not None:
            selected = candidate_for(best_feasible_item)
            selected_original = best_feasible_item.original_decision
            if not any(
                normalised_distance(
                    candidate.decision,
                    selected.decision,
                    repairing_problem.bounds,
                )
                <= self.diversity_tolerance
                for candidate in repaired_candidates
            ):
                repaired_candidates.append(selected)
        else:
            selected_index = min(
                range(len(repaired_candidates)),
                key=lambda index: selection_key(repaired_candidates[index]),
            )
            selected = repaired_candidates[selected_index]
            original_matches = [
                item
                for item in evaluated_candidates
                if normalised_distance(
                    item.repaired_decision,
                    selected.decision,
                    repairing_problem.bounds,
                )
                <= self.diversity_tolerance
                and item.repaired_evaluation == selected.evaluation
            ]
            if not original_matches:
                raise RuntimeError(
                    "selected repaired candidate lacks a matching original decision"
                )
            selected_original = original_matches[-1].original_decision
        result = replace(result, candidates=tuple(repaired_candidates))
        violation = sum(
            max(0.0, value)
            for value in selected.evaluation.inequality_constraints
        )
        total_evaluations = len(evaluated_candidates)
        feasible_before = sum(
            item.original_evaluation.feasible for item in evaluated_candidates
        )
        feasible_after = sum(
            item.repaired_evaluation.feasible for item in evaluated_candidates
        )
        repaired_count = sum(
            normalised_distance(
                item.original_decision,
                item.repaired_decision,
                repairing_problem.bounds,
            )
            > self.diversity_tolerance
            for item in evaluated_candidates
        )
        infeasible_after = total_evaluations - feasible_after
        feasibility_rate = (
            feasible_after / total_evaluations if total_evaluations else 0.0
        )

        known_network_constraints = (
            "ac_power_flow_convergence",
            "ac_topology_valid",
            "ac_undervoltage_pu",
            "ac_overvoltage_pu",
            "ac_thermal_overload_fraction",
            "ac_grid_exchange_overload_fraction",
        )
        constraint_names = tuple(item.name for item in base.constraints)
        additional_constraints = (
            len(selected.evaluation.inequality_constraints) - len(constraint_names)
        )
        if additional_constraints > 0:
            network_names = (
                known_network_constraints
                if additional_constraints == len(known_network_constraints)
                else tuple(
                    f"ac_constraint_{index}"
                    for index in range(additional_constraints)
                )
            )
            constraint_names += network_names

        def violation_metrics(
            evaluations: tuple[Evaluation, ...],
        ) -> dict[str, dict[str, float | int]]:
            counts = {name: 0 for name in constraint_names}
            magnitudes = {name: 0.0 for name in constraint_names}
            for evaluation in evaluations:
                for name, value in zip(
                    constraint_names, evaluation.inequality_constraints
                ):
                    if value > 0:
                        counts[name] += 1
                        magnitudes[name] += value
            return {
                name: {
                    "count": counts[name],
                    "total_excess": magnitudes[name],
                }
                for name in constraint_names
            }

        original_candidates = tuple(
            CandidateSolution(item.original_decision, item.original_evaluation)
            for item in evaluated_candidates
        )
        repaired_evaluations = tuple(
            item.repaired_evaluation for item in evaluated_candidates
        )
        best_before_candidate = (
            min(original_candidates, key=selection_key)
            if original_candidates
            else None
        )
        best_feasible = (
            candidate_for(best_feasible_item)
            if best_feasible_item is not None
            else None
        )
        variable_names = tuple(variable.name for variable in base.variables)
        repair_changes = [
            {
                "index": index,
                "variable": variable_names[index],
                "before": before,
                "after": after,
            }
            for index, (before, after) in enumerate(
                zip(selected_original, selected.decision)
            )
            if normalised_distance(
                (before,),
                (after,),
                (
                    (base.bounds[0][index],),
                    (base.bounds[1][index],),
                ),
            )
            > self.diversity_tolerance
        ]

        def objective_summary(
            items: list[_CandidateEvaluation],
            *,
            repaired: bool,
        ) -> tuple[float | None, float | None, float | None]:
            if not items:
                return None, None, None
            if repaired:
                values = [
                    raw_objective_score(candidate_for(item))
                    for item in items
                ]
            else:
                values = [
                    raw_objective_score(
                        CandidateSolution(
                            item.original_decision,
                            item.original_evaluation,
                        )
                    )
                    for item in items
                ]
            best_index = min(
                range(len(values)), key=lambda index: sign * values[index]
            )
            worst_index = max(
                range(len(values)), key=lambda index: sign * values[index]
            )
            return (
                values[best_index],
                sum(values) / len(values),
                values[worst_index],
            )

        grouped: dict[int, list[_CandidateEvaluation]] = {}
        for item in evaluated_candidates:
            grouped.setdefault(item.generation, []).append(item)
        per_generation: list[dict[str, Any]] = []
        previous_feasible_signed: float | None = None
        global_best_feasible_signed: float | None = None
        global_best_feasible_raw: float | None = None
        for generation in sorted(grouped):
            items = grouped[generation]
            count = len(items)
            raw_decisions = [item.original_decision for item in items]
            repaired_decisions = [item.repaired_decision for item in items]
            unique_raw = count_unique_decisions(
                raw_decisions,
                repairing_problem.bounds,
                self.diversity_tolerance,
            )
            unique_repaired = count_unique_decisions(
                repaired_decisions,
                repairing_problem.bounds,
                self.diversity_tolerance,
            )
            modified_count = sum(
                normalised_distance(
                    item.original_decision,
                    item.repaired_decision,
                    repairing_problem.bounds,
                )
                > self.diversity_tolerance
                for item in items
            )
            generation_feasible_before = sum(
                item.original_evaluation.feasible for item in items
            )
            generation_feasible_after = sum(
                item.repaired_evaluation.feasible for item in items
            )
            generation_best_before, mean_before, worst_before = objective_summary(
                items, repaired=False
            )
            best_after, mean_after, worst_after = objective_summary(
                items, repaired=True
            )
            feasible_items = [
                (item, raw_objective_score(candidate_for(item)))
                for item in items
                if item.repaired_evaluation.feasible
            ]
            feasible_raw: float | None
            if feasible_items:
                feasible_item, feasible_raw = min(
                    feasible_items, key=lambda pair: sign * pair[1]
                )
                feasible_signed: float | None = sign * feasible_raw
                feasible_objectives: list[float] | None = list(
                    feasible_item.repaired_evaluation.objectives
                )
            else:
                feasible_raw = None
                feasible_signed = None
                feasible_objectives = None
            improvement = (
                previous_feasible_signed - feasible_signed
                if previous_feasible_signed is not None
                and feasible_signed is not None
                else None
            )
            previous_feasible_signed = feasible_signed
            previous_global_signed = global_best_feasible_signed
            if (
                feasible_signed is not None
                and (
                    global_best_feasible_signed is None
                    or feasible_signed < global_best_feasible_signed
                )
            ):
                global_best_feasible_signed = feasible_signed
                global_best_feasible_raw = feasible_raw
            global_improvement = (
                previous_global_signed - global_best_feasible_signed
                if previous_global_signed is not None
                and global_best_feasible_signed is not None
                else None
            )
            collapse_count = max(0, unique_raw - unique_repaired)
            per_generation.append(
                {
                    "generation": generation,
                    "candidate_count": count,
                    "unique_raw_candidates": unique_raw,
                    "unique_repaired_candidates": unique_repaired,
                    "raw_diversity_ratio": unique_raw / count if count else 0.0,
                    "repaired_diversity_ratio": (
                        unique_repaired / count if count else 0.0
                    ),
                    "repair_modified_count": modified_count,
                    "repair_modified_fraction": (
                        modified_count / count if count else 0.0
                    ),
                    "repair_modified_percent": (
                        100.0 * modified_count / count if count else 0.0
                    ),
                    "feasible_before_repair": generation_feasible_before,
                    "feasible_before_repair_fraction": (
                        generation_feasible_before / count if count else 0.0
                    ),
                    "feasible_after_repair": generation_feasible_after,
                    "feasible_after_repair_fraction": (
                        generation_feasible_after / count if count else 0.0
                    ),
                    "feasible_candidate_count": generation_feasible_after,
                    "best_objective_before_repair": generation_best_before,
                    "mean_objective_before_repair": mean_before,
                    "worst_objective_before_repair": worst_before,
                    "best_objective_after_repair": best_after,
                    "mean_objective_after_repair": mean_after,
                    "worst_objective_after_repair": worst_after,
                    "best_objective": best_after,
                    "mean_objective": mean_after,
                    "worst_objective": worst_after,
                    "best_feasible_objective_after_repair": feasible_raw,
                    "best_feasible_objectives_after_repair": feasible_objectives,
                    "objective_improvement": improvement,
                    "global_best_feasible_objective_so_far": (
                        global_best_feasible_raw
                    ),
                    "global_best_feasible_improvement": global_improvement,
                    "repair_induced_collapse_count": collapse_count,
                    "repair_induced_collapse_fraction": (
                        collapse_count / unique_raw if unique_raw else 0.0
                    ),
                    "repair_induced_candidate_collapse": collapse_count > 0,
                    "objective_definition": (
                        "weighted_sum_of_four_objectives"
                        if items
                        and len(items[0].repaired_evaluation.objectives) == 4
                        else "first_objective"
                    ),
                }
            )

        best_feasible_details: dict[str, Any] | None = None
        if best_feasible is not None:
            best_feasible_details = {
                "decision": list(best_feasible.decision),
                "objectives": list(best_feasible.evaluation.objectives),
                "objective_score": raw_objective_score(best_feasible),
                "constraint_values": list(
                    best_feasible.evaluation.inequality_constraints
                ),
                "feasible": best_feasible.evaluation.feasible,
                "generation": (
                    best_feasible_item.generation
                    if best_feasible_item is not None
                    else None
                ),
                "dispatch": asdict(base.decode(best_feasible.decision)),
            }
        candidate_diagnostics = {
            "total_candidates_evaluated": total_evaluations,
            "feasible_before_repair": feasible_before,
            "feasible_after_repair": feasible_after,
            "modified_by_repair": repaired_count,
            "remain_infeasible_after_repair": infeasible_after,
            "repair_failure_count": repairing_problem.repair_failure_count,
            "invalid_candidate_count": repairing_problem.invalid_candidate_count,
            "no_feasible_candidate": feasible_after == 0,
            "constraint_violations": {
                "before_repair": violation_metrics(tuple(
                    item.original_evaluation for item in evaluated_candidates
                )),
                "after_repair": violation_metrics(repaired_evaluations),
            },
            "best_objective_before_repair": (
                list(best_before_candidate.evaluation.objectives)
                if best_before_candidate
                else None
            ),
            "best_objective_after_repair": (
                list(
                    min(
                        (candidate_for(item) for item in evaluated_candidates),
                        key=selection_key,
                    ).evaluation.objectives
                )
                if evaluated_candidates
                else None
            ),
            "best_feasible_candidate": (
                list(best_feasible.decision) if best_feasible else None
            ),
            "best_feasible_candidate_details": best_feasible_details,
            "per_generation": per_generation,
            "selected_candidate": {
                "original_candidate": list(selected_original),
                "repaired_candidate": list(selected.decision),
                "repair_changes": repair_changes,
                "constraint_values": list(
                    selected.evaluation.inequality_constraints
                ),
                "objective_values": list(selected.evaluation.objectives),
                "feasible": selected.evaluation.feasible,
            },
        }
        self.records.append(
            OptimizationStepRecord(
                step, result, selected, feasibility_rate, self.algorithm,
                constraint_names, repaired_count, candidate_diagnostics,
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
                "convergence_patience": self.convergence_patience,
                "convergence_tolerance": self.convergence_tolerance,
                "convergence_min_generations": self.convergence_min_generations,
                "objective_direction": self.objective_direction,
                "diversity_tolerance": self.diversity_tolerance,
            },
            "optimizer_parameters": asdict(
                make_optimizer(
                    self.algorithm,
                    population_size=self.population_size,
                    iterations=self.iterations,
                    convergence_patience=self.convergence_patience,
                    convergence_tolerance=self.convergence_tolerance,
                    convergence_min_generations=(
                        self.convergence_min_generations
                    ),
                    objective_direction=self.objective_direction,
                    diversity_tolerance=self.diversity_tolerance,
                )
            ),
            "seed": item.result.random_seed,
            "runtime_seconds": item.result.runtime_seconds,
            "evaluations": item.result.evaluations,
            "max_iterations": item.result.max_iterations,
            "iterations_executed": item.result.iterations_executed,
            "stopping_generation": item.result.stopping_generation,
            "termination_reason": item.result.termination_reason,
            "converged": item.result.converged,
            "feasible_candidate_found": item.result.feasible_candidate_found,
            "feasibility_rate": item.feasibility_rate,
            "feasibility_rate_before_repair": (
                item.candidate_diagnostics["feasible_before_repair"]
                / item.candidate_diagnostics["total_candidates_evaluated"]
                if item.candidate_diagnostics
                and item.candidate_diagnostics["total_candidates_evaluated"]
                else 0.0
            ),
            "feasibility_rate_after_repair": item.feasibility_rate,
            "repaired_candidate_count": item.repaired_candidate_count,
            "candidate_diagnostics": item.candidate_diagnostics,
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
