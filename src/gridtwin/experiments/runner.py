"""Reproducible, optimizer-independent experiment orchestration."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
from time import perf_counter
from typing import Any, Mapping, Sequence

from gridtwin.optimization.base import Optimizer
from gridtwin.core.interfaces import OptimizationProblem
from gridtwin.experiments.reproducibility import validate_seed
from gridtwin.evaluation.network_metrics import summarize_network_result
from gridtwin.experiments.scenarios import ExperimentScenario, OutputDecoder
from gridtwin.optimization.problem import (
    CandidateSolution,
    ConvergenceRecord,
    OptimizationResult,
)


@dataclass(frozen=True)
class ExperimentRecord:
    name: str
    random_seed: int
    result: OptimizationResult
    configuration: Mapping[str, Any] = field(default_factory=dict)
    algorithm: str = "optimizer"
    algorithm_parameters: Mapping[str, Any] = field(default_factory=dict)
    objective_values: tuple[float, ...] = ()
    constraint_violations: tuple[float, ...] = ()
    feasible: bool = False
    execution_time_seconds: float = 0.0
    convergence_history: tuple[ConvergenceRecord, ...] = ()
    energy_dispatch: Mapping[str, Any] = field(default_factory=dict)
    battery_soc_history: tuple[float, ...] = ()
    network_results: Mapping[str, Any] = field(default_factory=dict)
    network_metrics: Mapping[str, Any] = field(default_factory=dict)
    decision: tuple[float, ...] = ()


def _parameters(optimizer: Optimizer) -> dict[str, Any]:
    if is_dataclass(optimizer):
        return asdict(optimizer)
    return dict(vars(optimizer)) if hasattr(optimizer, "__dict__") else {}


def _inferred_configuration(problem: OptimizationProblem) -> dict[str, Any]:
    inputs = getattr(problem, "inputs", None)
    if inputs is not None:
        return {"problem_type": type(problem).__name__, "inputs": inputs}
    return {
        "problem_type": type(problem).__name__,
        "dimension": problem.dimension,
        "bounds": problem.bounds,
    }


def _record_configuration(
    problem: OptimizationProblem, configuration: Mapping[str, Any] | None
) -> dict[str, Any]:
    inferred = _inferred_configuration(problem)
    if not configuration:
        return inferred
    result = dict(configuration)
    result.setdefault("problem_type", inferred["problem_type"])
    if "inputs" in inferred:
        result.setdefault("problem_inputs", inferred["inputs"])
    return result


def _mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    if is_dataclass(value):
        return asdict(value)
    return {}


def _best_candidate(candidates: Sequence[CandidateSolution]) -> CandidateSolution:
    if not candidates:
        raise ValueError("optimizer returned no candidate solutions")

    def rank(candidate: CandidateSolution) -> tuple[float, ...]:
        violations = tuple(max(0.0, value) for value in candidate.evaluation.inequality_constraints)
        total_violation = sum(violations)
        return (0.0 if total_violation == 0 else 1.0, total_violation, *candidate.evaluation.objectives)

    return min(candidates, key=rank)


def _decode_outputs(
    problem: OptimizationProblem,
    decision: tuple[float, ...],
    decoder: OutputDecoder | None,
) -> tuple[dict[str, Any], tuple[float, ...], dict[str, Any]]:
    decoded: Mapping[str, Any] = decoder(decision) if decoder is not None else {}
    outputs = dict(decoded)
    dispatch = _mapping(outputs.get("energy_dispatch", {}))
    soc = tuple(float(value) for value in outputs.get("battery_soc_history", ()))
    inputs = getattr(problem, "inputs", None)
    decoder = getattr(problem, "decode", None)
    if not callable(decoder):
        decoder = getattr(getattr(problem, "_ems", None), "decode", None)
    if callable(decoder) and inputs is not None and hasattr(inputs, "initial_soc"):
        ems_dispatch = decoder(decision)
        dispatch = asdict(ems_dispatch)
        soc = (inputs.initial_soc, *ems_dispatch.state_of_charge)
    network = _mapping(outputs.get("network_results", {}))
    return dispatch, soc, network


def _network_metrics(
    network: Mapping[str, Any],
    configuration: Mapping[str, Any],
    problem: OptimizationProblem,
) -> dict[str, Any]:
    if "metrics" in network and isinstance(network["metrics"], Mapping):
        return dict(network["metrics"])
    if not network.get("snapshots"):
        return {}
    inputs = getattr(problem, "inputs", None)
    timestep = configuration.get("timestep_hours", getattr(inputs, "timestep_hours", None))
    if timestep is None:
        return {}
    load = configuration.get("load_kw")
    renewable = configuration.get("renewable_generation_kw")
    if inputs is not None and load is None and hasattr(inputs, "load_by_priority_kw"):
        load = tuple(sum(group[step] for group in inputs.load_by_priority_kw) for step in range(inputs.horizon_steps))
        renewable = tuple(
            inputs.pv_available_kw[step] + inputs.wind_available_kw[step]
            for step in range(inputs.horizon_steps)
        )
    if load is None and "load_kw" in configuration:
        load = configuration["load_kw"]
    if renewable is None and "renewable_generation_kw" in configuration:
        renewable = configuration["renewable_generation_kw"]
    metrics = summarize_network_result(
        network,
        float(timestep),
        load_kw=load,
        renewable_generation_kw=renewable,
    )
    return {
        name: getattr(metrics, name)
        for name in metrics.__dataclass_fields__
    }


def run_experiment(
    name: str,
    problem: OptimizationProblem,
    optimizer: Optimizer,
    random_seed: int,
    *,
    configuration: Mapping[str, Any] | None = None,
    algorithm: str | None = None,
    output_decoder: OutputDecoder | None = None,
) -> ExperimentRecord:
    """Run one seeded optimizer and preserve inputs, metrics, and decoded outputs."""

    validate_seed(random_seed)
    started_at = perf_counter()
    result = optimizer.optimize(problem, random_seed)
    elapsed = perf_counter() - started_at
    candidate = _best_candidate(result.candidates)
    evaluation = candidate.evaluation
    dispatch, soc, network = _decode_outputs(problem, candidate.decision, output_decoder)
    record_configuration = _record_configuration(problem, configuration)
    return ExperimentRecord(
        name=name,
        random_seed=random_seed,
        result=result,
        configuration=record_configuration,
        algorithm=algorithm or type(optimizer).__name__,
        algorithm_parameters=_parameters(optimizer),
        objective_values=evaluation.objectives,
        constraint_violations=tuple(
            value for value in evaluation.inequality_constraints if value > 0.0
        ),
        feasible=evaluation.feasible,
        execution_time_seconds=elapsed,
        convergence_history=result.convergence_history,
        energy_dispatch=dispatch,
        battery_soc_history=soc,
        network_results=network,
        network_metrics=_network_metrics(network, record_configuration, problem),
        decision=candidate.decision,
    )
