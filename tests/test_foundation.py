from dataclasses import dataclass
from typing import Sequence

import pytest
from pydantic import ValidationError

from gridtwin.algorithms.base import Optimizer
from gridtwin.components.models import BatterySpec
from gridtwin.cli import main
from gridtwin.config import SimulationConfig, load_config
from gridtwin.experiments.runner import run_experiment
from gridtwin.energy_management.interface import Dispatch, EnergyManagementInput
from gridtwin.networks.ieee33 import IEEE33Config, NetworkInput
from gridtwin.randomness import create_rng
from gridtwin.optimization.problem import (
    CandidateSolution,
    Evaluation,
    OptimizationProblem,
    OptimizationResult,
    evaluate_candidate,
)


def test_loads_example_configuration() -> None:
    config = load_config("examples/standalone.yaml")
    assert config.environment == "standalone"
    assert config.duration_hours == 24
    assert config.random_seed == 1729


def test_configuration_rejects_nonintegral_time_grid() -> None:
    with pytest.raises(ValidationError):
        SimulationConfig(
            environment="standalone",
            duration_hours=1,
            timestep_minutes=40,
            random_seed=0,
        )


def test_battery_ratings_validate_units_and_limits() -> None:
    battery = BatterySpec(
        capacity_kwh=20,
        max_charge_power_kw=5,
        max_discharge_power_kw=5,
        charge_efficiency=0.95,
        discharge_efficiency=0.95,
        min_soc=0.1,
        max_soc=0.9,
    )
    assert battery.capacity_kwh == 20
    with pytest.raises(ValidationError):
        BatterySpec(
            capacity_kwh=-1,
            max_charge_power_kw=5,
            max_discharge_power_kw=5,
            charge_efficiency=0.95,
            discharge_efficiency=0.95,
            min_soc=0.1,
            max_soc=0.9,
        )
    with pytest.raises(ValidationError):
        BatterySpec(
            capacity_kwh=20,
            max_charge_power_kw=5,
            max_discharge_power_kw=5,
            charge_efficiency=0.95,
            discharge_efficiency=0.95,
            min_soc=0.9,
            max_soc=0.1,
        )


@dataclass(frozen=True)
class QuadraticProblem:
    @property
    def dimension(self) -> int:
        return 1

    @property
    def bounds(self) -> tuple[tuple[float, ...], tuple[float, ...]]:
        return ((-1.0,), (1.0,))

    def evaluate(self, decision: Sequence[float]) -> Evaluation:
        return Evaluation((decision[0] ** 2,))


class TestOptimizer:
    def optimize(self, problem: OptimizationProblem, random_seed: int) -> OptimizationResult:
        decision = (0.25,)
        candidate = CandidateSolution(decision, problem.evaluate(decision))
        return OptimizationResult((candidate,), evaluations=1, runtime_seconds=0.0, random_seed=random_seed)


def test_experiment_passes_problem_to_optimizer_and_records_seed() -> None:
    optimizer: Optimizer = TestOptimizer()
    record = run_experiment("contract-check", QuadraticProblem(), optimizer, random_seed=11)
    assert record.random_seed == 11
    assert record.result.candidates[0].evaluation.objectives == (0.0625,)


def test_optimization_feasibility_uses_nonpositive_inequalities() -> None:
    assert Evaluation((1.0,), (-0.1, 0.0)).feasible
    assert not Evaluation((1.0,), (0.01,)).feasible


def test_candidate_evaluation_enforces_problem_bounds() -> None:
    candidate = evaluate_candidate(QuadraticProblem(), (0.25,))
    assert candidate.evaluation.objectives == (0.0625,)
    with pytest.raises(ValueError, match="within problem bounds"):
        evaluate_candidate(QuadraticProblem(), (1.1,))


def test_cli_validates_configuration(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["validate-config", "examples/standalone.yaml"]) == 0
    assert '"environment": "standalone"' in capsys.readouterr().out
    assert main(["validate-config", "examples/ieee33.yaml"]) == 0
    assert '"environment": "ieee33"' in capsys.readouterr().out


def test_dispatch_and_ieee33_inputs_enforce_physical_bounds() -> None:
    battery = BatterySpec(
        capacity_kwh=20,
        max_charge_power_kw=5,
        max_discharge_power_kw=4,
        charge_efficiency=0.95,
        discharge_efficiency=0.95,
        min_soc=0.1,
        max_soc=0.9,
    )
    inputs = EnergyManagementInput((2.0,), (1.0,), (0.2,), (0.1,), 1.0, 0.5, battery)
    assert Dispatch((1.0,), (0.0,)).validate_for(inputs)
    with pytest.raises(ValueError, match="exceeds battery rating"):
        Dispatch((6.0,), (0.0,)).validate_for(inputs)
    with pytest.raises(ValueError, match="between 1 and 33"):
        NetworkInput(((34, 1.0),), ())
    assert IEEE33Config().max_voltage_pu == 1.05


def test_random_generator_is_reproducible_and_seed_scoped() -> None:
    first = create_rng(29).random(5)
    second = create_rng(29).random(5)
    assert (first == second).all()
    with pytest.raises(ValueError, match="nonnegative integer"):
        create_rng(-1)
