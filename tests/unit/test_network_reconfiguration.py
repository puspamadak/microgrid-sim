from gridtwin.network.topology import SwitchAction
from gridtwin.optimization.reconfiguration import (
    NetworkReconfigurationOptimizer,
    SwitchPlanEvaluation,
)


def test_network_reconfiguration_chooses_best_improving_feasible_ac_plan() -> None:
    baseline = SwitchPlanEvaluation((), True, 0.0, 12.0)
    plans = (
        (SwitchAction("tie_33", "close"),),
        (SwitchAction("tie_34", "close"),),
    )

    result = NetworkReconfigurationOptimizer().optimize(
        plans,
        baseline=baseline,
        evaluator=lambda actions: (
            SwitchPlanEvaluation(actions, False, 0.5, 1.0)
            if actions[0].switch_id == "tie_33"
            else SwitchPlanEvaluation(actions, True, 0.0, 8.0)
        ),
    )

    assert result.selected.actions == plans[1]
    assert len(result.evaluations) == 2


def test_network_reconfiguration_keeps_baseline_when_no_candidate_improves() -> None:
    baseline = SwitchPlanEvaluation((), True, 0.0, 8.0)
    result = NetworkReconfigurationOptimizer().optimize(
        ((SwitchAction("tie_33", "close"),),),
        baseline=baseline,
        evaluator=lambda actions: SwitchPlanEvaluation(actions, True, 0.0, 9.0),
    )

    assert result.selected == baseline
