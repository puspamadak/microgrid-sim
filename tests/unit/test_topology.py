import pytest

from gridtwin.network.topology import Branch, SwitchAction, SwitchingController


def _branches() -> tuple[Branch, ...]:
    return (
        Branch("a", 1, 2, 0.1, 0.1, 1.0),
        Branch("b", 2, 3, 0.1, 0.1, 1.0),
        Branch("tie", 3, 1, 0.1, 0.1, 1.0, branch_type="tie", switch_id="tie_1",
               switchable=True, normally_closed=False, switch_closed=False),
    )


def test_switch_candidate_is_validated_before_commit() -> None:
    controller = SwitchingController(_branches(), permitted_topology="meshed")
    candidate, branches = controller.validate_candidate(SwitchAction("tie_1", "close"))
    assert candidate.accepted
    assert branches[-1].switch_closed
    assert not controller.branches[-1].switch_closed
    committed = controller.request(SwitchAction("tie_1", "close"))
    assert committed.accepted
    assert controller.branches[-1].operational


def test_radiality_parallel_and_disconnected_checks() -> None:
    controller = SwitchingController(_branches(), permitted_topology="radial")
    assert controller.validate().valid
    rejected = controller.request(SwitchAction("tie_1", "close"))
    assert not rejected.accepted
    assert "meshed" in rejected.validation.errors[0]
    disconnected = SwitchingController(
        (Branch("a", 1, 2, 0.1, 0.1, 1.0), Branch("b", 3, 4, 0.1, 0.1, 1.0))
    ).validate()
    assert not disconnected.valid
    assert disconnected.island_count == 2
    assert "2 islands" in disconnected.errors[0]
    isolated = SwitchingController(
        (Branch("a", 1, 2, 0.1, 0.1, 1.0),
         Branch("open", 2, 3, 0.1, 0.1, 1.0, switch_id="s", switchable=True,
                normally_closed=False, switch_closed=False)),
        require_connected=False,
    ).validate()
    assert isolated.isolated_buses == (3,)
    assert any("isolated buses" in error for error in isolated.errors)
    parallel = SwitchingController(
        (Branch("a", 1, 2, 0.1, 0.1, 1.0), Branch("b", 2, 1, 0.2, 0.2, 1.0)),
        permitted_topology="any",
    ).validate()
    assert not parallel.valid
    assert any("parallel operational" in error for error in parallel.errors)


def test_unknown_switch_id_is_rejected() -> None:
    controller = SwitchingController(_branches())
    with pytest.raises(ValueError, match="unknown switch ID"):
        controller.request(SwitchAction("bad_switch", "open"))
