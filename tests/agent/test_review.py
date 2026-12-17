import json
from pathlib import Path

import pytest

from fabx.agent.graph_single import investigate, resume_if_ready
from fabx.eval.cases import Label
from fabx.tools.actions import ActionStore


def test_review_resumes_from_disk_and_decisions_are_idempotent(
    tmp_path: Path,
    cases: dict[str, tuple[Path, Label]],
) -> None:
    case, _ = cases["limited"]
    store = ActionStore(tmp_path / "actions.sqlite")
    report = investigate(case, tmp_path, "restartable", store)
    assert report.budget_used.model_calls == 2
    hold, pm = store.list(report.investigation_id)
    assert json.loads((tmp_path / "status.json").read_text())["status"] == "awaiting_review"
    assert store.enqueue(report) == [hold, pm]

    restarted = ActionStore(store.path)
    accepted = restarted.decide(hold.action_id, "APPROVED", "reviewer")
    assert not resume_if_ready(case, tmp_path, "restartable", restarted)
    assert restarted.decide(hold.action_id, "APPROVED", "retry") == accepted
    with pytest.raises(ValueError, match="already approved"):
        restarted.decide(hold.action_id, "REJECTED", "retry")
    restarted.decide(pm.action_id, "REJECTED", "reviewer")
    assert resume_if_ready(case, tmp_path, "restartable", restarted)
    assert resume_if_ready(case, tmp_path, "restartable", restarted)
    assert [item.status for item in restarted.list()] == ["APPROVED", "REJECTED"]


def test_clean_and_exhausted_graphs_finish_without_proposals(
    tmp_path: Path,
    cases: dict[str, tuple[Path, Label]],
) -> None:
    case, _ = cases["clean"]
    for name, wall_s, expected in (
        ("clean", 60, "clean"),
        ("timed_out", 0, "insufficient_evidence"),
    ):
        output = tmp_path / name
        output.mkdir()
        store = ActionStore(output / "actions.sqlite")
        report = investigate(case, output, name, store, max_wall_s=wall_s)
        assert report.decision == expected
        assert store.list() == []
        assert json.loads((output / "status.json").read_text())["status"] == "complete"
        if not wall_s:
            assert report.budget_used.model_calls == report.budget_used.tool_calls == 0
