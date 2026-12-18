import subprocess
import sys
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from typing import Any

import pytest

from fabx.agent.graph_single import _model_call, investigate
from fabx.agent.provider import ProviderSettings, SocketModel, Spend, model_broker
from fabx.baselines.scripted import gather
from fabx.eval.cases import Label
from fabx.eval.runner import worker_command
from fabx.tools.actions import ActionStore
from fabx.tools.evidence import EvidenceLog
from fabx.tools.queries import CaseTools


def test_expired_call_and_small_token_budget(
    tmp_path: Path,
    cases: dict[str, tuple[Path, Label]],
) -> None:
    gate = Event()
    try:
        with pytest.raises(TimeoutError, match="deadline"):
            _model_call(gate.wait, 0.01)
    finally:
        gate.set()
    path, _ = cases["limited"]
    actions = ActionStore(tmp_path / "actions.sqlite")
    report = investigate(path, tmp_path, "limited-budget", actions, max_tokens=1)
    assert report.decision == "insufficient_evidence"
    assert report.budget_used.model_calls == 0
    assert not actions.list()


def test_provider_budget_reserves_before_admitting_requests(
    tmp_path: Path,
    cases: dict[str, tuple[Path, Label]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path, label = cases["limited"]
    tool = CaseTools(path, EvidenceLog(tmp_path, "test-broker", label.case.as_of))
    triage = gather(tool)
    invoked = []

    def complete(**kwargs: Any) -> SimpleNamespace:
        invoked.append(kwargs)
        return SimpleNamespace(
            model_dump=lambda: {
                "choices": [
                    {"message": {"content": '{"kind":"chamber_depth","target":"ETCH01-A"}'}}
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 25},
            }
        )

    monkeypatch.setitem(
        sys.modules,
        "litellm",
        SimpleNamespace(
            completion=complete,
            token_counter=lambda **_: 100,
        ),
    )
    settings = ProviderSettings(
        name="openai/fake-model", max_usd=0.00001, input_usd_per_million=1, output_usd_per_million=1
    )
    with (
        model_broker(Spend(settings), tmp_path) as endpoint,
        pytest.raises(TimeoutError, match="provider budget"),
    ):
        SocketModel(endpoint).plan(triage)
    assert not invoked
    larger = settings.model_copy(update={"max_usd": 1})
    with model_broker(Spend(larger), tmp_path) as endpoint:
        model = SocketModel(endpoint)
        assert model.plan(triage).kind == "chamber_depth"
        assert model.tokens == 125
        assert model.cost_usd == pytest.approx(0.000125)
    assert len(invoked) == 1

    # The child receives the broker endpoint without inheriting the host network.
    with model_broker(Spend(larger), tmp_path) as endpoint:
        script = (
            "from fabx.agent.provider import SocketModel; "
            "from fabx.baselines.scripted import gather; "
            "from fabx.case import read_case; "
            "from fabx.tools.evidence import EvidenceLog; "
            "from fabx.tools.queries import CaseTools; "
            "from pathlib import Path; "
            "case = Path('/case'); "
            "tools = CaseTools(case, EvidenceLog(Path('/out'), 'isolated', read_case(case).as_of)); "
            "assert SocketModel(Path('/provider.sock')).plan(gather(tools)).kind == 'chamber_depth'"
        )
        process = subprocess.run(
            [*worker_command(path, tmp_path, provider_socket=endpoint), "-c", script],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        assert process.returncode == 0, process.stderr
    assert len(invoked) == 2


def test_provider_supports_alarm_loop_and_independent_judge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    from fabx.agent.provider import Request, _TrialBroker

    def complete(**kwargs: Any) -> SimpleNamespace:
        task = kwargs["messages"][0]["content"]
        if "next tool" in task:
            content = {"action": "process"}
        elif "Independently grade" in task:
            content = {"grades": [
                {"claim": 0, "support": 2, "clarity": 4, "actionability": 4,
                 "physics": 4, "uncertainty": 4}
            ]}
        else:
            content = {
                "decision": "insufficient_evidence", "hypotheses": [],
                "claims": [], "proposed_actions": [], "next_check": "Collect a repeat.",
            }
        return SimpleNamespace(model_dump=lambda: {
            "choices": [{"message": {"content": json.dumps(content)}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 25},
        })

    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(
        completion=complete, token_counter=lambda **_: 100,
    ))
    settings = ProviderSettings(
        name="openai/fake-model", max_usd=1, input_usd_per_million=1, output_usd_per_million=1,
    )
    spend = Spend(settings)
    with model_broker(spend, tmp_path) as endpoint:
        model = SocketModel(endpoint)
        assert model.alarm_only({"message": "Alarm"}).decision == "insufficient_evidence"
    with model_broker(spend, tmp_path) as endpoint:
        model = SocketModel(endpoint)
        assert model.react([]).action == "process"
    grade = _TrialBroker(spend).invoke(Request(stage="judge", data="{}"))
    assert json.loads(str(grade["content"]))["grades"][0]["support"] == 2
    assert spend.spent == pytest.approx(0.000375)
