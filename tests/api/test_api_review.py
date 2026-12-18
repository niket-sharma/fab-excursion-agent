from pathlib import Path

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from fabx.api.main import create_app
from fabx.eval.cases import Label


def test_api_reviews_one_report_across_separate_calls(
    tmp_path: Path,
    cases: dict[str, tuple[Path, Label]],
) -> None:
    scenario, label = cases["limited"]
    (tmp_path / "cases").mkdir()
    (tmp_path / "cases" / scenario.name).symlink_to(scenario, target_is_directory=True)
    app = create_app(tmp_path, access_token="operator", reviewer_token="approver", reviewer="Avery")
    user = {"Authorization": "Bearer operator"}
    reviewer = {"Authorization": "Bearer approver"}
    with TestClient(app) as client:
        assert client.get("/cases").status_code == 401
        assert client.get("/cases", headers=user).json()[0]["case_id"] == scenario.name
        started = client.post(
            "/investigations",
            headers=user,
            json={
                "case_id": scenario.name,
                "alarm_id": label.case.alarm_id,
            },
        )
        assert started.status_code == 202
        path = f"/investigations/{started.json()['investigation_id']}"
        assert client.get(path, headers=user).json()["status"] == "awaiting_review"
        assert client.get(f"{path}/evidence", headers=user).json()
        timeline = client.get(f"{path}/timeline", headers=user).json()
        assert any(event["event"] == "model" for event in timeline)
        assert any(event["event"] == "tool" for event in timeline)
        assert "event: tool" in client.get(f"{path}/events", headers=user).text
        actions = client.get("/actions?status=PENDING", headers=user).json()
        assert len(actions) == 2
        for offset, action in enumerate(actions):
            endpoint = f"/actions/{action['action_id']}/decision"
            proposal = {
                "decision": "approve" if offset == 0 else "reject",
                "report_version": action["report_version"],
            }
            assert client.post(endpoint, headers=user, json=proposal).status_code == 403
            assert (
                client.post(
                    endpoint,
                    headers=reviewer,
                    json={**proposal, "report_version": 999},
                ).status_code
                == 409
            )
            resolved = client.post(endpoint, headers=reviewer, json=proposal)
            assert resolved.status_code == 200 and resolved.json()["decided_by"] == "Avery"
            expected = "awaiting_review" if offset == 0 else "complete"
            assert client.get(path, headers=user).json()["status"] == expected
