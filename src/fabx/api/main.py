"""Authenticated local HTTP adapter for public cases and simulated reviews."""

import asyncio
import json
import os
import re
from collections.abc import AsyncIterator
from pathlib import Path
from secrets import compare_digest
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, TypeAdapter, ValidationError

from fabx.agent.graph_single import investigate, resume_if_ready
from fabx.agent.investigation import scripted
from fabx.agent.schemas import RootCauseReport
from fabx.case import CaseId, CaseInfo, read_case
from fabx.telemetry import record_event
from fabx.tools.actions import Action, ActionStore
from fabx.tools.evidence import EvidenceLog
from fabx.tools.queries import CaseTools

IDENTIFIER = re.compile(r"[a-f0-9]{32}")
bearer = HTTPBearer(auto_error=False)


class InvestigationRequest(BaseModel):
    case_id: CaseId
    alarm_id: str
    agent: Literal["scripted", "single_graph", "single_graph_rag", "multi_graph"] = "single_graph"
    model: Literal["mock"] = "mock"


class ReviewRequest(BaseModel):
    decision: Literal["approve", "reject"]
    report_version: int


def _set_status(output: Path, status: str) -> None:
    temporary = output / "api-status.tmp"
    temporary.write_text(json.dumps({"status": status}) + "\n")
    temporary.replace(output / "status.json")
    record_event(output, output.name, "status", status=status)


def create_app(
    data: Path,
    *,
    access_token: str,
    reviewer_token: str,
    reviewer: str,
) -> FastAPI:
    """Create an API for an operator archive and a separately authenticated reviewer."""
    if not access_token or not reviewer_token or access_token == reviewer_token or not reviewer:
        raise ValueError("Configure distinct operator and reviewer credentials")
    app = FastAPI(title="Fab Excursion Agent", version="0.1.0")
    data.mkdir(parents=True, exist_ok=True)
    actions = ActionStore(data / "actions.sqlite")

    def access(
        credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
    ) -> Literal["operator", "reviewer"]:
        if credentials:
            token = credentials.credentials.encode()
            if compare_digest(token, reviewer_token.encode()):
                return "reviewer"
            if compare_digest(token, access_token.encode()):
                return "operator"
        raise HTTPException(
            401, "Valid credentials required", headers={"WWW-Authenticate": "Bearer"}
        )

    def review_role(role: Annotated[str, Depends(access)]) -> None:
        if role != "reviewer":
            raise HTTPException(403, "Reviewer credentials required")

    def case_path(case_id: str) -> tuple[Path, CaseInfo]:
        try:
            path = data / "cases" / TypeAdapter(CaseId).validate_python(case_id)
            info = read_case(path)
        except (ValidationError, FileNotFoundError) as exc:
            raise HTTPException(404, "Unknown case") from exc
        if info.case_id != case_id:
            raise HTTPException(404, "Unknown case")
        return path, info

    def investigation_path(ident: str) -> Path:
        if not IDENTIFIER.fullmatch(ident):
            raise HTTPException(404, "Unknown investigation")
        output = data / "investigations" / ident
        if not (output / "status.json").is_file() and not (output / "report.json").is_file():
            raise HTTPException(404, "Unknown investigation")
        return output

    def status(output: Path) -> dict[str, object]:
        status_file = output / "status.json"
        if status_file.exists():
            state = str(json.loads(status_file.read_text())["status"])
        else:
            state = "complete"
        report_path = output / "report.json"
        report = (
            RootCauseReport.model_validate_json(report_path.read_text())
            if report_path.exists()
            else None
        )
        return {"investigation_id": output.name, "status": state, "report": report}

    def run(case_dir: Path, output: Path, agent: str) -> None:
        _set_status(output, "running")
        try:
            if agent == "scripted":
                scripted(case_dir, output, output.name)
                _set_status(output, "complete")
            else:
                knowledge = None
                if agent == "single_graph_rag":
                    from fabx.rag.index import KnowledgeIndex, KnowledgeTools

                    case = read_case(case_dir)
                    index = KnowledgeIndex.model_validate_json(
                        (data / "index" / "knowledge.json").read_text()
                    )
                    knowledge = KnowledgeTools(index, EvidenceLog(output, output.name, case.as_of))
                investigate(case_dir, output, output.name, actions,
                            specialist=agent == "multi_graph", knowledge=knowledge)
        except (OSError, ValueError, RuntimeError):
            _set_status(output, "error")
            raise

    @app.get("/cases", dependencies=[Depends(access)])
    def list_cases() -> list[CaseInfo]:
        return [
            read_case(path.parent) for path in sorted((data / "cases").glob("case-*/case.json"))
        ]

    @app.get("/cases/{case_id}/alarms", dependencies=[Depends(access)])
    def list_alarms(case_id: str) -> list[dict[str, object]]:
        path, metadata = case_path(case_id)
        return CaseTools(path, EvidenceLog(data, "catalog", metadata.as_of)).published_alarms()

    @app.post("/investigations", status_code=202, dependencies=[Depends(access)])
    def start(request: InvestigationRequest, tasks: BackgroundTasks) -> dict[str, str]:
        case_dir, metadata = case_path(request.case_id)
        if request.alarm_id != metadata.alarm_id:
            raise HTTPException(422, "Select the bound trigger in this snapshot")
        ident = uuid4().hex
        output = data / "investigations" / ident
        output.mkdir(parents=True)
        (output / "case.json").write_text(metadata.model_dump_json())
        _set_status(output, "queued")
        tasks.add_task(run, case_dir, output, request.agent)
        return {"investigation_id": ident, "status": "queued"}

    @app.get("/investigations/{ident}", dependencies=[Depends(access)])
    def get_investigation(ident: str) -> dict[str, object]:
        return status(investigation_path(ident))

    @app.get("/investigations/{ident}/evidence", dependencies=[Depends(access)])
    def evidence(ident: str) -> list[dict[str, object]]:
        output = investigation_path(ident)
        report = status(output)["report"]
        if isinstance(report, RootCauseReport):
            cutoff = report.as_of
        elif (output / "case.json").exists():
            cutoff = read_case(output).as_of
        else:
            return []
        return [
            item.model_dump(mode="json")
            for item in EvidenceLog(output, ident, cutoff).read().values()
        ]

    @app.get("/investigations/{ident}/timeline", dependencies=[Depends(access)])
    def timeline(ident: str) -> list[dict[str, object]]:
        output = investigation_path(ident)
        log = output / "run.jsonl"
        if not log.exists():
            return []
        return [json.loads(line) for line in log.read_bytes().splitlines(keepends=True)
                if line.endswith(b"\n")]

    @app.get("/investigations/{ident}/events", dependencies=[Depends(access)])
    def events(ident: str) -> StreamingResponse:
        output = investigation_path(ident)

        async def stream() -> AsyncIterator[str]:
            offset = 0
            last_state = ""
            while True:
                log_path = output / "run.jsonl"
                if log_path.is_file():
                    with log_path.open("rb") as log:
                        log.seek(offset)
                        for line in log:
                            if not line.endswith(b"\n"):
                                break
                            offset += len(line)
                            event = json.loads(line)
                            yield f"event: {event['event']}\ndata: {json.dumps(event)}\n\n"
                current = str(status(output)["status"])
                if current != last_state:
                    yield f"event: status\ndata: {json.dumps({'status': current})}\n\n"
                    last_state = current
                if current in {"awaiting_review", "complete", "error"}:
                    return
                await asyncio.sleep(0.3)

        return StreamingResponse(stream(), media_type="text/event-stream")

    @app.get("/actions", dependencies=[Depends(access)])
    def list_actions(
        status: Literal["PENDING", "APPROVED", "REJECTED"] | None = None,
    ) -> list[Action]:
        return [action for action in actions.list() if status is None or action.status == status]

    @app.post("/actions/{action_id}/decision", dependencies=[Depends(review_role)])
    def decide(action_id: str, request: ReviewRequest) -> Action:
        action = actions.get(action_id)
        if action is None:
            raise HTTPException(404, "Unknown action")
        output = investigation_path(action.investigation_id)
        report = status(output)["report"]
        if (
            not isinstance(report, RootCauseReport)
            or request.report_version != action.report_version
        ):
            raise HTTPException(409, "Report version changed")
        try:
            item = actions.decide(
                action_id, "APPROVED" if request.decision == "approve" else "REJECTED", reviewer
            )
            case, _ = case_path(report.case_id)
            resume_if_ready(case, output, report.investigation_id, actions)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        return item

    @app.get("/benchmark", dependencies=[Depends(access)])
    def benchmark() -> list[dict[str, object]]:
        summaries = sorted((data / "evals").glob("*/summary.json"), key=lambda p: p.stat().st_mtime)
        if not summaries:
            return []
        latest = json.loads(summaries[-1].read_text())
        metrics = ("attempted", "triggered", "complete", "top1", "actions_correct", "median_wall_s")
        return [
            {"agent": name, "split": latest["split"], **{key: score[key] for key in metrics}}
            for name, score in latest["agents"].items()
        ]

    @app.get("/benchmark/confusion", dependencies=[Depends(access)])
    def benchmark_confusion() -> dict[str, object]:
        summaries = sorted((data / "evals").glob("*/summary.json"), key=lambda p: p.stat().st_mtime)
        if not summaries:
            return {}
        latest = json.loads(summaries[-1].read_text())
        return {name: score["confusion"] for name, score in latest["agents"].items()}

    return app


def app_from_env() -> FastAPI:
    """Configure the local app from operator-provided credentials."""
    return create_app(
        Path(os.environ.get("FABX_DATA", "data")),
        access_token=os.environ.get("FABX_API_TOKEN", ""),
        reviewer_token=os.environ.get("FABX_REVIEW_TOKEN", ""),
        reviewer=os.environ.get("FABX_REVIEWER", "local-reviewer"),
    )
