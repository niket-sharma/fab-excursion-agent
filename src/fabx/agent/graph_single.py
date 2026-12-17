"""Two-call LangGraph workflow with durable, simulated human review."""

import fcntl
import json
import time
from pathlib import Path
from typing import Literal, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, interrupt

from fabx.agent.investigation import assemble_report
from fabx.agent.llm import CassetteModel, Check, Model
from fabx.agent.schemas import Findings, RootCauseReport
from fabx.baselines.scripted import Triage, abstain, gather
from fabx.case import read_case
from fabx.tools.actions import ActionStore
from fabx.tools.evidence import EvidenceLog, EvidenceRecord
from fabx.tools.queries import CaseTools


class State(TypedDict, total=False):
    """Checkpoint values contain only JSON and public result references."""

    alarm: str
    trend: str
    gauges: str
    check_kind: Literal["chamber_depth", "gauge_depth"]
    target: str
    verified: str
    findings: str
    calls: int
    budget_exhausted: bool
    pending: list[str]


def _triage(state: State) -> Triage:
    return Triage(
        EvidenceRecord.model_validate_json(state["alarm"]),
        EvidenceRecord.model_validate_json(state["trend"]),
        EvidenceRecord.model_validate_json(state["gauges"]),
    )


def _write_status(output: Path, status: str) -> None:
    temp = output / "status.json.tmp"
    temp.write_text(json.dumps({"status": status}) + "\n")
    temp.replace(output / "status.json")


def _compile(
    saver: SqliteSaver,
    tools: CaseTools,
    output: Path,
    actions: ActionStore,
    *,
    review: bool,
    model: Model,
    max_wall_s: float,
    max_tools: int,
) -> CompiledStateGraph[State, None, State, State]:
    start = time.monotonic()

    def exhausted(next_tools: int = 0) -> bool:
        return tools.calls + next_tools > max_tools or time.monotonic() - start >= max_wall_s

    def triage(state: State) -> State:
        if exhausted(3):
            return {"budget_exhausted": True}
        data = gather(tools)
        return {
            "alarm": data.alarm.model_dump_json(),
            "trend": data.trend.model_dump_json(),
            "gauges": data.gauges.model_dump_json(),
        }

    def plan(state: State) -> State:
        if state.get("budget_exhausted") or exhausted(1):
            return {"budget_exhausted": True}
        check = model.plan(_triage(state))
        return {"check_kind": check.kind, "target": check.target, "calls": 1}

    def verify(state: State) -> State:
        if state.get("budget_exhausted") or exhausted(1):
            return {"budget_exhausted": True}
        chamber = state["target"] if state["check_kind"] == "chamber_depth" else None
        return {"verified": tools.query_measurements(chamber).model_dump_json()}

    def synthesize(state: State) -> State:
        if state.get("budget_exhausted") or exhausted(2):
            return {"budget_exhausted": True}
        result = model.synthesize(
            _triage(state),
            Check(state["check_kind"], state["target"]),
            EvidenceRecord.model_validate_json(state["verified"]),
        )
        return {"findings": result.model_dump_json(), "calls": 2, "budget_exhausted": exhausted(2)}

    def report(state: State) -> State:
        timed_out = state.get("budget_exhausted", False) or exhausted(2)
        decision = (
            abstain("Resume from the saved evidence with a larger investigation budget.")
            if timed_out
            else Findings.model_validate_json(state["findings"])
        )
        result = assemble_report(
            tools, decision, start, model_calls=state.get("calls", 0), derive_scope=not timed_out
        )
        if not timed_out and exhausted():
            result = assemble_report(
                tools,
                abstain("Resume from saved evidence after the investigation deadline."),
                start,
                model_calls=state.get("calls", 0),
                derive_scope=False,
            )
        temp = output / "report.json.tmp"
        temp.write_text(result.model_dump_json(indent=2) + "\n")
        temp.replace(output / "report.json")
        return {"pending": [a.action_id for a in actions.enqueue(result) if a.status == "PENDING"]}

    def route(state: State) -> Literal["human_review", "finish"]:
        return "human_review" if review and state.get("pending") else "finish"

    def human_review(state: State) -> State:
        _write_status(output, "awaiting_review")
        interrupt({"action_ids": state["pending"]})
        if any(a.status == "PENDING" for a in actions.list(tools.log.investigation_id)):
            raise ValueError("Resolve every proposal before resuming")
        return {"pending": []}

    def finish(state: State) -> State:
        _write_status(output, "complete")
        return {}

    graph = StateGraph(State)
    graph.add_node("triage", triage)
    graph.add_node("plan", plan)
    graph.add_node("verify", verify)
    graph.add_node("synthesize", synthesize)
    graph.add_node("report", report)
    graph.add_node("human_review", human_review)
    graph.add_node("finish", finish)
    graph.add_edge(START, "triage")
    graph.add_edge("triage", "plan")
    graph.add_edge("plan", "verify")
    graph.add_edge("verify", "synthesize")
    graph.add_edge("synthesize", "report")
    graph.add_conditional_edges("report", route)
    graph.add_edge("human_review", "finish")
    graph.add_edge("finish", END)
    return graph.compile(checkpointer=saver)


def _thread(ident: str) -> RunnableConfig:
    return {"configurable": {"thread_id": ident}}


def investigate(
    case_dir: Path,
    output: Path,
    ident: str,
    actions: ActionStore,
    *,
    review: bool = True,
    model: Model | None = None,
    max_wall_s: float = 60,
    max_tools: int = 12,
) -> RootCauseReport:
    """Investigate and either complete or checkpoint for human review."""
    case = read_case(case_dir)
    tools = CaseTools(case_dir, EvidenceLog(output, ident, case.as_of))
    with SqliteSaver.from_conn_string(str(output / "checkpoint.sqlite")) as saver:
        graph = _compile(
            saver,
            tools,
            output,
            actions,
            review=review,
            model=model or CassetteModel(),
            max_wall_s=max_wall_s,
            max_tools=max_tools,
        )
        graph.invoke({}, config=_thread(ident))
    return RootCauseReport.model_validate_json((output / "report.json").read_text())


def resume_if_ready(case_dir: Path, output: Path, ident: str, actions: ActionStore) -> bool:
    """Resume an interrupted thread exactly once after its queue is resolved."""
    with (output / "review.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if any(a.status == "PENDING" for a in actions.list(ident)):
            return False
        case = read_case(case_dir)
        tools = CaseTools(case_dir, EvidenceLog(output, ident, case.as_of))
        with SqliteSaver.from_conn_string(str(output / "checkpoint.sqlite")) as saver:
            graph = _compile(
                saver,
                tools,
                output,
                actions,
                review=True,
                model=CassetteModel(),
                max_wall_s=60,
                max_tools=12,
            )
            thread = _thread(ident)
            if "human_review" in graph.get_state(thread).next:
                graph.invoke(Command(resume=True), config=thread)
        return bool(json.loads((output / "status.json").read_text())["status"] == "complete")
