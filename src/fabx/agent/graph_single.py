"""Two-call LangGraph workflow with durable, simulated human review."""

import fcntl
import json
import time
from collections.abc import Callable
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
from typing import Literal, TypedDict, TypeVar

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, interrupt
from pydantic import TypeAdapter

from fabx.agent.investigation import assemble_report
from fabx.agent.llm import CassetteModel, Check, Model
from fabx.agent.schemas import Findings, RootCauseReport
from fabx.baselines.expanded import ExpandedTriage, gather_expanded, verify_expanded
from fabx.baselines.scripted import Triage, abstain, gather
from fabx.case import read_case
from fabx.rag.index import KnowledgeTools
from fabx.telemetry import record_event
from fabx.tools.actions import ActionStore
from fabx.tools.evidence import EvidenceLog, EvidenceRecord
from fabx.tools.queries import CaseTools


class State(TypedDict, total=False):
    """Checkpoint values contain only JSON and public result references."""

    alarm: str
    trend: str
    gauges: str
    additional: list[str]
    check_json: str
    check_kind: Literal["chamber_depth", "gauge_depth", "process"]
    target: str
    verified: str
    findings: str
    calls: int
    input_tokens: int
    output_tokens: int
    budget_exhausted: bool
    pending: list[str]


def _triage(state: State) -> Triage:
    return Triage(
        EvidenceRecord.model_validate_json(state["alarm"]),
        EvidenceRecord.model_validate_json(state["trend"]),
        EvidenceRecord.model_validate_json(state["gauges"]),
        tuple(EvidenceRecord.model_validate_json(value) for value in state.get("additional", [])),
    )


def _write_status(output: Path, investigation_id: str, status: str) -> None:
    temp = output / "status.json.tmp"
    temp.write_text(json.dumps({"status": status}) + "\n")
    temp.replace(output / "status.json")
    record_event(output, investigation_id, "status", status=status)


_Result = TypeVar("_Result")
DEFAULT_TOKEN_LIMIT = 262_144


def _model_call(operation: Callable[[], _Result], timeout: float) -> _Result:
    """Bound the wait for a model with no access to tools or persistent state."""
    responses: Queue[tuple[_Result | None, BaseException | None]] = Queue(maxsize=1)

    def run() -> None:
        try:
            responses.put((operation(), None))
        except BaseException as exc:  # noqa: BLE001
            responses.put((None, exc))

    Thread(target=run, daemon=True).start()
    try:
        result, error = responses.get(timeout=max(0, timeout))
    except Empty as exc:
        raise TimeoutError("Model deadline exceeded") from exc
    if error is not None:
        raise error
    assert result is not None
    return result


def _payload_size(*parts: str) -> int:
    """Conservative token estimate for the serialized offline replay inputs and outputs."""
    return sum(len(part.encode("utf-8")) for part in parts)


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
    max_tokens: int,
    knowledge: KnowledgeTools | None = None,
    specialist: bool = False,
) -> CompiledStateGraph[State, None, State, State]:
    start = time.monotonic()

    def model_step(node: str, operation: Callable[[], _Result]) -> _Result:
        began = time.monotonic()
        try:
            return _model_call(operation, start + max_wall_s - began)
        finally:
            record_event(
                output, tools.log.investigation_id, "model", time.monotonic() - began, node=node
            )

    def exhausted(next_tools: int = 0) -> bool:
        return tools.calls + next_tools > max_tools or time.monotonic() - start >= max_wall_s

    def triage(state: State) -> State:
        if exhausted(3):
            return {"budget_exhausted": True}
        if tools.case.profile == "expanded":
            expanded = gather_expanded(tools)
            data = Triage(expanded.alarm, expanded.comparisons, expanded.comparisons)
        else:
            data = gather(tools)
        extra = []
        if knowledge is not None and not exhausted(1):
            alarm = data.alarm.result[0]
            query = f"{alarm['source']} {alarm['feature']} {alarm['message']} process troubleshooting"
            guidance = knowledge.search_docs(query, k=3)
            tools.calls += 1
            extra.append(guidance.model_dump_json())
        return {
            "additional": extra,
            "alarm": data.alarm.model_dump_json(),
            "trend": data.trend.model_dump_json(),
            "gauges": data.gauges.model_dump_json(),
        }

    def plan(state: State) -> State:
        if state.get("budget_exhausted") or exhausted(1):
            return {"budget_exhausted": True}
        tokens = _payload_size(state["alarm"], state["trend"], state["gauges"],
                               *state.get("additional", []))
        if tokens >= max_tokens:
            return {"budget_exhausted": True}
        data = _triage(state)
        try:
            check = model_step("plan", lambda: model.plan(data))
        except TimeoutError:
            return {"calls": 1, "input_tokens": tokens, "budget_exhausted": True}
        check_json = json.dumps(asdict(check))
        output = _payload_size(check_json)
        return {
            "check_kind": check.kind,
            "target": check.target,
            "check_json": check_json,
            "calls": 1,
            "input_tokens": tokens,
            "output_tokens": output,
            "budget_exhausted": tokens + output > max_tokens,
        }

    def verify(state: State) -> State:
        if state.get("budget_exhausted") or exhausted(1):
            return {"budget_exhausted": True}
        data = _triage(state)
        check = TypeAdapter(Check).validate_json(state["check_json"])
        if check.kind == "process":
            verified = verify_expanded(tools, ExpandedTriage(data.alarm, data.trend))
        else:
            chamber = check.target if check.kind == "chamber_depth" else None
            verified = tools.query_measurements(chamber, parameter="etch_depth_nm")
        extra = list(state.get("additional", []))
        if exhausted(min(len(check.followups), 3) + 2):
            return {"budget_exhausted": True}
        for query in check.followups[:3]:
            try:
                if query.kind == "trace":
                    record = tools.summarize_trace(query.target)
                elif query.kind == "recipe":
                    record = tools.get_recipe_history(query.target)
                elif query.kind == "spc":
                    record = tools.spc_check(query.target)
                elif query.kind == "signal":
                    record = tools.signal_history(query.target, query.metric)
                else:
                    record = tools.gauge_cohorts(
                        query.target, tools.case.as_of - timedelta(hours=12)
                    )
            except ValueError:
                record_event(output, tools.log.investigation_id, "tool_error",
                             tool=query.kind, recovery="Choose a published reference.")
                continue
            extra.append(record.model_dump_json())
        return {"verified": verified.model_dump_json(), "additional": extra}

    def specialists(state: State) -> State:
        if not specialist or state.get("budget_exhausted") or exhausted(3):
            return {}
        from fabx.agent.graph_multi import gauge_specialist

        data = _triage(state)
        evidence = gauge_specialist(data.alarm, tools.gauge_cohorts)
        if evidence is None:
            return {}
        record_event(output, tools.log.investigation_id, "specialist",
                     node="metrology", evidence_id=evidence.evidence_id)
        return {"additional": [*state.get("additional", []), evidence.model_dump_json()]}

    def synthesize(state: State) -> State:
        if state.get("budget_exhausted") or exhausted(2):
            return {"budget_exhausted": True}
        data = _triage(state)
        check = TypeAdapter(Check).validate_json(state["check_json"])
        verified = EvidenceRecord.model_validate_json(state["verified"])
        tokens = state["input_tokens"] + _payload_size(
            state["alarm"],
            state["trend"],
            state["gauges"],
            state["verified"],
            check.kind,
            check.target,
            *state.get("additional", []),
        )
        if tokens + state["output_tokens"] >= max_tokens:
            return {"budget_exhausted": True}
        try:
            result = model_step("synthesize", lambda: model.synthesize(data, check, verified))
        except TimeoutError:
            return {"calls": 2, "input_tokens": tokens, "budget_exhausted": True}
        if specialist and isinstance(model, CassetteModel) and result.decision in {
            "clean", "insufficient_evidence"
        }:
            from fabx.agent.graph_multi import review_gauge

            for record in data.additional:
                if record.tool == "gauge_cohorts":
                    result = review_gauge(data.alarm, verified, record, result)
        findings = result.model_dump_json()
        output = state["output_tokens"] + _payload_size(findings)
        return {
            "findings": findings,
            "calls": 2,
            "input_tokens": tokens,
            "output_tokens": output,
            "budget_exhausted": exhausted(2) or tokens + output > max_tokens,
        }

    def report(state: State) -> State:
        timed_out = state.get("budget_exhausted", False) or exhausted(2)
        decision = (
            abstain("Resume from the saved evidence with a larger investigation budget.")
            if timed_out
            else Findings.model_validate_json(state["findings"])
        )
        result = assemble_report(
            tools,
            decision,
            start,
            model_calls=state.get("calls", 0),
            derive_scope=not timed_out,
            input_tokens=state.get("input_tokens", 0),
            output_tokens=state.get("output_tokens", 0),
        )
        if not timed_out and exhausted():
            result = assemble_report(
                tools,
                abstain("Resume from saved evidence after the investigation deadline."),
                start,
                model_calls=state.get("calls", 0),
                derive_scope=False,
                input_tokens=state.get("input_tokens", 0),
                output_tokens=state.get("output_tokens", 0),
            )
        temp = output / "report.json.tmp"
        temp.write_text(result.model_dump_json(indent=2) + "\n")
        temp.replace(output / "report.json")
        record_event(
            output,
            tools.log.investigation_id,
            "report",
            result.budget_used.wall_s,
            model_calls=result.budget_used.model_calls,
            tokens=result.budget_used.tokens,
            cost_usd=result.budget_used.cost_usd,
        )
        return {"pending": [a.action_id for a in actions.enqueue(result) if a.status == "PENDING"]}

    def route(state: State) -> Literal["human_review", "finish"]:
        return "human_review" if review and state.get("pending") else "finish"

    def human_review(state: State) -> State:
        _write_status(output, tools.log.investigation_id, "awaiting_review")
        interrupt({"action_ids": state["pending"]})
        if any(a.status == "PENDING" for a in actions.list(tools.log.investigation_id)):
            raise ValueError("Resolve every proposal before resuming")
        return {"pending": []}

    def finish(state: State) -> State:
        _write_status(output, tools.log.investigation_id, "complete")
        return {}

    graph = StateGraph(State)
    graph.add_node("triage", triage)
    graph.add_node("plan", plan)
    graph.add_node("verify", verify)
    graph.add_node("specialists", specialists)
    graph.add_node("synthesize", synthesize)
    graph.add_node("report", report)
    graph.add_node("human_review", human_review)
    graph.add_node("finish", finish)
    graph.add_edge(START, "triage")
    graph.add_edge("triage", "plan")
    graph.add_edge("plan", "verify")
    graph.add_edge("verify", "specialists")
    graph.add_edge("specialists", "synthesize")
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
    max_tokens: int = DEFAULT_TOKEN_LIMIT,
    knowledge: KnowledgeTools | None = None,
    specialist: bool = False,
) -> RootCauseReport:
    """Investigate and either complete or checkpoint for human review."""
    case = read_case(case_dir)
    tools = CaseTools(case_dir, EvidenceLog(output, ident, case.as_of))
    if model is not None:
        from fabx.agent.provider import SocketModel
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
            max_tokens=max_tokens,
            knowledge=knowledge,
            specialist=specialist,
        )
        graph.invoke({}, config=_thread(ident))
    result = RootCauseReport.model_validate_json((output / "report.json").read_text())
    if model is not None and isinstance(model, SocketModel):
        result.budget_used.tokens = model.tokens
        result.budget_used.cost_usd = model.cost_usd
        temporary = output / "report.json.tmp"
        temporary.write_text(result.model_dump_json(indent=2) + "\n")
        temporary.replace(output / "report.json")
    return result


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
                max_tokens=DEFAULT_TOKEN_LIMIT,
            )
            thread = _thread(ident)
            if "human_review" in graph.get_state(thread).next:
                graph.invoke(Command(resume=True), config=thread)
        return bool(json.loads((output / "status.json").read_text())["status"] == "complete")
