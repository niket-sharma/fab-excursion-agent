"""Offline comparators for the expanded benchmark."""

import time
from functools import partial
from pathlib import Path

from fabx.agent.graph_single import DEFAULT_TOKEN_LIMIT, _model_call
from fabx.agent.investigation import assemble_report
from fabx.agent.provider import SocketModel
from fabx.agent.schemas import Claim, Findings, Hypothesis, RootCauseReport
from fabx.baselines.expanded import ExpandedTriage, interpret_expanded
from fabx.baselines.scripted import abstain
from fabx.case import read_case
from fabx.tools.evidence import EvidenceLog, EvidenceRecord
from fabx.tools.queries import CaseTools


def run_comparator(
    case_dir: Path, output: Path, ident: str, agent: str, model: SocketModel | None = None,
) -> RootCauseReport:
    """Use the alarm alone, or select the next tool directly from its source."""
    start = time.monotonic()
    case = read_case(case_dir)
    tools = CaseTools(case_dir, EvidenceLog(output, ident, case.as_of))
    alarm = tools.get_alarm(case.alarm_id)
    source = alarm.result[0]["source"]
    if agent == "no_tools" and model is not None:
        public = alarm.result[0]
        try:
            findings = _model_call(
                lambda: model.alarm_only({
                    "source": source, "message": public["message"],
                    "entity_id": public["entity_id"], "feature": public["feature"],
                    "fab": "Synthetic logic route with etch, CVD, CMP and crossed metrology gauges.",
                }),
                60 - (time.monotonic() - start),
            )
        except TimeoutError:
            findings = abstain("Collect published process measurements within budget.")
        if findings.proposed_actions or any(
            item.evidence_ids for item in [*findings.claims, *findings.hypotheses]
        ):
            raise ValueError("Alarm-only output must not claim tool evidence")
    elif agent == "no_tools":
        # The offline comparator sees alarm text and its public entity only.
        public = alarm.result[0]
        if source == "FDC" and "endpoint" in public["message"].lower():
            findings = Findings(
                decision="process_excursion",
                hypotheses=[
                    Hypothesis(
                        rank=1,
                        fault_type="chamber_seasoning_drift",
                        entity_id=public["entity_id"],
                        confidence=0.35,
                        mechanism="Endpoint timing may reflect etch rate drift.",
                        evidence_ids=[],
                    )
                ],
                claims=[
                    Claim(statement="Endpoint timing may reflect etch rate drift.", evidence_ids=[])
                ],
                proposed_actions=[],
            )
        else:
            findings = abstain("Collect a matched control and a published process measurement.")
    else:
        findings = _react_loop(tools, alarm, start, model)
    report = assemble_report(
        tools,
        findings,
        start,
        model_calls=0 if model is None else model.calls,
        derive_scope=agent != "no_tools" and findings.decision != "insufficient_evidence",
        allow_uncited_hypotheses=agent == "no_tools",
    )
    if model is not None:
        report.budget_used.tokens = model.tokens
        report.budget_used.cost_usd = model.cost_usd
    (output / "report.json").write_text(report.model_dump_json(indent=2) + "\n")
    return report


def _react_loop(
    tools: CaseTools, alarm: EvidenceRecord, start: float, model: SocketModel | None,
) -> Findings:
    """Select the next bounded tool using the accumulated observations."""
    from fabx.agent.provider import LoopChoice

    source = alarm.result[0]["source"]
    available = {
        "process": tools.process_comparisons,
        "maintenance": lambda: tools.get_maintenance_events(alarm.result[0]["entity_id"]),
        "gauge": tools.metrology_tool_bias_check,
        "yield": tools.yield_by_chamber,
    }
    records: dict[str, EvidenceRecord] = {"alarm": alarm}
    verification = {"FDC": "maintenance", "SPC": "gauge", "YIELD": "yield"}[source]
    for _ in range(5):
        remaining = 60 - (time.monotonic() - start)
        observations = [
            {"tool": item.tool, "evidence_id": item.evidence_id, "result": item.result[:45]}
            for item in records.values()
        ]
        if remaining <= 0 or tools.calls >= 10 or (
            model is not None and model.tokens + len(str(observations).encode()) > DEFAULT_TOKEN_LIMIT
        ):
            break
        if model is None:
            if "process" not in records:
                choice = LoopChoice(action="process")
            elif verification not in records:
                choice = LoopChoice.model_validate({"action": verification})
            else:
                return interpret_expanded(
                    ExpandedTriage(alarm, records["process"]), records[verification]
                )
        else:
            try:
                choice = _model_call(partial(model.react, observations), remaining)
            except TimeoutError:
                break
        if choice.action == "finish":
            if choice.findings is not None:
                return choice.findings
            break
        if choice.action in records or choice.findings is not None:
            break
        records[choice.action] = available[choice.action]()
    return abstain("Complete the matched comparison within the investigation budget.")
