"""Run shared report validation and persistence."""

import time
from datetime import datetime
from pathlib import Path

from fabx.agent.schemas import AffectedScope, BudgetUsed, Claim, Findings, RootCauseReport
from fabx.baselines.scripted import gather, interpret
from fabx.case import read_case
from fabx.tools.evidence import EvidenceLog
from fabx.tools.queries import CaseTools


def assemble_report(
    tools: CaseTools,
    findings: Findings,
    start: float,
    *,
    model_calls: int = 0,
    derive_scope: bool = True,
) -> RootCauseReport:
    """Use published history to bound exposure and validate citations."""
    scope = AffectedScope()
    claims = list(findings.claims)
    if derive_scope and findings.decision == "process_excursion":
        target = findings.hypotheses[0].entity_id
        trend = tools.chamber_trend()
        peers = [r["duration_s"] for r in trend.result if r["chamber_id"] != target]
        if target and peers:
            upper = sorted(peers)[len(peers) // 2] + 0.7
            candidates = [
                datetime.fromisoformat(r["start_time"])
                for r in trend.result
                if r["chamber_id"] == target and r["duration_s"] > upper
            ]
            if candidates:
                since = min(candidates)
                history = tools.get_lot_history(target, since)
                scope = AffectedScope(
                    chamber_ids=[target],
                    onset_estimate=since,
                    lot_ids=sorted({r["lot_id"] for r in history.result}),
                    exposed_wafer_ids=[r["wafer_id"] for r in history.result],
                    confirmed_failure_ids=[
                        r["wafer_id"] for r in history.result if r["measured_low"]
                    ],
                )
                claims.append(
                    Claim(
                        statement=(
                            f"Published history identifies {len(scope.exposed_wafer_ids)} "
                            f"potentially exposed wafers on {target} since the first "
                            f"sampled duration shift."
                        ),
                        evidence_ids=[trend.evidence_id, history.evidence_id],
                    )
                )
    report = RootCauseReport(
        **findings.model_dump(exclude={"claims"}),
        claims=claims,
        investigation_id=tools.log.investigation_id,
        case_id=tools.case.case_id,
        trigger_alarm_id=tools.case.alarm_id,
        as_of=tools.case.as_of,
        summary=claims[0].statement if claims else "The available evidence is inconclusive.",
        timeline=[f"{tools.case.as_of.isoformat()} · {tools.case.alarm_id} published"],
        affected_scope=scope,
        budget_used=BudgetUsed(
            tool_calls=tools.calls, model_calls=model_calls, wall_s=time.monotonic() - start
        ),
    )
    if report.citations() - tools.log.read().keys():
        raise ValueError("Report contains invalid or cross-investigation evidence")
    if report.proposed_actions or report.hypotheses:
        equipment = tools.equipment_types()
        for hypothesis in report.hypotheses:
            expected_type = {
                "chamber_seasoning_drift": "CHAMBER",
                "metrology_drift": "METRO",
                "none": None,
            }[hypothesis.fault_type]
            actual_type = equipment.get(hypothesis.entity_id or "")
            if actual_type != expected_type or (expected_type is None and hypothesis.entity_id):
                raise ValueError("Hypothesis names an incompatible entity")
        target_types = {
            "CHAMBER_HOLD": {"CHAMBER"},
            "TOOL_HOLD": {"ETCH"},
            "REQUEST_PM": {"CHAMBER", "ETCH", "METRO"},
            "REQUEST_CALIBRATION": {"METRO", "CHAMBER"},
            "REQUEST_RECIPE_REVIEW": {"RECIPE"},
            "REQUEST_REQUALIFICATION": {"CHAMBER", "ETCH"},
            "INSPECT_SENSOR": {"CHAMBER", "ETCH"},
            "REQUEST_REMEASUREMENT": {"METRO", "CHAMBER"},
            "REQUEST_CLEAN": {"CHAMBER", "ETCH"},
        }
        for action in report.proposed_actions:
            if action.action_type == "NO_ACTION":
                continue
            if equipment.get(action.target_id or "") not in target_types[action.action_type]:
                raise ValueError("Proposal names an incompatible target")
    return report


def scripted(case_dir: Path, output: Path, investigation_id: str) -> RootCauseReport:
    """Run the scripted baseline and persist its report."""
    start = time.monotonic()
    case = read_case(case_dir)
    tools = CaseTools(case_dir, EvidenceLog(output, investigation_id, case.as_of))
    findings = interpret(gather(tools))
    report = assemble_report(tools, findings, start)
    (output / "report.json").write_text(report.model_dump_json(indent=2) + "\n")
    return report
