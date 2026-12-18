"""Run shared report validation and persistence."""

import time
from datetime import datetime
from pathlib import Path

from fabx.agent.schemas import AffectedScope, BudgetUsed, Claim, Findings, RootCauseReport
from fabx.baselines.expanded import gather_expanded, interpret_expanded, verify_expanded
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
    input_tokens: int = 0,
    output_tokens: int = 0,
    allow_uncited_hypotheses: bool = False,
) -> RootCauseReport:
    """Use published history to bound exposure and validate citations."""
    scope = AffectedScope()
    claims = list(findings.claims)
    if (
        derive_scope
        and findings.decision == "process_excursion"
        and tools.case.profile == "expanded"
    ):
        target = findings.hypotheses[0].entity_id
        assert target is not None
        fault = findings.hypotheses[0].fault_type
        metric, direction = {
            "chamber_seasoning_drift": ("endpoint_s", 1),
            "post_pm_chamber_mismatch": ("endpoint_s", 1),
            "recipe_change_error": ("rf_forward_w", -1),
            "focus_ring_wear": ("reflected_rf_w", 1),
            "mfc_drift": ("film_thickness_nm", -1),
            "pad_glazing": ("motor_current_a", -1),
            "particle_contamination": ("particle_count", 1),
        }.get(fault, ("endpoint_s", 1))
        signals = tools.signal_history(target, metric)
        # Walk back through the most recent shifted lots. The last normal lot
        # bounds the onset without treating the entire lookback as exposed.
        candidates = []
        last_normal = None
        for row in signals.result:
            if direction * row["z"] < 2:
                last_normal = datetime.fromisoformat(row["last_sample"])
                break
            # Include the whole first shifted lot rather than only the sampled wafer.
            candidates.append(datetime.fromisoformat(row["first_start"]))
        if candidates:
            since = min(candidates)
            if last_normal is not None:
                since = max(since, last_normal)
            history = tools.exposure_history(target, since)
            scope = AffectedScope(
                chamber_ids=sorted({row["chamber_id"] for row in history.result}),
                onset_estimate=since,
                lot_ids=sorted({row["lot_id"] for row in history.result}),
                exposed_wafer_ids=sorted({row["wafer_id"] for row in history.result}),
                confirmed_failure_ids=sorted(
                    {row["wafer_id"] for row in history.result if row["measured_failure"]}
                ),
                downstream_wip_ids=sorted(
                    {row["wafer_id"] for row in history.result if row["downstream"]}
                ),
            )
            claims.append(
                Claim(
                    statement=f"Published history bounds potential exposure on {target} since {since.isoformat()}.",
                    evidence_ids=[signals.evidence_id, history.evidence_id],
                )
            )
    elif derive_scope and findings.decision == "process_excursion":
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
            tool_calls=tools.calls,
            model_calls=model_calls,
            wall_s=time.monotonic() - start,
            tokens=input_tokens + output_tokens,
        ),
    )
    if not allow_uncited_hypotheses and any(
        not item.evidence_ids for item in [*report.hypotheses, *report.claims]
    ):
        raise ValueError("Hypotheses and claims require same-investigation evidence")
    if report.citations() - tools.log.read().keys():
        raise ValueError("Report contains invalid or cross-investigation evidence")
    if report.proposed_actions or report.hypotheses:
        equipment = tools.equipment_types()
        for hypothesis in report.hypotheses:
            expected_type = {
                "chamber_seasoning_drift": "CHAMBER",
                "metrology_drift": "METRO",
                "recipe_change_error": "RECIPE",
                "none": None,
            }.get(hypothesis.fault_type, "CHAMBER")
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
    if case.profile == "expanded":
        triage = gather_expanded(tools)
        findings = interpret_expanded(triage, verify_expanded(tools, triage))
    else:
        findings = interpret(gather(tools))
    report = assemble_report(tools, findings, start)
    (output / "report.json").write_text(report.model_dump_json(indent=2) + "\n")
    return report
