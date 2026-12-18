"""Deterministic four-case investigator operating only on public evidence."""

from dataclasses import dataclass
from statistics import median

from fabx.agent.schemas import Claim, Findings, Hypothesis, ProposedAction
from fabx.tools.evidence import EvidenceRecord
from fabx.tools.queries import CaseTools


@dataclass(frozen=True)
class Triage:
    """Recorded observations common to both investigators."""

    alarm: EvidenceRecord
    trend: EvidenceRecord
    gauges: EvidenceRecord
    additional: tuple[EvidenceRecord, ...] = ()


def gather(tools: CaseTools) -> Triage:
    """Gather bounded evidence about the trigger, equipment and measurement system."""
    return Triage(
        tools.get_alarm(tools.case.alarm_id),
        tools.chamber_trend(),
        tools.metrology_tool_bias_check(),
    )


def abstain(next_check: str) -> Findings:
    """Return an inconclusive decision without a process hold."""
    return Findings(
        decision="insufficient_evidence",
        hypotheses=[],
        claims=[],
        proposed_actions=[],
        next_check=next_check,
    )


def interpret(data: Triage) -> Findings:
    """Apply transparent process and gauge checks with full evidence provenance."""
    a = data.alarm.result[0]
    evidence = [data.alarm.evidence_id, data.trend.evidence_id, data.gauges.evidence_id]
    if a["source"] == "FDC":
        target = str(a["entity_id"])
        same = [r for r in data.trend.result if r["chamber_id"] == target]
        peers = [r["duration_s"] for r in data.trend.result if r["chamber_id"] != target]
        if len(same) < 3 or len(peers) < 3:
            return abstain("Collect three chamber traces and comparable healthy chamber traces.")
        no_clearance = not same[0]["cleared"]
        if same[0]["duration_s"] - median(peers) < 3:
            return abstain("Check that the endpoint trace and alarm refer to the same wafer.")
        if no_clearance:
            detail = "The affected chamber reached the recipe cap without observed clearance."
        else:
            detail = "The affected chamber took longer to reach endpoint, while clearance held."
        claim = f"{target}: {detail} Peer chambers had a median of {median(peers):.1f} s."
        actions = [
            ProposedAction(
                action_type="REQUEST_PM", target_id=target, rationale=detail, evidence_ids=evidence
            ),
        ]
        if no_clearance:
            actions.insert(
                0,
                ProposedAction(
                    action_type="CHAMBER_HOLD",
                    target_id=target,
                    rationale="An incomplete etch may have exposed material; confirm depth.",
                    evidence_ids=evidence,
                ),
            )
        return Findings(
            decision="process_excursion",
            hypotheses=[
                Hypothesis(
                    rank=1,
                    fault_type="chamber_seasoning_drift",
                    entity_id=target,
                    confidence=0.86,
                    mechanism=detail,
                    evidence_ids=evidence,
                )
            ],
            claims=[Claim(statement=claim, evidence_ids=evidence)],
            proposed_actions=actions,
        )

    gauge = str(a["metro_tool_id"])
    pairs = data.gauges.result[:5]
    if len(pairs) < 3 or len({row["chamber_id"] for row in pairs}) < 2:
        return abstain("Remeasure wafers from at least two chambers on both gauges.")
    deltas = [
        row["depth_a"] - row["depth_b"]
        if row["gauge_a"] == gauge
        else row["depth_b"] - row["depth_a"]
        for row in pairs
    ]
    paired_shift = median(deltas)
    if abs(paired_shift) > float(a["sigma"]) * 1.3:
        detail = (
            f"Same-wafer readings on {gauge} differ from the peer gauge by {paired_shift:+.1f} nm."
        )
        return Findings(
            decision="instrument_fault",
            hypotheses=[
                Hypothesis(
                    rank=1,
                    fault_type="metrology_drift",
                    entity_id=gauge,
                    confidence=0.85,
                    mechanism=detail,
                    evidence_ids=evidence,
                )
            ],
            claims=[Claim(statement=detail, evidence_ids=evidence)],
            proposed_actions=[
                ProposedAction(
                    action_type="REQUEST_CALIBRATION",
                    target_id=gauge,
                    rationale="Check gauge bias against the reference standard.",
                    evidence_ids=evidence,
                )
            ],
        )
    if (
        a["message"] == "Depth control chart flagged WE1."
        and data.trend.result
        and all(r["cleared"] for r in data.trend.result[:12])
        and max(r["duration_s"] for r in data.trend.result[:12])
        - min(r["duration_s"] for r in data.trend.result[:12])
        < 2
    ):
        detail = (
            "The isolated chart flag had no corroborating endpoint trend or paired gauge shift."
        )
        return Findings(
            decision="clean",
            hypotheses=[
                Hypothesis(
                    rank=1,
                    fault_type="none",
                    entity_id=None,
                    confidence=0.72,
                    mechanism=detail,
                    evidence_ids=evidence,
                )
            ],
            claims=[Claim(statement=detail, evidence_ids=evidence)],
            proposed_actions=[
                ProposedAction(
                    action_type="NO_ACTION", target_id=None, rationale=detail, evidence_ids=evidence
                )
            ],
        )
    return abstain("Repeat the flagged measurement on the second gauge and inspect chamber trends.")
