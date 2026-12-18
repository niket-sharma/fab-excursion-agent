"""Restricted metrology specialist for crossed-gauge failure modes."""

from collections.abc import Callable
from datetime import datetime, timedelta

from fabx.agent.schemas import Claim, Findings, Hypothesis, ProposedAction
from fabx.tools.evidence import EvidenceRecord


def gauge_specialist(
    alarm: EvidenceRecord, query: Callable[[str, datetime], EvidenceRecord]
) -> EvidenceRecord | None:
    """Obtain a crossed cohort only for the alarmed depth metric."""
    trigger = alarm.result[0]
    if trigger["source"] == "SPC" and trigger["feature"] == "etch_depth_nm":
        window = datetime.fromisoformat(trigger["alarm_time"]) - timedelta(hours=10)
        return query("etch_depth_nm", window)
    return None


def review_gauge(
    alarm: EvidenceRecord,
    verification: EvidenceRecord,
    cohorts: EvidenceRecord,
    findings: Findings,
) -> Findings:
    """Require a signed shift on multiple chambers and stable crossed peer measurements."""
    event = alarm.result[0]
    gauge = event["metro_tool_id"]
    if not gauge:
        return findings
    direction = 1 if event["mean_value"] > event["target"] else -1
    peers = {
        row["chamber_id"]
        for row in cohorts.result
        if row["gauge"] != gauge and abs(row["shift_z"]) < 1.5
    }
    shifted = {
        row["chamber_id"]
        for row in cohorts.result
        if row["gauge"] == gauge and row["wafers"] >= 2 and direction * row["shift_z"] >= 1.5
    }
    # At an early WE2/WE3 alarm, production readings may be sparse. Released
    # paired readings on distinct lots and chambers can still discriminate
    # an instrument offset from true wafer depth variation.
    sigma = event["sigma"]
    paired_chambers: set[str] = set()
    paired_lots: set[str] = set()
    if abs(event["mean_value"] - event["target"]) >= 2 * sigma:
        for pair in verification.result[:3]:
            if pair["gauge_a"] == gauge:
                suspect, peer = pair["depth_a"], pair["depth_b"]
            elif pair["gauge_b"] == gauge:
                suspect, peer = pair["depth_b"], pair["depth_a"]
            else:
                continue
            if direction * (suspect - peer) >= 2 * sigma and abs(peer - event["target"]) < 2 * sigma:
                paired_chambers.add(pair["chamber_id"])
                paired_lots.add(pair["wafer_id"].rsplit("-", 1)[0])
    paired_support = min(len(paired_chambers), len(paired_lots)) >= 2
    if len(peers & shifted) < 2 and not paired_support:
        return findings
    refs = [alarm.evidence_id, verification.evidence_id, cohorts.evidence_id]
    claim = (
        "Recent paired readings on independent lots and crossed chambers corroborate "
        "the triggering gauge's signed offset."
        if paired_support else
        "The triggering gauge shifted in the same direction across crossed chamber cohorts."
    )
    return Findings(
        decision="instrument_fault",
        hypotheses=[
            Hypothesis(
                rank=1,
                fault_type="metrology_drift",
                entity_id=gauge,
                confidence=0.75,
                mechanism=claim,
                evidence_ids=refs,
            )
        ],
        claims=[Claim(statement=claim, evidence_ids=refs)],
        proposed_actions=[
            ProposedAction(
                action_type="REQUEST_CALIBRATION",
                target_id=gauge,
                rationale=claim,
                evidence_ids=refs,
            )
        ],
    )
