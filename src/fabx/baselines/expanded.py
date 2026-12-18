"""Public-observation rules and discriminating queries for the expanded fab."""

from dataclasses import dataclass
from datetime import datetime
from statistics import median

from fabx.agent.schemas import ActionType, Claim, Decision, Findings, Hypothesis, ProposedAction
from fabx.baselines.scripted import abstain
from fabx.sim.route_config import Fault
from fabx.tools.evidence import EvidenceRecord
from fabx.tools.queries import CaseTools


@dataclass(frozen=True)
class ExpandedTriage:
    alarm: EvidenceRecord
    comparisons: EvidenceRecord


@dataclass(frozen=True)
class Candidate:
    fault: Fault
    entity: str | None
    actions: tuple[ActionType, ...]
    explanation: str


def gather_expanded(tools: CaseTools) -> ExpandedTriage:
    return ExpandedTriage(tools.get_alarm(tools.case.alarm_id), tools.process_comparisons())


def verify_expanded(tools: CaseTools, data: ExpandedTriage) -> EvidenceRecord:
    alarm = data.alarm.result[0]
    if alarm["source"] == "YIELD":
        return tools.yield_by_chamber()
    if alarm["source"] == "FDC":
        return tools.get_maintenance_events(alarm["entity_id"])
    return tools.metrology_tool_bias_check()


def _fdc(data: ExpandedTriage, verification: EvidenceRecord) -> Candidate | None:
    alarm = data.alarm.result[0]
    chamber = alarm["entity_id"]
    signals = [r for r in data.comparisons.result if r["chamber_id"] == chamber]
    by_metric = {value["metric"]: value for value in reversed(signals)}
    optical = by_metric.get("optical_range")
    endpoint = by_metric.get("endpoint_s")
    if optical and optical["latest_value"] < 0.1 and endpoint and abs(endpoint["latest_z"]) < 4:
        return Candidate(
            "sensor_fault",
            chamber,
            ("INSPECT_SENSOR",),
            "The optical channel flatlined while endpoint timing remained in range.",
        )
    if not endpoint or endpoint["latest_z"] < 3:
        return None
    if endpoint["recipe_version"] > 1:
        return Candidate(
            "recipe_change_error",
            endpoint["recipe_id"],
            ("REQUEST_RECIPE_REVIEW",),
            "The endpoint shift occurred on the newly published recipe version.",
        )
    when = datetime.fromisoformat(alarm["alarm_time"])
    nearby = [
        event
        for event in verification.result
        if event["event_type"] == "PM"
        and 0 <= (when - datetime.fromisoformat(event["end_time"])).total_seconds() < 43_200
    ]
    if nearby:
        return Candidate(
            "post_pm_chamber_mismatch",
            chamber,
            ("CHAMBER_HOLD", "REQUEST_REQUALIFICATION"),
            "The affected chamber shifted soon after published preventive maintenance.",
        )
    actions: tuple[ActionType, ...] = (
        ("CHAMBER_HOLD", "REQUEST_PM") if alarm["feature"] == ("timeout") else ("REQUEST_PM",)
    )
    return Candidate(
        "chamber_seasoning_drift",
        chamber,
        actions,
        "The chamber's endpoint duration exceeded the clean reference limit.",
    )


def _spc(data: ExpandedTriage, verification: EvidenceRecord) -> Candidate | None:
    alarm = data.alarm.result[0]
    gauge = alarm["metro_tool_id"]
    chamber = alarm["measurement_chamber"]
    measurement = alarm["feature"]
    if measurement == "etch_depth_nm" and gauge:
        pairs = [p for p in verification.result[:6] if gauge in {p["gauge_a"], p["gauge_b"]}]
        if len(pairs) >= 3 and len({p["chamber_id"] for p in pairs}) >= 2:
            residual = [
                p["depth_a"] - p["depth_b"]
                if p["gauge_a"] == gauge
                else p["depth_b"] - p["depth_a"]
                for p in pairs
            ]
            delta = alarm["mean_value"] - alarm["target"]
            if abs(median(residual)) > 1.4 * alarm["sigma"]:
                return Candidate(
                    "metrology_drift",
                    gauge,
                    ("REQUEST_CALIBRATION",),
                    "Paired wafer readings show a gauge-specific depth offset.",
                )
            if (
                abs(delta) > 3 * alarm["sigma"]
                and sum(
                    (value * delta > 0 and abs(value) > 2 * alarm["sigma"]) for value in residual
                )
                >= 2
            ):
                return Candidate(
                    "metrology_drift",
                    gauge,
                    ("REQUEST_CALIBRATION",),
                    "Recent paired readings corroborate the triggering gauge's offset.",
                )
        else:
            return None
    related = {
        row["metric"]: row
        for row in reversed(data.comparisons.result)
        if row["chamber_id"] == chamber
    }
    if (
        measurement == "edge_delta_nm"
        and alarm["mean_value"] > alarm["target"] + 2 * alarm["sigma"]
    ) and related.get("reflected_rf_w", {}).get("latest_z", 0) > 2:
        return Candidate(
            "focus_ring_wear",
            chamber,
            ("REQUEST_PM",),
            "Edge depth and reflected RF rose together on the same etch chamber.",
        )
    if (
        measurement == "film_thickness_nm"
        and alarm["mean_value"] < alarm["target"] - 3 * (alarm["sigma"])
    ):
        flow = related.get("precursor_flow")
        if flow and abs(flow["latest_z"]) < 2:
            return Candidate(
                "mfc_drift",
                chamber,
                ("CHAMBER_HOLD", "REQUEST_CALIBRATION"),
                "Film thickness fell despite normal indicated precursor flow; check calibration.",
            )
    if measurement in {"removal_nm", "post_cmp_nm"}:
        current = related.get("motor_current_a")
        if current and current["latest_z"] < -3:
            return Candidate(
                "pad_glazing",
                chamber,
                ("REQUEST_PM",),
                "Lower polish motor current corroborates reduced material removal.",
            )
    # An isolated 3-sigma point needs stable earlier measurements and supporting channels.
    flagged = related.get(measurement)
    if (
        "WE1." in alarm["message"]
        and flagged
        and flagged["lots"] >= 3
        and abs(flagged["median_z"]) < 1.8
        and all(abs(row["median_z"]) < 3 for row in related.values())
    ):
        return Candidate(
            "none",
            None,
            ("NO_ACTION",),
            "The isolated SPC point lacks a sustained shift or corroborating process signals.",
        )
    return None


def _yield(verification: EvidenceRecord) -> Candidate | None:
    ranked = verification.result
    if len(ranked) < 2 or ranked[0]["lots"] < 2:
        return None
    top = ranked[0]
    peer = median(row["defect_rate"] for row in ranked[1:])
    if top["defect_rate"] < peer + 0.008 or top["parametric_rate"] > 0.08:
        return None
    return Candidate(
        "particle_contamination",
        top["chamber_id"],
        ("CHAMBER_HOLD", "REQUEST_CLEAN"),
        "The sort loss concentrates in defect bins associated with one deposition chamber.",
    )


def interpret_expanded(data: ExpandedTriage, verification: EvidenceRecord) -> Findings:
    """Rank a supported explanation or abstain with a concrete follow-up."""
    source = data.alarm.result[0]["source"]
    if source == "FDC":
        candidate = _fdc(data, verification)
    elif source == "SPC":
        candidate = _spc(data, verification)
    else:
        candidate = _yield(verification)
    if candidate is None:
        return abstain("Collect a matched peer lot and paired gauge readings for the alarmed step.")
    decision: Decision = "process_excursion"
    if candidate.fault in {"sensor_fault", "metrology_drift"}:
        decision = "instrument_fault"
    elif candidate.fault == "none":
        decision = "clean"
    refs = [data.alarm.evidence_id, data.comparisons.evidence_id, verification.evidence_id]
    return Findings(
        decision=decision,
        hypotheses=[
            Hypothesis(
                rank=1,
                fault_type=candidate.fault,
                entity_id=candidate.entity,
                confidence=0.8,
                mechanism=candidate.explanation,
                evidence_ids=refs,
            )
        ],
        claims=[Claim(statement=candidate.explanation, evidence_ids=refs)],
        proposed_actions=[
            ProposedAction(
                action_type=action,
                target_id=candidate.entity,
                rationale=candidate.explanation,
                evidence_ids=refs,
            )
            for action in candidate.actions
        ],
    )
