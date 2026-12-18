"""Structured response replay for the offline agent workflow."""

import json
from dataclasses import dataclass
from importlib.resources import files
from statistics import median
from typing import Literal, Protocol

from fabx.agent.schemas import Claim, Findings, Hypothesis, ProposedAction
from fabx.baselines.expanded import ExpandedTriage, interpret_expanded
from fabx.baselines.scripted import Triage, abstain
from fabx.tools.evidence import EvidenceRecord


@dataclass(frozen=True)
class FollowUp:
    """An additional allowlisted investigation query."""

    kind: Literal["trace", "recipe", "spc", "signal", "cohorts"]
    target: str
    metric: str = ""


@dataclass(frozen=True)
class Check:
    """A discriminating query proposed after reading triage evidence."""

    kind: Literal["chamber_depth", "gauge_depth", "process"]
    target: str
    followups: tuple[FollowUp, ...] = ()


class Model(Protocol):
    """Model interface for a bounded two-call investigation."""

    def plan(self, triage: Triage) -> Check:
        """Select a measurement comparison."""

    def synthesize(self, triage: Triage, check: Check, result: EvidenceRecord) -> Findings:
        """Return a structured diagnosis after the comparison."""


class CassetteModel:
    """Replay public-observation response templates with fresh evidence IDs."""

    def plan(self, triage: Triage) -> Check:
        """Choose a chamber or gauge cross-check from the alarm source."""
        alarm = triage.alarm.result[0]
        if triage.trend.tool == "process_comparisons":
            return Check("process", str(alarm["entity_id"]))
        if alarm["source"] == "FDC":
            return Check("chamber_depth", str(alarm["entity_id"]))
        return Check("gauge_depth", str(alarm["metro_tool_id"]))

    def synthesize(self, triage: Triage, check: Check, result: EvidenceRecord) -> Findings:
        """Pick the cassette matching observable conditions only."""
        if check.kind == "process":
            findings = interpret_expanded(ExpandedTriage(triage.alarm, triage.trend), result)
            if findings.hypotheses:
                for record in triage.additional:
                    if record.tool == "search_docs" and record.result:
                        hit = record.result[0]
                        findings.claims.append(Claim(
                            statement=f"Synthetic guidance — {hit['section']}: {hit['snippet']}",
                            evidence_ids=[record.evidence_id],
                        ))
            return findings
        if not result.result:
            return abstain("Collect depth measurements to verify the alarm.")
        alarm = triage.alarm.result[0]
        key: str
        if check.kind == "chamber_depth":
            chamber = [r for r in triage.trend.result if r["chamber_id"] == check.target]
            peer = [r["duration_s"] for r in triage.trend.result if r["chamber_id"] != check.target]
            if len(chamber) < 3 or len(peer) < 3 or chamber[0]["duration_s"] < median(peer) + 3:
                return abstain("Compare earlier endpoint traces against unaffected chambers.")
            key = "duration" if chamber[0]["cleared"] else "timeout"
        else:
            pairs = triage.gauges.result[:5]
            if len(pairs) < 3 or len({p["chamber_id"] for p in pairs}) < 2:
                return abstain("Remeasure wafers from multiple chambers on both gauges.")
            shift = median(
                p["depth_a"] - p["depth_b"]
                if p["gauge_a"] == check.target
                else p["depth_b"] - p["depth_a"]
                for p in pairs
            )
            latest = triage.trend.result[:12]
            if abs(shift) > 1.3 * alarm["sigma"]:
                key = "gauge"
            elif (
                alarm["message"] == "Depth control chart flagged WE1."
                and latest
                and all(t["cleared"] for t in latest)
                and max(t["duration_s"] for t in latest) - min(t["duration_s"] for t in latest) < 2
            ):
                key = "clean"
            else:
                return abstain("Repeat the flagged reading and compare recent chamber traces.")

        path = files("fabx.agent").joinpath("cassettes", "etch.json")
        response = json.loads(path.read_text(encoding="utf-8"))[key]
        refs = [
            triage.alarm.evidence_id,
            triage.trend.evidence_id,
            triage.gauges.evidence_id,
            result.evidence_id,
        ]
        statement = response["statement"].format(target=check.target)
        target = None if key == "clean" else check.target
        return Findings(
            decision=response["decision"],
            hypotheses=[
                Hypothesis(
                    rank=1,
                    fault_type=response["fault"],
                    entity_id=target,
                    confidence=response["confidence"],
                    mechanism=statement,
                    evidence_ids=refs,
                )
            ],
            claims=[Claim(statement=statement, evidence_ids=refs)],
            proposed_actions=[
                ProposedAction(
                    action_type=action, target_id=target, rationale=why, evidence_ids=refs
                )
                for action, why in response["actions"]
            ],
        )
