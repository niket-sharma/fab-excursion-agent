"""Deterministic diagnosis, evidence and containment scores."""

from dataclasses import asdict, dataclass

from fabx.agent.schemas import RootCauseReport
from fabx.eval.cases import Label
from fabx.tools.evidence import EvidenceRecord


@dataclass(frozen=True)
class Scores:
    """Separate accuracy, missing holds and incorrect holds."""

    top1: bool
    top3: bool
    decision_correct: bool
    abstained: bool
    actions_correct: bool
    false_hold: bool
    wrong_hold: int
    required_hold_hits: int
    required_holds: int
    evidence_valid: bool
    exposure_precision: float | None
    exposure_recall: float | None

    def to_dict(self) -> dict[str, object]:
        """Serialize these metrics for offline comparison."""
        return asdict(self)


def score(report: RootCauseReport, label: Label, evidence: dict[str, EvidenceRecord]) -> Scores:
    """Score exact matches at the alarm cutoff without judging semantic support."""
    guesses = [(h.fault_type, h.entity_id) for h in report.hypotheses]
    expected = (label.fault_type, label.entity)
    actions = {(a.action_type, a.target_id) for a in report.proposed_actions}
    holds = {(kind, target) for kind, target in actions if kind in {"CHAMBER_HOLD", "TOOL_HOLD"}}
    required = set(label.required_holds)
    citations = report.citations()
    valid = bool(citations) and all(
        ref in evidence
        and evidence[ref].investigation_id == report.investigation_id
        and evidence[ref].as_of == report.as_of
        for ref in citations
    )
    exposed = set(report.affected_scope.exposed_wafer_ids)
    actual = set(label.exposed_ids)
    hit = len(exposed & actual)
    abstained = report.decision == "insufficient_evidence"
    return Scores(
        top1=not abstained and guesses[:1] == [expected],
        top3=not abstained and expected in guesses[:3],
        decision_correct=report.decision == label.decision,
        abstained=abstained,
        actions_correct=actions == set(label.actions),
        false_hold=bool(holds) and label.decision in {"instrument_fault", "clean"},
        wrong_hold=len(holds - required),
        required_hold_hits=len(holds & required),
        required_holds=len(required),
        evidence_valid=valid,
        exposure_precision=hit / len(exposed) if exposed else None,
        exposure_recall=hit / len(actual) if actual else None,
    )
