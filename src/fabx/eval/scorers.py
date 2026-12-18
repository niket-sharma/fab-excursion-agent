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
    failure_precision: float | None
    failure_recall: float | None
    empty_exposure_false_positive: bool
    empty_failure_false_positive: bool
    action_jaccard: float
    type_top1: bool
    actual_decision: str
    predicted_decision: str
    confidence: float | None
    proposed_holds: int
    material_claims: int
    valid_claims: int
    unavailable_failure_scope: bool
    unnecessary_process_hold: bool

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
    failures = set(report.affected_scope.confirmed_failure_ids or [])
    actual_failures = set(label.confirmed_failure_ids)
    failure_hits = len(failures & actual_failures)
    expected_actions = {pair for pair in label.actions if pair[0] != "NO_ACTION"}
    proposed = {pair for pair in actions if pair[0] != "NO_ACTION"}
    union = expected_actions | proposed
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
        failure_precision=failure_hits / len(failures) if failures else None,
        failure_recall=failure_hits / len(actual_failures) if actual_failures else None,
        empty_exposure_false_positive=not actual and bool(exposed),
        empty_failure_false_positive=not actual_failures and bool(failures),
        action_jaccard=len(expected_actions & proposed) / len(union) if union else 1.0,
        type_top1=bool(guesses) and not abstained and guesses[0][0] == label.fault_type,
        actual_decision=label.decision,
        predicted_decision=report.decision,
        confidence=report.hypotheses[0].confidence if report.hypotheses else None,
        proposed_holds=len(holds),
        material_claims=len(report.claims),
        valid_claims=sum(
            bool(claim.evidence_ids) and all(
                eid in evidence and evidence[eid].investigation_id == report.investigation_id
                and evidence[eid].as_of == report.as_of for eid in claim.evidence_ids
            ) for claim in report.claims
        ),
        unavailable_failure_scope=report.affected_scope.confirmed_failure_ids is None,
        unnecessary_process_hold=bool(holds) and label.decision == "process_excursion" and not required,
    )
