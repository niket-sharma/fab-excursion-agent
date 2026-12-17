from pathlib import Path

from fabx.agent.investigation import scripted
from fabx.eval.cases import Label
from fabx.eval.scorers import score
from fabx.tools.evidence import EvidenceLog


def test_contains_separate_containment_and_provenance_scores(
    tmp_path: Path,
    cases: dict[str, tuple[Path, Label]],
) -> None:
    case, label = cases["limited"]
    report = scripted(case, tmp_path, "original")
    evidence = EvidenceLog(tmp_path, "original", report.as_of).read()
    good = score(report, label, evidence)
    assert good.top1 and good.evidence_valid and good.required_hold_hits == 1

    no_hold = report.model_copy(update={"proposed_actions": report.proposed_actions[1:]})
    missed = score(no_hold, label, evidence)
    assert missed.top1 and missed.required_hold_hits == 0 and not missed.actions_correct

    action = report.proposed_actions[0].model_copy(update={"target_id": "ETCH02-B"})
    wrong = report.model_copy(update={"proposed_actions": [action, *report.proposed_actions[1:]]})
    assert score(wrong, label, evidence).wrong_hold == 1

    other = report.model_copy(update={"investigation_id": "different-run"})
    assert not score(other, label, evidence).evidence_valid
    claim = report.claims[0].model_copy(update={"evidence_ids": ["forged"]})
    forged = report.model_copy(update={"claims": [claim]})
    assert not score(forged, label, evidence).evidence_valid
