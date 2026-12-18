"""Import independent, claim-level evidence judgments for a completed run."""

import json
from pathlib import Path
from statistics import mean
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, Field, TypeAdapter

from fabx.agent.schemas import RootCauseReport
from fabx.tools.evidence import EvidenceLog

if TYPE_CHECKING:
    from fabx.agent.provider import ProviderSettings


class ClaimGrade(BaseModel):
    claim: int = Field(ge=0)
    support: Literal[0, 1, 2]
    clarity: int = Field(ge=1, le=5)
    actionability: int = Field(ge=1, le=5)
    physics: int = Field(ge=1, le=5)
    uncertainty: int = Field(ge=1, le=5)


class Judgment(ClaimGrade):
    investigation_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    reference_support: Literal[0, 1, 2] | None = None


class JudgeResponse(BaseModel):
    grades: list[ClaimGrade]


def evaluate_rubric(data: Path, results: Path, judgment_file: Path) -> dict[str, object]:
    """Score eligible cited claims and agreement on dual-graded claims."""
    trial_rows = json.loads(results.read_text())
    judgments = TypeAdapter(list[Judgment]).validate_json(judgment_file.read_text())
    by_claim = {(item.investigation_id, item.claim): item for item in judgments}
    if len(judgments) != len(by_claim):
        raise ValueError("Each claim requires a unique judgment")
    eligible = 0
    support = 0
    scored = []
    paired: list[tuple[int, int]] = []
    seen = set()
    for row in trial_rows:
        if row["status"] != "complete" or row["agent"] == "no_tools":
            continue
        ident = str(row["investigation_id"])
        if (
            not ident.isascii()
            or len(ident) != 32
            or any(ch not in "0123456789abcdef" for ch in ident)
        ):
            raise ValueError("Invalid investigation identifier in evaluation results")
        output = data / "investigations" / ident
        report = RootCauseReport.model_validate_json((output / "report.json").read_text())
        evidence = EvidenceLog(output, ident, report.as_of).read()
        for offset, claim in enumerate(report.claims):
            eligible += 1
            key = (ident, offset)
            item = by_claim.get(key)
            if item is None:
                continue
            seen.add(key)
            scored.append(item)
            valid = bool(claim.evidence_ids) and set(claim.evidence_ids) <= evidence.keys()
            support += valid and item.support == 2
            if item.reference_support is not None:
                paired.append((item.support, item.reference_support))
    if seen != by_claim.keys():
        raise ValueError("Judgments include a claim outside this evaluation")
    kappa = None
    if paired:
        agreement = mean(a == b for a, b in paired)
        chance = sum(
            mean(a == score for a, _ in paired) * mean(b == score for _, b in paired)
            for score in range(3)
        )
        if chance < 1:
            kappa = (agreement - chance) / (1 - chance)
    return {
        "eligible_claims": eligible,
        "judged_claims": len(scored),
        "fully_supported": support,
        "fully_supported_fraction": support / eligible if eligible else None,
        "paired_claims": len(paired),
        "cohens_kappa": kappa,
        "rubric_means": {
            field: mean(getattr(item, field) for item in scored) if scored else None
            for field in ("clarity", "actionability", "physics", "uncertainty")
        },
    }


def judge_run(
    data: Path, results: Path, settings: "ProviderSettings"
) -> dict[str, object]:
    """Grade reports with a separate explicitly budgeted provider and save raw judgments."""
    from importlib.util import find_spec

    from fabx.agent.provider import Request, Spend, _TrialBroker

    if find_spec("litellm") is None:
        raise ValueError("Install the optional provider dependencies")
    summary_path = results.parent / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    if settings.name in summary.get("models", {}).values():
        raise ValueError("Choose a judge model independent from the investigators")
    spend = Spend(settings)
    rows = json.loads(results.read_text())
    judgments: list[Judgment] = []
    failed = []
    for row in rows:
        if row["status"] != "complete" or row["agent"] == "no_tools":
            continue
        investigation_id = str(row["investigation_id"])
        if len(investigation_id) != 32 or any(c not in "0123456789abcdef" for c in investigation_id):
            raise ValueError("Invalid investigation identifier")
        path = data / "investigations" / investigation_id
        report = RootCauseReport.model_validate_json((path / "report.json").read_text())
        if not report.claims:
            continue
        evidence = EvidenceLog(path, investigation_id, report.as_of).read()
        request_data = {
            "claims": [claim.model_dump(mode="json") for claim in report.claims],
            "decision": report.decision,
            "proposed_actions": [action.model_dump(mode="json") for action in report.proposed_actions],
            "evidence": [evidence[ref].model_dump(mode="json")
                         for ref in sorted(report.citations() & evidence.keys())],
        }
        try:
            response = _TrialBroker(spend).invoke(Request(stage="judge", data=json.dumps(request_data)))
            if response.get("budget_exhausted"):
                failed.append({"investigation_id": investigation_id, "reason": "budget_exhausted"})
                continue
            grades = JudgeResponse.model_validate_json(str(response["content"])).grades
            if sorted(grade.claim for grade in grades) != list(range(len(report.claims))):
                raise ValueError("Judge did not grade every claim exactly once")
            judgments.extend(
                Judgment(investigation_id=investigation_id, **grade.model_dump()) for grade in grades
            )
        except Exception as exc:  # noqa: BLE001
            # Failed provider calls can still incur charges. Preserve completed grades.
            failed.append({"investigation_id": investigation_id, "reason": type(exc).__name__})
    destination = results.parent / "judge_judgments.json"
    destination.write_text(TypeAdapter(list[Judgment]).dump_json(judgments, indent=2).decode() + "\n")
    scores = evaluate_rubric(data, results, destination)
    scores.update(judge_model=settings.name, cost_usd=spend.spent, failed=failed)
    (results.parent / "judge_summary.json").write_text(json.dumps(scores, indent=2) + "\n")
    return scores
