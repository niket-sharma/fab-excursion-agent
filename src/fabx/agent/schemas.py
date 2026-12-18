"""Public investigation report models."""

from datetime import datetime
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from fabx.sim.route_config import Fault as FaultType

Decision = Literal["process_excursion", "instrument_fault", "clean", "insufficient_evidence"]
ActionType = Literal[
    "TOOL_HOLD",
    "CHAMBER_HOLD",
    "REQUEST_PM",
    "REQUEST_RECIPE_REVIEW",
    "REQUEST_CALIBRATION",
    "REQUEST_REQUALIFICATION",
    "INSPECT_SENSOR",
    "REQUEST_REMEASUREMENT",
    "REQUEST_CLEAN",
    "NO_ACTION",
]


class OutputModel(BaseModel):
    """Reject unexpected structured model output."""

    model_config = ConfigDict(extra="forbid")


class Cited(OutputModel):
    """A model item linked to successful tool results."""

    evidence_ids: list[str] = Field(min_length=1)


class Claim(Cited):
    """A statement and the tool records supporting it."""

    statement: str
    evidence_ids: list[str] = Field(min_length=0)


class Hypothesis(Cited):
    """Ranked explanation of the observed signal."""

    rank: int = Field(ge=1, le=5)
    fault_type: FaultType
    entity_id: str | None
    confidence: float = Field(ge=0, le=1)
    mechanism: str
    evidence_ids: list[str] = Field(min_length=0)


class ProposedAction(Cited):
    """A hypothetical review item. NO_ACTION is report-only."""

    action_type: ActionType
    target_id: str | None
    rationale: str

    @model_validator(mode="after")
    def validate_target(self) -> Self:
        """Only report-only recommendations may omit the target."""
        if (self.action_type == "NO_ACTION") != (self.target_id is None):
            raise ValueError("NO_ACTION requires a null target, actionable proposals require one")
        return self


class AffectedScope(OutputModel):
    """Material at risk and separately confirmed observations."""

    lot_ids: list[str] = Field(default_factory=list)
    chamber_ids: list[str] = Field(default_factory=list)
    exposed_wafer_ids: list[str] = Field(default_factory=list)
    confirmed_failure_ids: list[str] | None = None
    downstream_wip_ids: list[str] | None = None
    onset_estimate: datetime | None = None


class Findings(OutputModel):
    """Model- or rule-generated findings before final formatting."""

    decision: Decision
    hypotheses: list[Hypothesis] = Field(max_length=5)
    claims: list[Claim]
    proposed_actions: list[ProposedAction]
    next_check: str | None = None

    @model_validator(mode="after")
    def validate_decision(self) -> Self:
        """Check ranks, abstention and action consistency."""
        if [h.rank for h in self.hypotheses] != list(range(1, len(self.hypotheses) + 1)):
            raise ValueError("Hypothesis ranks must be consecutive")
        kinds = [a.action_type for a in self.proposed_actions]
        if "NO_ACTION" in kinds and (len(kinds) != 1 or self.decision != "clean"):
            raise ValueError("NO_ACTION is exclusive and requires a clean decision")
        if len({(a.action_type, a.target_id) for a in self.proposed_actions}) != len(kinds):
            raise ValueError("Repeated proposal")
        if self.decision == "insufficient_evidence":
            if not self.next_check or set(kinds) - {"REQUEST_REMEASUREMENT"}:
                raise ValueError("Abstention requires a next check and permits only remeasurement")
        elif not self.hypotheses or not self.claims:
            raise ValueError("A diagnosis needs a ranked hypothesis and claims")
        if self.decision != "process_excursion" and {"TOOL_HOLD", "CHAMBER_HOLD"} & set(kinds):
            raise ValueError("Process holds require a process excursion decision")
        return self


class BudgetUsed(OutputModel):
    """Actual investigation resource use."""

    tool_calls: int = 0
    model_calls: int = 0
    tokens: int = 0
    cost_usd: float = 0
    wall_s: float = 0


class RootCauseReport(Findings):
    """A cutoff-scoped diagnosis, evidence and proposed decisions."""

    investigation_id: str
    case_id: str
    trigger_alarm_id: str
    as_of: datetime
    report_version: int = 1
    summary: str
    timeline: list[str]
    affected_scope: AffectedScope
    budget_used: BudgetUsed

    def citations(self) -> set[str]:
        """Collect all references for validation."""
        return {
            eid
            for item in [*self.claims, *self.hypotheses, *self.proposed_actions]
            for eid in item.evidence_ids
        }
