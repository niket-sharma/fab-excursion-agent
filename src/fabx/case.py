"""Public identifiers and the only metadata delivered with a snapshot."""

from datetime import datetime
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

CaseId = Annotated[str, StringConstraints(pattern=r"^case-[a-f0-9]{20}$")]


class CaseInfo(BaseModel):
    """A public case frozen at its trigger."""

    model_config = ConfigDict(extra="forbid")
    case_id: CaseId
    alarm_id: str
    as_of: datetime
    profile: str = "etch_smoke"
    baseline_end: datetime | None = None
    capabilities: list[str] = Field(default_factory=list)


def read_case(path: Path) -> CaseInfo:
    """Load the public case metadata."""
    return CaseInfo.model_validate_json((path / "case.json").read_text())
