"""Append-only evidence records owned by one investigation."""

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import BaseModel

from fabx.telemetry import record_event


class EvidenceRecord(BaseModel):
    """Grounding metadata and the exact bounded result."""

    evidence_id: str
    investigation_id: str
    as_of: datetime
    tool: str
    version: int = 1
    parameters: dict[str, Any]
    result: list[dict[str, Any]]
    result_hash: str
    truncated: bool


class EvidenceLog:
    """Append query results with case-scoped references."""

    def __init__(self, directory: Path, investigation_id: str, as_of: datetime) -> None:
        self.path = directory / "evidence_log.jsonl"
        self.investigation_id = investigation_id
        self.as_of = as_of

    def record(
        self,
        tool: str,
        parameters: dict[str, Any],
        rows: list[dict[str, Any]],
        *,
        truncated: bool,
        elapsed: float = 0,
    ) -> EvidenceRecord:
        """Persist an immutable representation of the result."""
        payload = json.dumps(rows, sort_keys=True, default=str, allow_nan=False)
        item = EvidenceRecord(
            evidence_id=f"ev_{uuid4().hex}",
            investigation_id=self.investigation_id,
            as_of=self.as_of,
            tool=tool,
            parameters=parameters,
            result=json.loads(payload),
            result_hash=hashlib.sha256(payload.encode()).hexdigest(),
            truncated=truncated,
        )
        with self.path.open("a") as f:
            f.write(item.model_dump_json() + "\n")
        record_event(
            self.path.parent,
            self.investigation_id,
            "tool",
            elapsed,
            tool=tool,
            evidence_id=item.evidence_id,
            truncated=truncated,
        )
        return item

    def read(self) -> dict[str, EvidenceRecord]:
        """Read evidence belonging to this investigation and cutoff."""
        if not self.path.exists():
            return {}
        records = [
            EvidenceRecord.model_validate_json(line) for line in self.path.read_text().splitlines()
        ]
        scoped = {}
        for record in records:
            if record.investigation_id != self.investigation_id or record.as_of != self.as_of:
                continue
            payload = json.dumps(record.result, sort_keys=True, allow_nan=False)
            if hashlib.sha256(payload.encode()).hexdigest() != record.result_hash:
                raise ValueError("Evidence result does not match its recorded hash")
            if record.evidence_id in scoped:
                raise ValueError("Duplicate evidence identifier")
            scoped[record.evidence_id] = record
        return scoped
