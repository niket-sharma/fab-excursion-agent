"""Simulated action queue with transactional review."""

import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel

from fabx.agent.schemas import ProposedAction, RootCauseReport

Status = Literal["PENDING", "APPROVED", "REJECTED"]
Decision = Literal["APPROVED", "REJECTED"]

DDL = """
CREATE TABLE IF NOT EXISTS pending_actions (
    action_id TEXT PRIMARY KEY, investigation_id TEXT NOT NULL,
    report_version INTEGER NOT NULL, created_at TEXT NOT NULL,
    action_type TEXT NOT NULL, target_id TEXT NOT NULL, proposal TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'PENDING' CHECK (status IN ('PENDING','APPROVED','REJECTED')),
    decided_by TEXT, decided_at TEXT,
    UNIQUE (investigation_id, report_version, action_type, target_id)
)
"""


class Action(BaseModel):
    """Review status and immutable proposal."""

    action_id: str
    investigation_id: str
    report_version: int
    proposal: ProposedAction
    status: Status
    decided_by: str | None
    decided_at: str | None


class ActionStore:
    """Single SQLite queue for a CLI workspace or an isolated trial."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def _open(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute(DDL)
        return db

    def enqueue(self, report: RootCauseReport) -> list[Action]:
        """Enqueue each validated recommendation once per report version."""
        now = datetime.now(UTC).isoformat()
        with closing(self._open()) as db, db:
            for item in report.proposed_actions:
                if item.action_type == "NO_ACTION":
                    continue
                db.execute(
                    """
                    INSERT INTO pending_actions
                        (action_id, investigation_id, report_version, created_at, action_type,
                         target_id, proposal)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT (investigation_id, report_version, action_type, target_id)
                    DO NOTHING
                """,
                    [
                        uuid4().hex,
                        report.investigation_id,
                        report.report_version,
                        now,
                        item.action_type,
                        item.target_id,
                        item.model_dump_json(),
                    ],
                )
        return self.list(report.investigation_id)

    def list(self, ident: str | None = None) -> list[Action]:
        """List queue items, optionally limited to an investigation."""
        with closing(self._open()) as db:
            rows = db.execute(
                """
                SELECT * FROM pending_actions
                WHERE (? IS NULL OR investigation_id = ?)
                ORDER BY created_at, rowid
            """,
                [ident, ident],
            ).fetchall()
        return [_read_action(row) for row in rows]

    def get(self, action_id: str) -> Action | None:
        """Read a proposal by its opaque identifier."""
        with closing(self._open()) as db:
            row = db.execute(
                "SELECT * FROM pending_actions WHERE action_id = ?", [action_id]
            ).fetchone()
        return _read_action(row) if row is not None else None

    def decide(self, action_id: str, status: Decision, reviewer: str) -> Action:
        """Transition a pending proposal once and handle repeated requests."""
        with closing(self._open()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT * FROM pending_actions WHERE action_id = ?", [action_id]
            ).fetchone()
            if row is None:
                raise ValueError("Unknown action ID")
            if row["status"] == "PENDING":
                db.execute(
                    """
                    UPDATE pending_actions SET status = ?, decided_by = ?, decided_at = ?
                    WHERE action_id = ?
                """,
                    [status, reviewer, datetime.now(UTC).isoformat(), action_id],
                )
            elif row["status"] != status:
                raise ValueError(f"Proposal is already {row['status'].lower()}")
            final_row = db.execute(
                "SELECT * FROM pending_actions WHERE action_id = ?",
                [action_id],
            ).fetchone()
            return _read_action(final_row)


def _read_action(row: sqlite3.Row) -> Action:
    return Action(
        action_id=row["action_id"],
        investigation_id=row["investigation_id"],
        report_version=row["report_version"],
        proposal=ProposedAction.model_validate_json(row["proposal"]),
        status=row["status"],
        decided_by=row["decided_by"],
        decided_at=row["decided_at"],
    )
