"""Typed lookups that can only query the supplied read-only snapshot."""

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb

from fabx.case import read_case
from fabx.tools.evidence import EvidenceLog, EvidenceRecord

CAP = 200


def _connect(path: Path) -> duckdb.DuckDBPyConnection:
    return duckdb.connect(
        str(path),
        read_only=True,
        config={"threads": 1, "enable_external_access": False},
    )


class CaseTools:
    """Bind all tools to one case and one evidence log."""

    def __init__(self, case_dir: Path, log: EvidenceLog) -> None:
        self.case = read_case(case_dir)
        self.log = log
        self.path = case_dir / "fab.duckdb"
        self.calls = 0

    def _select(
        self,
        name: str,
        sql: str,
        args: list[Any],
        params: dict[str, Any],
    ) -> EvidenceRecord:
        self.calls += 1
        with _connect(self.path) as db:
            cursor = db.execute(sql, args)
            columns = [col[0] for col in cursor.description]
            results = [
                dict(
                    zip(
                        columns,
                        (v.astimezone(UTC) if isinstance(v, datetime) else v for v in row),
                        strict=True,
                    )
                )
                for row in cursor.fetchmany(CAP + 1)
            ]
        return self.log.record(name, params, results[:CAP], truncated=len(results) > CAP)

    def equipment_types(self) -> dict[str, str]:
        """Read identifiers and types for application-side proposal validation."""
        with _connect(self.path) as db:
            pairs = db.execute("""
                SELECT tool_id, tool_type FROM tools
                UNION ALL SELECT chamber_id, 'CHAMBER' FROM chambers
                UNION ALL SELECT DISTINCT recipe_id, 'RECIPE' FROM recipes
            """).fetchall()
        return {str(target): str(kind) for target, kind in pairs}

    def get_alarm(self, alarm_id: str) -> EvidenceRecord:
        """Read the bound trigger, with chart/measurement context when available."""
        if alarm_id != self.case.alarm_id:
            raise ValueError("Alarm is outside the bound case")
        return self._select(
            "get_alarm",
            """
            SELECT a.*, m.metro_tool_id, c.target, c.sigma, m.mean_value, m.wafer_id
            FROM alarms a LEFT JOIN metrology m ON m.meas_id = a.source_ids[1]
            LEFT JOIN spc_charts c ON c.chart_id = a.entity_id
            WHERE a.alarm_id = ?
        """,
            [alarm_id],
            {"alarm_id": alarm_id},
        )

    def get_lot_history(self, chamber_id: str, since: datetime) -> EvidenceRecord:
        """Read completed exposures for a chamber since a candidate onset."""
        return self._select(
            "get_lot_history",
            """
            SELECT h.wafer_id, h.lot_id, h.chamber_id, h.start_time, h.end_time,
                   EXISTS (
                       SELECT 1 FROM metrology m, recipes r
                       WHERE m.wafer_id = h.wafer_id AND r.recipe_id = h.recipe_id
                       AND r.version = h.recipe_version AND m.mean_value < r.target_nm - 3
                   ) AS measured_low
            FROM lot_history h WHERE h.chamber_id = ? AND h.start_time >= ?
            ORDER BY h.start_time, h.wafer_id
        """,
            [chamber_id, since],
            {"chamber_id": chamber_id, "since": since.isoformat()},
        )

    def query_measurements(self, chamber_id: str | None = None) -> EvidenceRecord:
        """Read published depth measurements, with gauge and exposure lineage."""
        return self._select(
            "query_measurements",
            """
            SELECT m.meas_id, m.wafer_id, h.lot_id, h.chamber_id, m.metro_tool_id,
                   m.mean_value, m.available_at, m.repeat_of
            FROM metrology m JOIN lot_history h USING (wafer_id)
            WHERE (? IS NULL OR h.chamber_id = ?)
            ORDER BY m.available_at DESC, m.meas_id
        """,
            [chamber_id, chamber_id],
            {"chamber_id": chamber_id},
        )

    def chamber_trend(self) -> EvidenceRecord:
        """Compare published endpoint duration and clearance across chambers."""
        return self._select(
            "chamber_trend",
            """
            SELECT t.trace_id, t.chamber_id, t.wafer_id, h.lot_id, t.start_time,
                   t.available_at, t.duration_s, t.cleared, r.cap_s
            FROM trace_index t JOIN lot_history h USING (wafer_id)
            JOIN recipes r ON r.recipe_id = h.recipe_id AND r.version = h.recipe_version
            ORDER BY t.available_at DESC, t.trace_id
        """,
            [],
            {},
        )

    def metrology_tool_bias_check(self) -> EvidenceRecord:
        """Compare released paired readings with known gauge, wafer and chamber."""
        return self._select(
            "metrology_tool_bias_check",
            """
            SELECT a.meas_id AS original_id, b.meas_id AS repeat_id,
                   a.wafer_id, h.chamber_id, a.metro_tool_id AS gauge_a,
                   b.metro_tool_id AS gauge_b, a.mean_value AS depth_a,
                   b.mean_value AS depth_b, c.target, c.sigma, b.available_at
            FROM metrology a JOIN metrology b ON a.meas_id = b.repeat_of
            JOIN lot_history h ON h.wafer_id = a.wafer_id
            CROSS JOIN spc_charts c
            WHERE c.chart_id = 'DEPTH-ALL'
            ORDER BY b.available_at DESC, b.meas_id
        """,
            [],
            {},
        )
