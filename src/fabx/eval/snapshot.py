"""Export an alarm-time database and trace file without private metadata."""

from datetime import datetime
from pathlib import Path

from fabx.sim.writer import open_db

FILTERS = {
    "tools": "SELECT * FROM private_run.tools",
    "chambers": "SELECT * FROM private_run.chambers",
    "recipes": "SELECT * FROM private_run.recipes WHERE available_at <= ?",
    "lots": "SELECT * FROM private_run.lots WHERE start_time <= ?",
    "wafers": """
        SELECT wafers.* FROM private_run.wafers wafers
        JOIN lots USING (lot_id)
    """,
    "trace_index": "SELECT * FROM private_run.trace_index WHERE available_at <= ?",
    "lot_history": """
        SELECT h.* REPLACE (i.trace_id AS trace_id)
        FROM private_run.lot_history h LEFT JOIN trace_index i ON h.trace_id = i.trace_id
        WHERE h.available_at <= ?
    """,
    "metrology": "SELECT * FROM private_run.metrology WHERE available_at <= ?",
    "spc_charts": "SELECT * FROM private_run.spc_charts",
    "spc_points": "SELECT * FROM private_run.spc_points WHERE point_time <= ?",
    "route_steps": "SELECT * FROM private_run.route_steps",
    "maintenance_events": "SELECT * FROM private_run.maintenance_events WHERE available_at <= ?",
    "wafer_yield": "SELECT * FROM private_run.wafer_yield WHERE available_at <= ?",
    "signal_points": "SELECT * FROM private_run.signal_points WHERE available_at <= ?",
    "alarms": "SELECT * FROM private_run.alarms WHERE alarm_time <= ?",
}


def export_snapshot(private: Path, destination: Path, cutoff: datetime) -> None:
    """Create a separate database and Parquet file containing published records only."""
    source = str((private / "fab.duckdb").resolve()).replace("'", "''")
    with open_db(destination / "fab.duckdb") as db:
        db.execute(f"ATTACH '{source}' AS private_run (READ_ONLY)")
        for table, query in FILTERS.items():
            db.execute(f"CREATE TABLE {table} AS {query}", [cutoff] if "?" in query else [])
        db.execute(
            """
            CREATE TEMP TABLE public_traces AS
            SELECT s.* FROM read_parquet(?) s
            SEMI JOIN trace_index i USING (trace_id)
            ORDER BY trace_id, t_s
        """,
            [str(private / "traces.parquet")],
        )
        db.execute(
            "COPY public_traces TO ? (FORMAT PARQUET)", [str(destination / "traces.parquet")]
        )
        db.execute("DETACH private_run")
