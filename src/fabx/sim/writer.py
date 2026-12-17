"""DuckDB and Parquet storage for the etch simulator."""

from collections.abc import Sequence
from pathlib import Path

import duckdb

SCHEMA = {
    "tools": "tool_id TEXT PRIMARY KEY, tool_type TEXT",
    "chambers": "chamber_id TEXT PRIMARY KEY, tool_id TEXT",
    "recipes": (
        "recipe_id TEXT, version INTEGER, target_nm DOUBLE, cap_s DOUBLE, available_at TIMESTAMPTZ"
    ),
    "lots": "lot_id TEXT PRIMARY KEY, product TEXT, route_id TEXT, start_time TIMESTAMPTZ",
    "wafers": "wafer_id TEXT PRIMARY KEY, lot_id TEXT, slot INTEGER",
    "lot_history": (
        "wafer_id TEXT PRIMARY KEY, lot_id TEXT, step_no INTEGER, chamber_id TEXT, "
        "recipe_id TEXT, recipe_version INTEGER, start_time TIMESTAMPTZ, end_time TIMESTAMPTZ, "
        "available_at TIMESTAMPTZ, trace_id TEXT"
    ),
    "metrology": (
        "meas_id TEXT PRIMARY KEY, wafer_id TEXT, step_no INTEGER, metro_tool_id TEXT, "
        "parameter TEXT, site_values DOUBLE[], mean_value DOUBLE, meas_time TIMESTAMPTZ, "
        "available_at TIMESTAMPTZ, repeat_of TEXT"
    ),
    "trace_index": (
        "trace_id TEXT PRIMARY KEY, wafer_id TEXT, chamber_id TEXT, "
        "start_time TIMESTAMPTZ, available_at TIMESTAMPTZ, duration_s DOUBLE, cleared BOOLEAN"
    ),
    "spc_charts": "chart_id TEXT PRIMARY KEY, scope TEXT, target DOUBLE, sigma DOUBLE",
    "spc_points": (
        "chart_id TEXT, meas_id TEXT, value DOUBLE, point_time TIMESTAMPTZ, violations TEXT[]"
    ),
    "alarms": (
        "alarm_id TEXT PRIMARY KEY, alarm_time TIMESTAMPTZ, source TEXT, entity_id TEXT, "
        "feature TEXT, source_ids TEXT[], message TEXT"
    ),
}

TRACE_SCHEMA = "trace_id TEXT, t_s FLOAT, step_phase TEXT, rf_fwd_w FLOAT, oes_endpoint_au FLOAT"


def open_db(path: Path, *, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    """Open with a single thread for small jobs and normalized UTC timestamps."""
    return duckdb.connect(str(path), read_only=read_only, config={"threads": 1, "TimeZone": "UTC"})


def insert_rows(
    db: duckdb.DuckDBPyConnection, table: str, rows: Sequence[tuple[object, ...]]
) -> None:
    """Bulk insert simulator-owned data with bound parameters."""
    if rows:
        # DuckDB expands parallel lists column-wise in one statement.
        columns = [list(column) for column in zip(*rows, strict=True)]
        projections = ", ".join("unnest(?)" for _ in columns)
        db.execute(f"INSERT INTO {table} SELECT {projections}", columns)


def write_run(
    directory: Path,
    tables: dict[str, list[tuple[object, ...]]],
    samples: list[tuple[object, ...]],
) -> None:
    """Write an assembled private run."""
    with open_db(directory / "fab.duckdb") as db:
        db.begin()
        for table, columns in SCHEMA.items():
            db.execute(f"CREATE TABLE {table} ({columns})")
            insert_rows(db, table, tables[table])
        db.execute(f"CREATE TEMP TABLE trace_samples ({TRACE_SCHEMA})")
        insert_rows(db, "trace_samples", samples)
        db.commit()
        db.execute("COPY trace_samples TO ? (FORMAT PARQUET)", [str(directory / "traces.parquet")])
