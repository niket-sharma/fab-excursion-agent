from datetime import datetime
from pathlib import Path

from fabx.eval.cases import ensure_case
from fabx.sim.route_config import load_route_benchmark, load_route_fab
from fabx.sim.writer import open_db


def test_expanded_route_cutoff_and_cache(tmp_path: Path) -> None:
    fab = load_route_fab(Path("configs/fab/default_fab.yaml"))
    case = load_route_benchmark(Path("configs/eval/dev.yaml")).cases[0]
    public, label = ensure_case(tmp_path, fab, case)
    assert ensure_case(tmp_path, fab, case) == (public, label)
    assert label.case.profile == "expanded"
    assert "yield" in label.case.capabilities
    cutoff = label.case.as_of
    with open_db(public / "fab.duckdb", read_only=True) as db:
        assert db.execute("SELECT count(*) FROM route_steps").fetchone() == (8,)
        assert (db.execute("SELECT count(*) FROM wafer_yield").fetchone() or (0,))[0] > 0
        for table in ("metrology", "wafer_yield", "maintenance_events", "signal_points"):
            row = db.execute(f"SELECT max(available_at) FROM {table}").fetchone()
            assert row and (row[0] is None or isinstance(row[0], datetime) and row[0] <= cutoff)
        overlapping = db.execute("""
            SELECT count(*) FROM (
                SELECT start_time, lag(end_time) OVER (PARTITION BY chamber_id ORDER BY start_time) AS prior
                FROM lot_history
            ) WHERE start_time < prior
        """).fetchone()
        assert overlapping == (0,)
        dangling = db.execute("""
            SELECT count(*) FROM alarms a, unnest(a.source_ids) s(ref)
            WHERE NOT (
                EXISTS (SELECT 1 FROM trace_index t WHERE t.trace_id = s.ref)
                OR EXISTS (SELECT 1 FROM metrology m WHERE m.meas_id = s.ref)
                OR EXISTS (SELECT 1 FROM wafer_yield y WHERE y.wafer_id = s.ref)
            )
        """).fetchone()
        assert dangling == (0,)
        assert db.execute("""
            SELECT count(*) FROM spc_points p JOIN metrology m USING (meas_id)
            WHERE m.repeat_of IS NOT NULL
        """).fetchone() == (0,)
