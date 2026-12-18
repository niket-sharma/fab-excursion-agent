"""Typed lookups that can only query the supplied read-only snapshot."""

import json
from datetime import UTC, datetime
from pathlib import Path
from threading import Timer
from time import monotonic
from typing import Any

import duckdb
import numpy as np

from fabx.case import read_case
from fabx.sim.writer import SCHEMA
from fabx.telemetry import record_event
from fabx.tools.evidence import EvidenceLog, EvidenceRecord

CAP = 200


def _connect(path: Path, *, external: bool = False) -> duckdb.DuckDBPyConnection:
    return duckdb.connect(
        str(path),
        read_only=True,
        config={"threads": 1, "enable_external_access": external},
    )


class CaseTools:
    """Bind all tools to one case and one evidence log."""

    def __init__(self, case_dir: Path, log: EvidenceLog) -> None:
        self.case = read_case(case_dir)
        self.log = log
        self.path = case_dir / "fab.duckdb"
        self.calls = 0
        self._cache: dict[tuple[str, str], EvidenceRecord] = {}

    def _select(
        self,
        name: str,
        sql: str,
        args: list[Any],
        params: dict[str, Any],
        *,
        cap: int = CAP,
        parquet: bool = False,
    ) -> EvidenceRecord:
        key = (name, json.dumps(params, sort_keys=True))
        if key in self._cache:
            return self._cache[key]
        self.calls += 1
        start = monotonic()
        with _connect(self.path, external=parquet) as db:
            timeout = Timer(10, db.interrupt)
            timeout.daemon = True
            timeout.start()
            try:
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
                    for row in cursor.fetchmany(cap + 1)
                ]
            except duckdb.Error as exc:
                record_event(
                    self.log.path.parent, self.log.investigation_id, "tool_error",
                    tool=name, error_code=type(exc).__name__,
                    recovery="Retry with a smaller published cohort.",
                )
                raise ValueError(f"{name} could not query the published snapshot") from exc
            finally:
                timeout.cancel()
                timeout.join()
        result = self.log.record(
            name,
            params,
            results[:cap],
            truncated=len(results) > cap,
            elapsed=monotonic() - start,
        )
        self._cache[key] = result
        return result

    def reject(self, tool: str, message: str) -> ValueError:
        """Record a failed call without minting a citable evidence ID."""
        record_event(
            self.log.path.parent, self.log.investigation_id, "tool_error",
            tool=tool, error_code="invalid_request", recovery=message,
        )
        return ValueError(message)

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
            raise self.reject("get_alarm", "Alarm is outside the bound case")
        expanded = self.case.profile == "expanded"
        target = "coalesce(s.reference, c.target)" if expanded else "c.target"
        signal_join = (
            "LEFT JOIN signal_points s ON s.source_id = m.meas_id AND s.metric = m.parameter"
            if expanded else ""
        )
        return self._select(
            "get_alarm",
            f"""
            SELECT a.*, m.metro_tool_id, {target} AS target,
                   c.sigma, m.mean_value, m.wafer_id,
                   h.chamber_id AS measurement_chamber, h.recipe_id, h.recipe_version,
                   h.start_time AS measurement_start
            FROM alarms a LEFT JOIN metrology m ON m.meas_id = a.source_ids[1]
            LEFT JOIN spc_charts c ON c.chart_id = a.entity_id
            {signal_join}
            LEFT JOIN lot_history h ON h.wafer_id = m.wafer_id AND h.step_no = m.step_no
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

    def query_measurements(
        self, chamber_id: str | None = None, parameter: str | None = None,
        start: datetime | None = None, end: datetime | None = None,
        metro_tool_id: str | None = None, limit: int = CAP,
    ) -> EvidenceRecord:
        """Read published measurements, with gauge and exposure lineage."""
        if not 1 <= limit <= CAP:
            raise ValueError("Measurement limit must be between 1 and 200")
        return self._select(
            "query_measurements",
            """
            SELECT m.meas_id, m.wafer_id, h.lot_id, h.chamber_id, m.metro_tool_id,
                   m.mean_value, m.available_at, m.repeat_of, m.parameter, m.step_no, m.site_values
            FROM metrology m JOIN lot_history h USING (wafer_id, step_no)
            WHERE (? IS NULL OR h.chamber_id = ?)
              AND (? IS NULL OR m.parameter = ?)
              AND (? IS NULL OR m.available_at >= ?)
              AND (? IS NULL OR m.available_at <= ?)
              AND (? IS NULL OR m.metro_tool_id = ?)
            ORDER BY m.available_at DESC, m.meas_id
        """,
            [chamber_id, chamber_id, parameter, parameter, start, start, end, end,
             metro_tool_id, metro_tool_id],
            {"chamber_id": chamber_id, "parameter": parameter,
             "start": start.isoformat() if start else None,
             "end": end.isoformat() if end else None,
             "metro_tool_id": metro_tool_id, "limit": limit},
            cap=limit,
        )

    def chamber_trend(self) -> EvidenceRecord:
        """Compare published endpoint duration and clearance across chambers."""
        return self._select(
            "chamber_trend",
            """
            SELECT t.trace_id, t.chamber_id, t.wafer_id, h.lot_id, t.start_time,
                   t.available_at, t.duration_s, t.cleared, r.cap_s
            FROM trace_index t JOIN lot_history h USING (trace_id)
            JOIN recipes r ON r.recipe_id = h.recipe_id AND r.version = h.recipe_version
            WHERE h.step_no = 3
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
            JOIN lot_history h ON h.wafer_id = a.wafer_id AND h.step_no = a.step_no
            CROSS JOIN spc_charts c
            WHERE a.parameter = 'etch_depth_nm'
              AND c.chart_id IN ('DEPTH-ALL', 'etch_depth_nm:ALL')
            ORDER BY b.available_at DESC, b.meas_id
        """,
            [],
            {},
        )

    def process_comparisons(self, chamber_id: str | None = None) -> EvidenceRecord:
        """Compare the last six independent lots for each process metric and chamber."""
        return self._select(
            "process_comparisons",
            """
            WITH per_lot AS (
                SELECT chamber_id, step_no, recipe_id, recipe_version, metric, lot_id,
                       avg((observed - reference)/sigma) AS z, avg(observed) AS value,
                       max(available_at) AS published, min(available_at) AS first_published
                FROM signal_points
                WHERE (? IS NULL OR chamber_id = ?)
                GROUP BY ALL
            ), recent AS (
                SELECT * FROM per_lot
                QUALIFY row_number() OVER (
                    PARTITION BY chamber_id, metric, recipe_version ORDER BY published DESC
                ) <= 6
            )
            SELECT chamber_id, step_no, recipe_id, recipe_version, metric, count(*) AS lots,
                   median(z) AS median_z, arg_max(z, published) AS latest_z,
                   arg_max(value, published) AS latest_value,
                   min(first_published) AS first_published, max(published) AS last_published
            FROM recent GROUP BY chamber_id, step_no, recipe_id, recipe_version, metric
            ORDER BY abs(latest_z) DESC, chamber_id, metric, recipe_version
            """,
            [chamber_id, chamber_id],
            {"chamber_id": chamber_id},
        )

    def get_maintenance_events(self, chamber_id: str | None = None) -> EvidenceRecord:
        """Read maintenance events that were already published by the cutoff."""
        return self._select(
            "get_maintenance_events",
            """
            SELECT * FROM maintenance_events WHERE (? IS NULL OR chamber_id = ?)
            ORDER BY available_at DESC, event_id
            """,
            [chamber_id, chamber_id],
            {"chamber_id": chamber_id},
        )

    def yield_by_chamber(self) -> EvidenceRecord:
        """Compare sort bins across deposition chambers over recent completed lots."""
        return self._select(
            "yield_by_chamber",
            """
            WITH recent AS (
                SELECT * FROM wafer_yield QUALIFY dense_rank() OVER (
                    ORDER BY substr(wafer_id, 1, 9) DESC
                ) <= 6
            )
            SELECT h.chamber_id, count(*) AS wafers, count(DISTINCT h.lot_id) AS lots,
                   sum(y.param_fails)/sum(y.die_total) AS parametric_rate,
                   sum(y.defect_fails)/sum(y.die_total) AS defect_rate
            FROM recent y JOIN lot_history h USING (wafer_id)
            WHERE h.step_no = 4 GROUP BY h.chamber_id
            ORDER BY defect_rate DESC, h.chamber_id
            """,
            [],
            {},
        )

    def signal_history(
        self, entity_id: str, metric: str, limit: int = 60
    ) -> EvidenceRecord:
        """Read chronological, lot-level standardized signals and physical process times."""
        if not 1 <= limit <= CAP:
            raise ValueError("Signal history limit must be between 1 and 200")
        return self._select(
            "signal_history",
            """
            WITH sampled AS (
                SELECT s.lot_id, s.step_no, min(h.start_time) AS first_sample,
                       max(h.start_time) AS last_sample,
                       median((s.observed-s.reference)/s.sigma) AS z,
                       count(*) AS samples, max(s.available_at) AS published
                FROM signal_points s JOIN lot_history h USING (wafer_id, step_no)
                WHERE (s.chamber_id = ? OR s.recipe_id = ?) AND s.metric = ?
                GROUP BY s.lot_id, s.step_no
            ), history AS (
                SELECT lot_id, step_no, min(start_time) AS first_start,
                       max(start_time) AS last_start
                FROM lot_history WHERE chamber_id = ? OR recipe_id = ?
                GROUP BY lot_id, step_no
            )
            SELECT s.*, h.first_start, h.last_start FROM sampled s
            JOIN history h USING (lot_id, step_no)
            ORDER BY published DESC
            LIMIT ?
            """,
            [entity_id, entity_id, metric, entity_id, entity_id, limit + 1],
            {"entity_id": entity_id, "metric": metric, "limit": limit},
            cap=limit,
        )

    def exposure_history(self, entity_id: str, since: datetime) -> EvidenceRecord:
        """Bound material exposed on a chamber or recipe and report downstream progress."""
        return self._select(
            "exposure_history",
            """
            WITH affected AS (
                SELECT * FROM lot_history WHERE (chamber_id = ? OR recipe_id = ?)
                  AND start_time >= ?
            )
            SELECT h.wafer_id, h.lot_id, h.chamber_id, h.start_time,
                   EXISTS (SELECT 1 FROM lot_history nxt
                           WHERE nxt.wafer_id = h.wafer_id AND nxt.step_no > h.step_no)
                        AS downstream,
                   EXISTS (SELECT 1 FROM signal_points s
                           WHERE s.wafer_id = h.wafer_id AND s.step_no = h.step_no
                           AND s.source_id LIKE 'M%' AND abs(s.observed-s.reference)>4*s.sigma)
                        AS measured_failure
            FROM affected h ORDER BY h.start_time DESC, h.wafer_id
            """,
            [entity_id, entity_id, since],
            {"entity_id": entity_id, "since": since.isoformat()},
        )

    def list_tables(self) -> EvidenceRecord:
        """List public snapshot tables and estimated row counts."""
        return self._select(
            "list_tables",
            "SELECT table_name, estimated_size AS row_count FROM duckdb_tables() "
            "WHERE schema_name = 'main' ORDER BY table_name",
            [],
            {},
        )

    def describe_table(self, table: str) -> EvidenceRecord:
        """Return fields and types for an allowlisted public table."""
        if table not in SCHEMA:
            raise ValueError("Unknown public table")
        return self._select(
            "describe_table",
            "SELECT column_name, data_type FROM duckdb_columns() "
            "WHERE schema_name = 'main' AND table_name = ? ORDER BY column_index",
            [table],
            {"table": table},
        )

    def list_traces(self, chamber_id: str | None = None) -> EvidenceRecord:
        """Return indexed traces already published at the case cutoff."""
        return self._select(
            "list_traces",
            """
            SELECT t.*, h.step_no FROM trace_index t JOIN lot_history h USING (trace_id)
            WHERE (? IS NULL OR t.chamber_id = ?)
            ORDER BY t.available_at DESC, t.trace_id
            """,
            [chamber_id, chamber_id],
            {"chamber_id": chamber_id},
        )

    def get_trace(self, trace_id: str, max_points: int = 300) -> EvidenceRecord:
        """Read bounded trace samples from the bound snapshot's Parquet export."""
        if not 1 <= max_points <= 300:
            raise ValueError("Trace sample limit must be between 1 and 300")
        with _connect(self.path) as db:
            found = db.execute(
                "SELECT 1 FROM trace_index WHERE trace_id = ?", [trace_id]
            ).fetchone()
        if not found:
            raise self.reject("trace", "Unknown published trace")
        return self._select(
            "get_trace",
            "SELECT * FROM read_parquet(?) WHERE trace_id = ? ORDER BY t_s LIMIT ?",
            [str(self.path.with_name("traces.parquet")), trace_id, max_points + 1],
            {"trace_id": trace_id, "max_points": max_points},
            cap=max_points,
            parquet=True,
        )

    def summarize_trace(self, trace_id: str) -> EvidenceRecord:
        """Summarize channel variation and phase duration for a published trace."""
        with _connect(self.path) as db:
            found = db.execute("SELECT 1 FROM trace_index WHERE trace_id = ?", [trace_id]).fetchone()
        if not found:
            raise self.reject("trace", "Unknown published trace")
        # Both the original etch profile and expanded channel maps use the same adapter.
        channels = (
            "unnest(map_entries(channels))" if self.case.profile == "expanded"
            else "unnest([{'key': 'rf_fwd_w', 'value': rf_fwd_w}, "
                 "{'key': 'oes_endpoint_au', 'value': oes_endpoint_au}])"
        )
        return self._select(
            "summarize_trace",
            f"""
            WITH samples AS (
                SELECT t_s, step_phase, {channels} AS entry
                FROM read_parquet(?) WHERE trace_id = ?
            )
            SELECT entry.key AS channel, avg(entry.value) AS mean,
                   stddev_pop(entry.value) AS std, min(entry.value) AS minimum,
                   max(entry.value) AS maximum, regr_slope(entry.value, t_s) AS slope,
                   min(t_s) AS first_s, max(t_s) AS last_s, count(*) AS samples
            FROM samples GROUP BY entry.key ORDER BY channel
            """,
            [str(self.path.with_name("traces.parquet")), trace_id],
            {"trace_id": trace_id}, parquet=True,
        )

    def compare_trace_groups(
        self, group_a: list[str], group_b: list[str],
    ) -> EvidenceRecord:
        """Compare per-trace channel means between disjoint bounded groups."""
        from collections import defaultdict

        from scipy.stats import ttest_ind

        a, b = set(group_a), set(group_b)
        if a & b or min(len(a), len(b)) < 2 or len(a | b) > 20:
            raise self.reject("compare_trace_groups", "Use disjoint groups of 2–20 traces total")
        start = monotonic()
        by_group: list[dict[str, list[float]]] = []
        references: list[str] = []
        for group in (a, b):
            means: dict[str, list[float]] = defaultdict(list)
            for ident in sorted(group):
                record = self.summarize_trace(ident)
                references.append(record.evidence_id)
                for row in record.result:
                    if row["mean"] is not None:
                        means[row["channel"]].append(row["mean"])
            by_group.append(means)
        rows = []
        for channel in sorted(by_group[0].keys() & by_group[1].keys()):
            left, right = by_group[0][channel], by_group[1][channel]
            delta = float(np.mean(left) - np.mean(right))
            pooled = float(np.sqrt((np.var(left, ddof=1) + np.var(right, ddof=1)) / 2))
            p = float(ttest_ind(left, right, equal_var=False).pvalue) if pooled else None
            rows.append({"channel": channel, "mean_difference": delta,
                         "effect_size": delta / pooled if pooled else None,
                         "p_value": p if p is not None and np.isfinite(p) else None,
                         "n_a": len(left), "n_b": len(right), "source_evidence_ids": references})
        self.calls += 1
        return self.log.record(
            "compare_trace_groups", {"group_a": sorted(a), "group_b": sorted(b)}, rows,
            truncated=False, elapsed=monotonic() - start,
        )

    def spc_check(self, chart_id: str, limit: int = 100) -> EvidenceRecord:
        """Read bounded recent chart points and their recorded Western Electric rules."""
        if not 1 <= limit <= CAP:
            raise ValueError("SPC limit must be between 1 and 200")
        return self._select(
            "spc_check",
            """
            SELECT p.*, c.target, c.sigma, (p.value-c.target)/c.sigma AS z
            FROM spc_points p JOIN spc_charts c USING (chart_id)
            WHERE p.chart_id = ? ORDER BY point_time DESC, meas_id DESC
            LIMIT ?
            """,
            [chart_id, limit + 1],
            {"chart_id": chart_id, "limit": limit}, cap=limit,
        )

    def commonality_analysis(
        self, bad_wafers: list[str], good_wafers: list[str]
    ) -> EvidenceRecord:
        """Compare factor presence within lots represented by both disjoint cohorts."""
        from fabx.analytics.statistics import matched_commonality

        bad, good = set(bad_wafers), set(good_wafers)
        if not bad or not good or bad & good or len(bad | good) > CAP:
            raise ValueError("Provide nonempty, disjoint cohorts of at most 200 wafers total")
        start = monotonic()
        self.calls += 1
        with _connect(self.path) as db:
            present = db.execute(
                "SELECT wafer_id FROM wafers WHERE wafer_id IN (SELECT unnest(?))",
                [sorted(bad | good)],
            ).fetchall()
            if len(present) != len(bad | good):
                raise ValueError("Unknown wafer in cohort")
            cursor = db.execute("""
                WITH cohort AS (
                    SELECT w.wafer_id, w.lot_id, w.wafer_id IN (SELECT unnest(?)) AS bad
                    FROM wafers w WHERE w.wafer_id IN (SELECT unnest(?))
                ), history AS (
                    SELECT c.*, h.step_no, h.recipe_version, h.chamber_id,
                           ch.tool_id, h.recipe_id
                    FROM cohort c JOIN lot_history h USING (wafer_id, lot_id)
                    JOIN chambers ch USING (chamber_id)
                ), factors AS (
                    SELECT wafer_id, lot_id, bad, step_no, recipe_version, recipe_id,
                           unnest(['chamber_id', 'tool_id']) AS factor,
                           unnest([chamber_id, tool_id]) AS value
                    FROM history
                ), totals AS (
                    SELECT lot_id, step_no, recipe_version, recipe_id,
                           count(*) FILTER (WHERE bad) AS bad_total,
                           count(*) FILTER (WHERE NOT bad) AS good_total
                    FROM history GROUP BY ALL
                    HAVING bad_total > 0 AND good_total > 0
                )
                , values_seen AS (
                    SELECT DISTINCT factor, value, step_no, recipe_id, recipe_version FROM factors
                )
                SELECT v.factor, v.value, t.step_no,
                       count(DISTINCT f.wafer_id) FILTER (WHERE f.bad) AS bad_hits,
                       count(DISTINCT f.wafer_id) FILTER (WHERE NOT f.bad) AS good_hits,
                       t.bad_total, t.good_total, t.lot_id
                FROM totals t JOIN values_seen v USING (step_no, recipe_version, recipe_id)
                LEFT JOIN factors f ON f.lot_id = t.lot_id AND f.step_no = t.step_no
                  AND f.recipe_version = t.recipe_version AND f.recipe_id = t.recipe_id
                  AND f.factor = v.factor AND f.value = v.value
                GROUP BY ALL
            """, [sorted(bad), sorted(bad | good)])
            columns = [col[0] for col in cursor.description]
            rows = [dict(zip(columns, row, strict=True)) for row in cursor.fetchall()]
        for row in rows:
            row["value"] = f"{row['value']} (step {row['step_no']})"
        results = matched_commonality(rows)
        return self.log.record(
            "commonality_analysis", {"bad_wafers": sorted(bad), "good_wafers": sorted(good)},
            results[:CAP], truncated=len(results) > CAP, elapsed=monotonic() - start,
        )

    def changepoint_detect(self, entity_id: str, metric: str) -> EvidenceRecord:
        """Detect a piecewise-constant shift in published lot-level signals using PELT."""
        import ruptures

        history = self.signal_history(entity_id, metric)
        rows = list(reversed(history.result))
        positions: list[int] = []
        if len(rows) >= 6:
            values = np.array([row["z"] for row in rows])
            positions = ruptures.Pelt(model="l2", min_size=2, jump=1).fit(values).predict(pen=8)
        self.calls += 1
        return self.log.record(
            "changepoint_detect", {"entity_id": entity_id, "metric": metric},
            [{"first_start": rows[i]["first_start"], "prior_z": rows[i-1]["z"],
              "next_z": rows[i]["z"], "source_evidence_id": history.evidence_id}
             for i in positions if i < len(rows)],
            truncated=history.truncated,
        )

    def anomaly_score_traces(self, chamber_id: str) -> EvidenceRecord:
        """Fit an Isolation Forest on the published clean interval for one chamber."""
        from fabx.analytics.models import fit_clean_model

        if self.case.baseline_end is None:
            raise ValueError("This snapshot has no published clean training interval")
        start = monotonic()
        self.calls += 1
        with _connect(self.path) as db:
            raw = db.execute("""
                SELECT source_id, metric, (observed-reference)/sigma, available_at
                FROM signal_points
                WHERE chamber_id = ? AND source_id LIKE 'T%'
                ORDER BY available_at, source_id, metric
            """, [chamber_id]).fetchall()
        traces: dict[str, dict[str, float]] = {}
        dates = {}
        for ident, metric, z, when in raw:
            traces.setdefault(ident, {})[metric] = z
            dates[ident] = when
        features = sorted({metric for values in traces.values() for metric in values})
        clean = [ident for ident, values in traces.items()
                 if dates[ident] < self.case.baseline_end and len(values) == len(features)]
        recent = [ident for ident, values in traces.items()
                  if dates[ident] >= self.case.baseline_end and len(values) == len(features)]
        if len(clean) < 10 or not recent:
            return self.log.record("anomaly_score_traces", {"chamber_id": chamber_id},
                                   [], truncated=False)
        matrix = np.array([[traces[ident][metric] for metric in features] for ident in clean])
        model, version = fit_clean_model(matrix, features)
        selected = recent[-CAP:]
        values = np.array([[traces[ident][metric] for metric in features] for ident in selected])
        scores = model.decision_function(values)
        return self.log.record(
            "anomaly_score_traces", {"chamber_id": chamber_id},
            [{"trace_id": ident, "score": float(score), "anomalous": bool(score < 0),
              "model_version": version, "training_traces": len(clean),
              "features": features, "baseline_end": self.case.baseline_end.isoformat()}
             for ident, score in zip(selected, scores, strict=True)],
            truncated=len(recent) > CAP, elapsed=monotonic() - start,
        )

    def get_recipe_history(self, recipe_id: str) -> EvidenceRecord:
        """Read published versions of the requested recipe."""
        return self._select(
            "get_recipe_history",
            "SELECT * FROM recipes WHERE recipe_id = ? ORDER BY version",
            [recipe_id],
            {"recipe_id": recipe_id},
        )

    def published_alarms(self) -> list[dict[str, Any]]:
        """List public alarm metadata for case navigation."""
        with _connect(self.path) as db:
            cursor = db.execute(
                "SELECT * FROM alarms ORDER BY alarm_time DESC, alarm_id LIMIT ?", [CAP]
            )
            columns = [col[0] for col in cursor.description]
            return [dict(zip(columns, row, strict=True)) for row in cursor.fetchall()]

    def gauge_cohorts(self, parameter: str, since: datetime) -> EvidenceRecord:
        """Summarize independent wafer measurements by gauge and chamber after a time boundary."""
        return self._select(
            "gauge_cohorts",
            """
            SELECT m.metro_tool_id AS gauge, h.chamber_id, count(DISTINCT h.lot_id) AS lots,
                   count(*) AS wafers, median((m.mean_value - c.target) / c.sigma) AS shift_z
            FROM metrology m JOIN lot_history h USING (wafer_id, step_no)
            JOIN spc_charts c ON c.chart_id = m.parameter || ':ALL'
            WHERE m.parameter = ? AND m.available_at >= ?
              AND m.repeat_of IS NULL
            GROUP BY m.metro_tool_id, h.chamber_id
            ORDER BY m.metro_tool_id, h.chamber_id
            """,
            [parameter, since],
            {"parameter": parameter, "since": since.isoformat()},
        )
