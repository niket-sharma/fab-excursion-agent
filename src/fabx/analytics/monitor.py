"""Evaluator-owned clean-reference drift reports and model artifacts."""

import hashlib
import json
import re
from collections import defaultdict
from datetime import timedelta
from pathlib import Path
from typing import Any

from fabx.analytics.statistics import distribution_shift
from fabx.sim.route_config import RouteFab
from fabx.sim.run import START
from fabx.sim.writer import open_db


def _run_directory(root: Path, run_id: str, fab: RouteFab) -> tuple[Path, str, str]:
    """Resolve a private run and verify that its versioned config matches."""
    ident = run_id.removeprefix("case-")
    if not re.fullmatch(r"[a-f0-9]{20}", ident):
        raise ValueError("Use an opaque simulator run or case identifier")
    run = root / "private" / ident
    manifest = json.loads((run / "manifest.json").read_text())
    config_hash = hashlib.sha256(fab.model_dump_json().encode()).hexdigest()
    if config_hash != manifest["config_hash"]:
        raise ValueError("Supply the versioned fab configuration for this run")
    return run, ident, config_hash


def trace_drift(root: Path, run_id: str, fab: RouteFab) -> tuple[Path, dict[str, Any]]:
    """Compare complete trace features before and after the frozen baseline interval."""
    run, ident, config_hash = _run_directory(root, run_id, fab)
    reference_end = START + timedelta(days=fab.clean_days)
    groups: dict[tuple[str, str], tuple[list[float], list[float]]] = defaultdict(
        lambda: ([], [])
    )
    with open_db(run / "fab.duckdb", read_only=True) as db:
        rows = db.execute("""
            SELECT chamber_id, metric, observed, available_at
            FROM signal_points WHERE source_id LIKE 'T%'
            ORDER BY available_at, source_id, metric
        """).fetchall()
    for chamber, metric, value, published in rows:
        baseline, recent = groups[chamber, metric]
        (baseline if published < reference_end else recent).append(value)
    results = []
    for (chamber, metric), (baseline, recent) in sorted(groups.items()):
        if min(len(baseline), len(recent)) < 5:
            continue
        results.append({
            "chamber_id": chamber, "metric": metric, "baseline_n": len(baseline),
            "recent_n": len(recent), **distribution_shift(baseline, recent),
            "baseline_version": hashlib.sha256(json.dumps(baseline).encode()).hexdigest()[:16],
        })
    report = {
        "run_id": ident, "feature_version": 1, "fab_hash": config_hash,
        "baseline_end": reference_end.isoformat(), "features": results,
    }
    destination = root / "monitor" / f"{ident}.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n")
    return destination, report


def register_models(root: Path, run_id: str, fab: RouteFab) -> list[dict[str, Any]]:
    """Train and persist clean-only models for a simulator-owned run."""
    from fabx.analytics.models import train_models

    run, _, _ = _run_directory(root, run_id, fab)
    cutoff = START + timedelta(days=fab.clean_days)
    with open_db(run / "fab.duckdb", read_only=True) as db:
        rows = db.execute("""
            SELECT chamber_id, source_id, metric, (observed-reference)/sigma, available_at
            FROM signal_points WHERE source_id LIKE 'T%' AND available_at < ?
            ORDER BY available_at, source_id, metric
        """, [cutoff]).fetchall()
    return train_models(root, rows, cutoff)
