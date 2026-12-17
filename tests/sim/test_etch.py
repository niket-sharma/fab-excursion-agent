from collections import defaultdict
from itertools import pairwise
from pathlib import Path

import pytest

from fabx.config import load_benchmark, load_fab
from fabx.sim.physics import etch
from fabx.sim.run import dispatch, simulate
from fabx.sim.spc import violations

FAB = load_fab(Path("configs/fab/etch_smoke.yaml"))
CASES = load_benchmark(Path("configs/eval/benchmark_smoke.yaml")).cases


def test_endpoint_compensates_until_cap() -> None:
    assert etch(2, 100, 60).duration_s == 50
    compensated = etch(1.8, 100, 60)
    assert compensated.duration_s == pytest.approx(55.55556)
    assert compensated.cleared and compensated.depth_nm == 100
    capped = etch(1.5, 100, 60)
    assert capped.duration_s == 60 and capped.depth_nm == 90 and not capped.cleared


def test_rules_use_latest_observation() -> None:
    assert violations([0.0, 3.1]) == ["WE1"]
    assert violations([2.5, -1.0, 2.3]) == ["WE2"]
    assert violations([1.1, 1.2, -0.1, 1.3, 1.4]) == ["WE3"]
    assert violations([0.2] * 8) == ["WE4"]
    assert violations([2.5, 2.4, -0.2]) == []


def test_deterministic_sampling_and_chamber_occupancy() -> None:
    run = simulate(FAB, CASES[0])
    assert run == simulate(FAB, CASES[0])
    by_lot = defaultdict(set)
    by_chamber = defaultdict(list)
    by_trace = {t[0]: t[2] for t in run.tables["trace_index"]}
    for wafer in run.tables["lot_history"]:
        _, lot, _, chamber, _, _, start, end, _, trace_id = wafer
        if trace_id:
            by_lot[lot].add(by_trace[trace_id])
        by_chamber[chamber].append((start, end))
    assert all(len(ids) == 3 for ids in by_lot.values())
    for intervals in by_chamber.values():
        intervals.sort()
        assert all(a[1] <= b[0] for a, b in pairwise(intervals))


def test_gauge_only_does_not_change_physics() -> None:
    from numpy.random import default_rng

    gauge = CASES[2]
    clean = gauge.model_copy(update={"kind": "clean", "entity": None})
    assert dispatch(FAB, gauge, default_rng(40)) == dispatch(FAB, clean, default_rng(40))


def test_missing_trigger_stays_missing_and_wrong_noisy_chamber_not_selected() -> None:
    weak = CASES[1].model_copy(update={"magnitude": 0.02})
    assert simulate(FAB, weak).trigger_id is None
    gauge = CASES[2]
    run = simulate(FAB, gauge)
    trigger = next(a for a in run.tables["alarms"] if a[0] == run.trigger_id)
    matching = next(m for m in run.tables["metrology"] if m[0] == trigger[5][0])
    assert matching[3] == gauge.entity
