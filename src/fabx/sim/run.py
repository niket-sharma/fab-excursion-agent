"""Generate etch operations, cross-routed gauge readings and published alarms."""

from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from itertools import groupby
from math import exp

import numpy as np
from numpy.random import Generator

from fabx.config import FabConfig, Scenario
from fabx.sim.physics import EtchOutcome, etch
from fabx.sim.spc import Limits, violations
from fabx.sim.writer import SCHEMA

START = datetime(2026, 3, 4, 6, tzinfo=UTC)
PRE_S = 7
POST_S = 8


@dataclass(frozen=True)
class WaferRun:
    """Process truth used only by the simulator."""

    wafer_id: str
    lot_id: str
    lot_index: int
    chamber: str
    start: datetime
    end: datetime
    outcome: EtchOutcome
    exposed: bool


@dataclass(frozen=True)
class Reading:
    """One reported center-depth measurement."""

    id: str
    wafer: WaferRun
    gauge: str
    value: float
    measured_at: datetime
    published: datetime
    repeat_of: str | None


@dataclass(frozen=True)
class Alarm:
    """A published alarm with references to observations."""

    time: datetime
    source: str
    entity: str
    feature: str
    source_ids: list[str]
    message: str


@dataclass
class Run:
    """Records for a private simulation, plus the matched trigger."""

    tables: dict[str, list[tuple[object, ...]]]
    samples: list[tuple[object, ...]]
    trigger_id: str | None
    trigger_time: datetime | None
    exposed_ids: list[str]
    failure_ids: list[str]


def dispatch(fab: FabConfig, case: Scenario, rng: Generator) -> list[WaferRun]:
    """Assign wafers in order while tracking occupancy and plasma exposure."""
    if fab.nominal_rate_nm_s * fab.etch_cap_s <= fab.target_depth_nm:
        raise ValueError("The nominal recipe must clear before the time cap")
    if case.kind == "seasoning" and (case.entity not in fab.chambers or case.magnitude >= 1):
        raise ValueError("Seasoning case needs a valid chamber and a fractional rate loss below 1")
    if case.kind == "gauge" and case.entity not in fab.gauges:
        raise ValueError("Gauge case needs a valid gauge")
    next_free = dict.fromkeys(fab.chambers, START)
    last_used = dict.fromkeys(fab.chambers, -1)
    plasma_s = dict.fromkeys(fab.chambers, 0.0)
    wafers: list[WaferRun] = []
    for lot in range(fab.lots):
        arrival = START + timedelta(seconds=lot * fab.lot_interval_s)
        for slot in range(1, fab.lot_size + 1):
            earliest = min(last_used.values())
            chamber = str(rng.choice([c for c in fab.chambers if last_used[c] == earliest]))
            last_used[chamber] = len(wafers)
            start = max(arrival, next_free[chamber]) + timedelta(seconds=float(rng.exponential(2)))
            exposed = case.kind == "seasoning" and chamber == case.entity and lot >= case.onset_lot
            loss = case.magnitude * (1 - exp(-plasma_s[chamber] / 1400)) if exposed else 0
            rate = fab.nominal_rate_nm_s * (1 - loss) * (1 + float(rng.normal(0, fab.rate_noise)))
            outcome = etch(rate, fab.target_depth_nm, fab.etch_cap_s)
            end = start + timedelta(seconds=PRE_S + outcome.duration_s + POST_S)
            next_free[chamber] = end
            if exposed:
                plasma_s[chamber] += outcome.duration_s
            lot_id = f"LOT{lot + 1:06}"
            wafers.append(
                WaferRun(f"{lot_id}-{slot:02}", lot_id, lot, chamber, start, end, outcome, exposed)
            )
    return wafers


def _sample(wafers: list[WaferRun], rng: Generator) -> list[WaferRun]:
    """Choose three chambers per lot, then one wafer from each."""
    selected = []
    for _, lot in groupby(wafers, key=lambda w: w.lot_index):
        by_chamber: dict[str, list[WaferRun]] = defaultdict(list)
        for wafer in lot:
            by_chamber[wafer.chamber].append(wafer)
        for chamber in rng.choice(sorted(by_chamber), size=3, replace=False):
            pool = by_chamber[str(chamber)]
            selected.append(pool[int(rng.integers(len(pool)))])
    return selected


def _trace(wafer: WaferRun, trace_id: str, rng: Generator) -> list[tuple[object, ...]]:
    duration = wafer.outcome.duration_s
    end = PRE_S + duration + POST_S
    timeline = sorted({*map(float, range(int(end) + 1)), PRE_S + duration, end})
    rows: list[tuple[object, ...]] = []
    for t in timeline:
        if t < 5:
            phase = "STABILIZE"
        elif t < PRE_S:
            phase = "IGNITE"
        elif t < PRE_S + duration:
            phase = "MAIN"
        elif t < PRE_S + duration + 3:
            phase = "ENDPOINT"
        else:
            phase = "PURGE"
        rf = 500.0 if phase in {"IGNITE", "MAIN"} else 0.0
        oes = 0.3 if wafer.outcome.cleared and t >= PRE_S + duration else 1.0
        rows.append((trace_id, t, phase, rf, oes + float(rng.normal(0, 0.01))))
    return rows


def _measure(
    fab: FabConfig,
    case: Scenario,
    selected: list[WaferRun],
    rng: Generator,
) -> list[Reading]:
    readings: list[Reading] = []
    for lot_idx, lot in groupby(selected, key=lambda w: w.lot_index):
        for sample, wafer in enumerate(list(lot)[:2]):
            measured_at = wafer.end + timedelta(seconds=20)
            first_id = f"M{len(readings) + 1:06}"
            first_gauge = (lot_idx + sample) % 2
            for repeat in range(2 if sample == 0 else 1):
                gauge = fab.gauges[(first_gauge + repeat) % 2]
                bias = 0.0
                if case.kind == "gauge" and gauge == case.entity and lot_idx >= case.onset_lot:
                    bias = case.magnitude * min(1.0, (lot_idx - case.onset_lot + 1) / 7)
                value = wafer.outcome.depth_nm + bias + float(rng.normal(0, fab.gauge_noise_nm))
                delay = fab.report_delay_s + repeat * fab.repeat_delay_s
                readings.append(
                    Reading(
                        f"M{len(readings) + 1:06}",
                        wafer,
                        gauge,
                        value,
                        measured_at + timedelta(seconds=repeat * fab.repeat_delay_s),
                        measured_at + timedelta(seconds=delay),
                        first_id if repeat else None,
                    )
                )
    return sorted(readings, key=lambda r: (r.published, r.id))


def simulate(fab: FabConfig, case: Scenario) -> Run:
    """Simulate measurements and choose the first matching alarm without fabricating one."""
    dispatch_rng, sample_rng, trace_rng, gauge_rng, history_rng = [
        np.random.default_rng(seed) for seed in np.random.SeedSequence(case.seed).spawn(5)
    ]
    wafers = dispatch(fab, case, dispatch_rng)
    selected = _sample(wafers, sample_rng)
    trace_ids = {w.wafer_id: f"T{i:06}" for i, w in enumerate(selected, start=1)}
    readings = _measure(fab, case, selected, gauge_rng)
    limits = Limits.fit(
        history_rng.normal(
            fab.target_depth_nm,
            fab.gauge_noise_nm,
            fab.baseline_points,
        ).tolist()
    )
    tables: dict[str, list[tuple[object, ...]]] = {table: [] for table in SCHEMA}
    tools = sorted({c.rsplit("-", 1)[0] for c in fab.chambers})
    tables["tools"].extend((t, "ETCH") for t in tools)
    tables["tools"].extend((g, "METRO") for g in fab.gauges)
    tables["chambers"] = [(c, c.rsplit("-", 1)[0]) for c in fab.chambers]
    tables["recipes"] = [("GATE", 1, fab.target_depth_nm, fab.etch_cap_s, START)]
    tables["lots"] = [
        (w.lot_id, "LOGIC", "GATE", START + timedelta(seconds=w.lot_index * fab.lot_interval_s))
        for w in wafers
        if w.wafer_id.endswith("-01")
    ]
    tables["wafers"] = [(w.wafer_id, w.lot_id, int(w.wafer_id[-2:])) for w in wafers]
    tables["lot_history"] = [
        (
            w.wafer_id,
            w.lot_id,
            3,
            w.chamber,
            "GATE",
            1,
            w.start,
            w.end,
            w.end,
            trace_ids.get(w.wafer_id),
        )
        for w in wafers
    ]
    tables["metrology"] = [
        (
            r.id,
            r.wafer.wafer_id,
            3,
            r.gauge,
            "etch_depth_nm",
            [r.value],
            r.value,
            r.measured_at,
            r.published,
            r.repeat_of,
        )
        for r in readings
    ]
    tables["trace_index"] = [
        (
            trace_ids[w.wafer_id],
            w.wafer_id,
            w.chamber,
            w.start,
            w.end,
            w.outcome.duration_s,
            w.outcome.cleared,
        )
        for w in selected
    ]
    alarms = []
    samples = []
    trace_lookup = {}
    previous: dict[str, WaferRun] = {}
    for wafer in sorted(selected, key=lambda w: (w.end, w.wafer_id)):
        trace_id = trace_ids[wafer.wafer_id]
        trace_lookup[trace_id] = wafer
        samples.extend(_trace(wafer, trace_id, trace_rng))
        prior = previous.get(wafer.chamber)
        if not wafer.outcome.cleared:
            alarms.append(
                Alarm(
                    wafer.end,
                    "FDC",
                    wafer.chamber,
                    "timeout",
                    [trace_id],
                    "Main phase ended without observed clearance.",
                )
            )
        elif (
            prior
            and prior.outcome.cleared
            and min(prior.outcome.duration_s, wafer.outcome.duration_s)
            > fab.target_depth_nm / fab.nominal_rate_nm_s + 3
        ):
            alarms.append(
                Alarm(
                    wafer.end,
                    "FDC",
                    wafer.chamber,
                    "duration",
                    [trace_ids[prior.wafer_id], trace_id],
                    "Two consecutive sampled main phases exceeded the duration limit.",
                )
            )
        previous[wafer.chamber] = wafer

    tables["spc_charts"] = [("DEPTH-ALL", "ALL", limits.center, limits.sigma)]
    chart: list[float] = []
    read_lookup = {}
    for r in readings:
        if r.repeat_of is not None:
            continue
        read_lookup[r.id] = r
        chart.append(limits.zscore(r.value))
        flags = violations(chart)
        tables["spc_points"].append(("DEPTH-ALL", r.id, r.value, r.published, flags))
        if flags:
            alarms.append(
                Alarm(
                    r.published,
                    "SPC",
                    "DEPTH-ALL",
                    "etch_depth_nm",
                    [r.id],
                    f"Depth control chart flagged {', '.join(flags)}.",
                )
            )

    start_window = START + timedelta(seconds=case.onset_lot * fab.lot_interval_s)
    trigger_id = None
    cutoff = None
    for i, alarm in enumerate(sorted(alarms, key=lambda a: (a.time, a.source_ids)), start=1):
        alarm_id = f"ALM{i:06}"
        tables["alarms"].append(
            (
                alarm_id,
                alarm.time,
                alarm.source,
                alarm.entity,
                alarm.feature,
                alarm.source_ids,
                alarm.message,
            )
        )
        if trigger_id or alarm.time < start_window or alarm.feature != case.trigger:
            continue
        if case.kind == "seasoning":
            match = alarm.entity == case.entity and all(
                trace_lookup[x].exposed for x in alarm.source_ids
            )
        elif case.kind == "gauge":
            r = read_lookup[alarm.source_ids[0]]
            match = r.gauge == case.entity and r.wafer.lot_index >= case.onset_lot
        else:
            match = alarm.message == "Depth control chart flagged WE1."
        if match:
            trigger_id, cutoff = alarm_id, alarm.time

    return Run(
        tables,
        samples,
        trigger_id,
        cutoff,
        [w.wafer_id for w in wafers if cutoff and w.exposed and w.end <= cutoff],
        sorted(
            {
                r.wafer.wafer_id
                for r in readings
                if cutoff
                and r.published <= cutoff
                and r.wafer.outcome.depth_nm < fab.target_depth_nm - 3
            }
        ),
    )
