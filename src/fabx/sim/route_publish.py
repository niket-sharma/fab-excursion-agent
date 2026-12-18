"""Turn expanded route outcomes into timestamped observations and alarms."""

import json
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import groupby
from statistics import mean

import numpy as np
from numpy.random import Generator

from fabx.sim.route_config import RouteFab, RouteScenario
from fabx.sim.route_physics import (
    WaferState,
    expected_wear_offset,
    measurement_limits,
    process,
    yield_probabilities,
)
from fabx.sim.route_run import Operation, Wafer, dispatch
from fabx.sim.run import POST_S, PRE_S, START, Alarm, Run
from fabx.sim.spc import Limits, violations
from fabx.sim.writer import SCHEMA

TRACE_METRICS = {
    3: {
        "endpoint_s": (50.0, 0.75),
        "optical_range": (0.7, 0.12),
        "reflected_rf_w": (4.2, 0.45),
        "rf_forward_w": (500, 6),
    },
    4: {"precursor_flow": (1.0, 0.025)},
    5: {"motor_current_a": (7.95, 0.12)},
}


@dataclass(frozen=True)
class Point:
    ident: str
    operation: Operation
    metric: str
    value: float
    published: datetime
    limits: Limits


def _sample(lot: list[Wafer], number: int, rng: Generator) -> list[Operation]:
    groups: dict[str, list[Operation]] = defaultdict(list)
    for wafer in lot:
        op = wafer.history[number - 1]
        groups[op.chamber].append(op)
    chosen = [pool[int(rng.integers(len(pool)))] for pool in groups.values()]
    rng.shuffle(chosen)
    if len(chosen) < 3:
        used = {op.wafer for op in chosen}
        extras = [w.history[number - 1] for w in lot if w.wafer_id not in used]
        rng.shuffle(extras)
        chosen.extend(extras[: 3 - len(chosen)])
    return chosen[:3]


def _trace(
    fab: RouteFab,
    op: Operation,
    ident: str,
    rng: Generator,
) -> tuple[list[tuple[object, ...]], dict[str, float]]:
    duration = op.outcome.seconds
    end = PRE_S + duration + POST_S
    rows: list[tuple[str, float, str, float | None, float | None, dict[str, float]]] = []
    optical: list[float] = []
    values: dict[str, float] = {}
    for t in sorted({*np.arange(0, end, fab.sample_interval_s).tolist(), PRE_S + duration, end}):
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
        channels = {}
        for channel, target in op.outcome.channels.items():
            if channel == "oes_endpoint_au":
                signal = target
                if op.applied != "sensor_fault":
                    signal = 0.3 if op.outcome.cleared and t >= PRE_S + duration else target
                    signal += float(rng.normal(0, 0.008))
                optical.append(signal)
            else:
                settling = 1 - 0.04 * np.exp(-t / 2)
                signal = target * float(settling) * (1 + float(rng.normal(0, 0.003)))
            channels[channel] = signal
        rows.append(
            (ident, t, phase, channels.get("rf_fwd_w"), channels.get("oes_endpoint_au"), channels)
        )
    if op.step == 3:
        values = {
            "endpoint_s": duration,
            "optical_range": max(optical) - min(optical),
            "reflected_rf_w": mean(row[5]["rf_refl_w"] for row in rows if row[2] == "MAIN"),
            "rf_forward_w": mean(row[5]["rf_fwd_w"] for row in rows if row[2] == "MAIN"),
        }
    elif op.step == 4:
        values = {"precursor_flow": mean(row[5]["precursor_flow"] for row in rows)}
    elif op.step == 5:
        values = {"motor_current_a": mean(row[5]["motor_current_a"] for row in rows)}
    return [(*row[:5], json.dumps(row[5])) for row in rows], values


def _yield_observations(
    fab: RouteFab,
    wafers: list[Wafer],
    rng: Generator,
    tables: dict[str, list[tuple[object, ...]]],
) -> list[Alarm]:
    lots: list[tuple[datetime, float, list[str]]] = []
    for _, members in groupby(wafers, key=lambda w: w.lot):
        released: list[tuple[datetime, float, str]] = []
        for wafer in members:
            when = wafer.history[-1].end + timedelta(seconds=fab.sort_delay_s)
            param, defect = yield_probabilities(fab, wafer.state)
            param_fails = int(rng.binomial(fab.dies, 1 - param))
            defect_fails = int(rng.binomial(fab.dies - param_fails, 1 - defect))
            good = fab.dies - param_fails - defect_fails
            rate = good / fab.dies
            tables["wafer_yield"].append(
                (wafer.wafer_id, when, when, fab.dies, good, rate, param_fails, defect_fails)
            )
            released.append((when, rate, wafer.wafer_id))
        lots.append(
            (max(r[0] for r in released), mean(r[1] for r in released), [r[2] for r in released])
        )
    lots.sort()
    rolling = [
        (
            lot[0],
            mean(item[1] for item in lots[i - 2 : i + 1]),
            [wafer for item in lots[i - 2 : i + 1] for wafer in item[2]],
        )
        for i, lot in enumerate(lots)
        if i >= 2
    ]
    clean = [rate for when, rate, _ in rolling if when < START + timedelta(days=fab.clean_days)]
    limits = Limits.fit(clean) if len(clean) > 2 else Limits(0.95, 0.01)
    return [
        Alarm(when, "YIELD", "LOGIC", "yield", ids, "Three-lot sort yield below its limit.")
        for when, rate, ids in rolling
        if limits.sigma and limits.zscore(rate) < -3
    ]


def _measurement_baselines(fab: RouteFab, rng: Generator) -> dict[str, Limits]:
    """Build independent clean references using the same process and gauge noise models."""
    references = measurement_limits(fab)
    observations: dict[str, list[float]] = defaultdict(list)
    etch_wear_max = min(1.0, fab.clean_rf_hours * 3600 / (
        fab.etch_target_nm / fab.etch_rate_nm_s * 500
    ))
    for _ in range(fab.baseline_points):
        state = WaferState()
        for step in fab.route:
            wear = float(rng.uniform(0, etch_wear_max if step.kind == "ETCH" else 1))
            result = process(
                fab, step, state, "none", 0, float(rng.normal(0, fab.process_noise)), wear
            )
            for metric, truth in result.values.items():
                sigma = references[metric][1] * (1 if metric == "etch_depth_nm" else .72)
                observations[metric].append(
                    truth - expected_wear_offset(fab, metric, wear) + float(rng.normal(0, sigma))
                )
    return {metric: Limits.fit(values) for metric, values in observations.items()}


def simulate_route(fab: RouteFab, case: RouteScenario) -> Run:
    """Simulate one case and select the first eligible observation-driven trigger."""
    queue_rng, selection_rng, trace_rng, gauge_rng, baseline_rng, sort_rng = [
        np.random.default_rng(seed) for seed in np.random.SeedSequence(case.seed).spawn(6)
    ]
    wafers, maintenance = dispatch(fab, case, queue_rng)
    tables: dict[str, list[tuple[object, ...]]] = {table: [] for table in SCHEMA}
    onset = START + timedelta(days=case.onset_day)
    nominal_depth = fab.etch_target_nm
    for number, step in enumerate(fab.route, start=1):
        tables["route_steps"].append(
            ("RT-LOGIC-A", number, step.name, step.kind, step.recipe, step.chambers)
        )
        tables["chambers"].extend((c, c.rsplit("-", 1)[0]) for c in step.chambers)
        tables["tools"].extend((c.rsplit("-", 1)[0], step.kind) for c in step.chambers)
        tables["recipes"].append((step.recipe, 1, nominal_depth, step.seconds, START))
        versions = [
            op.start for wafer in wafers for op in wafer.history
            if op.step == number and op.recipe_version == 2
        ]
        if versions:
            tables["recipes"].append((step.recipe, 2, nominal_depth, step.seconds, min(versions)))
    tables["tools"] = sorted(set(tables["tools"]) | {(g, "METRO") for g in fab.gauges})
    tables["chambers"] = sorted(set(tables["chambers"]))
    tables["maintenance_events"] = [
        (
            f"EV{i:06}",
            event.chamber,
            event.event,
            event.part,
            event.start,
            event.end,
            event.end,
            event.notes,
        )
        for i, event in enumerate(maintenance, start=1)
    ]
    references = measurement_limits(fab)
    chart_limits = _measurement_baselines(fab, baseline_rng)
    trace_baselines = {
        metric: Limits.fit(baseline_rng.normal(target, sigma, fab.baseline_points).tolist())
        for metrics in TRACE_METRICS.values()
        for metric, (target, sigma) in metrics.items()
    }
    tables["spc_charts"] = [
        (f"{metric}:{scope}", scope, limits.center, limits.sigma)
        for metric, limits in chart_limits.items()
        for scope in ["ALL", *sorted({c for step in fab.route for c in step.chambers})]
    ]
    alarms: list[Alarm] = []
    samples: list[tuple[object, ...]] = []
    trace_ids: dict[tuple[str, int], str] = {}
    trace_ops: dict[str, Operation] = {}
    readings: list[tuple[Point, str, str | None]] = []
    signal_points: list[Point] = []
    for index, (lot_id, members) in enumerate(groupby(wafers, key=lambda w: w.lot)):
        lot = list(members)
        tables["lots"].append((lot_id, "LOGIC", "RT-LOGIC-A", lot[0].arrival))
        for number in (2, 3, 4, 5):
            selected = _sample(lot, number, selection_rng)
            if number != 2:
                for op in selected:
                    ident = f"T{len(trace_ids) + 1:07}"
                    trace_ids[op.wafer, number] = ident
                    trace_ops[ident] = op
                    rows, metrics = _trace(fab, op, ident, trace_rng)
                    samples.extend(rows)
                    tables["trace_index"].append(
                        (
                            ident,
                            op.wafer,
                            op.chamber,
                            op.start,
                            op.end,
                            op.outcome.seconds,
                            op.outcome.cleared,
                        )
                    )
                    for metric, value in metrics.items():
                        limits = trace_baselines[metric]
                        signal_points.append(Point(ident, op, metric, value, op.end, limits))
                        if metric == "rf_forward_w" and limits.zscore(value) < -4:
                            alarms.append(
                                Alarm(
                                    op.end,
                                    "FDC",
                                    op.chamber,
                                    "rf_power",
                                    [ident],
                                    "Forward RF fell below its trace limit.",
                                )
                            )
                        elif metric == "optical_range" and value < 0.1:
                            alarms.append(
                                Alarm(
                                    op.end,
                                    "FDC",
                                    op.chamber,
                                    "optical_flatline",
                                    [ident],
                                    "Optical channel reported a flatline.",
                                )
                            )
                        elif metric == "endpoint_s" and not op.outcome.cleared:
                            alarms.append(
                                Alarm(
                                    op.end,
                                    "FDC",
                                    op.chamber,
                                    "timeout",
                                    [ident],
                                    "Main phase ended without observed clearance.",
                                )
                            )
                        elif metric == "endpoint_s" and limits.zscore(value) > 4:
                            alarms.append(
                                Alarm(
                                    op.end,
                                    "FDC",
                                    op.chamber,
                                    "duration",
                                    [ident],
                                    "Endpoint duration exceeded its trace limit.",
                                )
                            )
            for rank, op in enumerate(selected[:2]):
                for metric, truth in op.outcome.values.items():
                    root_id = f"M{len(readings) + 1:07}"
                    for repeat in range(2 if rank == 0 else 1):
                        gauge = fab.gauges[(index + rank + repeat) % 2]
                        published = op.end + timedelta(
                            seconds=(fab.gauge_delay_s + repeat * fab.repeat_delay_s)
                        )
                        shifted = (
                            case.kind == "metrology_drift"
                            and gauge == case.entity
                            and metric == "etch_depth_nm"
                            and op.start >= onset
                        )
                        nominal = chart_limits[metric]
                        limits = Limits(
                            nominal.center + expected_wear_offset(fab, metric, op.wear), nominal.sigma
                        )
                        gauge_sigma = 1 if metric == "etch_depth_nm" else 0.72
                        value = truth + float(gauge_rng.normal(0, references[metric][1] * gauge_sigma))
                        if shifted:
                            elapsed_hours = (op.start - onset).total_seconds() / 3600
                            value += case.magnitude * min(1, elapsed_hours / 18)
                        ident = f"M{len(readings) + 1:07}"
                        point = Point(ident, op, metric, value, published, limits)
                        readings.append((point, gauge, root_id if repeat else None))
                        sites = [value] * 9
                        if metric == "etch_depth_nm":
                            edge = op.outcome.values["edge_delta_nm"]
                            sites = [value, *([value + edge / 2] * 4), *([value + edge] * 4)]
                        tables["metrology"].append(
                            (
                                ident,
                                op.wafer,
                                number,
                                gauge,
                                metric,
                                sites,
                                value,
                                published - timedelta(seconds=fab.gauge_delay_s),
                                published,
                                root_id if repeat else None,
                            )
                        )
    samples.sort(key=lambda row: (str(row[0]), float(str(row[1]))))
    charts: dict[tuple[str, str], list[float]] = defaultdict(list)
    read_index = {}
    for point, gauge, repeat_of in sorted(
        readings, key=lambda item: (item[0].published, item[0].ident)
    ):
        read_index[point.ident] = (point, gauge, repeat_of)
        if repeat_of:
            continue
        signal_points.append(point)
        for scope in ("ALL", point.operation.chamber):
            chart = charts[point.metric, scope]
            chart_id = f"{point.metric}:{scope}"
            chart.append(point.limits.zscore(point.value))
            rules = violations(chart)
            tables["spc_points"].append(
                (
                    chart_id, point.ident,
                    point.value - expected_wear_offset(fab, point.metric, point.operation.wear),
                    point.published, rules,
                )
            )
            if rules:
                alarms.append(
                    Alarm(
                        point.published,
                        "SPC",
                        chart_id,
                        point.metric,
                        [point.ident],
                        f"Control chart flagged {', '.join(rules)}.",
                    )
                )
    tables["signal_points"] = [
        (
            p.ident,
            p.operation.wafer,
            p.operation.lot,
            p.operation.chamber,
            p.operation.step,
            fab.route[p.operation.step - 1].recipe,
            p.operation.recipe_version,
            p.metric,
            p.value,
            p.limits.center,
            p.limits.sigma,
            p.published,
        )
        for p in signal_points
    ]
    tables["wafers"] = [(w.wafer_id, w.lot, w.slot) for w in wafers]
    tables["lot_history"] = [
        (
            op.wafer,
            op.lot,
            op.step,
            op.chamber,
            fab.route[op.step - 1].recipe,
            op.recipe_version,
            op.start,
            op.end,
            op.end,
            trace_ids.get((op.wafer, op.step)),
        )
        for wafer in wafers
        for op in wafer.history
    ]
    alarms.extend(_yield_observations(fab, wafers, sort_rng, tables))
    direct = {
        wafer.wafer_id: min(op.end for op in wafer.history if op.applied == case.kind)
        for wafer in wafers
        if case.kind not in {"metrology_drift", "sensor_fault", "none"}
        and any(op.applied == case.kind for op in wafer.history)
    }
    candidate_id = None
    cutoff = None
    for idx, alarm in enumerate(sorted(alarms, key=lambda a: (a.time, a.entity, a.source_ids)), 1):
        ident = f"ALM{idx:07}"
        tables["alarms"].append(
            (
                ident,
                alarm.time,
                alarm.source,
                alarm.entity,
                alarm.feature,
                alarm.source_ids,
                alarm.message,
            )
        )
        if candidate_id or alarm.feature != case.trigger or alarm.time < onset:
            continue
        if case.kind == "none":
            match = alarm.source == "SPC" and alarm.message == "Control chart flagged WE1."
        elif alarm.source == "YIELD":
            match = any(wafer in direct for wafer in alarm.source_ids)
        elif alarm.source == "FDC":
            match = trace_ops[alarm.source_ids[0]].applied == case.kind
        else:
            point, gauge, _ = read_index[alarm.source_ids[0]]
            match = (
                gauge == case.entity and point.operation.start >= onset
                if case.kind == "metrology_drift"
                else point.operation.applied == case.kind
            )
        if match and alarm.time <= onset + timedelta(hours=case.trigger_window_hours):
            candidate_id, cutoff = ident, alarm.time
    exposure = sorted(wafer for wafer, when in direct.items() if cutoff and when <= cutoff)
    failure = sorted(
        {
            point.operation.wafer
            for point, _, _ in readings
            if cutoff
            and point.published <= cutoff
            and point.operation.wafer in exposure
            and abs(point.operation.nominal.values[point.metric] - point.limits.center)
            <= 4 * point.limits.sigma
            and abs(point.operation.outcome.values[point.metric] - point.limits.center)
            > 4 * point.limits.sigma
        }
    )
    return Run(tables, samples, candidate_id, cutoff, exposure, failure)
