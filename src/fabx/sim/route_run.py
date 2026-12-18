"""Seeded dispatch and maintenance for the expanded simulator."""

from dataclasses import dataclass
from datetime import datetime, timedelta

from numpy.random import Generator

from fabx.sim.route_config import Fault, RouteFab, RouteScenario
from fabx.sim.route_physics import Outcome, WaferState, process
from fabx.sim.run import POST_S, PRE_S, START


@dataclass(frozen=True)
class Operation:
    wafer: str
    lot: str
    step: int
    chamber: str
    start: datetime
    end: datetime
    outcome: Outcome
    nominal: Outcome
    recipe_version: int
    applied: Fault
    wear: float


@dataclass(frozen=True)
class Maintenance:
    chamber: str
    event: str
    part: str
    start: datetime
    end: datetime
    notes: str


@dataclass
class Wafer:
    wafer_id: str
    lot: str
    slot: int
    arrival: datetime
    history: list[Operation]
    state: WaferState
    nominal: WaferState


def dispatch(
    fab: RouteFab, case: RouteScenario, rng: Generator
) -> tuple[list[Wafer], list[Maintenance]]:
    """Schedule least-recently-used equipment and retain a common-noise nominal twin."""
    days = case.days or fab.days
    onset = START + timedelta(days=case.onset_day)
    if not fab.clean_days <= case.onset_day < days:
        raise ValueError("Fault onset must fall in the monitoring period")
    chambers = {chamber for step in fab.route for chamber in step.chambers}
    candidates = chambers | set(fab.gauges) | {step.recipe for step in fab.route}
    if (case.entity is None and case.kind != "none") or (
        case.entity is not None and (case.entity not in candidates or case.kind == "none")
    ):
        raise ValueError("Scenario entity is incompatible with the route")
    entity_groups = {
        "chamber_seasoning_drift": set(fab.route[2].chambers),
        "focus_ring_wear": set(fab.route[2].chambers),
        "sensor_fault": set(fab.route[2].chambers),
        "post_pm_chamber_mismatch": set(fab.route[2].chambers),
        "mfc_drift": set(fab.route[3].chambers),
        "particle_contamination": set(fab.route[3].chambers),
        "pad_glazing": set(fab.route[4].chambers),
        "recipe_change_error": {fab.route[2].recipe},
        "metrology_drift": set(fab.gauges),
    }
    if case.kind != "none" and case.entity not in entity_groups[case.kind]:
        raise ValueError("Fault does not match the selected equipment type")
    if case.kind in {"chamber_seasoning_drift", "mfc_drift", "post_pm_chamber_mismatch"} and not (
        0 < case.magnitude < 0.5
    ):
        raise ValueError("Fractional process loss must be positive and below 0.5")
    if case.kind == "recipe_change_error" and not -0.8 < -case.magnitude < 0:
        raise ValueError("Recipe RF loss must be positive and below 0.8")

    free = dict.fromkeys(chambers, START)
    last = dict.fromkeys(chambers, -1)
    rf = dict.fromkeys(chambers, 0.0)
    usage = dict.fromkeys(chambers, 0)
    pm_due = dict.fromkeys(chambers, START + timedelta(days=fab.pm_days))
    part_due = dict.fromkeys(chambers, START + timedelta(days=fab.replacement_days))
    maintenance: list[Maintenance] = []
    after_pm = False
    arrival = START
    wafers: list[Wafer] = []
    counter = 0
    lot_count = 0
    while True:
        arrival += timedelta(days=float(rng.exponential(1 / fab.lots_per_day)))
        if arrival >= START + timedelta(days=days):
            break
        lot_count += 1
        lot_id = f"LOT{lot_count:06}"
        for slot in range(1, fab.wafers_per_lot + 1):
            ident = f"{lot_id}-{slot:02}"
            wafer = Wafer(ident, lot_id, slot, arrival, [], WaferState(), WaferState())
            upstream = arrival
            for number, step in enumerate(fab.route, start=1):
                least_recent = min(last[c] for c in step.chambers)
                chamber = str(rng.choice([c for c in step.chambers if last[c] == least_recent]))
                last[chamber] = counter
                counter += 1
                start = max(upstream, free[chamber]) + timedelta(
                    seconds=float(rng.exponential(fab.queue_s))
                )
                target = case.entity in {chamber, step.recipe}
                active = target and start >= onset
                event: tuple[str, str, int] | None = None
                if active and case.kind == "post_pm_chamber_mismatch" and not after_pm:
                    event = ("PM", "focus ring", 240)
                    after_pm = True
                elif start >= part_due[chamber]:
                    event = ("PART_REPLACE", "pad" if step.kind == "CMP" else "consumables", 300)
                    part_due[chamber] = start + timedelta(days=fab.replacement_days)
                elif start >= pm_due[chamber]:
                    event = ("PM", "chamber", 240)
                    pm_due[chamber] = start + timedelta(days=fab.pm_days)
                elif step.kind == "ETCH" and rf[chamber] >= fab.clean_rf_hours * 3600:
                    event = ("WET_CLEAN", "liner", 180)
                if event:
                    category, part, duration = event
                    end = start + timedelta(seconds=duration)
                    maintenance.append(
                        Maintenance(chamber, category, part, start, end, "Routine maintenance log.")
                    )
                    start = end
                    rf[chamber] = 0
                    usage[chamber] = 0
                fault = case.kind if active else "none"
                if fault == "sensor_fault" and step.kind != "ETCH":
                    fault = "none"
                strength = case.magnitude
                if fault == "chamber_seasoning_drift":
                    age_h = (start - onset).total_seconds() / 3600
                    strength *= min(1, 0.45 + max(age_h, 0) / 12)
                if fault == "recipe_change_error":
                    strength = -strength
                noise = float(rng.normal(0, fab.process_noise))
                wear = min(1.0, usage[chamber] / 500)
                result = process(fab, step, wafer.state, fault, strength, noise, wear)
                nominal = process(fab, step, wafer.nominal, "none", 0, noise, wear)
                overhead = PRE_S + POST_S if step.channels else 0
                end = start + timedelta(seconds=result.seconds + overhead)
                free[chamber] = upstream = end
                usage[chamber] += 1
                rf[chamber] += result.seconds
                wafer.history.append(
                    Operation(
                        ident,
                        lot_id,
                        number,
                        chamber,
                        start,
                        end,
                        result,
                        nominal,
                        2 if fault == "recipe_change_error" or (
                            case.kind != "none" and number == 1
                            and start >= onset - timedelta(minutes=30)
                        ) else 1,
                        fault,
                        wear,
                    )
                )
            wafers.append(wafer)
    distractor = next(chamber for chamber in sorted(chambers) if chamber != case.entity)
    inspection_time = onset - timedelta(minutes=20)
    maintenance.append(
        Maintenance(
            distractor,
            "INSPECTION",
            "housing",
            inspection_time,
            inspection_time,
            "Visual inspection. No maintenance performed.",
        )
    )
    return wafers, sorted(maintenance, key=lambda item: (item.end, item.chamber))
