"""Clean-run SPC and FDC calibration from independently seeded simulations."""

from collections import defaultdict
from collections.abc import Sequence
from datetime import timedelta
from typing import Any

from fabx.sim.route_config import RouteFab, RouteScenario
from fabx.sim.route_publish import simulate_route
from fabx.sim.run import START


def calibrate(fab: RouteFab, seeds: Sequence[int], days: int) -> dict[str, Any]:
    """Measure flagged points, episodes and FDC rates after the clean warmup."""
    stats: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    lots = traces = fdc = 0
    monitoring = START + timedelta(days=fab.clean_days)
    for seed in seeds:
        scenario = RouteScenario(
            name=f"calibration-{seed}",
            seed=seed,
            kind="none",
            entity=None,
            onset_day=fab.clean_days,
            magnitude=0,
            trigger="etch_depth_nm",
            difficulty="easy",
            days=days,
        )
        run = simulate_route(fab, scenario)
        prior: dict[str, bool] = defaultdict(bool)
        for chart, _, _, published, flags in run.tables["spc_points"]:
            if not isinstance(published, type(monitoring)) or published < monitoring:
                continue
            key = str(chart)
            stats[key][0] += 1
            stats[key][1] += bool(flags)
            stats[key][2] += bool(flags) and not prior[key]
            prior[key] = bool(flags)
        lots += sum(
            row[3] >= monitoring
            for row in run.tables["lots"]
            if isinstance(row[3], type(monitoring))
        )
        traces += sum(
            row[4] >= monitoring
            for row in run.tables["trace_index"]
            if isinstance(row[4], type(monitoring))
        )
        fdc += sum(
            row[2] == "FDC" and row[1] >= monitoring
            for row in run.tables["alarms"]
            if isinstance(row[1], type(monitoring))
        )
    return {
        "seeds": list(seeds),
        "monitoring_lots": lots,
        "fdc_alarms": fdc,
        "published_traces": traces,
        "fdc_rate": fdc / traces if traces else None,
        "charts": {
            key: {
                "points": points,
                "flagged_points": flagged,
                "episodes": episodes,
                "flag_rate": flagged / points,
                "episodes_per_100_lots": 100 * episodes / lots,
            }
            for key, (points, flagged, episodes) in sorted(stats.items())
            if lots
        },
    }
