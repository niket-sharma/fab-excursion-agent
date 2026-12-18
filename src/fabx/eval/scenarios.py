"""Generate reproducible scenario variants from private fault templates."""

from pathlib import Path

import numpy as np
import yaml

from fabx.sim.route_config import RouteBenchmark, RouteFab, RouteScenario


def load_scenarios(path: Path) -> list[RouteScenario]:
    raw = yaml.safe_load(path.read_text())
    if isinstance(raw, dict) and "cases" in raw:
        return RouteBenchmark.model_validate(raw).cases
    return [RouteScenario.model_validate(raw)]


def generate(
    fab: RouteFab,
    library: list[RouteScenario],
    seed: int,
    per_type: int,
) -> RouteBenchmark:
    rng = np.random.default_rng(seed)
    grouped = {
        kind: [case for case in library if case.kind == kind]
        for kind in sorted({case.kind for case in library})
    }
    generated = []
    occupied = {item.seed for item in library}
    difficulty = ("easy", "medium", "hard")
    for kind, group in grouped.items():
        for index in range(per_type):
            template = group[index % len(group)]
            candidate = int(rng.integers(1, 2**31 - 1))
            while candidate in occupied:
                candidate = int(rng.integers(1, 2**31 - 1))
            occupied.add(candidate)
            days = template.days or fab.days
            # Keep an independent monitoring window and preserve each template's trigger regime.
            onset = float(
                rng.uniform(fab.clean_days + 0.05, min(fab.clean_days + 0.9, days - 0.05))
            )
            values = template.model_dump()
            values.update(
                name=f"{kind}__generated_{index + 1:02}",
                seed=candidate,
                onset_day=round(onset, 4),
                difficulty=difficulty[index % 3],
            )
            generated.append(RouteScenario.model_validate(values))
    return RouteBenchmark(version=1, split="development", cases=generated)
