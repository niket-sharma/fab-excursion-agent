"""Check synthetic corpus material against evaluator-only scenario identifiers."""

import re
from datetime import timedelta

from fabx.rag.index import KnowledgeIndex
from fabx.sim.route_config import RouteBenchmark
from fabx.sim.run import START


def _normalized(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def corpus_overlap(index: KnowledgeIndex, benchmark: RouteBenchmark) -> list[tuple[str, str]]:
    """Find names, entity/date pairs and complete numeric parameter tuples."""
    overlaps = set()
    for section in index.sections:
        text = f"{section.doc_id} {section.section} {section.text}"
        normalized = _normalized(text)
        numbers = re.findall(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])", text)
        numeric = {float(value) for value in numbers}
        for case in benchmark.cases:
            date = START + timedelta(days=case.onset_day)
            dates = {date.strftime(fmt) for fmt in ("%Y%m%d", "%m%d%Y", "%B%d%Y", "%b%d%Y")}
            identifiers = _normalized(case.name) in normalized
            entity_date = (
                case.entity is not None
                and _normalized(case.entity) in normalized
                and any(_normalized(value) in normalized for value in dates)
            )
            settings = {float(case.seed), case.onset_day, case.magnitude}
            if identifiers or entity_date or settings <= numeric:
                overlaps.add((section.doc_id, case.name))
    return sorted(overlaps)
