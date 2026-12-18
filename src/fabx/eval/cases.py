"""Private evaluator cache and public snapshot creation."""

import hashlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import BaseModel

from fabx.case import CaseInfo, read_case
from fabx.config import FabConfig, Scenario
from fabx.eval.snapshot import export_snapshot
from fabx.sim.route_config import RouteFab, RouteScenario
from fabx.sim.route_publish import simulate_route
from fabx.sim.run import START, Run, simulate
from fabx.sim.writer import write_run


class DetectionMiss(ValueError):
    """A valid simulation that did not publish an eligible alarm."""


class Label(BaseModel):
    """Evaluator-only expected diagnosis and containment."""

    case: CaseInfo
    fault_type: str
    entity: str | None
    decision: str
    actions: list[tuple[str, str | None]]
    required_holds: list[tuple[str, str]]
    exposed_ids: list[str]
    confirmed_failure_ids: list[str]


def _label(case: Scenario, public: CaseInfo, exposed: list[str], failures: list[str]) -> Label:
    if case.kind == "seasoning":
        fault_type, decision = "chamber_seasoning_drift", "process_excursion"
        actions = [("REQUEST_PM", case.entity)]
    elif case.kind == "gauge":
        fault_type, decision = "metrology_drift", "instrument_fault"
        actions = [("REQUEST_CALIBRATION", case.entity)]
    else:
        fault_type, decision = "none", "clean"
        actions = [("NO_ACTION", None)]
    holds = []
    if case.trigger == "timeout" and case.entity:
        holds.append(("CHAMBER_HOLD", case.entity))
        actions.extend(holds)
    return Label(
        case=public,
        fault_type=fault_type,
        entity=case.entity,
        decision=decision,
        actions=actions,
        required_holds=holds,
        exposed_ids=exposed,
        confirmed_failure_ids=failures,
    )


def _route_label(case: RouteScenario, public: CaseInfo, result: Run) -> Label:
    expected = {
        "chamber_seasoning_drift": ["REQUEST_PM"],
        "focus_ring_wear": ["REQUEST_PM"],
        "mfc_drift": ["CHAMBER_HOLD", "REQUEST_CALIBRATION"],
        "recipe_change_error": ["REQUEST_RECIPE_REVIEW"],
        "post_pm_chamber_mismatch": ["CHAMBER_HOLD", "REQUEST_REQUALIFICATION"],
        "particle_contamination": ["CHAMBER_HOLD", "REQUEST_CLEAN"],
        "pad_glazing": ["REQUEST_PM"],
        "metrology_drift": ["REQUEST_CALIBRATION"],
        "sensor_fault": ["INSPECT_SENSOR"],
        "none": ["NO_ACTION"],
    }[case.kind].copy()
    if case.kind == "chamber_seasoning_drift" and case.trigger == "timeout":
        expected.append("CHAMBER_HOLD")
    decision = "process_excursion"
    if case.kind in {"metrology_drift", "sensor_fault"}:
        decision = "instrument_fault"
    elif case.kind == "none":
        decision = "clean"
    return Label(
        case=public,
        fault_type=case.kind,
        entity=case.entity,
        decision=decision,
        actions=[(action, case.entity) for action in expected],
        required_holds=[("CHAMBER_HOLD", case.entity)]
        if case.entity and "CHAMBER_HOLD" in expected
        else [],
        exposed_ids=result.exposed_ids,
        confirmed_failure_ids=result.failure_ids,
    )


def _digest(fab: FabConfig | RouteFab, scenario: Scenario | RouteScenario) -> str:
    digest = hashlib.sha256(fab.model_dump_json().encode() + scenario.model_dump_json().encode())
    src = Path(__file__).resolve().parents[1]
    for f in [
        *sorted((src / "sim").glob("*.py")),
        src / "eval/snapshot.py",
        Path(__file__),
        src / "config.py",
        src / "case.py",
    ]:
        digest.update(f.read_bytes())
    return digest.hexdigest()[:20]


def _generate(
    private: Path, fab: FabConfig | RouteFab, scenario: Scenario | RouteScenario, case_id: str
) -> None:
    expanded = isinstance(fab, RouteFab) and isinstance(scenario, RouteScenario)
    if isinstance(fab, RouteFab) and isinstance(scenario, RouteScenario):
        result = simulate_route(fab, scenario)
    elif isinstance(fab, FabConfig) and isinstance(scenario, Scenario):
        result = simulate(fab, scenario)
    else:
        raise TypeError("Fab and scenario profiles differ")
    label = None
    if result.trigger_id is not None and result.trigger_time is not None:
        public = CaseInfo(
            case_id=case_id,
            alarm_id=result.trigger_id,
            as_of=result.trigger_time,
            profile="expanded" if expanded else "etch_smoke",
            baseline_end=START + timedelta(days=fab.clean_days) if isinstance(fab, RouteFab) else None,
            capabilities=["maintenance", "yield", "downstream_wip", "site_maps"]
            if expanded
            else [],
        )
        if isinstance(scenario, RouteScenario):
            label = _route_label(scenario, public, result)
        else:
            label = _label(scenario, public, result.exposed_ids, result.failure_ids)
    with TemporaryDirectory(dir=private.parent) as tmp:
        pending = Path(tmp) / "run"
        pending.mkdir(mode=0o700)
        write_run(pending, result.tables, result.samples, extra_channels=expanded)
        if label is not None:
            (pending / "ground_truth.json").write_text(label.model_dump_json(indent=2))
        (pending / "manifest.json").write_text(
            json.dumps(
                {
                    "schema_version": 2,
                    "detection_status": "triggered" if label is not None else "detection_miss",
                    "generated_at": datetime.now(UTC).isoformat(),
                    "config_hash": hashlib.sha256(fab.model_dump_json().encode()).hexdigest(),
                    "case_id": case_id,
                    "seed": scenario.seed,
                    "scenario": scenario.model_dump(),
                    "row_counts": {table: len(rows) for table, rows in result.tables.items()},
                },
                indent=2,
            )
        )
        try:
            pending.rename(private)
        except OSError:
            if not (private / "manifest.json").exists():
                raise


def _export(private: Path, case_dir: Path, case: CaseInfo, cutoff: datetime) -> None:
    with TemporaryDirectory(dir=case_dir.parent) as tmp:
        pending = Path(tmp) / "export"
        pending.mkdir()
        export_snapshot(private, pending, cutoff)
        (pending / "case.json").write_text(case.model_dump_json(indent=2))
        try:
            pending.rename(case_dir)
        except OSError:
            if not (case_dir / "case.json").exists():
                raise


def ensure_case(
    root: Path, fab: FabConfig | RouteFab, scenario: Scenario | RouteScenario
) -> tuple[Path, Label]:
    """Generate or reuse a content-addressed run and alarm-time export."""
    key = _digest(fab, scenario)
    private = root / "private" / key
    case_dir = root / "cases" / f"case-{key}"
    private.parent.mkdir(parents=True, exist_ok=True)
    case_dir.parent.mkdir(parents=True, exist_ok=True)
    if not (private / "manifest.json").exists():
        _generate(private, fab, scenario, case_dir.name)
    label_file = private / "ground_truth.json"
    if not label_file.exists():
        raise DetectionMiss(f"Detection miss: {scenario.name} produced no matching trigger")
    label = Label.model_validate_json(label_file.read_text())
    if not (case_dir / "case.json").exists():
        _export(private, case_dir, label.case, label.case.as_of)
    if read_case(case_dir) != label.case:
        raise ValueError("Cached snapshot metadata differs from the trigger")
    return case_dir, label
