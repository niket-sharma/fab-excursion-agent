"""Private evaluator cache and public snapshot creation."""

import hashlib
import json
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import BaseModel

from fabx.case import CaseInfo, read_case
from fabx.config import FabConfig, Scenario
from fabx.eval.snapshot import export_snapshot
from fabx.sim.run import simulate
from fabx.sim.writer import write_run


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


def _digest(fab: FabConfig, scenario: Scenario) -> str:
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


def _generate(private: Path, fab: FabConfig, scenario: Scenario, case_id: str) -> None:
    result = simulate(fab, scenario)
    if result.trigger_id is None or result.trigger_time is None:
        raise ValueError(f"Detection miss: {scenario.name} produced no matching trigger")
    public = CaseInfo(case_id=case_id, alarm_id=result.trigger_id, as_of=result.trigger_time)
    label = _label(scenario, public, result.exposed_ids, result.failure_ids)
    with TemporaryDirectory(dir=private.parent) as tmp:
        pending = Path(tmp) / "run"
        pending.mkdir(mode=0o700)
        write_run(pending, result.tables, result.samples)
        (pending / "ground_truth.json").write_text(label.model_dump_json(indent=2))
        (pending / "manifest.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "case_id": case_id,
                    "scenario": scenario.model_dump(),
                    "row_counts": {table: len(rows) for table, rows in result.tables.items()},
                },
                indent=2,
            )
        )
        try:
            pending.rename(private)
        except OSError:
            if not (private / "ground_truth.json").exists():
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


def ensure_case(root: Path, fab: FabConfig, scenario: Scenario) -> tuple[Path, Label]:
    """Generate or reuse a content-addressed run and alarm-time export."""
    key = _digest(fab, scenario)
    private = root / "private" / key
    case_dir = root / "cases" / f"case-{key}"
    private.parent.mkdir(parents=True, exist_ok=True)
    case_dir.parent.mkdir(parents=True, exist_ok=True)
    if not (private / "ground_truth.json").exists():
        _generate(private, fab, scenario, case_dir.name)
    label = Label.model_validate_json((private / "ground_truth.json").read_text())
    if not (case_dir / "case.json").exists():
        _export(private, case_dir, label.case, label.case.as_of)
    if read_case(case_dir) != label.case:
        raise ValueError("Cached snapshot metadata differs from the trigger")
    return case_dir, label
