import shutil
from pathlib import Path

from fabx.agent.investigation import scripted
from fabx.eval.cases import Label
from fabx.sim.writer import open_db


def test_without_cross_gauge_pairs_the_investigator_abstains(
    tmp_path: Path,
    cases: dict[str, tuple[Path, Label]],
) -> None:
    case, _ = cases["gauge"]
    modified = tmp_path / "case"
    shutil.copytree(case, modified)
    with open_db(modified / "fab.duckdb") as db:
        db.execute("DELETE FROM metrology WHERE repeat_of IS NOT NULL")
    report = scripted(modified, tmp_path, "confounded")
    assert report.decision == "insufficient_evidence"
    assert report.next_check and "both gauges" in report.next_check
    assert report.proposed_actions == []
