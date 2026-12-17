import json
import shutil
import subprocess
from pathlib import Path

from fabx.agent.investigation import scripted
from fabx.eval.cases import Label
from fabx.eval.runner import worker_command
from fabx.eval.snapshot import FILTERS, export_snapshot
from fabx.sim.writer import open_db


def test_future_and_private_label_mutation_leave_case_invariant(
    tmp_path: Path,
    cases: dict[str, tuple[Path, Label]],
) -> None:
    case, label = cases["limited"]
    private = tmp_path / "private"
    shutil.copytree(case.parents[1] / "private" / case.name.removeprefix("case-"), private)
    with open_db(private / "fab.duckdb") as db:
        db.execute(
            "UPDATE metrology SET mean_value = 999 WHERE available_at > ?", [label.case.as_of]
        )
        db.execute(
            "UPDATE trace_index SET duration_s = 999 WHERE available_at > ?", [label.case.as_of]
        )
        db.execute("UPDATE alarms SET message = 'private' WHERE alarm_time > ?", [label.case.as_of])
        db.execute(
            """
            CREATE TEMP TABLE altered AS
            SELECT p.* REPLACE (
                CASE WHEN i.available_at > ? THEN 99 ELSE p.oes_endpoint_au END AS oes_endpoint_au
            )
            FROM read_parquet(?) p JOIN trace_index i USING (trace_id)
        """,
            [label.case.as_of, str(private / "traces.parquet")],
        )
        db.execute("COPY altered TO ? (FORMAT PARQUET)", [str(private / "changed.parquet")])
    (private / "changed.parquet").replace(private / "traces.parquet")
    (private / "ground_truth.json").write_text("{}")
    export = tmp_path / "export"
    export.mkdir()
    export_snapshot(private, export, label.case.as_of)
    shutil.copyfile(case / "case.json", export / "case.json")

    with (
        open_db(case / "fab.duckdb", read_only=True) as left,
        open_db(export / "fab.duckdb", read_only=True) as right,
    ):
        for table in FILTERS:
            assert (
                left.execute(f"SELECT * FROM {table} ORDER BY ALL").fetchall()
                == right.execute(
                    f"SELECT * FROM {table} ORDER BY ALL",
                ).fetchall()
            )
        for db, base in ((left, case), (right, export)):
            assert db.execute(
                "SELECT count(*) FROM read_parquet(?) WHERE oes_endpoint_au = 99",
                [str(base / "traces.parquet")],
            ).fetchone() == (0,)
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    a = scripted(case, first, "first")
    b = scripted(export, second, "second")
    assert a.summary == b.summary and a.affected_scope == b.affected_scope
    a_rows = [
        json.loads(line)["result"]
        for line in (first / "evidence_log.jsonl").read_text().splitlines()
    ]
    b_rows = [
        json.loads(line)["result"]
        for line in (second / "evidence_log.jsonl").read_text().splitlines()
    ]
    assert a_rows == b_rows


def test_worker_cannot_see_private_files(
    tmp_path: Path,
    cases: dict[str, tuple[Path, Label]],
) -> None:
    import pytest

    if not shutil.which("bwrap"):
        pytest.skip("bubblewrap required for process isolation test")
    case, _ = cases["clean"]
    output = tmp_path / "output"
    output.mkdir()
    private = case.parents[1] / "private" / case.name.removeprefix("case-") / "ground_truth.json"
    assert private.exists()
    result = subprocess.run(
        [
            *worker_command(case, output),
            "-c",
            (
                "from pathlib import Path\nimport sys\n"
                "assert Path('/case/case.json').is_file()\n"
                "assert not Path(sys.argv[1]).exists()"
            ),
            str(private),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
