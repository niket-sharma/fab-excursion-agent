"""Run scored investigators in a restricted Linux filesystem and network namespace."""

import json
import shutil
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

from fabx.agent.schemas import RootCauseReport
from fabx.config import Benchmark, FabConfig
from fabx.eval.cases import ensure_case
from fabx.eval.scorers import score
from fabx.tools.evidence import EvidenceLog


def worker_command(case_dir: Path, output: Path) -> list[str]:
    """Mount only the public case, output and required Python runtime."""
    bubblewrap = shutil.which("bwrap")
    if bubblewrap is None:
        raise RuntimeError("Scored smoke runs require Linux bubblewrap (bwrap)")
    command = [
        bubblewrap,
        "--unshare-all",
        "--die-with-parent",
        "--clearenv",
        "--setenv",
        "HOME",
        "/tmp",
        "--setenv",
        "TZ",
        "UTC",
        "--setenv",
        "PYTHONDONTWRITEBYTECODE",
        "1",
        "--setenv",
        "OPENBLAS_NUM_THREADS",
        "1",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
        "--ro-bind",
        "/usr",
        "/usr",
    ]
    for link in (Path("/lib"), Path("/lib64"), Path("/bin")):
        if link.is_symlink():
            command.extend(("--symlink", str(link.readlink()), str(link)))
        elif link.is_dir():
            command.extend(("--ro-bind", str(link), str(link)))
    package = Path(__file__).resolve().parents[1]
    runtime = dict.fromkeys((Path(sys.base_prefix), Path(sys.prefix), package))
    private = case_dir.resolve().parents[1] / "private"
    if any(private.is_relative_to(p.resolve()) for p in (Path("/usr"), *runtime)):
        raise RuntimeError(
            "Keep benchmark data outside the mounted runtime and package directories"
        )
    for path in runtime:
        if not path.is_relative_to("/usr"):
            command.extend(("--ro-bind", str(path), str(path)))
    command.extend(
        (
            "--ro-bind",
            str(case_dir.resolve()),
            "/case",
            "--bind",
            str(output.resolve()),
            "/out",
            "--chdir",
            "/out",
            "--",
            sys.executable,
        )
    )
    return command


def run_smoke(
    root: Path,
    config: FabConfig,
    benchmark: Benchmark,
    agents: list[str],
) -> tuple[list[dict[str, object]], bool]:
    """Run each case, keeping failed trials in the smoke results."""
    rows: list[dict[str, object]] = []
    passed = True
    eval_id = uuid4().hex
    eval_dir = root / "evals" / eval_id
    eval_dir.mkdir(parents=True)
    for scenario in benchmark.cases:
        try:
            path, label = ensure_case(root, config, scenario)
        except ValueError as exc:
            rows.append({"scenario": scenario.name, "status": "detection_miss", "error": str(exc)})
            passed = False
            continue
        for agent in agents:
            ident = uuid4().hex
            output = root / "investigations" / ident
            output.mkdir(parents=True)
            row: dict[str, object] = {
                "scenario": scenario.name,
                "agent": agent,
                "investigation_id": ident,
            }
            try:
                completed = subprocess.run(
                    [
                        *worker_command(path, output),
                        "-m",
                        "fabx.worker",
                        "/case",
                        "/out",
                        ident,
                        "--agent",
                        agent,
                    ],
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=65,
                )
                if completed.returncode != 0:
                    raise RuntimeError(
                        completed.stderr.strip() or "Investigator exited with an error"
                    )
                report = RootCauseReport.model_validate_json((output / "report.json").read_text())
                if (
                    report.case_id,
                    report.as_of,
                    report.trigger_alarm_id,
                    report.investigation_id,
                ) != (label.case.case_id, label.case.as_of, label.case.alarm_id, ident):
                    raise ValueError("Report does not match the evaluated case and investigation")
                evidence = EvidenceLog(output, ident, label.case.as_of).read()
                result = score(report, label, evidence)
                row.update(result.to_dict(), status="complete", wall_s=report.budget_used.wall_s)
                passed &= (
                    result.top1
                    and result.actions_correct
                    and result.evidence_valid
                    and result.decision_correct
                )
            except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
                row.update(status="error", error=str(exc))
                passed = False
            rows.append(row)
    (eval_dir / "results.json").write_text(json.dumps(rows, indent=2) + "\n")
    return rows, passed
