"""Run scored investigators in a restricted Linux filesystem and network namespace."""

import json
import shutil
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from time import monotonic
from uuid import uuid4

from fabx.agent.provider import Spend, model_broker
from fabx.agent.schemas import RootCauseReport
from fabx.config import Benchmark, FabConfig
from fabx.eval.cases import DetectionMiss, Label, ensure_case
from fabx.eval.scorers import score
from fabx.tools.evidence import EvidenceLog


def worker_command(
    case_dir: Path, output: Path, knowledge: Path | None = None, provider_socket: Path | None = None
) -> list[str]:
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
    if provider_socket is not None:
        command.extend(("--ro-bind", str(provider_socket.resolve()), "/provider.sock"))
    if knowledge is not None:
        command.extend(("--ro-bind", str(knowledge.resolve()), "/knowledge.json"))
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


def run_trial(
    root: Path,
    path: Path,
    label: Label,
    scenario: str,
    agent: str,
    spend: Spend | None = None,
) -> dict[str, object]:
    """Run a fresh investigation and score it from the private parent process."""
    ident = uuid4().hex
    output = root / "investigations" / ident
    output.mkdir(parents=True)
    row: dict[str, object] = {
        "scenario": scenario,
        "agent": agent,
        "investigation_id": ident,
    }
    start = monotonic()
    knowledge = None
    if agent == "single_graph_rag":
        from fabx.rag.index import KnowledgeIndex

        index_path = root / "index" / "knowledge.json"
        if not index_path.exists():
            return dict(row, status="error", error="Build the knowledge index before RAG runs")
        knowledge = output / "knowledge.json"
        KnowledgeIndex.model_validate_json(index_path.read_text()).as_of(label.case.as_of).save(
            knowledge
        )
    try:
        connection = (
            model_broker(spend, output)
            if spend is not None and agent != "scripted"
            else nullcontext()
        )
        with connection as provider_socket:
            completed = subprocess.run(
                [
                    *worker_command(path, output, knowledge, provider_socket),
                    "-m",
                    "fabx.worker",
                    "/case",
                    "/out",
                    ident,
                    "--agent",
                    agent,
                    *(["--knowledge", "/knowledge.json"] if knowledge is not None else []),
                    *(["--provider-socket", "/provider.sock"] if provider_socket else []),
                ],
                check=False,
                capture_output=True,
                text=True,
                timeout=65,
            )
        if completed.returncode != 0:
            raise RuntimeError(completed.stderr.strip() or "Investigator exited with an error")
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
        row.update(
            tool_calls=report.budget_used.tool_calls,
            model_calls=report.budget_used.model_calls,
            tokens=report.budget_used.tokens,
            cost_usd=report.budget_used.cost_usd,
        )
        if agent == "no_tools":
            row["evidence_valid"] = None
    except subprocess.TimeoutExpired as exc:
        row.update(status="timeout", error=str(exc))
    except (OSError, ValueError, RuntimeError) as exc:
        row.update(status="error", error=str(exc))
    usage = output / "provider_usage.json"
    if usage.exists():
        billed = json.loads(usage.read_text())
        row.update(cost_usd=billed["cost_usd"], provider=billed["model"])
    row["elapsed_s"] = monotonic() - start
    return row


def run_smoke(
    root: Path,
    config: FabConfig,
    benchmark: Benchmark,
    agents: list[str],
) -> tuple[list[dict[str, object]], bool]:
    """Run each smoke case, retaining misses and failed trials in the results."""
    rows: list[dict[str, object]] = []
    eval_dir = root / "evals" / uuid4().hex
    eval_dir.mkdir(parents=True)
    for scenario in benchmark.cases:
        try:
            path, label = ensure_case(root, config, scenario)
        except DetectionMiss as exc:
            rows.append({"scenario": scenario.name, "status": "detection_miss", "error": str(exc)})
            continue
        rows.extend(run_trial(root, path, label, scenario.name, agent) for agent in agents)
    (eval_dir / "results.json").write_text(json.dumps(rows, indent=2) + "\n")
    passed = bool(rows) and all(
        row["status"] == "complete"
        and all(
            row[metric]
            for metric in (
                "top1",
                "actions_correct",
                "evidence_valid",
                "decision_correct",
            )
        )
        for row in rows
    )
    return rows, passed
