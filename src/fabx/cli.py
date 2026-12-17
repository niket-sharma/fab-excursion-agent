"""Command-line entry point."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import typer

if TYPE_CHECKING:
    from fabx.tools.actions import Decision

app = typer.Typer(no_args_is_help=True, help="Investigate synthetic fab excursions.")


@app.callback()
def main() -> None:
    """Run the fab excursion toolkit."""


sim_app = typer.Typer(no_args_is_help=True, help="Simulate seeded etch cases.")
app.add_typer(sim_app, name="sim")


@sim_app.command("smoke")
def sim_smoke(
    data: Path = Path("data"),
    fab: Path = Path("configs/fab/etch_smoke.yaml"),
    benchmark: Path = Path("configs/eval/benchmark_smoke.yaml"),
) -> None:
    """Generate or reuse four cases and show public trigger metadata."""
    from fabx.config import load_benchmark, load_fab
    from fabx.eval.cases import ensure_case

    config = load_fab(fab)
    for scenario in load_benchmark(benchmark).cases:
        _, label = ensure_case(data, config, scenario)
        typer.echo(label.case.model_dump_json())


def _investigate(case_dir: Path, data: Path, agent: str) -> None:
    from uuid import uuid4

    from fabx.agent.investigation import scripted

    ident = uuid4().hex
    output = data / "investigations" / ident
    output.mkdir(parents=True)
    if agent == "scripted":
        report = scripted(case_dir, output, ident)
        typer.echo(report.model_dump_json(indent=2))
    elif agent == "single_graph":
        import os

        from fabx.agent.graph_single import investigate as run_graph
        from fabx.tools.actions import ActionStore

        if os.environ.get("FABX_LLM", "mock") != "mock":
            raise typer.BadParameter("The current CLI supports FABX_LLM=mock.")
        store = ActionStore(data / "actions.sqlite")
        report = run_graph(case_dir, output, ident, store)
        typer.echo(report.model_dump_json(indent=2))
        for action in store.list(ident):
            typer.echo(
                f"{action.status} {action.action_id} "
                f"{action.proposal.action_type} {action.proposal.target_id}",
                err=True,
            )
    else:
        raise typer.BadParameter("Available agents: scripted, single_graph")


@app.command()
def investigate(
    case: str = typer.Option(...),
    alarm: str = typer.Option(...),
    agent: str = typer.Option("scripted"),
    data: Path = Path("data"),
) -> None:
    """Investigate one public case and write the report."""
    from pydantic import TypeAdapter, ValidationError

    from fabx.case import CaseId, read_case

    try:
        case_dir = data / "cases" / TypeAdapter(CaseId).validate_python(case)
        metadata = read_case(case_dir)
    except (ValidationError, FileNotFoundError) as exc:
        raise typer.BadParameter("Unknown or invalid public case.") from exc
    if metadata.case_id != case or metadata.alarm_id != alarm:
        raise typer.BadParameter("Alarm does not match the case trigger.")
    _investigate(case_dir, data, agent)


@app.command()
def demo(
    data: Path = Path("data"),
    fab: Path = Path("configs/fab/etch_smoke.yaml"),
    benchmark: Path = Path("configs/eval/benchmark_smoke.yaml"),
) -> None:
    """Investigate the seeded etch timeout and print simulated review items."""
    from fabx.config import load_benchmark, load_fab
    from fabx.eval.cases import ensure_case

    scenario = next((c for c in load_benchmark(benchmark).cases if c.trigger == "timeout"), None)
    if scenario is None:
        raise typer.BadParameter("The demo needs a timeout scenario.")
    case_dir, _ = ensure_case(data, load_fab(fab), scenario)
    _investigate(case_dir, data, "single_graph")


actions_app = typer.Typer(no_args_is_help=True, help="Review simulated recommendations.")
app.add_typer(actions_app, name="actions")


@actions_app.command("list")
def list_actions(data: Path = Path("data")) -> None:
    """List pending and reviewed proposals."""
    from fabx.tools.actions import ActionStore

    if (data / "actions.sqlite").exists():
        for action in ActionStore(data / "actions.sqlite").list():
            typer.echo(action.model_dump_json())


def _decide(data: Path, action_id: str, status: Decision) -> None:
    import os
    import pwd

    from fabx.agent.graph_single import resume_if_ready
    from fabx.agent.schemas import RootCauseReport
    from fabx.tools.actions import ActionStore

    store = ActionStore(data / "actions.sqlite")
    try:
        item = store.decide(action_id, status, pwd.getpwuid(os.geteuid()).pw_name)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    output = data / "investigations" / item.investigation_id
    report = RootCauseReport.model_validate_json((output / "report.json").read_text())
    completed = resume_if_ready(
        data / "cases" / report.case_id, output, item.investigation_id, store
    )
    typer.echo(item.model_dump_json())
    typer.echo(
        "Investigation complete." if completed else "Other proposals still await review.", err=True
    )


@actions_app.command()
def approve(action_id: str, data: Path = Path("data")) -> None:
    """Record approval of a simulated proposal."""
    _decide(data, action_id, "APPROVED")


@actions_app.command()
def reject(action_id: str, data: Path = Path("data")) -> None:
    """Record rejection of a simulated proposal."""
    _decide(data, action_id, "REJECTED")


eval_app = typer.Typer(no_args_is_help=True, help="Score the offline smoke scenarios.")
app.add_typer(eval_app, name="eval")


@eval_app.command("run")
def eval_run(
    agents: str = "scripted,single_graph",
    data: Path = Path("data"),
    fab: Path = Path("configs/fab/etch_smoke.yaml"),
    benchmark: Path = Path("configs/eval/benchmark_smoke.yaml"),
) -> None:
    """Compare one or more investigators against the known causes."""
    import json

    from fabx.config import load_benchmark, load_fab
    from fabx.eval.runner import run_smoke

    selected = agents.split(",")
    if set(selected) - {"scripted", "single_graph"} or len(set(selected)) != len(selected):
        raise typer.BadParameter("Available agents: scripted, single_graph")
    rows, passed = run_smoke(data, load_fab(fab), load_benchmark(benchmark), selected)
    for row in rows:
        typer.echo(json.dumps(row))
    if not passed:
        raise typer.Exit(1)
