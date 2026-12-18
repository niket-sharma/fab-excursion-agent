"""Command-line entry point."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Annotated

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


@eval_app.command("full")
def eval_full(
    agents: str = "scripted",
    jobs: int = typer.Option(2, min=1, max=4),
    data: Path = Path("data"),
    fab: Path = Path("configs/fab/default_fab.yaml"),
    benchmark: Path = Path("configs/eval/benchmark_v1.yaml"),
    provider: str | None = None,
    repeats: int = typer.Option(1, min=1, max=20),
    cost_cap_usd: float | None = None,
    input_usd_per_million: float | None = None,
    output_usd_per_million: float | None = None,
) -> None:
    """Run a development or held-out offline evaluation."""
    from fabx.agent.provider import ProviderSettings
    from fabx.eval.full import run_full
    from fabx.sim.route_config import load_route_benchmark, load_route_fab

    try:
        settings = None
        costs = (cost_cap_usd, input_usd_per_million, output_usd_per_million)
        if provider is not None:
            if (
                cost_cap_usd is None
                or input_usd_per_million is None
                or output_usd_per_million is None
            ):
                raise ValueError(
                    "Paid calls require a total cap and explicit input and output rates"
                )
            settings = ProviderSettings(
                name=provider,
                max_usd=cost_cap_usd,
                input_usd_per_million=input_usd_per_million,
                output_usd_per_million=output_usd_per_million,
            )
        elif any(cost is not None for cost in costs):
            raise ValueError("Provider pricing options require an explicit --provider model")
        output, _ = run_full(
            data,
            load_route_fab(fab),
            load_route_benchmark(benchmark),
            tuple(agent.strip() for agent in agents.split(",")),
            jobs,
            settings,
            repeats,
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo((output / "leaderboard.md").read_text())
    typer.echo(f"Artifacts: {output}")


@sim_app.command("run")
def sim_run(
    scenario: Annotated[str, typer.Option()],
    data: Path = Path("data"),
    fab: Path = Path("configs/fab/default_fab.yaml"),
    days: int | None = typer.Option(None, min=6),
    seed: int = typer.Option(30001, min=0),
) -> None:
    """Generate alarm-time exports from expanded scenario YAML or a clean run."""
    from fabx.eval.cases import DetectionMiss, ensure_case
    from fabx.eval.scenarios import load_scenarios
    from fabx.sim.route_config import RouteScenario, load_route_fab

    config = load_route_fab(fab)
    if scenario == "none":
        cases = [
            RouteScenario(
                name="clean",
                seed=seed,
                kind="none",
                entity=None,
                onset_day=config.clean_days,
                magnitude=0,
                trigger="etch_depth_nm",
                difficulty="easy",
                days=days,
            )
        ]
    else:
        cases = load_scenarios(Path(scenario))
        if days is not None:
            cases = [case.model_copy(update={"days": days}) for case in cases]
    for case in cases:
        try:
            _, label = ensure_case(data, config, case)
        except DetectionMiss as exc:
            typer.echo(str(exc), err=True)
        else:
            typer.echo(label.case.model_dump_json())


scenarios_app = typer.Typer(no_args_is_help=True, help="Generate seeded private scenario variants.")
app.add_typer(scenarios_app, name="scenarios")


@scenarios_app.command("generate")
def scenarios_generate(
    output: Annotated[Path, typer.Option()],
    library: Path = Path("configs/eval/dev.yaml"),
    fab: Path = Path("configs/fab/default_fab.yaml"),
    per_type: int = typer.Option(4, min=1, max=100),
    seed: int = typer.Option(42, min=0),
) -> None:
    """Generate a development split from versioned scenario templates."""
    import yaml

    from fabx.eval.scenarios import generate, load_scenarios
    from fabx.sim.route_config import load_route_fab

    benchmark = generate(load_route_fab(fab), load_scenarios(library), seed, per_type)
    if output.exists():
        raise typer.BadParameter("Choose a nonexisting output to preserve the original split")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(yaml.safe_dump(benchmark.model_dump(mode="json"), sort_keys=False))
    typer.echo(f"Wrote {len(benchmark.cases)} private scenarios to {output}")


@app.command("index")
def index_build(
    corpus: Path = Path("corpus"),
    output: Path = Path("data/index/knowledge.json"),
    benchmark: Path | None = None,
) -> None:
    """Build the synthetic knowledge index."""
    from fabx.rag.index import build_index

    index = build_index(corpus)
    if benchmark is not None:
        from fabx.eval.leakage import corpus_overlap
        from fabx.sim.route_config import load_route_benchmark

        if corpus_overlap(index, load_route_benchmark(benchmark)):
            raise typer.BadParameter("Synthetic corpus overlaps evaluator-only benchmark fields")
    index.save(output)
    typer.echo(f"Indexed {len(index.sections)} sections in {output}")


mcp_app = typer.Typer(no_args_is_help=True, help="Serve or inspect bound MCP tools.")
app.add_typer(mcp_app, name="mcp")


@mcp_app.command("serve")
def mcp_serve(
    case_dir: Annotated[Path, typer.Option(envvar="FABX_CASE_DIR")],
    output: Annotated[Path, typer.Option(envvar="FABX_MCP_OUTPUT")],
    index: Annotated[Path | None, typer.Option(envvar="FABX_KNOWLEDGE_INDEX")] = None,
) -> None:
    """Serve the tools for one published snapshot over stdio."""
    from fabx.mcp_server import build_server

    build_server(case_dir, output, index).run(transport="stdio")


@mcp_app.command("inspect")
def mcp_inspect(
    case_dir: Annotated[Path, typer.Option(envvar="FABX_CASE_DIR")],
    output: Annotated[Path, typer.Option(envvar="FABX_MCP_OUTPUT")],
    index: Annotated[Path | None, typer.Option(envvar="FABX_KNOWLEDGE_INDEX")] = None,
) -> None:
    """Connect to the stdio server and list its tools."""
    import asyncio

    from fabx.mcp_server import inspect_tools

    for name in asyncio.run(inspect_tools(case_dir, output, index)):
        typer.echo(name)


@sim_app.command("inspect")
def sim_inspect(case_dir: Path) -> None:
    """Inspect opaque public case metadata without opening simulator history."""
    from fabx.case import read_case

    typer.echo(read_case(case_dir).model_dump_json(indent=2))


@sim_app.command("calibrate")
def sim_calibrate(
    seeds: str = "30001,30002,30003",
    days: int = typer.Option(8, min=6),
    fab: Path = Path("configs/fab/default_fab.yaml"),
) -> None:
    """Measure SPC false flags and alarm episodes in clean seeded simulations."""
    import json

    from fabx.eval.calibration import calibrate
    from fabx.sim.route_config import load_route_fab

    try:
        selected = tuple(int(value) for value in seeds.split(","))
        if len(set(selected)) != len(selected) or min(selected) < 0:
            raise ValueError("Calibration seeds must be unique and nonnegative")
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(calibrate(load_route_fab(fab), selected, days), indent=2))


monitor_app = typer.Typer(no_args_is_help=True, help="Compare frozen clean trace distributions.")
app.add_typer(monitor_app, name="monitor")


@monitor_app.command("drift")
def monitor_drift(
    run: Annotated[str, typer.Option()],
    data: Path = Path("data"),
    fab: Path = Path("configs/fab/default_fab.yaml"),
) -> None:
    """Write PSI and KS drift metrics for a simulator-owned run."""
    from fabx.analytics.monitor import trace_drift
    from fabx.sim.route_config import load_route_fab

    try:
        path, result = trace_drift(data, run, load_route_fab(fab))
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"Compared {len(result['features'])} chamber features. Report: {path}")


@monitor_app.command("train")
def monitor_train(
    run: Annotated[str, typer.Option()],
    data: Path = Path("data"),
    fab: Path = Path("configs/fab/default_fab.yaml"),
) -> None:
    """Register versioned Isolation Forest models fitted on clean trace history."""
    import json

    from fabx.analytics.monitor import register_models
    from fabx.sim.route_config import load_route_fab

    typer.echo(json.dumps(register_models(data, run, load_route_fab(fab)), indent=2))


@eval_app.command("rubric")
def eval_rubric(
    results: Path,
    judgments: Path,
    data: Path = Path("data"),
) -> None:
    """Grade a completed run with externally supplied independent judgments."""
    import json

    from fabx.eval.rubric import evaluate_rubric

    scores = evaluate_rubric(data, results, judgments)
    (results.parent / "rubric.json").write_text(json.dumps(scores, indent=2) + "\n")
    typer.echo(json.dumps(scores, indent=2))


@eval_app.command("judge")
def eval_judge(
    results: Path,
    provider: Annotated[str, typer.Option()],
    cost_cap_usd: Annotated[float, typer.Option(min=0)],
    input_usd_per_million: Annotated[float, typer.Option(min=0)],
    output_usd_per_million: Annotated[float, typer.Option(min=0)],
    data: Path = Path("data"),
) -> None:
    """Grade claims with an independent provider under an explicit spending cap."""
    import json

    from fabx.agent.provider import ProviderSettings
    from fabx.eval.rubric import judge_run

    settings = ProviderSettings(
        name=provider, max_usd=cost_cap_usd,
        input_usd_per_million=input_usd_per_million,
        output_usd_per_million=output_usd_per_million,
    )
    typer.echo(json.dumps(judge_run(data, results, settings), indent=2))


if __name__ == "__main__":
    app()
