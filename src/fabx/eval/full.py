"""Expanded offline benchmark and paired scenario-level reporting."""

import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from importlib.util import find_spec
from pathlib import Path
from statistics import mean, median
from time import monotonic
from typing import Any
from uuid import uuid4

import numpy as np

from fabx.agent.provider import ProviderSettings, Spend
from fabx.eval.cases import DetectionMiss, ensure_case
from fabx.eval.runner import run_trial
from fabx.sim.route_config import RouteBenchmark, RouteFab, RouteScenario

AGENTS = ("scripted", "single_graph", "no_tools", "react_loop", "single_graph_rag", "multi_graph")


def _evaluate_case(
    case: RouteScenario,
    *,
    root: Path,
    fab: RouteFab,
    agents: tuple[str, ...],
    spend: Spend | None = None,
    repeats: int = 1,
) -> list[dict[str, Any]]:
    start = monotonic()
    try:
        path, label = ensure_case(root, fab, case)
    except (DetectionMiss, OSError, ValueError, RuntimeError) as exc:
        status = "detection_miss" if isinstance(exc, DetectionMiss) else "simulation_error"
        return [
            {
                "scenario": case.name,
                "class": case.kind,
                "agent": agent,
                "status": status,
                "error": str(exc),
                "prepare_s": monotonic() - start,
                "repeat": repeat,
            }
            for agent in agents
            for repeat in range(1 if agent == "scripted" else repeats)
        ]
    prepare = monotonic() - start
    return [
        dict(
            run_trial(root, path, label, case.name, agent, spend),
            **{"class": case.kind},
            prepare_s=prepare,
            repeat=repeat,
        )
        for agent in agents
        for repeat in range(1 if agent == "scripted" else repeats)
    ]


def summarize(rows: list[dict[str, Any]], agents: tuple[str, ...]) -> dict[str, Any]:
    """Summarize attempts, failures and paired top-1 differences."""
    results: dict[str, Any] = {"agents": {}, "paired_top1": {}, "paired_efficiency": {}}
    by_agent = {agent: [r for r in rows if r["agent"] == agent] for agent in agents}
    for agent, trials in by_agent.items():
        complete = [r for r in trials if r["status"] == "complete"]
        rank = [r for r in complete if r["confidence"] is not None]
        times = [r["elapsed_s"] for r in complete]
        classes: dict[str, Counter[str]] = defaultdict(Counter)
        for trial in trials:
            counts = classes[trial["class"]]
            counts["attempted"] += 1
            counts["triggered"] += trial["status"] not in {"detection_miss", "simulation_error"}
            counts[trial["status"]] += 1
            counts["top1"] += bool(trial.get("top1"))
        confusion: dict[str, Counter[str]] = defaultdict(Counter)
        for row in complete:
            confusion[row["actual_decision"]][row["predicted_decision"]] += 1
        metrics: dict[str, Any] = {
            "attempted": len(trials),
            "triggered": sum(v["triggered"] for v in classes.values()),
            "complete": len(complete),
            "by_class": classes,
            "confusion": confusion,
            "median_wall_s": median(times) if times else None,
            "p95_wall_s": float(np.percentile(times, 95)) if times else None,
            "median_cost_usd": median(r["cost_usd"] for r in complete) if complete else None,
            "semantic_evidence": None,
            "median_tool_calls": median(r["tool_calls"] for r in complete) if complete else None,
            "median_model_calls": median(r["model_calls"] for r in complete) if complete else None,
            "median_tokens": median(r["tokens"] for r in complete) if complete else None,
            "brier": mean((r["confidence"] - r["top1"]) ** 2 for r in rank) if rank else None,
            "negative_cases_completed": sum(
                r["actual_decision"] in {"instrument_fault", "clean"} for r in complete
            ),
        }
        for key in (
            "top1",
            "top3",
            "type_top1",
            "abstained",
            "actions_correct",
            "evidence_valid",
            "false_hold",
            "wrong_hold",
            "proposed_holds",
            "required_hold_hits",
            "required_holds",
            "empty_exposure_false_positive",
            "empty_failure_false_positive",
            "material_claims",
            "valid_claims",
            "unavailable_failure_scope",
            "unnecessary_process_hold",
        ):
            metrics[key] = sum(r.get(key) or 0 for r in complete)
        if agent == "no_tools":
            metrics["evidence_valid"] = None
        for key in (
            "exposure_precision",
            "exposure_recall",
            "failure_precision",
            "failure_recall",
            "action_jaccard",
        ):
            observed = [r[key] for r in complete if r[key] is not None]
            metrics[key] = {"mean": mean(observed) if observed else None, "n": len(observed)}
        attempted, triggered, completed = len(trials), metrics["triggered"], len(complete)
        decided = completed - metrics["abstained"]
        negative = metrics["negative_cases_completed"]
        metrics["negative_cases_triggered"] = sum(
            trial["class"] in {"none", "metrology_drift", "sensor_fault"}
            and trial["status"] not in {"detection_miss", "simulation_error"} for trial in trials
        )
        rates = {
            "detection": (triggered, attempted),
            "completion": (completed, triggered),
            "top1_end_to_end": (metrics["top1"], attempted),
            "top3_end_to_end": (metrics["top3"], attempted),
            "top1_given_trigger": (metrics["top1"], triggered),
            "top3_given_trigger": (metrics["top3"], triggered),
            "accuracy_given_decision": (metrics["top1"], decided),
            "coverage": (decided, triggered),
            "abstention": (metrics["abstained"], completed),
            "false_hold": (metrics["false_hold"], metrics["negative_cases_triggered"]),
            "false_hold_given_report": (metrics["false_hold"], negative),
            "required_hold_recall": (metrics["required_hold_hits"], metrics["required_holds"]),
            "wrong_target": (metrics["wrong_hold"], metrics["proposed_holds"]),
            "evidence_ids": (metrics["evidence_valid"], completed),
            "claim_citation_validity": (
                metrics["valid_claims"] if agent != "no_tools" else None,
                metrics["material_claims"],
            ),
        }
        metrics["rates"] = {
            key: {"numerator": num, "denominator": den,
                  "rate": num / den if den and num is not None else None}
            for key, (num, den) in rates.items()
        }
        # Exact one-sided 95% upper bound for zero false holds, independent cases only.
        metrics["false_hold_upper_95"] = (
            1 - 0.05 ** (1 / negative)
            if negative and metrics["false_hold"] == 0
            and len({r["scenario"] for r in trials}) == len(trials) else None
        )
        results["agents"][agent] = metrics

    reference = "single_graph" if "single_graph" in by_agent else agents[0]
    def scenario_means(trials: list[dict[str, Any]]) -> dict[str, float]:
        values: dict[str, list[bool]] = defaultdict(list)
        for row in trials:
            values[row["scenario"]].append(bool(row.get("top1")))
        return {key: mean(items) for key, items in values.items()}

    ref = scenario_means(by_agent[reference])
    rng = np.random.default_rng(42)
    for agent in agents:
        if agent == reference:
            continue
        deltas = np.asarray(
            [value - ref[key] for key, value in scenario_means(by_agent[agent]).items()]
        )
        samples = rng.choice(deltas, size=(4000, len(deltas)), replace=True).mean(axis=1)
        results["paired_top1"][agent] = {
            "reference": reference,
            "n": len(deltas),
            "delta": float(deltas.mean()),
            "interval_95": np.quantile(samples, [0.025, 0.975]).tolist(),
        }
        efficiency = {}
        for field in ("elapsed_s", "cost_usd"):
            grouped: list[dict[str, float]] = []
            for variant in (reference, agent):
                values: dict[str, list[float]] = defaultdict(list)
                for trial in by_agent[variant]:
                    if trial["status"] == "complete":
                        values[trial["scenario"]].append(trial[field])
                grouped.append({key: mean(items) for key, items in values.items()})
            paired = [grouped[1][key] - grouped[0][key]
                      for key in sorted(grouped[0].keys() & grouped[1].keys())]
            efficiency[field] = {"n": len(paired), "median_delta": median(paired) if paired else None}
        results["paired_efficiency"][agent] = efficiency
    return results


def _source_hash() -> str:
    """Identify the installed simulator, investigator, prompts and scoring implementation."""
    package = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted([*package.rglob("*.py"), *package.rglob("*.json")]):
        digest.update(path.relative_to(package).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def run_full(
    root: Path,
    fab: RouteFab,
    benchmark: RouteBenchmark,
    agents: tuple[str, ...],
    jobs: int,
    provider: ProviderSettings | None = None,
    repeats: int = 1,
) -> tuple[Path, dict[str, Any]]:
    """Evaluate the fixed split and write raw results before publishing the summary."""
    if not agents or len(set(agents)) != len(agents) or set(agents) - set(AGENTS):
        raise ValueError("Select distinct supported agents")
    if not 1 <= jobs <= 4:
        raise ValueError("jobs must be between 1 and 4")
    if not 1 <= repeats <= 20:
        raise ValueError("Repeats must be between 1 and 20")
    if provider is not None and set(agents) == {"scripted"}:
        raise ValueError("Select a model-backed investigator for a paid model run")
    if provider is not None and find_spec("litellm") is None:
        raise ValueError("Install the optional provider dependencies with uv run --extra provider")
    index_hash = None
    if "single_graph_rag" in agents:
        from fabx.eval.leakage import corpus_overlap
        from fabx.rag.index import KnowledgeIndex

        path = root / "index" / "knowledge.json"
        if not path.exists():
            raise ValueError("Build the knowledge index before RAG comparisons")
        index = KnowledgeIndex.model_validate_json(path.read_text())
        index_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        if corpus_overlap(index, benchmark):
            raise ValueError("Knowledge index overlaps evaluator-only scenario fields")
    spend = Spend(provider) if provider is not None else None
    source_hash = _source_hash()
    target = root / "evals" / uuid4().hex
    target.mkdir(parents=True)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        batches = pool.map(
            partial(_evaluate_case, root=root, fab=fab, agents=agents, spend=spend, repeats=repeats),
            benchmark.cases
        )
        rows = [row for batch in batches for row in batch]
    summary = summarize(rows, agents)
    summary.update(
        split=benchmark.split,
        version=benchmark.version,
        repeats=repeats,
        source_hash=source_hash,
        index_hash=index_hash,
        fab_hash=hashlib.sha256(fab.model_dump_json().encode()).hexdigest(),
        benchmark_hash=hashlib.sha256(benchmark.model_dump_json().encode()).hexdigest(),
        models={
            agent: "public-observation replay"
            if agent in {"single_graph", "single_graph_rag", "multi_graph"}
            else "deterministic rules"
            for agent in agents
        },
        budget={"worker_wall_s": 65, "investigation_wall_s": 60, "tool_calls": 12,
                "token_limit": 262144, "per_trial_usd": 1.5, "network": False, "usd": 0},
    )
    if provider is not None and spend is not None:
        summary["provider"] = provider.model_dump()
        summary["budget"].update(
            {
                "usd": provider.max_usd,
                "billed_usd": spend.spent,
                "provider_network": "broker only",
            }
        )
        for agent in agents:
            if agent != "scripted":
                summary["models"][agent] = provider.name
    (target / "results.json").write_text(json.dumps(rows, indent=2) + "\n")
    (target / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    markdown = [
        f"# Fab excursion benchmark — {benchmark.split}",
        "",
        "| Investigator | Triggers | Valid reports | Exact top-1 | Top-3 | Correct proposals | Median seconds |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for agent, scores in summary["agents"].items():
        attempted = scores["attempted"]
        seconds = scores["median_wall_s"]
        elapsed = f"{seconds:.3f}" if seconds is not None else "unavailable"
        markdown.append(
            f"| {agent} | {scores['triggered']}/{attempted} | {scores['complete']}/{attempted} "
            f"| {scores['top1']}/{attempted} | {scores['top3']}/{attempted} "
            f"| {scores['actions_correct']}/{attempted} | {elapsed} |"
        )
    markdown.extend(
        [
            "",
            (
                "All attempted trials count toward accuracy. "
                + ("Hosted-model evaluation." if provider else "Offline deterministic responses.")
                + " Semantic evidence support is ungraded."
            ),
            "",
            "See summary.json for per-class counts, scope, hold metrics, and paired intervals.",
        ]
    )
    (target / "leaderboard.md").write_text("\n".join(markdown) + "\n")
    from fabx.eval.tracking import track_evaluation

    track_evaluation(target, summary)
    return target, summary
