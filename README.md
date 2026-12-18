# Fab Excursion Agent

Investigate synthetic semiconductor process excursions using observations published at alarm time. A seeded, physics-informed eight-step fab simulator supplies known causes, affected material, and acceptable simulated actions to an isolated evaluator. Investigators use shared typed tools, cite observations, and propose containment or maintenance for human review.

```mermaid
flowchart LR
    Sim[Private seeded simulator] --> Export[Alarm-time snapshot]
    Sim --> Eval[Ground-truth evaluator]
    Export --> Tools[Typed tools and MCP]
    Corpus[Synthetic corpus] --> Tools
    Tools --> Agent[Scripted or LangGraph investigator]
    Agent --> Report[Cited report and evidence log]
    Report --> Eval
    Report --> Review[CLI or API human review]
    Eval --> Board[Benchmark leaderboard]
```

## Run locally

Use Python 3.11 or newer and [uv](https://docs.astral.sh/uv/). Scored smoke runs require Linux with Bubblewrap (`bwrap`) and unprivileged namespaces. Once dependencies are installed, the demo and smoke suite run offline.

```bash
make setup
make demo
make eval-smoke
```

The demo prints a report and IDs for the pending chamber-hold and maintenance proposals. Review each separately. Replace the quoted value with an ID from the listing.

```bash
uv run fabx actions list
uv run fabx actions approve 'ACTION_ID'
uv run fabx actions reject 'OTHER_ACTION_ID'
```

These decisions affect the review queue only. They do not change equipment or the simulation. The investigation completes when all proposals for its report are resolved.

## Evidence and scoring

The suite covers compensated seasoning drift, an etch timeout, a biased gauge and a clean statistical alarm. It generates or reuses DuckDB and Parquet snapshots under `data/cases/`. Private simulator records and expected outcomes stay outside the scored worker. Each report and its evidence log appear under `data/investigations/`, and score records appear under `data/evals/`.

```bash
make lint
make test
```

See [implementation progress](docs/PROGRESS.md) and [decisions](docs/DECISIONS.md). The fixture scores measure integration and scripted logic on four cases. The expanded offline benchmark measures deterministic investigator behavior on synthetic data. Hosted-model quality requires an explicitly budgeted provider run.

## Expanded benchmark

```bash
make eval-full
uv run fabx eval full --benchmark configs/eval/dev.yaml --agents scripted,single_graph,no_tools,react_loop
uv run fabx sim calibrate --days 30
uv run fabx eval full --benchmark configs/eval/benchmark_v3.yaml --agents scripted,single_graph,react_loop,no_tools,multi_graph --jobs 4
```

The expanded simulator covers the eight-step logic route, maintenance, wafer sort, nine fault types, and a clean control. The default v1 benchmark freezes 40 attempted cases. Versioned v2 and v3 use independent seeds and longer observation windows for clean controls. Missed triggers remain in the end-to-end denominator. Each benchmark writes `results.json`, `summary.json`, and `leaderboard.md` under `data/evals/`. Use `--repeats 2` for repeated model-backed trials, paired by scenario. The independent `negative_v1.yaml` suite estimates false holds, and `specialist_v1.yaml` measures the gauge specialist on targeted cases. To compare retrieval and the experimental gauge specialist, build the index and select both variants.

```bash
make index
uv run fabx eval full --benchmark configs/eval/dev.yaml --agents single_graph,single_graph_rag,multi_graph
```

For an opt-in hosted model, run `uv run --extra provider fabx eval full` with any model-backed investigator (including `no_tools`, `react_loop` and `multi_graph`), an explicit LiteLLM model via `--provider`, and `--cost-cap-usd`, `--input-usd-per-million`, and `--output-usd-per-million` set to your cap and verified rates. The broker sends published observations and report prompts to the configured provider. Model credentials stay in the evaluator process. Independent claim grades can be imported with `fabx eval rubric RESULTS_JSON JUDGMENTS_JSON`. The optional `fabx eval judge RESULTS_JSON` command requires a separate model, explicit `--provider`, `--cost-cap-usd`, and both pricing flags. It saves per-claim grades and reports coverage and spend. Dual-graded reference claims support Cohen's kappa.

## MCP and local dashboard

```bash
uv run --extra mcp --extra analytics fabx mcp inspect --case-dir data/cases/CASE_ID --output data/investigations/my-mcp-session --index data/index/knowledge.json
make check-integrations
```

Use distinct values for `FABX_API_TOKEN` and `FABX_REVIEW_TOKEN` before starting the API. `FABX_REVIEWER` sets the reviewer name recorded in the audit queue. Use either token to view cases in Streamlit and the reviewer token to decide proposals.

```bash
make serve-api
make serve-ui
```

The default services bind to loopback. The Compose `ui` profile runs the API and Streamlit against the local data directory. Set `FABX_UID` and `FABX_GID` to your local account IDs if they differ from 1000. The separate `observability` profile starts Phoenix and MLflow. With the `tracing` extra installed, set `FABX_OTLP_TRACES_ENDPOINT` to a Phoenix OTLP HTTP traces endpoint to export local CLI or API investigation spans.

## Trace analytics and tracking

The tools expose matched-lot commonality, trace summaries and comparisons, SPC points, PELT change detection and clean-trained Isolation Forest scores. The expanded snapshot records the public clean training cutoff. For evaluator-owned simulation runs:

```bash
uv run --extra analytics fabx monitor train --run CASE_ID
uv run fabx monitor drift --run CASE_ID
```

Model artifacts and drift reports are saved under `data/models/` and `data/monitor/`. The optional `tracking` extra logs evaluation runs and registers fitted trace models when `FABX_MLFLOW_TRACKING_URI` is configured. For instance, point it to the local MLflow Compose service. Artifact versions include the clean training data, feature definitions and model configuration.

## Results and limitations

See [progress and measured outcomes](docs/PROGRESS.md) for the benchmark results, accuracy denominators, confidence intervals, calibration, and retrieval quality. [Implementation decisions](docs/DECISIONS.md) describes the evidence boundary and simulator assumptions. All data, manuals, incidents and decisions are synthetic.
