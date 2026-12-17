# Fab Excursion Agent

Investigate synthetic semiconductor etch alarms using the data published when the alarm fired. The CLI compares a scripted investigator and a LangGraph workflow that replays structured model responses. Reports cite queries and propose simulated containment or maintenance for human review.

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

See [implementation progress](docs/PROGRESS.md) and [decisions](docs/DECISIONS.md). The fixture scores measure integration and scripted logic on four cases. Live model quality and generalization require the held-out benchmark.
