# Implementation decisions

## Local evaluator isolation

Scored runs launch single-case workers with Bubblewrap. The mount namespace contains the public snapshot, Python runtime, package code and the individual output directory. The network namespace and cleared environment keep evaluation offline. The CLI demo can use the typed tools directly. Linux and enabled unprivileged namespaces are prerequisites for scoring.

## Initial simulator scope and storage

The smoke profile covers one etch step and center-depth metrology. Yield and downstream WIP are unavailable. Each case uses one small Parquet file and a filtered DuckDB export. The process simulator uses a seeded rate-loss ramp and actual endpoint traces rather than prewritten alarms. The full route, richer site maps and additional fault mechanisms belong to the expanded simulator.

## Offline agent and simulated approvals

The first LangGraph release uses public-observation response templates with fresh citations. The model interface supports the verification and synthesis steps, while the offline fixture adapter keeps CI independent of providers. Live provider configuration and spend enforcement remain pending. Review uses an idempotent SQLite queue, a durable LangGraph checkpoint and the effective local OS identity.
