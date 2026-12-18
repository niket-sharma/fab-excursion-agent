# Implementation decisions

## Local evaluator isolation

Scored runs launch single-case workers with Bubblewrap. The mount namespace contains the public snapshot, Python runtime, package code and the individual output directory. The network namespace and cleared environment keep evaluation offline. The CLI demo can use the typed tools directly. Linux and enabled unprivileged namespaces are prerequisites for scoring.

## Initial simulator scope and storage

The smoke profile covers one etch step and center-depth metrology. Yield and downstream WIP are unavailable. Each case uses one small Parquet file and a filtered DuckDB export. The process simulator uses a seeded rate-loss ramp and actual endpoint traces rather than prewritten alarms. The full route, richer site maps and additional fault mechanisms belong to the expanded simulator.

## Offline agent and simulated approvals

The first LangGraph release uses public-observation response templates with fresh citations. The model interface supports the verification and synthesis steps, while the offline fixture adapter keeps CI independent of providers. The evaluator supports an optional provider broker with explicit model selection, pricing and spend limits. Review uses an idempotent SQLite queue, a durable LangGraph checkpoint and the effective local OS identity.

## Expanded simulation and held-out scoring

The expanded profile uses a composite wafer and route-step key. It adds route definitions, published maintenance and sort records, site maps, and trace channels. The first four-case profile remains the default. Snapshots filter each record at publication time, and worker mounts exclude private scenario files and labels. Detection misses are cached in private manifests and remain in the attempted denominator.

The benchmark writes aggregate metrics, raw per-trial records, and paired bootstrap intervals. The held-out split has 40 fixed attempts using shortened eight-day runs. The default fab remains 30 days. The simulator uses independently seeded chart references, a common-noise nominal twin, and synthetic yield parameters. The original frozen split retains missing control triggers. Separate independently generated splits use 30-day clean controls with an extended fixed observation window. The original v1 inputs remain unchanged.

## Model limits and grading

Offline investigations use conservative serialized-byte token estimates, timed model calls, typed tool limits and a deterministic abstention when the budget is exhausted. External model calls require an explicit model, maximum spend and per-million-token rates. The evaluator reserves configured charges before admitting requests and brokers only model calls over a per-trial Unix socket. Worker network isolation stays enabled. Hosted responses have independent token usage and bounded completion size. Provider failures can retain the reservation when billing is unknown.

Exact citation validity and semantic support are recorded separately. Independent rubric inputs include zero-based claim indexes, support from 0 to 2, and 1–5 grades for clarity, actionability, physics and uncertainty. Optional reference scores produce Cohen’s kappa. Live provider and judge quality remain unverified.

## MCP, retrieval and review interfaces

The MCP stdio session registers bound Python methods and writes to a dedicated evidence log. The BM25 index uses the published-date cutoff before ranking. Retrieval is performed during triage using the published alarm. Retrieved text enters the model's plan and synthesis context as untrusted evidence. The offline replay can cite guidance while keeping deterministic diagnosis rules.

The API and Streamlit use the same tools and durable action queue. The API has separate operator and reviewer credentials, validates action report versions, and records the reviewer identity against each simulated decision. It exposes public cases, reports, evidence, events and aggregate benchmark results. Optional OTLP spans contain event metadata. Local investigations also append run events as JSONL.

## Specialist experiment

The gauge specialist was added to test a measured failure mode in which an abrupt or shallow instrument shift could be mistaken for a clean alarm. It compares signed gauge shifts across crossed process chambers before overriding a clean or inconclusive diagnosis. The specialist can also recognize two recent corroborating paired readings from separate chambers and lots when a triggering measurement exceeds two standard deviations, even if crossed production cohorts are sparse. The supervisor and specialist run within the same graph, model, tool, token and timeout limits as the single-agent comparison. The single agent remains the default.


## Published measurement calibration

The independent clean reference draws now apply the same nominal physics and gauge noise as monitored runs. Repeated gauge readings remain available for diagnosis and are excluded from production SPC. Predictable focus-ring and CMP pad wear are removed from chart values using the configured nominal wear coefficient and maintenance usage counter. Raw metrology values remain in the snapshot; expanded signal points carry the effective reference for their wafer. The SPC point stores the equivalent value at nominal fresh-consumable conditions. This accounts for predictable aging without widening limits or changing the Western Electric rules. Independent 30-day clean calibration averaged 1.79% flagged all-chamber points. Versioned simulator source hashes invalidate pre-change artifacts.

The public case metadata records the independent clean-history end for trace models. Older snapshots without a clean interval can still be investigated, while anomaly fitting requires a declared reference. Exposure estimates include the entire first shifted independent lot, bounded by the last observed normal sample when available. Scope remains an estimate based on sampled signals.

## Expanded model comparisons

The optional provider broker supports alarm-only, bounded ReAct-style typed tool selection, single agent, retrieval and specialist variants. The single graph allows three additional typed discriminating checks within shared investigation limits. Repeated trials use independent investigation IDs, and paired bootstrap samples keep all repeats of a scenario together. The evaluator records configuration hashes, per-class counts, conditional and attempted-case rates, model identifiers, claim-level citation validity, exposure and efficiency. Independent rubric scoring supports either imported judgments or a separately budgeted judge; no hosted model or judge call is required for offline checks.

The v1 configuration remains the default. Additional independent configurations are derived from the development templates using fixed generation seeds: v2 (785931), v3 (3847173), negative v1 (906431), specialist v1 (1583749). The simulator changed after the first v2 results due to independent clean calibration, so v3 evaluates the updated version on fresh scenarios. Negative and specialist suites are targeted regression comparisons. Report their denominators separately from the balanced benchmark.

## Integration and model tracking

Local and MCP tools share the same bound case queries and evidence recorder. The analytics extra provides PELT and Isolation Forest. Clean training derives a deterministic model version from the actual clean feature matrix, algorithm settings and library version. The evaluator can persist model artifacts and register them with an explicitly configured MLflow store. PSI and KS drift reports compare frozen clean trace features against completed monitoring features. No evaluator-private path is exposed to investigators.

The API exposes both the append-only event stream and a snapshot timeline, including evidence available while an investigation is running. Streamlit shows the timeline, cited claims, trend charts, review actions and benchmark decision confusion. Container services use a non-root user and configurable local UID/GID to preserve ownership of mounted investigation artifacts. Deployment checks use local disposable containers.
