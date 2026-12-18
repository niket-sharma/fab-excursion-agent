# Fab excursion investigation

## Problem

A logic fab must identify the affected process, distinguish equipment faults from measurement artifacts, and protect material when a quality alarm is published. Investigations require correlated information from equipment traces, route history, SPC, metrology, maintenance and engineering knowledge. The cost of delayed diagnosis depends on exposure and inappropriate containment.

## Stakeholders and outcomes

Process and equipment engineers need a ranked explanation and discriminating checks. Yield engineering needs a cutoff-scoped estimate of exposed material and confirmed failures. The fab manager and authorized reviewer need justified, simulated containment decisions with an audit trail.

The benchmark measures correct root causes, required holds, false holds, exposure precision and recall, evidence support, latency and model cost. The simulator produces independent ground truth for evaluating those decisions.

## Approach

A seeded simulator generates an eight-step logic route with nine fault mechanisms and clean controls. The evaluator exports only records available at the alarm cutoff. A scripted baseline and model-backed investigators share typed read tools and produce structured reports with evidence references. Proposed actions enter a durable review queue. The same workflow is available in the CLI, MCP and local API/dashboard.

## Measured behavior

The four-case offline release passes its diagnosis and proposal checks. Expanded benchmark comparisons, independent negative controls, clean calibration and retrieval results are recorded in [PROGRESS.md](PROGRESS.md). The project uses synthetic data and deterministic model responses by default. A separate, budgeted hosted-model comparison and independent semantic grading are needed to establish model-specific quality and cost.
