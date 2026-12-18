# Implementation progress

| Milestone | Status |
|---|---|
| M0–M2 · Package, smoke simulator, snapshots, scripted scoring | Complete, verified offline |
| M3 · Single agent, budget and simulated review | Complete, verified offline |
| M4 · Expanded simulator and benchmark | Complete offline implementation, calibrated clean SPC, nine faults and clean controls, multiple versioned splits, repeatable scoring, hosted-provider and judge paths |
| M5 · MCP and retrieval | Complete, local/MCP parity and cutoff mutation tests, typed analytics, 30-query retrieval evaluation |
| M6 · API, UI and deployment | Complete, authenticated review, live timeline, evidence and confusion matrix, Docker packaging, local model/drift artifacts and optional tracking |
| M7 · Multi-agent experiment | Complete, paired supervisor/gauge-specialist comparison. Single agent remains the default |

## Current benchmark results

The four-case smoke suite passes for both investigators. All eight trials match the expected diagnosis and proposal set with valid citation IDs.

The calibrated simulator's fresh balanced v3 split contains 40 independent scenarios, including four naturally triggered clean controls. All 40 triggered and completed. The scripted, single-graph, retrieval, plain-loop and specialist variants each scored 36/40 (90%) exact top-1, exact top-3 and correct proposal sets. The alarm-only comparator scored 2/40 (5%) top-1 and 0/40 correct proposals. All 28 process excursions and four sensor faults were correctly diagnosed. Gauge drift accounted for three errors, and a clean control accounted for one error.

| Metric | Single graph, v3 |
|---|---:|
| Triggered / attempted | 40/40 |
| Top-1 and top-3 | 36/40 (90%) |
| Correct proposal sets | 36/40 (90%) |
| Same-investigation citation IDs on material claims | 66/66 |
| Reports with valid citation IDs | 38/40 (two abstentions) |
| Required holds | 14/14 |
| Wrong hold targets | 0/14 |
| False holds on triggered traps and controls | 0/12 |
| Mean exposure precision (28 observed cases) | 97.9% |
| Mean exposure recall (28 observed cases) | 75.5% |
| Mean confirmed failure precision / recall (16 observed cases) | 100% / 92.2% |
| Median / p95 end-to-end investigation time | 1.30 s / 1.82 s |
| Median evaluation cost | $0 (offline replay) |

The exposure precision and recall improve on the earlier expanded implementation, which included several prior unaffected lots when estimating onset. The revised estimator uses the first shifted independent lot and bounds it by the last observed normal sample. The plan's v1 benchmark remains the default and scored 36/40 on the calibrated simulator, with 37 triggers.

The independent targeted negative suite has 36 attempts, 35 completed alarms (one clean detection miss), and zero false process holds. Under independent binomial sampling, the one-sided 95% upper bound is 8.2% for these 35 completed synthetic cases. The suite achieved 23/36 exact diagnoses because weak gauge-offset cases often abstain or are confused with clean alarms. The small balanced v3 negative subset alone has an upper bound of 22.1%.

Benchmark artifacts:

- v3 fresh balanced comparison — `data/evals/cf04d0db23b04b32840db2bdae7873ff/`
- v3 confirmation run (same diagnosis, action and scope scores) — `data/evals/4eec46942ec74f3a8e825911053a85b4/`
- v1 scripted regression — `data/evals/51ef6f4941d64d8eb51b2fe1a2d9ba4d/`
- Negative suite — `data/evals/0ecf5b3c774d4922af293c0352a2a9dd/`
- Specialist targeted comparison — `data/evals/0eada44660654adc9c83b567e2338593/`

These generated artifacts are local and ignored by Git. The YAML inputs and generation seeds are versioned for regeneration.

## Calibration and retrieval

Across three independently seeded 30-day clean simulations (30001, 30002, 30003), 184 of 10,307 eligible all-chamber SPC points were flagged (1.79%), meeting the aggregate 2% target. There were zero FDC alarms across 6,626 published monitoring traces. Several individual chart families remain slightly above 2%. Nominal consumable-age normalization reduced extraneous chart flags driven by predictable CMP pad wear while preserving the raw observations and frozen Western Electric rules.

The curated synthetic corpus contains 33 indexed sections. BM25 returned a gold document in the top five for all 30 queries, with mean reciprocal rank of 0.950. The index passed the benchmark overlap checks for all versioned expanded splits. Retrieval occurs during model triage, and the offline retrieval variant ties the single graph on v3; it adds cited engineering guidance without changing the offline diagnosis.

## Specialist experiment

The measured failure mode is an early statistical depth alarm during a shallow gauge drift, where the triggering gauge may be confused with a clean process. A restricted metrology specialist checks independent crossed-gauge cohorts and recent same-wafer paired readings. On the development comparison, the additional paired-reading check improved exact diagnoses from 16/20 to 17/20. On the independent targeted suite, both variants scored 12/20 with 19 triggers, including five of twelve gauge cases. Both also scored 36/40 on v3. The paired top-1 interval is [0, 0] on these two fixed offline comparisons; median paired added latency is 0.006 s on the targeted suite, and there is no hosted spend.

The single agent remains the default. Early alarms can precede adequate corroborating measurements, and a larger model or an additional released reading may be needed to discriminate those cases.

## Verification and limits

- The clean Python 3.11 CI sequence requires the MCP, API and UI extras for strict type checking. `make lint` installs those extras explicitly so mypy can resolve the adapter decorators. The analytics tests run with their optional dependencies in `make check-integrations`.
- `make lint` and `make test` passed (22 tests with the optional integration dependencies installed). `make eval-smoke`, `make demo`, `make eval-full`, `make index`, MCP inspect and `make check-integrations` also passed.
- The API review test exercises separate reviewer credentials, evidence and event access, invalid report versions, partial decisions and final status. Container image build, Compose configuration and the local non-root container API/Streamlit endpoints were verified. Streamlit AppTest completed an operator investigation, displayed the timeline and exercised approve and reject against the API. Model registration and evaluation logging were verified with a disposable local MLflow store. Trace drift reporting and clean-only model training produced local artifacts.
- A two-case repeat check completed two scripted trials and four single-agent trials, with case-paired summary intervals.
- Hosted provider stages and judge requests were checked with fake responses. The default comparisons have no paid calls, credentials or model downloads. The provider and judge commands require explicit model selection and pricing/spending limits.
- Citation validity establishes provenance. Semantic support, independent hand-labeled judge agreement, real-model quality and real-model cost still require actual graded model runs. The synthetic negative-case confidence bound does not establish a production safety rate.
- The synthetic simulator uses reduced-order process models and simplified dispatch. Cases are scored at their first matching published trigger. Exposure remains an estimate, especially when trace and measurement sampling is sparse.
