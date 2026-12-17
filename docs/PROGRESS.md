# Implementation progress

| Milestone | Status |
|---|---|
| M0 · Package, CLI and checks | Complete |
| M1 · Etch cases and alarm-time snapshots | Four seeded cases implemented |
| M2 · Scripted investigation and scoring | Implemented and verified under Bubblewrap |
| M3 · Single agent and simulated approval | Offline LangGraph workflow implemented and verified |
| M4 · Full simulator and held-out comparison | Pending |

`make demo` produces a report and simulated actions. Approval and rejection work from separate CLI processes. In the smoke suite, both investigators matched the expected top cause and proposal set on all four fixtures with valid citation IDs. Exposure recall was about 61% for compensated drift and 52% for the timeout. Scope estimates start at the first observed duration shift and can miss earlier exposed material.

With dependencies installed, one local eight-trial eval took about 8 seconds with an empty simulation cache and 3 seconds when cached. Lint, the 12 tests and the smoke suite passed on Python 3.11. These fixtures exercise integration. Semantic evidence grading, live model runs and held-out performance are pending.
