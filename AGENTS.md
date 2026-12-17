# Fab Excursion Agent

The implementation plan is at `plan/fab-excursion-implementation-plan.md` when present. Current progress and decisions are in `docs/`.

- Follow the requested milestone range. Use the same typed tools for the scripted baseline and the agent.
- The simulator and evaluator own private labels and full history. Investigators receive only an alarm-time export.
- Keep smoke tests offline. Use seeded simulation, versioned configuration and per-investigation evidence logs.
- Run `make lint` and `make test` before completing a milestone. Document changes to interfaces and any verification limits.
