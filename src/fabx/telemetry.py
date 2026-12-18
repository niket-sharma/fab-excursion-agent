"""Local investigation events with an opt-in OTLP export."""

from __future__ import annotations

import json
import os
import time
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from opentelemetry.trace import Tracer


@lru_cache(maxsize=1)
def _tracer(endpoint: str) -> Tracer:
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    provider = TracerProvider(resource=Resource.create({"service.name": "fabx"}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
    tracer: Tracer = provider.get_tracer("fabx")
    return tracer


def record_event(
    directory: Path,
    investigation_id: str,
    event: str,
    elapsed: float = 0,
    **attributes: str | float | bool,
) -> None:
    """Append a bounded trace event and export its timing when explicitly configured."""
    end = time.time_ns()
    fields = {"investigation_id": investigation_id, "elapsed_s": elapsed, **attributes}
    payload = json.dumps({"event": event, "epoch_ns": end, **fields}).encode() + b"\n"
    descriptor = os.open(directory / "run.jsonl", os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
    try:
        os.write(descriptor, payload)
    finally:
        os.close(descriptor)
    endpoint = os.environ.get("FABX_OTLP_TRACES_ENDPOINT")
    if endpoint:
        span = _tracer(endpoint).start_span(
            event,
            start_time=end - int(elapsed * 1_000_000_000),
            attributes=fields,
        )
        span.end(end_time=end)
