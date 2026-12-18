from pathlib import Path

import pytest

from fabx.eval.cases import ensure_case
from fabx.sim.route_config import load_route_benchmark, load_route_fab
from fabx.tools.evidence import EvidenceLog
from fabx.tools.queries import CaseTools


def test_expanded_analytics_use_published_history(tmp_path: Path) -> None:
    pytest.importorskip("ruptures")
    pytest.importorskip("sklearn")
    fab = load_route_fab(Path("configs/fab/default_fab.yaml"))
    scenario = load_route_benchmark(Path("configs/eval/dev.yaml")).cases[0]
    public, label = ensure_case(tmp_path, fab, scenario)
    tools = CaseTools(public, EvidenceLog(tmp_path, "analytics", label.case.as_of))
    traces = tools.list_traces(scenario.entity).result
    summary = tools.summarize_trace(traces[0]["trace_id"])
    assert {row["channel"] for row in summary.result} >= {"rf_fwd_w", "oes_endpoint_au"}
    groups = tools.compare_trace_groups(
        [row["trace_id"] for row in traces[:2]],
        [row["trace_id"] for row in traces[2:4]],
    )
    assert groups.result
    scores = tools.anomaly_score_traces(scenario.entity or "")
    assert scores.result and all(row["training_traces"] >= 10 for row in scores.result)
    assert all(row["baseline_end"] < label.case.as_of.isoformat() for row in scores.result)
    assert tools.changepoint_detect(scenario.entity or "", "endpoint_s").tool == "changepoint_detect"
    wafers = tools.query_measurements(parameter="etch_depth_nm").result
    ids = list(dict.fromkeys(row["wafer_id"] for row in wafers))
    commonality = tools.commonality_analysis(ids[::2], ids[1::2])
    assert all(row["matched_lots"] >= 1 for row in commonality.result)
    with pytest.raises(ValueError):
        tools.commonality_analysis(ids[:2], ids[:2])
