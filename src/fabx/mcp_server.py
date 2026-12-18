"""Stdio adapters for bound public tools using the MCP Python SDK."""

import sys
from pathlib import Path
from typing import Annotated

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.server.fastmcp import FastMCP
from pydantic import Field

from fabx.case import read_case
from fabx.rag.index import KnowledgeIndex, KnowledgeTools
from fabx.tools.evidence import EvidenceLog, EvidenceRecord
from fabx.tools.queries import CaseTools


def build_server(case_dir: Path, output: Path, index_path: Path | None = None) -> FastMCP:
    """Bind the stdio session to one exported case and one evidence directory."""
    case = read_case(case_dir)
    output.mkdir(parents=True, exist_ok=True)
    evidence = EvidenceLog(output, output.name, case.as_of)
    tools = CaseTools(case_dir, evidence)
    server = FastMCP("Fab Excursion Agent")
    for name, function in (
        ("fab_db_get_alarm", tools.get_alarm),
        ("fab_db_list_tables", tools.list_tables),
        ("fab_db_describe_table", tools.describe_table),
        ("fab_db_query_measurements", tools.query_measurements),
        ("fab_db_get_lot_history", tools.get_lot_history),
        ("fab_db_get_recipe_history", tools.get_recipe_history),
        ("fab_db_get_maintenance_events", tools.get_maintenance_events),
        ("analytics_chamber_trend", tools.chamber_trend),
        ("analytics_metrology_tool_bias_check", tools.metrology_tool_bias_check),
        ("analytics_process_comparisons", tools.process_comparisons),
        ("analytics_yield_by_chamber", tools.yield_by_chamber),
        ("sensors_list_traces", tools.list_traces),
        ("sensors_summarize_trace", tools.summarize_trace),
        ("sensors_compare_trace_groups", tools.compare_trace_groups),
        ("analytics_commonality_analysis", tools.commonality_analysis),
        ("analytics_spc_check", tools.spc_check),
        ("analytics_signal_history", tools.signal_history),
        ("analytics_changepoint_detect", tools.changepoint_detect),
        ("analytics_anomaly_score_traces", tools.anomaly_score_traces),
        ("analytics_gauge_cohorts", tools.gauge_cohorts),
        ("analytics_exposure_history", tools.exposure_history),
    ):
        server.add_tool(function, name=name)

    @server.tool(name="sensors_get_trace")
    def get_trace(
        trace_id: str,
        max_points: Annotated[int, Field(ge=1, le=300)] = 300,
    ) -> EvidenceRecord:
        """Read samples for a published trace in the bound snapshot."""
        return tools.get_trace(trace_id, max_points)

    if index_path is not None:
        knowledge = KnowledgeTools(
            KnowledgeIndex.model_validate_json(index_path.read_text()), evidence
        )
        server.add_tool(knowledge.search_docs, name="knowledge_search_docs")
        server.add_tool(knowledge.get_doc_section, name="knowledge_get_doc_section")
    return server


def server_parameters(
    case_dir: Path,
    output: Path,
    index_path: Path | None = None,
) -> StdioServerParameters:
    """Build parameters for a local MCP child process."""
    args = [
        "-m",
        "fabx.cli",
        "mcp",
        "serve",
        "--case-dir",
        str(case_dir.resolve()),
        "--output",
        str(output.resolve()),
    ]
    if index_path is not None:
        args.extend(("--index", str(index_path.resolve())))
    return StdioServerParameters(command=sys.executable, args=args)


async def inspect_tools(case_dir: Path, output: Path, index_path: Path | None) -> list[str]:
    async with (
        stdio_client(server_parameters(case_dir, output, index_path)) as (read, write),
        ClientSession(read, write) as session,
    ):
        await session.initialize()
        listing = await session.list_tools()
        return sorted(tool.name for tool in listing.tools)
