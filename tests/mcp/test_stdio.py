import asyncio
from pathlib import Path

import pytest

pytest.importorskip("mcp")

from mcp import ClientSession
from mcp.client.stdio import stdio_client

from fabx.eval.cases import Label
from fabx.mcp_server import server_parameters
from fabx.tools.evidence import EvidenceLog
from fabx.tools.queries import CaseTools


def test_stdio_reuses_local_tools_and_rejects_unknown_traces(
    tmp_path: Path,
    cases: dict[str, tuple[Path, Label]],
) -> None:
    case, label = cases["limited"]
    expected = CaseTools(case, EvidenceLog(tmp_path, "local", label.case.as_of))
    alarm = expected.get_alarm(label.case.alarm_id)
    trace = expected.list_traces().result[0]["trace_id"]
    output = tmp_path / "stdio"

    async def check() -> None:
        async with (
            stdio_client(server_parameters(case, output)) as (read, write),
            ClientSession(read, write) as session,
        ):
            await session.initialize()
            reply = await session.call_tool("fab_db_get_alarm", {"alarm_id": label.case.alarm_id})
            assert not reply.isError and reply.structuredContent
            assert reply.structuredContent["result_hash"] == alarm.result_hash
            series = await session.call_tool(
                "sensors_get_trace", {"trace_id": trace, "max_points": 3}
            )
            assert not series.isError and series.structuredContent
            assert series.structuredContent["truncated"]
            assert len(series.structuredContent["result"]) == 3
            rejected = await session.call_tool("sensors_get_trace", {"trace_id": "T999999"})
            assert rejected.isError

    asyncio.run(check())
    records = EvidenceLog(output, output.name, label.case.as_of).read()
    assert [record.tool for record in records.values()] == ["get_alarm", "get_trace"]


def test_mcp_result_invariant_under_future_mutation(
    tmp_path: Path, cases: dict[str, tuple[Path, Label]],
) -> None:
    import shutil

    from fabx.eval.snapshot import export_snapshot
    from fabx.sim.writer import open_db

    case, label = cases["limited"]
    private = tmp_path / "private"
    shutil.copytree(case.parents[1] / "private" / case.name.removeprefix("case-"), private)
    with open_db(private / "fab.duckdb") as db:
        db.execute("UPDATE metrology SET mean_value=999 WHERE available_at > ?", [label.case.as_of])
        db.execute("UPDATE trace_index SET duration_s=999 WHERE available_at > ?", [label.case.as_of])
    (private / "ground_truth.json").write_text("{}")
    export = tmp_path / "copy"
    export.mkdir()
    export_snapshot(private, export, label.case.as_of)
    shutil.copyfile(case / "case.json", export / "case.json")

    async def hashes(path: Path, output: Path) -> list[str]:
        values = []
        async with (
            stdio_client(server_parameters(path, output)) as (read, write),
            ClientSession(read, write) as session,
        ):
            await session.initialize()
            for tool, parameters in (
                ("fab_db_get_alarm", {"alarm_id": label.case.alarm_id}),
                ("fab_db_query_measurements", {"limit": 10}),
                ("analytics_chamber_trend", {}),
            ):
                response = await session.call_tool(tool, parameters)
                assert not response.isError and response.structuredContent
                values.append(response.structuredContent["result_hash"])
        return values

    assert asyncio.run(hashes(case, tmp_path / "first")) == asyncio.run(
        hashes(export, tmp_path / "second")
    )
