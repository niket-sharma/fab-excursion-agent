"""Streamlit operator workspace for the authenticated Fab API."""

import os
from datetime import UTC, datetime
from typing import Any

import httpx
import streamlit as st

st.set_page_config(page_title="Fab Excursion Agent", page_icon="◉", layout="wide")
st.title("Fab Excursion Agent")

with st.sidebar:
    st.header("Connection")
    server = os.environ.get("FABX_API_URL", "http://127.0.0.1:8000")
    token = st.text_input("API token", type="password")
    if not token:
        st.info("Enter an operator or reviewer token.")
        st.stop()


def api(method: str, path: str, **kwargs: Any) -> Any:
    try:
        response = httpx.request(
            method,
            f"{server.rstrip('/')}{path}",
            headers={"Authorization": f"Bearer {token}"},
            timeout=15,
            **kwargs,
        )
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as exc:
        st.error(exc.response.json().get("detail", "The API rejected the request."))
    except httpx.RequestError:
        st.error("The Fab API is unavailable.")
    return None


cases_tab, report_tab, benchmark_tab = st.tabs(["Alarms", "Investigation", "Benchmark"])

with cases_tab:
    cases = api("GET", "/cases")
    if cases:
        chosen = st.selectbox(
            "Alarm-time snapshot",
            cases,
            format_func=lambda item: f"{item['alarm_id']} · {item['as_of']}",
        )
        alarms = api("GET", f"/cases/{chosen['case_id']}/alarms")
        if alarms:
            st.dataframe(
                [
                    {key: row[key] for key in ("alarm_id", "alarm_time", "source", "message")}
                    for row in alarms
                ],
                hide_index=True,
                width="stretch",
            )
        agent = st.selectbox("Investigator", ["single_graph", "scripted", "single_graph_rag", "multi_graph"])
        if st.button("Investigate trigger", type="primary"):
            run = api(
                "POST",
                "/investigations",
                json={
                    "case_id": chosen["case_id"],
                    "alarm_id": chosen["alarm_id"],
                    "agent": agent,
                },
            )
            if run:
                st.session_state["investigation_id"] = run["investigation_id"]
                st.success("Investigation started. Open the Investigation tab.")
    elif cases == []:
        st.info("Generate a case to view its published alarms.")

with report_tab:
    ident = st.text_input("Investigation ID", key="investigation_id")

    @st.fragment(run_every=2)
    def show_investigation(ident: str) -> None:
        current = api("GET", f"/investigations/{ident}")
        if not current:
            return
        st.caption(current["status"].replace("_", " ").capitalize())
        events = api("GET", f"/investigations/{ident}/timeline") or []
        if events:
            st.subheader("Timeline")
            st.dataframe([
                {"Time": datetime.fromtimestamp(event["epoch_ns"] / 1e9, UTC),
                 "Step": event.get("node", event.get("tool", event["event"])),
                 "Status": event.get("status", ""),
                 "Seconds": round(event["elapsed_s"], 3),
                 "Evidence": event.get("evidence_id", "")}
                for event in events
            ], hide_index=True, width="stretch")
        records = api("GET", f"/investigations/{ident}/evidence") or []
        report = current["report"]
        if not report:
            if records:
                st.write("Published observations")
                for item in records:
                    with st.expander(item["tool"]):
                        st.dataframe(item["result"], width="stretch")
            return
        st.subheader("Diagnosis")
        st.write(report["summary"])
        for item in report["hypotheses"]:
            label = item["fault_type"].replace("_", " ").capitalize()
            st.progress(item["confidence"], text=f"{label} · {item['entity_id'] or 'No entity'}")
            st.write(item["mechanism"])
        if report["next_check"]:
            st.write(report["next_check"])
        st.subheader("Evidence")
        for claim in report["claims"]:
            st.write(claim["statement"])
            if claim["evidence_ids"]:
                st.caption(" · ".join(claim["evidence_ids"]))
        for item in records:
            with st.expander(item["tool"].replace("_", " ").capitalize()):
                st.code(item["evidence_id"])
                st.json(item["parameters"])
                st.dataframe(item["result"], width="stretch")
                if item["tool"] == "signal_history" and item["result"]:
                    st.line_chart(item["result"], x="first_start", y="z")
                if item["tool"] == "get_trace" and item["result"]:
                    st.line_chart(item["result"], x="t_s", y="oes_endpoint_au")
                if item["tool"] == "chamber_trend" and item["result"]:
                    st.line_chart(
                        item["result"], x="start_time", y="duration_s", color="chamber_id"
                    )
        st.subheader("Review")
        pending = api("GET", "/actions", params={"status": "PENDING"}) or []
        for item in pending:
            if item["investigation_id"] != ident:
                continue
            action_id, proposal = item["action_id"], item["proposal"]
            st.write(
                f"{proposal['action_type'].replace('_', ' ').capitalize()} · {proposal['target_id']}"
            )
            st.write(proposal["rationale"])
            approve, reject = st.columns(2)
            for column, label in ((approve, "Approve"), (reject, "Reject")):
                if column.button(label, key=f"{action_id}-{label}"):
                    updated = api(
                        "POST",
                        f"/actions/{action_id}/decision",
                        json={
                            "decision": label.lower(),
                            "report_version": item["report_version"],
                        },
                    )
                    if updated:
                        st.rerun(scope="fragment")

    if ident:
        show_investigation(ident)

with benchmark_tab:
    rows = api("GET", "/benchmark")
    if rows:
        st.dataframe(rows, hide_index=True, width="stretch")
        matrices = api("GET", "/benchmark/confusion") or {}
        if matrices:
            selected = st.selectbox("Decision confusion matrix", list(matrices))
            st.dataframe([{"Actual": label, **counts} for label, counts in matrices[selected].items()],
                         hide_index=True, width="stretch")
    elif rows == []:
        st.info("Run the expanded benchmark to populate this view.")
