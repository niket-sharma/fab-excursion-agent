"""Investigator entry point, receiving only public case and output paths."""

import argparse
from pathlib import Path

from fabx.agent.investigation import scripted


def main() -> None:
    """Run the chosen investigator with an already created output directory."""
    parser = argparse.ArgumentParser()
    parser.add_argument("case_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("investigation_id")
    parser.add_argument(
        "--agent",
        choices=[
            "scripted",
            "single_graph",
            "no_tools",
            "react_loop",
            "single_graph_rag",
            "multi_graph",
        ],
        default="scripted",
    )
    parser.add_argument("--knowledge", type=Path)
    parser.add_argument("--provider-socket", type=Path)
    args = parser.parse_args()
    model = None
    if args.provider_socket:
        from fabx.agent.provider import SocketModel

        model = SocketModel(args.provider_socket)
    if args.agent == "scripted":
        scripted(args.case_dir, args.output, args.investigation_id)
    elif args.agent in {"no_tools", "react_loop"}:
        from fabx.baselines.comparison import run_comparator

        run_comparator(args.case_dir, args.output, args.investigation_id, args.agent, model)
    else:
        from fabx.agent.graph_single import investigate
        from fabx.tools.actions import ActionStore

        knowledge = None
        if args.knowledge:
            from fabx.case import read_case
            from fabx.rag.index import KnowledgeIndex, KnowledgeTools
            from fabx.tools.evidence import EvidenceLog

            case = read_case(args.case_dir)
            index = KnowledgeIndex.model_validate_json(args.knowledge.read_text())
            knowledge = KnowledgeTools(
                index, EvidenceLog(args.output, args.investigation_id, case.as_of)
            )
        investigate(
            args.case_dir,
            args.output,
            args.investigation_id,
            ActionStore(args.output / "actions.sqlite"),
            review=False,
            knowledge=knowledge,
            model=model,
            specialist=args.agent == "multi_graph",
        )


if __name__ == "__main__":
    main()
