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
    parser.add_argument("--agent", choices=["scripted", "single_graph"], default="scripted")
    args = parser.parse_args()
    if args.agent == "scripted":
        scripted(args.case_dir, args.output, args.investigation_id)
    else:
        from fabx.agent.graph_single import investigate
        from fabx.tools.actions import ActionStore

        investigate(
            args.case_dir,
            args.output,
            args.investigation_id,
            ActionStore(args.output / "actions.sqlite"),
            review=False,
        )


if __name__ == "__main__":
    main()
