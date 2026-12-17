from pathlib import Path

import pytest

from fabx.config import load_benchmark, load_fab
from fabx.eval.cases import Label, ensure_case


@pytest.fixture(scope="session")
def cases(tmp_path_factory: pytest.TempPathFactory) -> dict[str, tuple[Path, Label]]:
    root = tmp_path_factory.mktemp("fabx")
    config = load_fab(Path("configs/fab/etch_smoke.yaml"))
    return {
        case.name: ensure_case(root, config, case)
        for case in load_benchmark(Path("configs/eval/benchmark_smoke.yaml")).cases
    }
