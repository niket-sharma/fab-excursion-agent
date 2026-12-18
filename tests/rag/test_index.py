from datetime import UTC, datetime
from pathlib import Path

import yaml

from fabx.rag.index import KnowledgeTools, Section, build_index
from fabx.tools.evidence import EvidenceLog

FIXTURES = Path(__file__).parent.parent / "fixtures"


def test_gold_retrieval_and_case_cutoff(tmp_path: Path) -> None:
    index = build_index(Path("corpus"))
    cutoff = datetime(2026, 3, 4, tzinfo=UTC)
    index.sections.append(
        Section(
            doc_id="future",
            doc_type="incidents",
            section="Future revelation",
            published=datetime(2030, 1, 1, tzinfo=UTC),
            text="optical endpoint phase",
        )
    )
    tools = KnowledgeTools(index, EvidenceLog(tmp_path, "retrieval", cutoff))
    queries = yaml.safe_load((FIXTURES / "rag_queries.yaml").read_text())
    assert len(queries) == 30
    ranks = []
    for case in queries:
        result = tools.search_docs(case["query"], k=5)
        docs = [hit["doc_id"] for hit in result.result]
        assert "future" not in docs
        ranks.append(next((i for i, doc in enumerate(docs, 1) if doc in case["gold"]), 0))
    assert sum(rank > 0 for rank in ranks) / len(ranks) >= 0.9
    assert sum(1 / rank for rank in ranks if rank) / len(ranks) >= 0.65


def test_benchmark_specific_corpus_overlap_is_reported() -> None:
    from fabx.eval.leakage import corpus_overlap
    from fabx.sim.route_config import load_route_benchmark

    benchmark = load_route_benchmark(Path("configs/eval/benchmark_v1.yaml"))
    index = build_index(Path("corpus"))
    assert not corpus_overlap(index, benchmark)
    case = benchmark.cases[0]
    index.sections.append(
        Section(
            doc_id="contaminated",
            doc_type="incidents",
            section="Private scenario",
            text=case.name.replace("_", " ").upper(),
            published=datetime(2025, 1, 1, tzinfo=UTC),
        )
    )
    assert ("contaminated", case.name) in corpus_overlap(index, benchmark)
