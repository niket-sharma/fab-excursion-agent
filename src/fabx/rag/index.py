"""A cutoff-aware BM25 index for the synthetic Markdown corpus."""

import json
import re
from collections import Counter
from datetime import UTC, date, datetime, time
from math import log
from pathlib import Path

import yaml
from pydantic import BaseModel

from fabx.tools.evidence import EvidenceLog, EvidenceRecord

WORD = re.compile(r"[a-z][a-z0-9]+")
HEADINGS = re.compile(r"^#{1,6}\s+(.+)$", re.MULTILINE)


class Section(BaseModel):
    doc_id: str
    doc_type: str
    section: str
    published: datetime
    text: str


class KnowledgeIndex(BaseModel):
    version: int = 1
    sections: list[Section]

    def as_of(self, cutoff: datetime) -> "KnowledgeIndex":
        return KnowledgeIndex(sections=[s for s in self.sections if s.published <= cutoff])

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2) + "\n")

    def search(
        self, query: str, *, kind: str | None = None, k: int = 5
    ) -> list[tuple[Section, float]]:
        if not 1 <= k <= 20 or len(query) > 1000:
            raise ValueError("Search requires a bounded query and 1–20 hits")
        sections = [s for s in self.sections if kind is None or s.doc_type == kind]
        tokens = [WORD.findall(f"{s.section} {s.text}".lower()) for s in sections]
        if not tokens:
            return []
        query_tokens = set(WORD.findall(query.lower()))
        df: Counter[str] = Counter()
        for words in tokens:
            df.update(set(words) & query_tokens)
        average = sum(map(len, tokens)) / len(tokens) or 1
        scored = []
        for section, words in zip(sections, tokens, strict=True):
            tf = Counter(words)
            length_norm = 0.25 + 0.75 * len(words) / average
            score = sum(
                log(1 + (len(tokens) - df[word] + 0.5) / (df[word] + 0.5))
                * (tf[word] * 2.2 / (tf[word] + 1.2 * length_norm))
                for word in sorted(query_tokens)
                if tf[word]
            )
            if score:
                scored.append((section, score))
        return sorted(scored, key=lambda item: (-item[1], item[0].doc_id, item[0].section))[:k]


def build_index(corpus: Path) -> KnowledgeIndex:
    sections = []
    paths = sorted(corpus.glob("*/*.md"))
    if not paths:
        raise ValueError("No Markdown documents found")
    for path in paths:
        marker, frontmatter, body = path.read_text(encoding="utf-8").split("---", 2)
        metadata = yaml.safe_load(frontmatter)
        if (
            marker.strip()
            or not metadata.get("synthetic")
            or not isinstance(metadata.get("published"), date)
        ):
            raise ValueError(f"Missing synthetic corpus metadata in {path}")
        publication = datetime.combine(metadata["published"], time(), tzinfo=UTC)
        headings = list(HEADINGS.finditer(body))
        for index, heading in enumerate(headings):
            stop = headings[index + 1].start() if index + 1 < len(headings) else len(body)
            words = body[heading.end() : stop].split()
            for start in range(0, len(words), 340):
                sections.append(
                    Section(
                        doc_id=path.stem,
                        doc_type=path.parent.name,
                        section=heading.group(1) if not start else f"{heading.group(1)} ({start})",
                        published=publication,
                        text=" ".join(words[start : start + 400]),
                    )
                )
                if start + 400 >= len(words):
                    break
    return KnowledgeIndex(sections=sections)


class KnowledgeTools:
    """Expose indexed synthetic documents as ordinary investigation evidence."""

    def __init__(self, index: KnowledgeIndex, evidence: EvidenceLog) -> None:
        self.index = index.as_of(evidence.as_of)
        self.evidence = evidence

    def search_docs(self, query: str, doc_type: str | None = None, k: int = 5) -> EvidenceRecord:
        hits = self.index.search(query, kind=doc_type, k=k)
        return self.evidence.record(
            "search_docs",
            {"query": query, "doc_type": doc_type, "k": k},
            [
                {"doc_id": s.doc_id, "section": s.section, "snippet": s.text, "score": score}
                for s, score in hits
            ],
            truncated=False,
        )

    def get_doc_section(self, doc_id: str, section: str) -> EvidenceRecord:
        for item in self.index.sections:
            if item.doc_id == doc_id and item.section == section:
                return self.evidence.record(
                    "get_doc_section",
                    {"doc_id": doc_id, "section": section},
                    [json.loads(item.model_dump_json())],
                    truncated=False,
                )
        raise ValueError("Section is unavailable at the case cutoff")
