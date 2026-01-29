"""Serializable records shared by loaders, splitters, retrieval and evaluation."""

from dataclasses import asdict, dataclass, field
from pathlib import Path
import hashlib
import json
from typing import Any, Iterable


def stable_id(*parts: object) -> str:
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()[:24]


@dataclass
class Document:
    id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Chunk:
    id: str
    document_id: str
    text: str
    metadata: dict[str, Any]
    token_start: int
    token_end: int


@dataclass
class SearchHit:
    chunk: Chunk
    bm25_score: float | None = None
    dense_score: float | None = None
    fusion_score: float = 0.0
    rerank_score: float | None = None


def write_jsonl(path: Path, records: Iterable) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")


def read_jsonl(path: Path, record_type):
    with path.open(encoding="utf-8") as stream:
        return [record_type(**json.loads(line)) for line in stream if line.strip()]
