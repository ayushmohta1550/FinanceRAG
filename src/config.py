"""Explicit, persisted retrieval defaults; sizes are embedding-tokenizer tokens."""

from dataclasses import dataclass


@dataclass(frozen=True)
class PipelineConfig:
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    splitter: str = "semantic"
    chunk_size: int = 400
    chunk_overlap: int = 60
    semantic_threshold: float = 0.65
    candidate_k: int = 50
    rerank_k: int = 50
    top_k: int = 10
    rrf_constant: int = 60
    batch_size: int = 32
    query_prefix: str = "Represent this sentence for searching relevant passages: "

    def __post_init__(self):
        if self.splitter not in {"structure", "semantic"}:
            raise ValueError("splitter must be structure or semantic")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("Require 0 <= chunk_overlap < chunk_size")
        if min(self.candidate_k, self.rerank_k, self.top_k, self.batch_size, self.rrf_constant) < 1:
            raise ValueError("Retrieval counts, batch size and RRF constant must be positive")
        if self.rerank_k < self.top_k:
            raise ValueError("rerank_k must be at least top_k")
        if not -1 <= self.semantic_threshold <= 1:
            raise ValueError("semantic_threshold must be between -1 and 1")
