"""Build persisted indexes and query them without re-embedding the corpus."""

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
import time
import numpy as np

from .config import PipelineConfig
from .models import CrossEncoderReranker, SentenceEmbedder
from .retrieval import HybridRetriever, normalized
from .schema import Chunk, read_jsonl, write_jsonl
from .splitters import TokenSplitter

logger = logging.getLogger(__name__)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_index(documents, directory: Path, config: PipelineConfig, device=None, provenance=None):
    import faiss

    if directory.exists() and any(directory.iterdir()):
        raise ValueError(f"Index directory is not empty: {directory}. Choose a new directory to preserve existing runs.")
    directory.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    embedder = SentenceEmbedder(config.embedding_model, config.batch_size, device)
    embedder.validate_chunk_size(config.chunk_size)
    splitter = TokenSplitter(embedder.tokenizer, config.chunk_size, config.chunk_overlap,
                             config.splitter, embedder, config.semantic_threshold)
    logger.info("Splitting %d document units with %s splitter", len(documents), config.splitter)
    chunks = splitter.split(documents)
    logger.info("Embedding %d chunks", len(chunks))
    # Include report identity without contaminating chunk bodies or token offsets.
    passages = [passage_text(c) for c in chunks]
    content_limit = embedder.model.max_seq_length
    lengths = embedder.tokenizer(passages, add_special_tokens=True, truncation=False, verbose=False)["input_ids"]
    if any(len(ids) > content_limit for ids in lengths):
        raise ValueError("A chunk plus report identity exceeds the embedding model limit; reduce chunk size or title length")
    embeddings = normalized(embedder.encode(passages))
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    write_jsonl(directory / "chunks.jsonl", chunks)
    np.save(directory / "embeddings.npy", embeddings, allow_pickle=False)
    faiss.write_index(index, str(directory / "index.faiss"))
    manifest = {
        "format_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config": asdict(config),
        "documents": len(documents), "chunks": len(chunks),
        "embedding_dimension": embeddings.shape[1],
        "build_seconds": round(time.perf_counter() - start, 3),
        "provenance": provenance or {},
        "files": {name: sha256_file(directory / name) for name in ("chunks.jsonl", "embeddings.npy", "index.faiss")},
    }
    # The manifest is written last: incomplete builds cannot be opened as indexes.
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def passage_text(chunk):
    metadata = chunk.metadata
    identity = " ".join(str(metadata.get(k, "")) for k in ("title", "company", "year")).strip()
    return f"{identity}\n{chunk.text}" if identity else chunk.text


class FinancialRAG:
    """Retrieve evidence with provenance; does not fabricate financial answers."""

    def __init__(self, directory: Path, device=None, load_reranker=True):
        import faiss

        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("format_version") != 1:
            raise ValueError("Unsupported index format")
        for name, expected in manifest["files"].items():
            if name not in {"chunks.jsonl", "embeddings.npy", "index.faiss"}:
                raise ValueError("Unexpected index file in manifest")
            if sha256_file(directory / name) != expected:
                raise ValueError(f"Index file checksum mismatch: {name}")
        self.config = PipelineConfig(**manifest["config"])
        self.manifest = manifest
        chunks = read_jsonl(directory / "chunks.jsonl", Chunk)
        embeddings = np.load(directory / "embeddings.npy", allow_pickle=False)
        self.retriever = HybridRetriever(chunks, embeddings, faiss.read_index(str(directory / "index.faiss")))
        self.embedder = SentenceEmbedder(self.config.embedding_model, self.config.batch_size, device)
        self.reranker = CrossEncoderReranker(self.config.reranker_model, self.config.batch_size, device) if load_reranker else None

    def search(self, query: str, backend="faiss", years=None, top_k=None,
               rerank=True, mode="hybrid") -> dict:
        query = query.strip()
        if not query:
            raise ValueError("Query cannot be empty")
        count = self.config.top_k if top_k is None else top_k
        if not 1 <= count <= self.config.rerank_k:
            raise ValueError(f"top_k must be between 1 and {self.config.rerank_k}")
        query_tokens = self.embedder.tokenizer(self.config.query_prefix + query, add_special_tokens=True)["input_ids"]
        if len(query_tokens) > self.embedder.model.max_seq_length:
            raise ValueError("Query exceeds the embedding model token limit; shorten the question")
        start = time.perf_counter()
        # Do actual inference so timing never substitutes a cached query lookup.
        vector = self.embedder.encode([self.config.query_prefix + query], use_cache=False)[0]
        candidates = self.retriever.retrieve(query, vector, self.config.candidate_k,
                                             self.config.rerank_k, self.config.rrf_constant,
                                             backend, years, mode)
        retrieved_at = time.perf_counter()
        if rerank:
            if self.reranker is None:
                raise ValueError("Reranker was not loaded")
            hits = self.reranker.rerank(query, candidates, count)
        else:
            hits = candidates[:count]
        elapsed = time.perf_counter() - start
        return {
            "query": query, "mode": mode, "backend": backend, "reranked": rerank,
            "requested_top_k": count, "returned": len(hits), "candidate_count": len(candidates),
            "timing_seconds": {"retrieval": round(retrieved_at - start, 4),
                               "reranking": round(time.perf_counter() - retrieved_at, 4),
                               "total": round(elapsed, 4)},
            "results": [{"rank": rank, "chunk_id": hit.chunk.id,
                         "document_id": hit.chunk.document_id, "text": hit.chunk.text,
                         "metadata": hit.chunk.metadata,
                         "scores": {"bm25": hit.bm25_score, "cosine": hit.dense_score,
                                    "rrf": hit.fusion_score, "cross_encoder": hit.rerank_score}}
                        for rank, hit in enumerate(hits, 1)],
        }
