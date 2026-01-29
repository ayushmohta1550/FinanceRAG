"""Lazy local model adapters; only model downloads require network access."""

import numpy as np
import hashlib
import logging
import os
from pathlib import Path
import sqlite3

from .schema import stable_id


class SentenceEmbedder:
    def __init__(self, model_name: str, batch_size: int = 32, device: str | None = None,
                 cache_dir: Path | None = None):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device=device)
        self.tokenizer = self.model.tokenizer
        if not self.tokenizer.is_fast:
            raise ValueError("A fast tokenizer is required for lossless token-offset chunking")
        self.batch_size = batch_size
        dimension_fn = getattr(self.model, "get_embedding_dimension", None) or self.model.get_sentence_embedding_dimension
        self.dimension = int(dimension_fn())
        first = self.model[0]
        revision = getattr(getattr(getattr(first, "auto_model", None), "config", None), "_commit_hash", None)
        if Path(model_name).is_dir():
            revision = [(str(p), p.stat().st_size, p.stat().st_mtime_ns)
                        for p in sorted(Path(model_name).rglob("*")) if p.is_file()]
        identity = stable_id(model_name, revision, self.model.max_seq_length)
        directory = cache_dir or Path(os.environ.get("HF_HOME", Path(__file__).resolve().parents[1] / ".cache/huggingface")).parent / "embeddings"
        directory.mkdir(parents=True, exist_ok=True)
        self.cache_file = directory / f"{identity}.sqlite3"
        with sqlite3.connect(self.cache_file, timeout=60) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("CREATE TABLE IF NOT EXISTS embeddings (key TEXT PRIMARY KEY, vector BLOB NOT NULL)")

    def encode(self, texts: list[str], use_cache=True) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        if not use_cache:
            return self._encode_batch(texts)
        keys = [hashlib.sha256(text.encode("utf-8")).hexdigest() for text in texts]
        unique = dict(zip(keys, texts))
        vectors = {}
        with sqlite3.connect(self.cache_file, timeout=60) as db:
            for key in unique:
                row = db.execute("SELECT vector FROM embeddings WHERE key = ?", (key,)).fetchone()
                if row:
                    vector = np.frombuffer(row[0], dtype=np.float32)
                    if len(vector) != self.dimension or not np.isfinite(vector).all():
                        raise ValueError(f"Corrupt embedding cache: {self.cache_file}")
                    vectors[key] = vector
            missing = sorted((key for key in unique if key not in vectors), key=lambda k: len(unique[k]), reverse=True)
            logging.info("Embedding %d unique new texts; reusing %d cached vectors", len(missing), len(vectors))
            from tqdm.auto import tqdm
            for start in tqdm(range(0, len(missing), self.batch_size), desc="Embedding", disable=len(missing) <= self.batch_size):
                batch_keys = missing[start:start + self.batch_size]
                batch = self._encode_batch([unique[key] for key in batch_keys])
                db.executemany("INSERT OR REPLACE INTO embeddings VALUES (?, ?)",
                               [(key, vector.tobytes()) for key, vector in zip(batch_keys, batch)])
                db.commit()
                vectors.update(zip(batch_keys, batch))
        return np.stack([vectors[key] for key in keys])

    def _encode_batch(self, texts):
        return np.asarray(self.model.encode(
            texts, batch_size=self.batch_size, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=False,
        ), dtype=np.float32)

    def validate_chunk_size(self, size: int):
        limit = self.model.max_seq_length - self.tokenizer.num_special_tokens_to_add(pair=False)
        if size > limit:
            raise ValueError(f"chunk_size={size} exceeds embedding model content limit {limit}")


class CrossEncoderReranker:
    def __init__(self, model_name: str, batch_size: int = 32, device: str | None = None):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name, device=device, max_length=512)
        self.batch_size = batch_size

    def rerank(self, query, hits, top_k: int):
        if not hits:
            return []
        scores = np.asarray(self.model.predict(
            [(query, hit.chunk.text) for hit in hits], batch_size=self.batch_size,
            show_progress_bar=False,
        )).reshape(-1)
        if len(scores) != len(hits) or not np.isfinite(scores).all():
            raise ValueError("Reranker returned invalid scores")
        for hit, score in zip(hits, scores):
            hit.rerank_score = float(score)
        return sorted(hits, key=lambda h: (-h.rerank_score, h.chunk.id))[:top_k]
