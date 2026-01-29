"""BM25 + dense cosine retrieval, reciprocal rank fusion and two dense backends."""

from collections import defaultdict
import re
import numpy as np

from .schema import SearchHit


def lexical_tokens(text: str) -> list[str]:
    # Keep decimal values and fiscal years; do not remove financial stopwords.
    return re.findall(r"[a-z0-9]+(?:[.,][0-9]+)*", text.lower())


def normalized(vectors):
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or not np.isfinite(vectors).all():
        raise ValueError("Embeddings must be a finite 2-D matrix")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError("Zero-length embeddings cannot be used for cosine search")
    return np.ascontiguousarray(vectors / norms, dtype=np.float32)


class HybridRetriever:
    def __init__(self, chunks, embeddings, faiss_index=None):
        from rank_bm25 import BM25Okapi

        if not chunks:
            raise ValueError("Cannot index an empty corpus")
        self.chunks = chunks
        self.embeddings = normalized(embeddings)
        if len(self.embeddings) != len(chunks):
            raise ValueError("Chunk and embedding counts differ")
        tokens = [lexical_tokens(chunk.text) for chunk in chunks]
        self.token_sets = [set(row) for row in tokens]
        if not any(tokens):
            raise ValueError("Corpus has no lexical tokens")
        self.bm25 = BM25Okapi(tokens)
        if faiss_index is None:
            import faiss
            faiss_index = faiss.IndexFlatIP(self.embeddings.shape[1])
            faiss_index.add(self.embeddings)
        if faiss_index.ntotal != len(chunks) or faiss_index.d != self.embeddings.shape[1]:
            raise ValueError("FAISS index and embeddings do not match")
        self.faiss_index = faiss_index

    def retrieve(self, query, query_vector, candidate_k=50, rerank_k=50,
                 rrf_constant=60, backend="faiss", years=None, mode="hybrid"):
        if not query.strip():
            raise ValueError("Query cannot be empty")
        if mode not in {"hybrid", "bm25", "dense"}:
            raise ValueError("mode must be hybrid, bm25 or dense")
        if min(candidate_k, rerank_k, rrf_constant) < 1:
            raise ValueError("Retrieval counts must be positive")
        eligible = [i for i, c in enumerate(self.chunks)
                    if not years or str(c.metadata.get("year")) in {str(y) for y in years}]
        if not eligible:
            return []
        count = min(candidate_k, len(eligible))
        lexical = self.bm25.get_scores(lexical_tokens(query))
        # Okapi scores can be nonpositive in small corpora. Match by actual
        # token intersection, not score sign, to keep legitimate lexical hits.
        query_tokens = set(lexical_tokens(query))
        bm25_order = sorted((i for i in eligible if self.token_sets[i] & query_tokens),
                            key=lambda i: (-lexical[i], i))[:count]
        vector = normalized(np.asarray(query_vector).reshape(1, -1))
        if vector.shape[1] != self.embeddings.shape[1]:
            raise ValueError("Query embedding dimension does not match corpus")
        if backend == "cosine":
            scores = (self.embeddings @ vector.T).reshape(-1)
            dense_order = sorted(eligible, key=lambda i: (-scores[i], i))[:count]
            dense_scores = {i: float(scores[i]) for i in dense_order}
        elif backend == "faiss":
            # Search all entries only when needed for an exact metadata filter.
            search_k = len(self.chunks) if years else count
            values, indexes = self.faiss_index.search(vector, search_k)
            allowed = set(eligible)
            dense_order = [int(i) for i in indexes[0] if i >= 0 and int(i) in allowed][:count]
            dense_scores = {int(i): float(s) for i, s in zip(indexes[0], values[0]) if int(i) in dense_order}
        else:
            raise ValueError("backend must be faiss or cosine")
        fused = defaultdict(float)
        lists = [bm25_order, dense_order] if mode == "hybrid" else [bm25_order if mode == "bm25" else dense_order]
        for ordered in lists:
            for rank, index in enumerate(ordered, 1):
                fused[index] += 1 / (rrf_constant + rank)
        selected = sorted(fused, key=lambda i: (-fused[i], i))[:rerank_k]
        return [SearchHit(self.chunks[i], float(lexical[i]) if i in bm25_order else None,
                          dense_scores.get(i), fused[i]) for i in selected]
