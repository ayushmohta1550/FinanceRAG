"""Held-out retrieval evaluation. Relevance labels never modify search results."""

import json
import math
from pathlib import Path
import statistics


def retrieval_metrics(ranked_ids, relevant_ids, k=10):
    relevant = set(relevant_ids)
    if not relevant:
        raise ValueError("Each evaluation question needs at least one relevant ID")
    # Multiple chunks of a relevant document count once for document-level metrics.
    ranked = list(dict.fromkeys(ranked_ids))[:k]
    gains = [int(doc_id in relevant) for doc_id in ranked]
    matches = sum(gains)
    dcg = sum(gain / math.log2(i + 2) for i, gain in enumerate(gains))
    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(relevant))))
    first = next((i + 1 for i, gain in enumerate(gains) if gain), None)
    return {f"recall@{k}": matches / len(relevant), f"precision@{k}": matches / k,
            f"hit_rate@{k}": float(matches > 0), f"mrr@{k}": 1 / first if first else 0.0,
            f"ndcg@{k}": dcg / ideal}


def evaluate(pipeline, questions: Path, backend="faiss", mode="hybrid", rerank=True):
    with questions.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if not rows:
        raise ValueError("Evaluation file is empty")
    ids = [row["id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Evaluation question IDs must be unique")
    known_chunks = {c.id for c in pipeline.retriever.chunks}
    known_documents = {c.document_id for c in pipeline.retriever.chunks}
    # Validate every label before running expensive model inference.
    for row in rows:
        if not row.get("query", "").strip():
            raise ValueError(f"Question {row['id']} has no query")
        key = "relevant_chunk_ids" if "relevant_chunk_ids" in row else "relevant_document_ids"
        relevant = row.get(key, [])
        known = known_chunks if key == "relevant_chunk_ids" else known_documents
        if not relevant or not set(relevant) <= known:
            raise ValueError(f"Question {row['id']} has missing or unknown relevance labels")
    results = []
    for row in rows:
        response = pipeline.search(row["query"], backend=backend, mode=mode, rerank=rerank,
                                   years=row.get("years"))
        key = "relevant_chunk_ids" if "relevant_chunk_ids" in row else "relevant_document_ids"
        field = "chunk_id" if key == "relevant_chunk_ids" else "document_id"
        metrics = retrieval_metrics([r[field] for r in response["results"]], row[key], pipeline.config.top_k)
        results.append({"id": row["id"], "label_level": field, "metrics": metrics, "search": response})
    times = sorted(r["search"]["timing_seconds"]["total"] for r in results)
    return {
        "questions": len(results), "mode": mode, "reranked": rerank, "backend": backend,
        "metrics": {name: statistics.mean(r["metrics"][name] for r in results) for name in results[0]["metrics"]},
        "latency_seconds": {"median": statistics.median(times), "p95": times[math.ceil(.95 * len(times)) - 1]},
        "timing_note": "Includes query embedding, search and reranking; excludes model/index loading. First query may be cold.",
        "per_question": results,
    }
