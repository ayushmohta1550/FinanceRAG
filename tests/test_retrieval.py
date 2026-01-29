import numpy as np
import pytest

from finance_rag.retrieval import HybridRetriever, normalized
from finance_rag.schema import Chunk
from finance_rag.evaluation import retrieval_metrics


@pytest.fixture
def retriever():
    chunks = [Chunk(str(i), str(i), text, {"year": year}, 0, 3) for i, (text, year) in enumerate([
        ("Adobe subscription revenue increased", 2021),
        ("Adobe operating cash flow", 2022),
        ("Adobe subscription recurring revenue", 2022),
    ])]
    return HybridRetriever(chunks, np.array([[1, .1], [.1, 1], [.9, .2]], dtype=np.float32))


def test_cosine_and_faiss_agree(retriever):
    query = np.array([.9, .15])
    cosine = retriever.retrieve("subscription revenue", query, backend="cosine")
    faiss = retriever.retrieve("subscription revenue", query, backend="faiss")
    assert [h.chunk.id for h in cosine] == [h.chunk.id for h in faiss]
    assert [h.dense_score for h in cosine] == pytest.approx([h.dense_score for h in faiss], abs=1e-6)
    assert len({h.chunk.id for h in faiss}) == len(faiss)
    assert any(h.bm25_score is not None and h.dense_score is not None for h in faiss)


@pytest.mark.parametrize("backend", ["cosine", "faiss"])
def test_year_filter_applies_to_both_retrievers(retriever, backend):
    hits = retriever.retrieve("subscription revenue", [1, 0], backend=backend, years=[2022])
    assert hits and all(h.chunk.metadata["year"] == 2022 for h in hits)
    assert retriever.retrieve("revenue", [1, 0], backend=backend, years=[1999]) == []


def test_bm25_ablation_does_not_add_unmatched_documents(retriever):
    hits = retriever.retrieve("cash", [1, 0], mode="bm25")
    assert [h.chunk.id for h in hits] == ["1"]
    assert retriever.retrieve("nonexistentword", [1, 0], mode="bm25") == []


def test_small_corpus_with_negative_bm25_scores_still_matches():
    chunk = Chunk("a", "a", "revenue", {}, 0, 1)
    r = HybridRetriever([chunk], np.array([[1, 0]]))
    assert len(r.retrieve("revenue", [1, 0], mode="bm25")) == 1


def test_zero_embeddings_are_rejected():
    with pytest.raises(ValueError, match="Zero-length"):
        normalized(np.array([[0, 0]]))


def test_metrics_known_ranking():
    metrics = retrieval_metrics(["wrong", "right", "right", "other"], ["right", "missing"], k=10)
    assert metrics["recall@10"] == .5
    assert metrics["precision@10"] == .1
    assert metrics["mrr@10"] == .5
    assert metrics["hit_rate@10"] == 1
    assert 0 < metrics["ndcg@10"] < 1
