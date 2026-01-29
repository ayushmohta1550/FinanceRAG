from types import SimpleNamespace
import numpy as np

from finance_rag.models import SentenceEmbedder


def test_embedding_cache_deduplicates_and_resumes(tmp_path, monkeypatch):
    import sentence_transformers

    calls = []

    class Model:
        max_seq_length = 512
        tokenizer = SimpleNamespace(is_fast=True)

        def __init__(self, *args, **kwargs):
            pass

        def __getitem__(self, index):
            return SimpleNamespace(auto_model=SimpleNamespace(config=SimpleNamespace(_commit_hash="revision1")))

        def get_sentence_embedding_dimension(self):
            return 2

        def encode(self, texts, **kwargs):
            calls.append(texts)
            return np.array([[len(text), 1] for text in texts], dtype=np.float32)

    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", Model)
    embedder = SentenceEmbedder("test-model", cache_dir=tmp_path)
    first = embedder.encode(["alpha", "beta", "alpha"])
    assert len(calls) == 1 and len(calls[0]) == 2
    assert np.array_equal(first[0], first[2])
    resumed = SentenceEmbedder("test-model", cache_dir=tmp_path)
    second = resumed.encode(["beta", "alpha"])
    assert len(calls) == 1
    assert np.array_equal(first[[1, 0]], second)
    resumed.encode(["gamma", "alpha"])
    assert calls[-1] == ["gamma"]
    resumed.encode(["alpha"], use_cache=False)
    assert calls[-1] == ["alpha"]
