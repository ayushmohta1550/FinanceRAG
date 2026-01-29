import json
import numpy as np
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from finance_rag.config import PipelineConfig
from finance_rag.evaluation import evaluate
from finance_rag.schema import Document
import finance_rag.pipeline as module


class FakeEmbedder:
    def __init__(self, *args):
        backend = Tokenizer(models.WordLevel({"[UNK]": 0, "revenue": 1, "cash": 2}, unk_token="[UNK]"))
        backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        self.tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
        self.model = type("Model", (), {"max_seq_length": 512})()

    def validate_chunk_size(self, size):
        pass

    def encode(self, texts, **kwargs):
        return np.array([[1 + text.count("revenue"), 1 + text.count("cash")] for text in texts], dtype=np.float32)


class FakeReranker:
    def __init__(self, *args):
        pass

    def rerank(self, query, hits, top_k):
        for hit in hits:
            hit.rerank_score = float(hit.chunk.text.count(query))
        return sorted(hits, key=lambda h: -h.rerank_score)[:top_k]


@pytest.fixture
def index(tmp_path, monkeypatch):
    monkeypatch.setattr(module, "SentenceEmbedder", FakeEmbedder)
    monkeypatch.setattr(module, "CrossEncoderReranker", FakeReranker)
    directory = tmp_path / "index"
    config = PipelineConfig(splitter="structure")
    docs = [Document("doc1", "revenue revenue cash", {"year": 2021}),
            Document("doc2", "cash cash revenue", {"year": 2022})]
    module.build_index(docs, directory, config)
    return directory


def test_index_round_trip_reranking_and_query_validation(index):
    pipeline = module.FinancialRAG(index)
    result = pipeline.search("revenue")
    assert result["returned"] == 2 and result["requested_top_k"] == 10
    assert result["results"][0]["document_id"] == "doc1"
    assert result["results"][0]["scores"]["cross_encoder"] == 2
    assert pipeline.search("cash", years=[2022])["returned"] == 1
    with pytest.raises(ValueError, match="top_k"):
        pipeline.search("cash", top_k=0)
    with pytest.raises(ValueError, match="empty"):
        pipeline.search(" ")


def test_corrupt_index_is_rejected(index):
    with (index / "chunks.jsonl").open("a", encoding="utf-8") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="checksum"):
        module.FinancialRAG(index)


def test_build_refuses_to_overwrite_existing_index(index):
    with pytest.raises(ValueError, match="not empty"):
        module.build_index([], index, PipelineConfig())


def test_evaluation_labels_do_not_change_retrieval(index, tmp_path):
    pipeline = module.FinancialRAG(index)
    questions = tmp_path / "questions.jsonl"
    question = {"id": "q1", "query": "revenue", "relevant_document_ids": ["doc1"]}
    questions.write_text(json.dumps(question), encoding="utf-8")
    first = evaluate(pipeline, questions)
    question["relevant_document_ids"] = ["doc2"]
    questions.write_text(json.dumps(question), encoding="utf-8")
    second = evaluate(pipeline, questions)
    assert first["per_question"][0]["search"]["results"] == second["per_question"][0]["search"]["results"]
    assert first["metrics"]["mrr@10"] != second["metrics"]["mrr@10"]
    question["relevant_document_ids"] = ["not-in-corpus"]
    questions.write_text(json.dumps(question), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown"):
        evaluate(pipeline, questions)


def test_invalid_configuration():
    with pytest.raises(ValueError):
        PipelineConfig(top_k=51)
    with pytest.raises(ValueError):
        PipelineConfig(chunk_overlap=400)
