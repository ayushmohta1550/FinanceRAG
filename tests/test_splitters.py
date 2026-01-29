import numpy as np
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from finance_rag.schema import Document
from finance_rag.splitters import TokenSplitter


@pytest.fixture
def tokenizer():
    words = ["[UNK]", "alpha", "alpha.", "beta", "beta."] + [f"word{i}" for i in range(1000)]
    backend = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")


class TopicEmbedder:
    def encode(self, texts):
        return np.array([[1, 0] if "alpha" in t else [0, 1] for t in texts], dtype=np.float32)


@pytest.mark.parametrize("method", ["structure", "semantic"])
def test_token_budget_overlap_and_full_coverage(tokenizer, method):
    text = " ".join(f"word{i}" for i in range(953))
    doc = Document("source", text, {"year": 2021, "page": 7})
    splitter = TokenSplitter(tokenizer, 400, 60, method, TopicEmbedder())
    chunks = splitter.split([doc])
    assert len(chunks) == 3
    assert chunks[0].token_start == 0
    assert chunks[-1].token_end == 953
    for left, right in zip(chunks, chunks[1:]):
        assert left.token_end - right.token_start == 60
    covered = set()
    for chunk in chunks:
        covered.update(range(chunk.token_start, chunk.token_end))
        assert len(tokenizer(chunk.text, add_special_tokens=False)["input_ids"]) <= 400
        assert chunk.metadata["year"] == 2021 and chunk.metadata["page"] == 7
        assert chunk.text == text[chunk.metadata["char_start"]:chunk.metadata["char_end"]]
    assert covered == set(range(953))
    assert [c.id for c in chunks] == [c.id for c in splitter.split([doc])]


def test_semantic_boundary_changes_chunking(tokenizer):
    text = "alpha " * 59 + "alpha.\n\n" + "beta " * 19 + "beta.\n\n" + "beta " * 39 + "beta."
    doc = Document("topics", text)
    structure = TokenSplitter(tokenizer, 100, 10, "structure").split([doc])
    semantic = TokenSplitter(tokenizer, 100, 10, "semantic", TopicEmbedder()).split([doc])
    assert structure[0].token_end == 80
    assert semantic[0].token_end == 60


def test_pages_are_not_combined(tokenizer):
    chunks = TokenSplitter(tokenizer, method="structure").split([
        Document("page1", "alpha", {"page": 1}), Document("page2", "beta", {"page": 2})])
    assert [c.document_id for c in chunks] == ["page1", "page2"]


@pytest.mark.parametrize("size,overlap", [(400, 400), (400, -1), (0, 0)])
def test_bad_token_budget_rejected(tokenizer, size, overlap):
    with pytest.raises(ValueError):
        TokenSplitter(tokenizer, size, overlap, "structure")
