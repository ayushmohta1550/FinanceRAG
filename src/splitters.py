"""Structure and semantic splitting with a hard token cap and exact token overlap.

The original text is sliced using tokenizer character offsets; decode/re-encode
round trips are avoided. Semantic boundaries use adjacent sentence embeddings.
Pages and reports are never merged. Oversized tables use bounded row-aware
windows; their header is also stored in metadata for downstream consumers.
"""

from bisect import bisect_right
import re
import logging
import numpy as np

from .schema import Chunk, Document, stable_id


def sentence_spans(text: str) -> list[tuple[int, int]]:
    # Decimal points do not end sentences. Paragraph breaks are always boundaries.
    spans = []
    start = 0
    for match in re.finditer(r"(?<=[.!?])\s+(?=[A-Z0-9\"(])|\n\s*\n", text):
        if text[start:match.start()].strip():
            spans.append((start, match.start()))
        start = match.end()
    if text[start:].strip():
        spans.append((start, len(text)))
    return spans


class TokenSplitter:
    def __init__(self, tokenizer, chunk_size=400, overlap=60, method="semantic",
                 embedder=None, semantic_threshold=0.65):
        if not 0 <= overlap < chunk_size:
            raise ValueError("Require 0 <= overlap < chunk_size")
        if method not in {"structure", "semantic"}:
            raise ValueError("Unknown splitting method")
        if method == "semantic" and embedder is None:
            raise ValueError("Semantic splitting requires an embedder")
        self.tokenizer = tokenizer
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.method = method
        self.embedder = embedder
        self.semantic_threshold = semantic_threshold

    def split(self, documents: list[Document]) -> list[Chunk]:
        if len({doc.id for doc in documents}) != len(documents):
            raise ValueError("Document IDs must be unique")
        self._prepared = {}
        if self.method == "semantic":
            entries = [(doc, self._units(doc)) for doc in documents
                       if doc.metadata.get("kind") != "table" and len(sentence_spans(doc.text)) >= 2]
            texts = [doc.text[a:b] for doc, units in entries for a, b in units]
            if texts:
                logging.info("Embedding %d sentence units for semantic boundaries", len(texts))
                vectors = self.embedder.encode(texts)
                cursor = 0
                for doc, units in entries:
                    self._prepared[doc.id] = (units, vectors[cursor:cursor + len(units)])
                    cursor += len(units)
        chunks = []
        for doc in documents:
            chunks.extend(self.split_document(doc))
        if not chunks:
            raise ValueError("No chunks produced")
        return chunks

    def split_document(self, doc: Document) -> list[Chunk]:
        encoded = self.tokenizer(doc.text, add_special_tokens=False, return_offsets_mapping=True,
                                 truncation=False, verbose=False)
        offsets = encoded["offset_mapping"]
        if not offsets:
            return []
        token_ends = [end for _, end in offsets]
        structural, semantic = self._boundaries(doc)

        def to_token(position):
            return bisect_right(token_ends, position)

        structure_tokens = sorted({to_token(p) for p in structural if to_token(p) > 0})
        semantic_tokens = {to_token(p): score for p, score in semantic.items()}
        chunks = []
        start = 0
        while start < len(offsets):
            limit = min(start + self.chunk_size, len(offsets))
            end = limit
            if limit < len(offsets):
                # Prevent tiny chunks and guarantee forward progress after overlap.
                minimum = start + max(self.overlap + 1, self.chunk_size // 2)
                if self.method == "semantic" and doc.metadata.get("kind") != "table":
                    candidates = [(score, -position, position) for position, score in semantic_tokens.items()
                                  if minimum <= position <= limit and score < self.semantic_threshold]
                    if candidates:
                        end = min(candidates)[2]
                    else:
                        end = self._last_boundary(structure_tokens, minimum, limit)
                else:
                    end = self._last_boundary(structure_tokens, minimum, limit)
            char_start = offsets[start][0]
            char_end = len(doc.text) if end == len(offsets) else offsets[end - 1][1]
            text = doc.text[char_start:char_end]
            # WordPiece suffixes can re-tokenize differently at a window edge.
            # Shorten at the end if necessary to enforce the actual token budget.
            while len(self.tokenizer(text, add_special_tokens=False)["input_ids"]) > self.chunk_size:
                end -= 1
                char_end = offsets[end - 1][1]
                text = doc.text[char_start:char_end]
            meta = {**doc.metadata, "splitter": self.method, "chunk_index": len(chunks),
                    "char_start": char_start, "char_end": char_end,
                    "token_count": len(self.tokenizer(text, add_special_tokens=False)["input_ids"])}
            if doc.metadata.get("kind") == "table":
                meta["table_header"] = doc.text.splitlines()[0]
            chunks.append(Chunk(stable_id(doc.id, self.method, start, end, text), doc.id, text, meta, start, end))
            if end == len(offsets):
                break
            next_start = end - self.overlap
            if next_start <= start:
                raise ValueError("Tokenizer could not create a chunk larger than the requested overlap")
            start = next_start
        return chunks

    @staticmethod
    def _last_boundary(boundaries, minimum, limit):
        index = bisect_right(boundaries, limit) - 1
        return boundaries[index] if index >= 0 and boundaries[index] >= minimum else limit

    def _boundaries(self, doc):
        text = doc.text
        if doc.metadata.get("kind") == "table":
            return [m.start() for m in re.finditer(r"\n", text)] + [len(text)], {}
        paragraphs = [m.start() for m in re.finditer(r"\n\s*\n", text)]
        spans = sentence_spans(text)
        structural = sorted(set(paragraphs + [end for _, end in spans]))
        if self.method == "structure" or len(spans) < 2:
            return structural, {}
        if doc.id in getattr(self, "_prepared", {}):
            units, vectors = self._prepared[doc.id]
        else:
            units = self._units(doc)
            vectors = self.embedder.encode([text[a:b] for a, b in units])
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        vectors = vectors / np.maximum(norms, 1e-12)
        similarities = np.sum(vectors[:-1] * vectors[1:], axis=1)
        return structural, {units[i][1]: float(score) for i, score in enumerate(similarities)}

    def _units(self, doc):
        # Bound long sentences before embedding to prevent silent truncation.
        units = []
        for start, end in sentence_spans(doc.text):
            offsets = self.tokenizer(doc.text[start:end], add_special_tokens=False,
                                     return_offsets_mapping=True, verbose=False)["offset_mapping"]
            for i in range(0, len(offsets), self.chunk_size):
                j = min(i + self.chunk_size, len(offsets))
                units.append((start + offsets[i][0], start + offsets[j - 1][1]))
        return units
