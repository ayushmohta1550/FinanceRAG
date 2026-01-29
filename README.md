# FinanceRAG

Hybrid retrieval over Adobe annual reports, with all implementation files directly in `src/`.
The included corpus contains ten Adobe Form 10-K reports for fiscal years
2015-2024 (1,077 PDF pages).

## What it implements

- **Hybrid search:** BM25 and semantic retrieval, combined with reciprocal rank fusion.
- **Reranking:** CrossEncoder relevance scoring, returning the **top 10 chunks**.
- **Both loader paths:** Hugging Face/JSONL (`HFDataLoader`), or PyMuPDF text with pdfplumber table extraction.
- **Both splitting methods:** structure-based and semantic sentence-boundary splitting.
- **Chunking:** a maximum of **400 tokens**, with **60-token overlap** within each document unit.
- **Both similarity backends:** direct cosine similarity and FAISS inner product over normalized vectors.
- **Provenance:** report filename, fiscal year, PDF page, document ID, chunk ID and individual retrieval scores.
- **Reusable artifacts:** extracted-document and embedding caches, persisted indexes, and a retrieval evaluator.

Default models are `BAAI/bge-small-en-v1.5` for embeddings and
`cross-encoder/ms-marco-MiniLM-L-6-v2` for reranking. The pipeline returns financial
evidence chunks with source information.

## Install

Use Python 3.11 or newer, from this directory:

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -e ".[test]"
```

Models download on first use. No OpenAI or Kaggle credentials are required for
the included Adobe documents. Model files, generated indexes and the virtual
environment are excluded from Git.

## Build either variant

```powershell
.venv/Scripts/python.exe -m finance_rag extract
.venv/Scripts/python.exe -m finance_rag --device cpu build --splitter structure --index artifacts/structure
.venv/Scripts/python.exe -m finance_rag --device cpu build --splitter semantic --index artifacts/semantic
```

To use `HFDataLoader` on the same exported Adobe corpus:

```powershell
.venv/Scripts/python.exe -m finance_rag --device cpu build --loader hf --corpus artifacts/documents.jsonl --splitter semantic --index artifacts/hf-semantic
```

Builds preserve existing nonempty index directories. Use a new `--index` path
for a new experiment. CPU indexing can take several minutes; completed embedding
batches are cached and reused if a build is interrupted.

## Search

```powershell
.venv/Scripts/python.exe -m finance_rag --device cpu search "What was Adobe subscription revenue in fiscal 2022?" --years 2022 --backend faiss
.venv/Scripts/python.exe -m finance_rag --device cpu search "What was Adobe subscription revenue in fiscal 2022?" --years 2022 --backend cosine
```

Search defaults to `artifacts/semantic`. Supply `--index artifacts/structure`
to use the structure baseline. `--output PATH` saves the complete JSON response.

## Test and evaluate

```powershell
.venv/Scripts/python.exe -m pytest -q
.venv/Scripts/python.exe -m finance_rag --device cpu evaluate --questions evaluation/adobe_smoke.jsonl --output artifacts/evaluation.json
```

The three included source-checked questions are development smoke cases. The
evaluator measures retrieval relevance; larger held-out evaluations require
independently verified labels.

## Layout

```text
src/                     Loaders, splitters, models, retrieval, pipeline, CLI and evaluation
input/                   Ten Adobe PDFs, source manifest and corpus notes
dataset/                 Preserved benchmark query files for asking the RAG
tests/                   Loader, splitting, retrieval, persistence and cache tests
evaluation/              Source-checked development questions
docs/IMPLEMENTATION.md   Detailed options, architecture and limitations
pyproject.toml           Package metadata and dependencies
requirements.txt         Convenience installer for this package
```

See [the implementation guide](docs/IMPLEMENTATION.md) for all options and
[the corpus manifest](input/manifest.json) for source URLs and file checksums.
Licensed under [MIT](LICENSE).
