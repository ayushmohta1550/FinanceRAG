# Local financial report retrieval

## Architecture and defaults

All implementation files live directly in `src/`. Setuptools maps the import
package `finance_rag` to this directory, so `python -m finance_rag` and existing
imports continue to work without a nested source folder.

```text
Adobe PDFs -- PyMuPDF text + pdfplumber tables --+
                                               +-- documents -- splitter -- chunks
JSONL / HF corpus -- HFDataLoader --------------+

chunks -- BM25 ----------------------------+
       -- BGE embeddings -- cosine / FAISS +-- RRF -- CrossEncoder -- top 10
```

| Setting | Default |
| --- | --- |
| Embedding model | `BAAI/bge-small-en-v1.5` (384 dimensions) |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Chunk size | At most 400 embedding-tokenizer tokens, excluding special tokens |
| Overlap | 60 source-token positions between adjacent chunks in the same document unit |
| Splitting | Semantic; structure mode is also available |
| Semantic boundary | Adjacent sentence cosine similarity below 0.65 |
| Candidates | Up to 50 BM25 + 50 dense hits, deduplicated by chunk ID |
| Fusion | Reciprocal rank fusion, constant 60 |
| Reranking | Best 50 fused candidates |
| Output | Top 10 chunks, or fewer if the corpus/filter has fewer candidates |
| Vector search | FAISS `IndexFlatIP`; direct NumPy cosine is also available |
| Table detection | Ruled tables, falling back to text alignment, with numeric-content filtering |

FAISS inner product equals cosine here because **both stored vectors and query
vectors are L2 normalized**. Both backends are exact search, not approximate ANN.
RRF combines ranks rather than incompatible BM25 and embedding score scales.
The RRF constant of 60 is separate from the 60-token overlap.

BM25 tokenization preserves words, numbers and decimal values. Dense search uses
a BGE query instruction; document embeddings include report identity. Semantic
splitting embeds sentences without that search instruction.

## Installation

From the FinanceRAG directory:

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -e ".[test]"
.venv/Scripts/python.exe -m pytest -q
```

Use a clean virtual environment. Models are downloaded on the first build/search and cached under
`.cache/huggingface`. No OpenAI or Kaggle credentials are needed for the Adobe PDFs.
Build-time vectors are deduplicated and cached under `.cache/embeddings`, keyed
by model revision, sequence limit and exact input text. Each completed batch is
committed, so an interrupted build can reuse its completed inference work.
Search queries always run actual embedding inference rather than cached lookups.
Use `--device cuda` instead of `--device cpu` when a compatible GPU is installed.
Global flags (`--device`, `--threads`, `--cache-dir`) go **before** the subcommand.
The default thread count is the smaller of 8 and the machine's logical CPU count.

`pyproject.toml` defines the package and its dependencies. `requirements.txt`
provides a convenience installer (`pip install -r requirements.txt`) without
duplicating those dependency definitions.

## Load PDFs: PyMuPDF + pdfplumber

```powershell
.venv/Scripts/python.exe -m finance_rag extract
```

Reads `input/*.pdf` and writes `artifacts/documents.jsonl`. Metadata includes
source filename, company, fiscal year, page number (1-based PDF page, not printed
page), kind (`text` or `table`), and table bounding box where applicable.
Document IDs are deterministic. Table areas are removed from the plain text
stream to avoid duplicate indexing of the same table.

For tables with horizontal rules but no vertical separators, repeated numeric
alignment is used to infer columns with pdfplumber. This remains heuristic;
multirow headers, merged cells and some percentage columns require source review.
PDF extraction uses two worker processes by default (`--pdf-workers 1` disables
parallelism).

The extraction cache has input SHA-256 hashes and option values; stale input or
changed extraction settings triggers regeneration. The cached document file is
also checksummed. Text-only extraction and explicit table strategies are available:

```powershell
.venv/Scripts/python.exe -m finance_rag extract --no-tables --documents artifacts/text-only.jsonl
.venv/Scripts/python.exe -m finance_rag extract --table-strategy lines --documents artifacts/ruled-tables.jsonl
```

`--max-pages 3` limits extraction to three pages **per PDF**, solely for smoke
testing. Use a separate `--documents` and `--index` path for such partial runs.

## Both splitting methods

Structure baseline:

```powershell
.venv/Scripts/python.exe -m finance_rag --device cpu build --loader pdf --splitter structure --index artifacts/structure
```

Semantic version:

```powershell
.venv/Scripts/python.exe -m finance_rag --device cpu build --loader pdf --splitter semantic --index artifacts/semantic
```

Both obey a hard 400-token cap and use 60-token source overlap. Structure mode
prefers paragraph/sentence boundaries. Semantic mode scores adjacent sentences,
prefers a low-similarity boundary within the allowed window, and falls back to
structure/token boundaries if no suitable semantic boundary exists. Boundaries
below half the target size are avoided to prevent tiny fragments. Consequently,
400 is a maximum, not a fixed length for every chunk.

Chunks never cross page/document units. Tables use row boundaries where possible
instead of semantic sentence splitting. Oversized rows and overlap can still
produce partial rows. The original table header remains in `metadata.table_header`;
consumers performing numerical extraction should reconstruct the source table
rather than infer a value from an isolated row fragment. There is no OCR.

Artifacts per index:

```text
chunks.jsonl    Text, token offsets, character offsets and provenance
embeddings.npy Normalized float32 embeddings; loaded without pickle
index.faiss    Exact inner-product FAISS index
manifest.json  Models, parameters, source hashes, counts, build time and checksums
```

An existing nonempty index directory is never overwritten. Use a new `--index`
path for an experiment. A manifest is written only after all artifacts are saved.
Query loading verifies checksums, counts and embedding dimensions.

## HFDataLoader: JSONL and Hugging Face corpora

Minimal corpus rows:

```json
{"_id":"adobe-2021-page42","title":"Adobe FY2021 10-K","text":"Financial report passage...","year":2021,"page":42}
```

`id` is also accepted, and source fields can be supplied in a `metadata` object.
Use **corpus text**, never a file of questions, reference answers or qrels.

The PDF extraction export is itself compatible with the HF path, so both loader
implementations can be exercised against the same Adobe content:

```powershell
.venv/Scripts/python.exe -m finance_rag --device cpu build --loader hf --corpus artifacts/documents.jsonl --splitter structure --index artifacts/hf-structure
.venv/Scripts/python.exe -m finance_rag --device cpu build --loader hf --corpus artifacts/documents.jsonl --splitter semantic --index artifacts/hf-semantic
```

For a benchmark JSONL corpus, point `--corpus` at its downloaded corpus file.
A remote corpus dataset is supported with:

```powershell
.venv/Scripts/python.exe -m finance_rag build --loader hf --hf-repo ORGANIZATION/DATASET --subset CONFIG --split corpus --index artifacts/hf-remote
```

Replace those placeholders with an actual corpus dataset. QA-only datasets must
first be converted to their source-document corpus. Duplicate IDs are rejected.

## Search using either similarity backend

```powershell
.venv/Scripts/python.exe -m finance_rag --device cpu search "What was Adobe's subscription revenue in 2022?" --years 2022 --backend faiss --output artifacts/example-faiss.json
.venv/Scripts/python.exe -m finance_rag --device cpu search "What was Adobe's subscription revenue in 2022?" --years 2022 --backend cosine --output artifacts/example-cosine.json
```

Use `--years 2021 2022` for comparisons or omit the flag to search the entire
corpus. A year filter applies to **both** lexical and dense candidates before
fusion. The CLI does not silently infer a year restriction from the question.

Every hit includes text, report/page provenance and BM25, cosine, RRF and
CrossEncoder scores. A score can be null if that candidate was contributed only
by the other retriever. CrossEncoder scores are relevance scores, not calibrated
answer correctness probabilities. Returned timings exclude model/index startup.

Use `--mode bm25`, `--mode dense`, or `--no-rerank` for ablations. Even a BM25-only
ablation currently loads/encodes the query through the common search path, so its
reported time is not a pure lexical-engine microbenchmark.

## Evaluate retrieval without label leakage

Create a JSONL file of independently checked questions and relevant IDs, copied
from `chunks.jsonl`. Choose a single label level per evaluation for comparability:

```json
{"id":"q1","query":"What was subscription revenue in fiscal 2022?","years":[2022],"relevant_chunk_ids":["REPLACE_WITH_VERIFIED_CHUNK_ID"]}
```

Alternatively use `relevant_document_ids` for original input document-unit IDs.
For PDFs these are page-text/table IDs, not the whole PDF's filename. All IDs are
validated before querying. Duplicates in document-level rankings count once.

```powershell
.venv/Scripts/python.exe -m finance_rag --device cpu evaluate --questions evaluation/questions.jsonl --output artifacts/evaluation.json
.venv/Scripts/python.exe -m finance_rag --device cpu evaluate --questions evaluation/questions.jsonl --mode bm25 --no-rerank --output artifacts/bm25-evaluation.json
```

Reports Recall@10, Precision@10, HitRate@10, MRR@10, NDCG@10, median/p95 latency
and per-question results. These are binary-relevance metrics. They evaluate
retrieved evidence; they do not measure answer accuracy, metric extraction or
financial reasoning. Relevance labels are used **only** for scoring, never to
insert or reorder retrieved documents. Tune settings on development questions
and reserve independent questions for final evaluation.

The package returns retrieved evidence. Answer generation, arithmetic validation
and large-scale benchmark evaluation are separate work.

## References

- [FAISS cosine similarity via normalized inner product](https://github.com/facebookresearch/faiss/wiki/MetricType-and-distances)
- [Sentence Transformers model API](https://www.sbert.net/docs/package_reference/sentence_transformer/SentenceTransformer.html)
- [CrossEncoder API](https://www.sbert.net/docs/package_reference/cross_encoder/cross_encoder.html)
- [PyMuPDF extraction](https://pymupdf.readthedocs.io/en/latest/app1.html)
- [pdfplumber table extraction](https://github.com/jsvine/pdfplumber#extracting-tables)
- [Adobe financial reports](https://www.adobe.com/investor-relations/financial-documents.html)
