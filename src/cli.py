"""CLI entry points for extraction, indexing, search and reproducible evaluation."""

import argparse
from dataclasses import asdict
import json
import logging
import os
from pathlib import Path
import sys

from .config import PipelineConfig
from .loaders import HFDataLoader, PDFDocumentLoader
from .pipeline import FinancialRAG, build_index, sha256_file
from .schema import Document, read_jsonl, write_jsonl

ROOT = Path(__file__).resolve().parents[1]


def _json_write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def _pdf_options(parser):
    parser.add_argument("--input", type=Path, default=ROOT / "input", help="PDF directory")
    parser.add_argument("--documents", type=Path, default=ROOT / "artifacts/documents.jsonl", help="Extracted document cache")
    parser.add_argument("--max-pages", type=int, help="Limit pages PER PDF for smoke tests")
    parser.add_argument("--no-tables", action="store_true", help="Use PyMuPDF text extraction only")
    parser.add_argument("--table-strategy", choices=["auto", "lines", "text"], default="auto")
    parser.add_argument("--pdf-workers", type=int, default=2, help="Parallel PDF extraction processes")


def parser():
    root = argparse.ArgumentParser(description="Financial hybrid retrieval: BM25 + cosine/FAISS + CrossEncoder")
    root.add_argument("--device", default=None, help="cpu or cuda; auto-detect when omitted")
    root.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 1), help="CPU PyTorch/FAISS threads (at most 8 by default)")
    root.add_argument("--cache-dir", type=Path, default=ROOT / ".cache/huggingface")
    sub = root.add_subparsers(dest="command", required=True)
    extract = sub.add_parser("extract", help="Extract PDF text and tables to corpus JSONL")
    _pdf_options(extract)
    build = sub.add_parser("build", help="Create a fresh persistent retrieval index")
    _pdf_options(build)
    build.add_argument("--loader", choices=["pdf", "hf"], default="pdf")
    build.add_argument("--corpus", type=Path, help="Corpus JSONL for HFDataLoader")
    build.add_argument("--hf-repo", help="Hugging Face dataset ID, instead of --corpus")
    build.add_argument("--subset", help="Hugging Face dataset configuration")
    build.add_argument("--split", default="corpus", help="Hugging Face corpus split")
    build.add_argument("--index", type=Path, default=ROOT / "artifacts/semantic")
    defaults = PipelineConfig()
    build.add_argument("--splitter", choices=["structure", "semantic"], default=defaults.splitter)
    for field in ("chunk_size", "chunk_overlap", "candidate_k", "rerank_k", "top_k", "rrf_constant", "batch_size"):
        build.add_argument("--" + field.replace("_", "-"), type=int, default=getattr(defaults, field))
    build.add_argument("--semantic-threshold", type=float, default=defaults.semantic_threshold)
    build.add_argument("--embedding-model", default=defaults.embedding_model)
    build.add_argument("--reranker-model", default=defaults.reranker_model)
    build.add_argument("--query-prefix", default=defaults.query_prefix,
                       help="BGE search instruction; pass an empty string for models that do not use it")
    search = sub.add_parser("search", help="Return top-10 evidence chunks with page citations")
    search.add_argument("query")
    evaluate = sub.add_parser("evaluate", help="Evaluate against independently supplied relevance labels")
    evaluate.add_argument("--questions", type=Path, required=True, help="Labeled question JSONL")
    for command in (search, evaluate):
        command.add_argument("--index", type=Path, default=ROOT / "artifacts/semantic")
        command.add_argument("--backend", choices=["faiss", "cosine"], default="faiss")
        command.add_argument("--mode", choices=["hybrid", "bm25", "dense"], default="hybrid")
        command.add_argument("--no-rerank", action="store_true", help="Ablation: return fusion ranking")
        command.add_argument("--output", type=Path, help="Save the full JSON response")
    search.add_argument("--years", type=int, nargs="+", help="Restrict retrieval to fiscal years")
    search.add_argument("--top-k", type=int, default=None, help="Override saved top-k (default 10)")
    return root


def extract_documents(args):
    files = sorted(args.input.glob("*.pdf"))
    if not files:
        raise ValueError(f"No PDFs found in {args.input}")
    provenance = {
        "loader": "pymupdf+pdfplumber", "loader_version": 3, "max_pages_per_pdf": args.max_pages,
        "extract_tables": not args.no_tables, "table_strategy": args.table_strategy,
        "sources": {str(p.resolve()): sha256_file(p) for p in files},
    }
    cache_manifest = args.documents.with_suffix(".meta.json")
    if args.documents.is_file() and cache_manifest.is_file():
        cached = json.loads(cache_manifest.read_text(encoding="utf-8"))
        if cached.get("provenance") == provenance and cached.get("sha256") == sha256_file(args.documents):
            logging.info("Reusing verified extraction cache: %s", args.documents)
            return read_jsonl(args.documents, Document), provenance
    documents = PDFDocumentLoader(not args.no_tables, args.table_strategy, args.pdf_workers).load(args.input, args.max_pages)
    write_jsonl(args.documents, documents)
    _json_write(cache_manifest, {"provenance": provenance, "sha256": sha256_file(args.documents),
                               "documents": len(documents)})
    return documents, provenance


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parser().parse_args(argv)
    if args.threads < 1:
        raise SystemExit("--threads must be positive")
    os.environ.setdefault("HF_HOME", str(args.cache_dir.resolve()))
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("faiss.loader").setLevel(logging.WARNING)
    try:
        if args.command == "extract":
            documents, _ = extract_documents(args)
            print(json.dumps({"document_units": len(documents),
                              "tables": sum(d.metadata.get("kind") == "table" for d in documents),
                              "output": str(args.documents.resolve())}, indent=2))
            return
        import torch
        import faiss
        torch.set_num_threads(args.threads)
        faiss.omp_set_num_threads(args.threads)
        if args.command == "build":
            if args.index.exists() and any(args.index.iterdir()):
                raise ValueError(f"Index directory is not empty: {args.index}; choose a new --index path")
            config = PipelineConfig(**{key: getattr(args, key) for key in asdict(PipelineConfig())})
            if args.loader == "pdf":
                if args.corpus or args.hf_repo:
                    raise ValueError("--corpus and --hf-repo require --loader hf")
                documents, provenance = extract_documents(args)
            else:
                documents = HFDataLoader(args.cache_dir / "datasets").load(args.corpus, args.hf_repo, args.subset, args.split)
                provenance = {"loader": "huggingface", "corpus": str(args.corpus) if args.corpus else None,
                              "hf_repo": args.hf_repo, "subset": args.subset, "split": args.split}
                if args.corpus:
                    provenance["corpus_sha256"] = sha256_file(args.corpus)
            manifest = build_index(documents, args.index, config, args.device, provenance)
            print(json.dumps(manifest, indent=2))
            return
        pipeline = FinancialRAG(args.index, args.device, load_reranker=not args.no_rerank)
        if args.command == "search":
            response = pipeline.search(args.query, args.backend, args.years, args.top_k,
                                       not args.no_rerank, args.mode)
        else:
            from .evaluation import evaluate
            response = evaluate(pipeline, args.questions, args.backend, args.mode, not args.no_rerank)
        if args.output:
            _json_write(args.output, response)
        print(json.dumps(response, indent=2, ensure_ascii=False))
    except (ValueError, FileNotFoundError) as error:
        raise SystemExit(str(error)) from error
