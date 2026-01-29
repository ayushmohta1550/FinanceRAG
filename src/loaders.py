"""Two ingestion paths: actual PDFs, or a JSONL/Hugging Face corpus.

No query expansions, reference answers or relevance labels are indexed as documents.
"""

from pathlib import Path
from dataclasses import dataclass
from concurrent.futures import ProcessPoolExecutor, as_completed
import logging
import re
from typing import Iterator

from .schema import Document, stable_id

logger = logging.getLogger(__name__)


@dataclass
class _ExtractedTable:
    bbox: tuple
    values: list

    def extract(self):
        return self.values


def _pdf_metadata(path: Path) -> dict:
    match = re.search(r"(.+?)[_ -]((?:19|20)\d{2})[_ -]?(10K|10Q)?", path.stem, re.I)
    return {
        "source": str(path.resolve()),
        "filename": path.name,
        "title": path.stem,
        "company": match[1].replace("_", " ") if match else "",
        "year": int(match[2]) if match else None,
        "report_type": match[3].upper() if match and match[3] else "",
    }


def _cell(value) -> str:
    return re.sub(r"\s+", " ", str(value if value is not None else "")).replace("|", "\\|").strip()


def _markdown_table(rows) -> str:
    rows = [[_cell(cell) for cell in row] for row in rows if row and any(_cell(c) for c in row)]
    if not rows:
        return ""
    width = max(map(len, rows))
    rows = [row + [""] * (width - len(row)) for row in rows]
    lines = ["| " + " | ".join(row) + " |" for row in rows]
    lines.insert(1, "| " + " | ".join(["---"] * width) + " |")
    return "\n".join(lines)


class PDFDocumentLoader:
    """PyMuPDF text blocks + pdfplumber tables, with page-level source metadata.

    Table regions are removed from the text stream to avoid double indexing. A
    text-alignment table strategy is tried if ruled-table detection finds none.
    This is heuristic PDF extraction, not OCR or a financial statement validator.
    """

    def __init__(self, extract_tables: bool = True, table_strategy: str = "auto", workers: int = 1):
        if table_strategy not in {"auto", "lines", "text"}:
            raise ValueError("table_strategy must be auto, lines or text")
        self.extract_tables = extract_tables
        self.table_strategy = table_strategy
        if workers < 1:
            raise ValueError("workers must be positive")
        self.workers = workers

    def load(self, directory: Path, max_pages: int | None = None) -> list[Document]:
        import pymupdf
        import pdfplumber

        if max_pages is not None and max_pages < 1:
            raise ValueError("max_pages must be positive")
        paths = [directory] if directory.is_file() and directory.suffix.lower() == ".pdf" else sorted(directory.glob("*.pdf"))
        if not paths:
            raise ValueError(f"No PDFs found in {directory.resolve()}")
        if self.workers > 1 and len(paths) > 1:
            results = {}
            logger.info("Extracting %d PDFs with %d workers", len(paths), self.workers)
            with ProcessPoolExecutor(max_workers=min(self.workers, len(paths))) as pool:
                futures = {pool.submit(_load_pdf_file, path, max_pages, self.extract_tables, self.table_strategy): path for path in paths}
                for future in as_completed(futures):
                    path = futures[future]
                    results[path] = future.result()
                    logger.info("Completed %s (%d document units)", path.name, len(results[path]))
            return [doc for path in paths for doc in results[path]]
        documents = []
        for path in paths:
            logger.info("Extracting %s", path.name)
            with pymupdf.open(path) as pdf, pdfplumber.open(path) as tables_pdf:
                if pdf.needs_pass and not pdf.authenticate(""):
                    raise ValueError(f"PDF requires a password: {path}")
                for index, page in enumerate(pdf):
                    if max_pages is not None and index >= max_pages:
                        break
                    meta = {**_pdf_metadata(path), "page": index + 1, "loader": "pymupdf+pdfplumber"}
                    tables = self._tables(tables_pdf.pages[index]) if self.extract_tables else []
                    # Both libraries use top-left page coordinates. Crop offsets must
                    # be translated before testing word positions against table boxes.
                    crop_x, crop_y = page.cropbox_position
                    boxes = [table.bbox for table in tables]
                    if boxes:
                        lines: dict[tuple, list[str]] = {}
                        for word in page.get_text("words", sort=True):
                            x0, y0, x1, y1, text, block, line, *_ = word
                            cx, cy = (x0 + x1) / 2 + crop_x, (y0 + y1) / 2 + crop_y
                            if not any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for b in boxes):
                                lines.setdefault((block, line), []).append(text)
                        text = "\n".join(" ".join(words) for words in lines.values())
                    else:
                        blocks = page.get_text("blocks", sort=True)
                        text = "\n\n".join(b[4].strip() for b in blocks if b[6] == 0 and b[4].strip())
                    if text.strip():
                        documents.append(Document(stable_id(path.name, index, "text"), text.strip(), {**meta, "kind": "text"}))
                    for number, table in enumerate(tables):
                        text = _markdown_table(table.extract())
                        if text:
                            documents.append(Document(
                                stable_id(path.name, index, "table", number), text,
                                {**meta, "kind": "table", "table_index": number, "bbox": list(table.bbox)},
                            ))
                    tables_pdf.pages[index].close()
        if not documents:
            raise ValueError("PDFs contained no extractable text; scanned reports require OCR")
        return documents

    def _tables(self, page):
        settings = {"vertical_strategy": "lines", "horizontal_strategy": "lines"}
        if self.table_strategy == "text":
            settings = {"vertical_strategy": "text", "horizontal_strategy": "text"}
        found = page.find_tables(table_settings=settings)
        refined = []
        for table in found:
            # Adobe statements often have horizontal rules but no vertical rules.
            # Recover columns from repeated right-aligned numeric word positions
            # in that ruled region instead of treating the entire row as one cell.
            if max((len(row) for row in table.extract()), default=0) == 1:
                refined.extend(self._numeric_columns(page, table) or [table])
            else:
                refined.append(table)
        accepted = self._financial_tables(refined)
        if not accepted and self.table_strategy == "auto":
            found = page.find_tables(table_settings={"vertical_strategy": "text", "horizontal_strategy": "text"})
            accepted = self._financial_tables(found)
        return accepted

    @staticmethod
    def _financial_tables(found):
        # Reject tiny detections that are usually headings, rather than tables.
        accepted = []
        for table in found:
            rows = table.extract()
            if len(rows) < 3 or max((len(row) for row in rows), default=0) < 2:
                continue
            cells = [_cell(c) for row in rows for c in row if _cell(c)]
            numeric = sum(bool(re.fullmatch(r"[\s$€£¥(\-+]*\d[\d, .%()\-+]*", c)) for c in cells)
            # Text alignment alone also detects prose columns. Require financial
            # numeric content before removing the detected region from body text.
            if numeric >= 4 and numeric / max(len(cells), 1) >= 0.2:
                accepted.append(table)
        return accepted

    @staticmethod
    def _numeric_columns(page, table):
        words = page.crop(table.bbox).extract_words()
        numeric = [word for word in words if re.fullmatch(r"[$(\-+]*\d[\d,.()%\-+]*", word["text"])]
        groups = []
        for word in sorted(numeric, key=lambda word: word["x1"]):
            if groups and abs(word["x1"] - groups[-1][-1]["x1"]) <= 3:
                groups[-1].append(word)
            else:
                groups.append([word])
        groups = [group for group in groups if len(group) >= 3]
        if len(groups) < 2:
            return []
        right_edges = [sum(w["x1"] for w in group) / len(group) for group in groups]
        left_edges = [min(w["x0"] for w in group) for group in groups]
        boundaries = [table.bbox[0], max(table.bbox[0] + 1, left_edges[0] - 10)]
        boundaries += [(right_edges[i] + left_edges[i + 1]) / 2 for i in range(len(groups) - 1)]
        boundaries.append(table.bbox[2])
        if any(b <= a for a, b in zip(boundaries, boundaries[1:])):
            return []
        bbox = (table.bbox[0], max(page.bbox[1], table.bbox[1] - 28), table.bbox[2], table.bbox[3])
        candidates = page.crop(bbox).find_tables({
            "vertical_strategy": "explicit", "explicit_vertical_lines": boundaries,
            "horizontal_strategy": "text", "intersection_tolerance": 6,
        })
        return [_ExtractedTable(tuple(candidate.bbox), candidate.extract()) for candidate in candidates]


def _load_pdf_file(path, max_pages, extract_tables, table_strategy):
    """Picklable worker entry point for Windows multiprocessing."""
    return PDFDocumentLoader(extract_tables, table_strategy).load(path, max_pages)


class HFDataLoader:
    """Read a corpus JSONL file or a Hugging Face dataset corpus split.

    Supports _id/id, title, text plus optional source/page/year/company metadata.
    Unlike the legacy loader, query files are not required to ingest a corpus.
    """

    def __init__(self, cache_dir: Path | None = None):
        self.cache_dir = cache_dir or Path(__file__).resolve().parents[1] / ".cache/huggingface/datasets"

    def load(self, corpus_file: Path | None = None, hf_repo: str | None = None,
             subset: str | None = None, split: str = "corpus") -> list[Document]:
        from datasets import load_dataset

        if bool(corpus_file) == bool(hf_repo):
            raise ValueError("Provide exactly one of corpus_file or hf_repo")
        if corpus_file:
            if not corpus_file.is_file():
                raise FileNotFoundError(corpus_file)
            dataset = load_dataset("json", data_files=str(corpus_file), split="train", cache_dir=str(self.cache_dir))
        else:
            dataset = load_dataset(hf_repo, name=subset, split=split, cache_dir=str(self.cache_dir))
        documents = list(self._documents(dataset, str(corpus_file or hf_repo)))
        if not documents:
            raise ValueError("Corpus contains no nonempty documents")
        return documents

    @staticmethod
    def _documents(rows, source: str) -> Iterator[Document]:
        seen = set()
        for index, row in enumerate(rows):
            if "text" not in row:
                raise ValueError("HF corpus rows must contain a text field (QA-only datasets are not corpora)")
            text = row["text"]
            if not isinstance(text, str):
                raise ValueError(f"Corpus row {index} has a non-string text field")
            if not text.strip():
                continue
            doc_id = str(row.get("_id", row.get("id", index)))
            if doc_id in seen:
                raise ValueError(f"Duplicate corpus document ID: {doc_id}")
            seen.add(doc_id)
            metadata = dict(row.get("metadata") or {})
            metadata.update({k: row[k] for k in ("title", "source", "page", "year", "company", "kind") if row.get(k) is not None})
            metadata.setdefault("title", "")
            metadata.setdefault("source", source)
            metadata.setdefault("kind", "text")
            metadata["loader"] = "huggingface"
            yield Document(doc_id, text.strip(), metadata)
