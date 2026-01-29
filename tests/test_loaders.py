import json
import pytest
from types import SimpleNamespace

from finance_rag.loaders import HFDataLoader, PDFDocumentLoader


def test_hf_jsonl_retains_document_ids_and_provenance(tmp_path):
    path = tmp_path / "corpus.jsonl"
    rows = [
        {"_id": "annual-1", "title": "Adobe 2021", "text": "Revenue was 100", "year": 2021, "page": 42},
        {"_id": "annual-2", "title": "Adobe 2022", "text": "Revenue was 120", "year": 2022, "page": 44},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    docs = HFDataLoader(tmp_path / "hf-cache").load(corpus_file=path)
    assert [d.id for d in docs] == ["annual-1", "annual-2"]
    assert docs[0].metadata["year"] == 2021 and docs[0].metadata["page"] == 42


def test_hf_duplicate_ids_rejected():
    with pytest.raises(ValueError, match="Duplicate"):
        list(HFDataLoader._documents([{"id": "same", "text": "a"}, {"id": "same", "text": "b"}], "test"))


def test_hf_does_not_treat_qa_rows_as_documents():
    with pytest.raises(ValueError, match="text field"):
        list(HFDataLoader._documents([{"question": "Revenue?", "answer": "100"}], "test"))


def test_contents_page_is_not_misclassified_as_financial_table():
    rows = [[f"Item {i}. Section title {i + 10}", ""] for i in range(6)]
    table = SimpleNamespace(rows=[SimpleNamespace(cells=[1, 2])] * len(rows), extract=lambda: rows)
    assert PDFDocumentLoader._financial_tables([table]) == []


def test_pdf_text_and_table_extraction(tmp_path):
    import pymupdf

    path = tmp_path / "Adobe_2021_10K.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((40, 40), "Adobe financial results and annual review")
        # A small ruled table with two numeric columns and four data rows.
        for x in [40, 200, 300, 400]:
            page.draw_line((x, 100), (x, 250))
        for y in range(100, 251, 30):
            page.draw_line((40, y), (400, y))
        for row, cells in enumerate([
            ["Metric", "2020", "2021"], ["Revenue", "100", "120"],
            ["Income", "20", "30"], ["Cash", "40", "50"], ["Assets", "60", "80"],
        ]):
            for x, value in zip([45, 205, 305], cells):
                page.insert_text((x, 120 + 30 * row), value)
        pdf.save(path)
    docs = PDFDocumentLoader(table_strategy="lines").load(tmp_path)
    tables = [d for d in docs if d.metadata["kind"] == "table"]
    texts = [d for d in docs if d.metadata["kind"] == "text"]
    assert len(tables) == 1
    assert "Revenue" in tables[0].text and "120" in tables[0].text
    assert "120" not in " ".join(d.text for d in texts)
    assert all(d.metadata["year"] == 2021 and d.metadata["page"] == 1 for d in docs)
    assert "Adobe financial" in texts[0].text
    plain = PDFDocumentLoader(extract_tables=False).load(tmp_path)
    assert all(d.metadata["kind"] == "text" for d in plain)
    assert "120" in plain[0].text


def test_horizontal_rule_table_recovers_numeric_columns(tmp_path):
    import pymupdf

    path = tmp_path / "Adobe_2022_10K.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        for y in range(100, 251, 30):
            page.draw_line((40, y), (400, y))
        for row, cells in enumerate([
            ["Metric", "2021", "2022"], ["Revenue", "100", "120"],
            ["Income", "20", "30"], ["Cash", "40", "50"], ["Assets", "60", "80"],
        ]):
            page.insert_text((45, 120 + row * 30), cells[0])
            for right, text in zip([255, 355], cells[1:]):
                page.insert_textbox((right - 50, 105 + row * 30, right, 130 + row * 30), text, align=2)
        pdf.save(path)
    docs = PDFDocumentLoader().load(path)
    tables = [doc for doc in docs if doc.metadata["kind"] == "table"]
    assert len(tables) == 1
    assert "Revenue" in tables[0].text
    assert "| 100 | 120 |" in tables[0].text
