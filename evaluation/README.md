# Retrieval smoke cases

`adobe_smoke.jsonl` contains three manually source-checked subscription-revenue
questions, with relevant table document IDs from Adobe's FY2021, FY2022 and
FY2024 reports. Source PDF pages are 43, 40 and 42 respectively (1-based PDF
pages, not printed page labels). Reference amounts are in millions of dollars.

These cases check that the local extraction/index/search/evaluation path works.
They are **development smoke cases**, not a held-out benchmark or support for
historical CV metrics. The reference amounts are provided for human review;
the retrieval evaluator scores relevant IDs, not numeric answer extraction.

```powershell
.venv/Scripts/python.exe -m finance_rag --device cpu evaluate --questions evaluation/adobe_smoke.jsonl --output artifacts/adobe-smoke-evaluation.json
```

Document IDs depend on the extraction version and table ordering. Recheck labels
against `artifacts/documents.jsonl` if you regenerate the corpus with different
table extraction settings. Do not put this question/answer file in the corpus.
