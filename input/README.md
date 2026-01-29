# Adobe annual-report corpus

Ten official Adobe Form 10-K PDFs, fiscal years 2015-2024, downloaded from Adobe
Investor Relations. Filenames use the fiscal year, not the filing date.

The official archive is https://www.adobe.com/investor-relations/financial-documents.html.
Each PDF's source URL is recorded in `manifest.json` together with its SHA-256,
byte size and page count. This is a custom single-company corpus, not the complete
FinanceBench benchmark or a labeled evaluation dataset.

Run `python -m finance_rag extract` from an installed FinanceRAG environment to
produce page-text and table document units under `artifacts/`.
