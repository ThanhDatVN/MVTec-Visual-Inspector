# Server results, 08 December 2026

- [PDF, six pages](pdf/mvtec-server-results-20261208.pdf): scored result, comparison with v1/v6, recipe diagram, limitations, leaderboard gaps and next work.
- [Editable Word report](docx/mvtec-server-results-20261208.docx): the same report with native tables, headings and hyperlinks.
- [Standalone interactive HTML](html/mvtec-server-results-20261208.html): open locally in a browser; choose metric/split and inspect current score and delta from v6. All figures are embedded and no external assets are required.

The artifacts contain authored metric-only figures. No dataset pixels, private GT, vendor weights or prediction archive are included.

[Source report](../reports/61-ungated-server-results.md), [analysis and provenance](../reports/studies/ad2-server/ungated-20261208/analysis.json), [visual verification](../reports/studies/ad2-server/ungated-20261208/document-verification.json), [post-server research plan](../docs/34-post-server-results-and-next-work.md).

The builder is `scripts/server_results_report.py` and uses the committed aggregate snapshot for reproducibility. PDF rendering uses headless LibreOffice with a dedicated temporary profile; every final page was rendered with PyMuPDF and visually inspected. Runtime-only dependencies and render previews remain in the ignored `artifacts/` directory.
