# Behavior, quirks, and limits

`pypdftomd` reconstructs Markdown deterministically from embedded PDF geometry on local CPU. Because it relies on geometry and typography heuristics rather than a neural layout model, a few deliberate behaviors can look surprising until you know the rule behind them.

## Warnings vs. completeness

`pypdftomd` is designed to **fail loud** when a page is unreliable:

- **Inline markers** (`<!-- extraction-warning: ... -->`, `<!-- extraction-confidence: ... -->`, `<!-- extraction: local-ocr ... -->`) are emitted at column 0 on affected pages.
- **Line-1 summary (`--include-summary`)** prepends `<!-- extraction-summary: pages_with_warnings=[...] warning_counts={...} -->`. On CLI runs, when any page carries a warning, the same summary is mirrored to `stderr` as `extraction-summary: ...` (retained even when `--quiet` is set).
- **Exit codes:** `0` succeeds even when warnings are present (unless `--fail-on-warning` is set, which writes outputs first and exits `3`). Hard failures exit `1`; invalid CLI arguments exit `2`.
- **Body-prose safety:** Source lines that happen to start with `<!-- Page`, `<!-- extraction`, or Markdown thematic breaks (`---`, `***`, `___`) are backslash-escaped on assembly (for example `\<!-- extraction-warning: ...`) so downstream parsers never confuse document prose with generated sentinels.
- **What a clean run does and does not prove:** Zero warnings means no font-decoding failure, OCR failure, worker crash, chart grid, or flagged unaligned numeric table was triggered. It does **not** guarantee that every borderless table or unstyled heading matches a human layout reading — visually spot-check critical pages with `--render-pages`.

## Common quirks and workarounds

### 1. Running headers and footers vanish after page 1

- **Cause:** On PDFs with 3 or more pages, `pypdftomd` suppresses margin-band lines (within 72 pt of the top or bottom edge in native unrotated coordinates) whose normalized text repeats on at least `max(3, floor(30% of pages))` distinct pages at a consistent vertical position (`stddev < 5%` of mean page text span). Explicit `Page N` / `Page N of M` folio labels and ligatures are normalized for matching, while lines shorter than 10 normalized characters or carrying structural prefixes (`#`, `- `, `* `, bullets, numbered items) are kept.
- **Symptom:** A repeated journal masthead, document title, or confidential footer appears on its **first occurrence** (lowest page number) and is omitted on later pages. On 1–2 page PDFs, repeated headers/footers are never suppressed. When extracting a slice with `--pages`, repetition is still scored across the full document so selected pages match their full-document output (causing a cold margin pre-pass).
- **Flag / warning:** Always enabled in native extraction; emits no warning.
- **Workaround:** Check page 1 (or the lowest page where the header appears) for the preserved first occurrence, or render pages with `--render-pages` if you need per-page margin stamps.

### 2. Numeric or borderless tables render as prose (`unaligned_table`)

- **Cause:** Table extraction is strongest on ruled frames, painted/shaded bands, booktabs rules, and cleanly aligned borderless runs. When a numeric/financial table fails column-track alignment or splits into separate side-by-side label and value columns, `pypdftomd` abstains from emitting a guessed grid rather than fabricating cell boundaries.
- **Symptom:** Rows appear as plain text or split label/value blocks instead of a GFM table, and the page emits `unaligned_table` (see [Warning keys](#warning-keys-warning_counts) below). `--analyze` also lists tabular pages (including financial/currency tables) in `tabular_pages_needing_visual_verification`. Tables reconstructed over chart-like vector marks emit `chart_grid_table` instead.
- **Workaround:** Render flagged pages for visual verification (`pypdftomd report.pdf --pages 4 --render-pages ./pages --dpi 300`), pass `--fail-on-warning` in pipelines that must halt on unverified tables, or route heavy borderless/multi-span tables to a neural table model such as Docling.

### 3. Headings do not promote, or disappear under `--fast`

- **Cause:** Heading tiers (`#`, `##`, `###`, ...) are clustered from document-wide font statistics (size tiers, bold/TeX-bold weight, numbered sequences, sidebar promotion) minus vetoes for figure/table captions, list items, TOC entries, and sentence-like prose fragments.
- **Symptom:** Documents where headings share the body font size and weight produce plain paragraphs; short bold lines that match caption or prose-fragment vetoes stay unpromoted. Passing `--fast` skips the document-wide font pre-pass, paragraph reflow, and heading classification.
- **Workaround:** Omit `--fast` when heading structure matters. For navigation on uniform-font PDFs, use `pypdftomd report.pdf --toc` to read the PDF's embedded outline directly.

### 4. Scanned PDFs error out instead of emitting warning-only Markdown

- **Cause:** When `--ocr-fallback` or `--force-ocr` is requested on a PDF whose selected pages have no recoverable embedded text and the chosen OCR backend is missing (`tesseract` binary not found, or `[ocr-rapid]` not installed), `pypdftomd` refuses to succeed with marker-only output.
- **Symptom:** On a pure scan with a missing OCR backend, extraction **fails with exit code `1`** rather than writing warning-only Markdown. On a **mixed PDF** where at least one page has recoverable embedded text, text-bearing pages are salvaged and un-OCRed pages emit `ocr_backend_unavailable` (see [Warning keys](#warning-keys-warning_counts); exit `0`, or exit `3` with `--fail-on-warning`). Note that `--analyze` also returns `verdict: mixed` when a mostly digital PDF has an image-only cover or divider page — inspect `pages_needing_ocr` and `reasons` to skip OCR on decorative covers.
- **Workaround:** Run `pypdftomd --check-ocr` (or `pypdftomd --check-ocr --ocr-engine rapid`) before batch OCR. For Tesseract, install the system `tesseract` executable (no extra Python package is needed; `pypdftomd[ocr-tesseract]` is an empty compatibility extra) or set `TESSERACT_CMD`. For RapidOCR, run `pip install "pypdftomd[ocr-rapid]"`.

### 5. Equations, superscripts/subscripts, and unmapped glyphs

- **Cause:** Baseline-shifted or flagged runs convert to Unicode superscripts/subscripts when they hold only digits and signs (`x²`, `10⁻⁶`, `H₂O`) and to `<sup>…</sup>` or `<sub>…</sub>` tags when they hold a letter (`V<sub>ref</sub>`), guarded against false conversion on mixed-size headings and normal prose. The tags appear in the Markdown only: table values returned by the table API or written to CSV carry the run's letters without them. Complex 2D math (stacked fractions, matrices, multi-line equations) is not converted to LaTeX, and Type3 or custom-encoded math fonts may lack `/ToUnicode` tables. TeX math glyphs that a PDF draws by glyph name (for example n-ary operators and size-suffixed delimiters) are recovered natively when `/ToUnicode` lacks them, but extensible delimiter pieces appear as separate Unicode pieces (such as `⎛`, `⎜`, `⎝`), not one assembled fence.
- **Symptom:** Affected pages emit `type3` or `unmapped_glyphs` (noting `\ufffd` replacement characters when native text is kept, or noting local OCR replacement when a broadly unmapped page is OCRed). `--analyze` reports all pages with unresolved glyphs in `unmapped_glyph_pages`, while only broadly unmapped pages (`> 5%` suspect characters or no readable words) enter `pages_needing_ocr`.
- **Workaround:** Inspect warned pages with `--render-pages --dpi 300` (or inspect `*_unmapped_fallback.png` when `--images-output` is set). Under `--ocr-fallback`, pages with isolated unmapped glyphs on readable prose/math stay native to avoid degrading clean text/math, while broadly unmapped or unsafe-Type3 pages route to local OCR automatically.

## Warning-marker glossary and sentinel formats

### Structural sentinels

| Sentinel | Meaning |
|---|---|
| `<!-- extraction-summary: pages_with_warnings=[2] warning_counts={unmapped_glyphs:1} -->` | Optional line-1 machine-readable summary (`--include-summary`); mirrored to `stderr` as `extraction-summary: ...` when any page has a warning (retained even under `--quiet`). |
| `<!-- Page N -->` | 1-indexed physical page header (omitted with `--plain`). |
| `---` | Page separator between pages (omitted with `--plain`). |

### Warning keys (`warning_counts`)

| Key | Inline sentinel format | In `failed_pages`? | Meaning |
|---|---|---|---|
| `type3` | `<!-- extraction-warning: Type3 font lacks ToUnicode mapping; local OCR required -->` | No | Page uses a Type3 font without a usable `/ToUnicode` map. |
| `unmapped_glyphs` | `<!-- extraction-warning: page contains {N} block(s) with unmapped glyphs (font lacks ToUnicode mapping; renderer shows �); equations/tables on this page may be corrupt — visually verify against the rendered page image -->` (on OCR-replaced pages, `renderer shows \ufffd` becomes `page replaced by local OCR`) | No | One or more text blocks contain unresolved glyphs; isolated unmapped glyphs on readable pages stay native under `--ocr-fallback`, while broadly unmapped pages route to OCR. |
| `chart_grid_table` | `<!-- extraction-warning: table reconstructed from chart-grid region; cell associations unreliable -->` | No | Table was built over chart-like vector marks. |
| `unaligned_table` | `<!-- extraction-warning: unaligned numeric table or split label/value columns detected; row associations may be de-synced — visually verify against the rendered page image -->` | No | Abstained numeric table or side-by-side split label/value columns detected; verify visually. |
| `low_confidence` | `<!-- extraction-confidence: low ({N}%) — scanned/low-quality page; visually verify ... -->` | No | Local OCR reported low recognition confidence. |
| `empty_ocr` | `<!-- extraction: local-ocr — empty OCR result; page image-only or unreadable; visually verify render -->` | No | Local OCR returned no readable text. |
| `ocr_timeout` | `<!-- extraction-warning: OCR timed out or failed on page {N}; embedded text retained (none if the page has no text layer) — retry with --workers 1 or re-run when the machine is idle -->` | Yes | Per-page OCR timed out or failed; embedded text (if any) was retained. |
| `ocr_page_render_failed` | `<!-- extraction-warning: OCR could not load or render page {N}; page content is incomplete; check the PDF and file access before retrying -->` | Yes | Page could not be loaded or rendered for OCR (or worker crashed during OCR). |
| `ocr_backend_unavailable` | `<!-- extraction-warning: OCR backend '{engine}' unavailable; page {N} not OCRed, embedded text retained; install the OCR backend to recover scanned/image content -->` | No | Requested OCR backend was unavailable on a salvaged mixed PDF. |
| `embedded_extraction_failed` | `<!-- extraction-warning: embedded text extraction failed on page {N}; page content is incomplete; retry extraction or enable OCR fallback -->` | Yes | Embedded text extraction failed or crashed for the page. |
| `table_detection_failed` | `<!-- extraction-warning: table detection failed on page {N}; prose-only output may omit table structure; retry extraction -->` | No | Table detection raised an error; prose-only fallback was retained. |
| `no_text_layer` | `<!-- extraction-warning: page {N} draws graphics or images but has no extractable text; its content is missing from this output — visually verify against the rendered page image or enable OCR fallback -->` | No | Page paints images, gradients or vector graphics but has no text. Dropped when `--ocr-fallback` recognizes text for the page. |
| `damaged_page` | `<!-- extraction-warning: damaged content on page {N}; its data is incomplete or unreadable in the file, so text, tables or images may be missing — visually verify against the rendered page image -->` | No | The page's content, or a form it draws, is missing, cut off or damaged in the file. A wrong checksum on whole data does not warn, and a page whose content needs more than 8 MiB to read and decode is not checked. The page may still hold partial text. |
| `layout_fallback` | `<!-- extraction-warning: layout analysis fell back on page {N}; text is kept in plainer form and reading order or structure may be degraded -->` | No | A layout stage failed and the page was written in plainer form. Not cached. |
| `hidden_text` | `<!-- extraction-warning: page {N} contains hidden, invisible, same-color, or covered text ({reasons}); text is retained — visually verify against the rendered page image -->` | No | Page contains invisible (`Tr=3` / alpha 0 beside visible text), white-on-white, same-color-as-background, or opaque-box-covered text. All text is retained; invisible-only OCR text layers stay quiet. |

For slow, hung, or worker-crashing PDFs, see [Troubleshooting hung or slow PDFs](troubleshooting-hung-pdfs.md).
