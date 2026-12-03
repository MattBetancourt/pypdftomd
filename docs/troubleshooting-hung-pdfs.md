# Troubleshooting hung or slow PDFs

Complex or malformed PDFs can still run slowly, spike memory, or terminate a worker process during extraction. Here is how `pypdftomd` `0.4.4+` handles those cases, what `--analyze` tells you, and how to isolate and report a problem file.

## Built-in safeguards in 0.4.4+

`pypdftomd` bounds artwork inspection and recovers from worker crashes by default:

- Pages with dense tiled raster artwork (`> 500` image placement ops) skip embedded-image materialization during text reads, and font pre-pass reads never materialize embedded images. A single-pass artwork scanner caps both vector (`> 5000` fill/stroke ops) and image (`> 500` image ops) inspection.
- Cold CLI runs without `--quiet` print bounded-cadence progress lines to stderr (at most ~10 updates per phase, with a 4-page minimum stride for font scanning matching extraction chunks, plus a `0/total` start line for chunked extraction and OCR) for font scanning (`Scanning document fonts: (done/total pages)`, and `Scanning document fonts (pass 2): (done/total pages)` when a second layout pass runs), page extraction (`Extracting PDF: done/total pages`), OCR (`Running OCR: done/total pages`), and preflight analysis (`Analyzing PDF: page N (done/total assessed)`), leaving stdout pure Markdown or JSON. Cache hits emit no progress lines. Because pages run in 4-page worker chunks, a slow chunk pauses progress output until that chunk finishes.
- `--analyze` and `get_pdf_metadata(...)["extraction_assessment"]` include sorted 1-indexed `dense_vector_pages`, `dense_image_pages`, and `tabular_pages_needing_visual_verification` lists (`[]` when falling back to `pypdf`), and `--analyze` compresses `assessed_pages` into `--pages` range notation (e.g., `"1-93"`).
- If a parallel worker process dies mid-run (for example, from an OOM kill or native crash), `pypdftomd` keeps completed chunks and retries each unconfirmed page once in a fresh single-page subprocess. Any page that still terminates gets an `embedded_extraction_failed` or `ocr_page_render_failed` warning and is excluded from the cache. When at least one page survives with extractable text, output is written atomically, lost pages appear in `failed_pages` (`--json`) and `failed_pages=[...]` (stderr), and the CLI exits `0` by default or `3` with `--fail-on-warning`. In both `--json` and stderr, `failed_pages` lists all sorted 1-indexed pages carrying hard per-page failure warnings (`embedded_extraction_failed`, `ocr_page_render_failed`, or `ocr_timeout`), whether from a worker crash or an inline extraction/OCR failure. Temporary worker staging directories are cleaned up automatically. If zero pages survive, extraction raises an error and rolls back partial outputs.
- Total-failure errors include per-page warning counts when available, fatal CLI errors fall back to the exception class name if the error message is empty, and locked-PDF errors use a consistent prefix across modes.

### Cases that can still stall or lose pages

1. A page that crashes or triggers an OOM kill even inside its isolated single-page worker is still lost for that run (listed in `failed_pages`). If every selected page fails, extraction exits with an error and rolls back outputs.
2. Pages below the artwork caps (`5000` vector ops or `500` image ops) or with unusually dense layout geometry can still take seconds to tens of seconds each, pausing stderr progress between 4-page chunks.
3. Multi-page scanned PDFs routed through local Tesseract or RapidOCR can run for minutes depending on page count, DPI, and worker count.

## What `--analyze` does and does not tell you

Do not treat `--analyze` as a hang detector or runtime guarantee.

`--analyze` honors `--pages` (reporting range-compressed `assessed_pages` alongside `page_count`, `confidence`, `reasons`, and `tabular_pages_needing_visual_verification`, and printing bounded `Analyzing PDF` progress to stderr unless `--quiet`). Both `--analyze` and `get_pdf_metadata(...)["extraction_assessment"]` report `dense_vector_pages` (`> 5000` vector ops) and `dense_image_pages` (`> 500` image ops), so text-bearing pages with heavy artwork are visible during preflight. To locate target pages before extracting a large PDF, use `--toc` (embedded outline) or `--find QUERY` (text-layer search).

OCR routing (`verdict`, `pages_needing_ocr`, `reasons`) stays separate from artwork density. Those fields check whether pages lack usable embedded text, not how expensive a page is to render. A page with normal embedded text and thousands of tiled images will not appear in `pages_needing_ocr`, and a `text_based` verdict does not guarantee fast extraction.

## Workarounds for slow or crashing documents

- Check `--json` (`failed_pages`) and `--analyze` (`dense_vector_pages`, `dense_image_pages`) to see whether worker salvage already isolated specific failing pages or whether specific pages carry dense artwork. Pass `--fail-on-warning` if salvaged runs should exit `3` instead of `0`.
- Bisect the document with `--pages` (for example `--pages 1-15` vs. `--pages 16-31`, then a single page such as `--pages 30`) to extract healthy pages and pinpoint the slow or crashing page.
- Lower concurrency with `--workers 1` to cut peak memory use and surface deterministic per-page errors.
- Skip the whole-document font pre-pass with `--fast` to test whether a stall happens before page extraction starts (heading hierarchy inference is reduced under `--fast`).
- Pass `--no-cache` while diagnosing so timings, stderr progress lines, and warnings reflect a live run.

## Reporting a hung or crashing PDF

When opening a [GitHub issue](https://github.com/MattBetancourt/pypdftomd/issues), please include what you can without uploading private or unlicensed PDFs:

- Output of `pypdftomd --version`, `python --version`, and your OS.
- Exact CLI command and flags (`--pages`, `--workers`, `--fast`, `--images-output`, `--no-cache`, `--json`, `--fail-on-warning`, OCR flags).
- Offending 1-indexed page number(s) isolated via `--pages` or listed in `failed_pages`.
- Elapsed wall time (or timeout duration), exit code, and stderr output (`extraction-summary:`, `failed_pages=[...]`).
- Output of `pypdftomd <file.pdf> --analyze` (or `--pages <N> --analyze`), including `dense_vector_pages` and `dense_image_pages`.
- A link to a public PDF or a minimal single-page reproducer if the original file cannot be shared.
