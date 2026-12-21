# Troubleshooting hung or slow PDFs

Complex or malformed PDFs can still run slowly, spike memory, or terminate a worker process during extraction. Here is how `pypdftomd` handles those cases, what `--analyze` tells you, and how to isolate and report a problem file.

## Built-in safeguards

- **Bounded artwork scanning:** A single-pass scanner caps vector (`> 5000` fill/stroke ops) and image (`> 500` image ops) inspection; dense raster pages skip embedded-image materialization during text reads, and font pre-pass reads never materialize images.
- **Progress reporting:** Cold CLI runs (without `--quiet`) print bounded progress updates to `stderr` for font scanning, extraction, OCR, and `--analyze`, leaving `stdout` pure Markdown or JSON. Cache hits emit no progress; slow 4-page worker chunks pause updates until the chunk finishes.
- **Worker crash salvage:** If a parallel worker dies mid-run (e.g., OOM or native crash), completed chunks are kept and unconfirmed pages are retried once in an isolated single-page subprocess.
- **Failure reporting:** Pages that still fail receive `embedded_extraction_failed` or `ocr_page_render_failed`, skip caching, and appear in `failed_pages` (`--json` and `stderr`, alongside `ocr_timeout`). If at least one page survives, output writes atomically (exit `0`, or `3` with `--fail-on-warning`); if zero pages survive, partial outputs roll back and extraction exits `1`.

### Cases that can still stall or lose pages

1. Pages that crash or OOM even inside an isolated single-page worker are lost for that run (`failed_pages`).
2. Pages below the artwork caps or with dense layout geometry can still take seconds to tens of seconds each, pausing `stderr` progress between 4-page chunks.
3. Multi-page scanned PDFs routed through local Tesseract or RapidOCR can take minutes depending on page count, DPI, and worker count.

## What `--analyze` does and does not tell you

Do not treat `--analyze` as a hang detector or runtime guarantee.

`--analyze` honors `--pages` and `--workers` and (along with `get_pdf_metadata(...)["extraction_assessment"]`) reports sorted 1-indexed `dense_vector_pages` (`> 5000` vector ops), `dense_image_pages` (`> 500` image ops), and `tabular_pages_needing_visual_verification`, plus range-compressed `assessed_pages`, `page_count`, `confidence`, and `reasons`. To locate target pages on a large PDF before extracting, use `--toc` or `--find QUERY`.

OCR routing (`verdict`, `pages_needing_ocr`, `reasons`) is independent of artwork density: it checks whether pages lack usable embedded text, not render cost. A `text_based` verdict does not guarantee fast extraction.

## Workarounds for slow or crashing documents

- Check `--json` (`failed_pages`) and `--analyze` (`dense_vector_pages`, `dense_image_pages`) to pinpoint failing or artwork-heavy pages; pass `--fail-on-warning` to exit `3` on salvaged runs.
- Bisect with `--pages` (e.g. `--pages 1-15` vs. `--pages 16-31`, then a single page) to extract healthy pages and isolate the offender.
- Run with `--workers 1` to reduce peak memory and surface deterministic per-page errors (also applies to `--analyze`, `--metadata`, `--tables-output`, and `--render-page-images`).
- Pass `--fast` to skip the whole-document font pre-pass (omits heading classification) and test whether a stall happens before page extraction.
- Pass `--no-cache` while diagnosing so timings, progress lines, and warnings reflect a live run.

## Reporting a hung or crashing PDF

When opening a [GitHub issue](https://github.com/MattBetancourt/pypdftomd/issues), include what you can without uploading private or unlicensed PDFs:

- Output of `pypdftomd --version`, `python --version`, and your OS.
- Exact CLI command and flags, plus the isolated 1-indexed page number(s) or `failed_pages` list.
- Elapsed wall time (or timeout), exit code, and `stderr` output (`extraction-summary:`, `failed_pages=[...]`).
- Output of `pypdftomd <file.pdf> --analyze` (or `--pages <N> --analyze`).
- A link to a public PDF or a minimal single-page reproducer if the original file cannot be shared.
