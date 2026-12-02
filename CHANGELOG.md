# Changelog

User-facing changes and release history for pypdftomd.

## 0.4.4 - 2026-12-02

- Salvage surviving pages when a parallel worker process dies mid-run. Keep
  completed chunks, retry each unconfirmed page once in an isolated single-page
  worker, and mark pages that still crash with `embedded_extraction_failed` or
  `ocr_page_render_failed` warnings. Lost pages appear under `failed_pages` in
  `--json` output and stderr summaries; degraded runs skip the cache and exit
  `3` when `--fail-on-warning` is set.
- Skip materializing embedded images during font pre-pass reads and during
  text reads on pages with dense tiled raster artwork (`> 500` image ops),
  preventing multi-minute hangs on complex visual PDFs.
- Report sorted 1-indexed `dense_vector_pages` (`> 5000` vector ops) and
  `dense_image_pages` (`> 500` image ops) in `--analyze` output and
  `get_pdf_metadata(...)["extraction_assessment"]` without changing OCR routing.
- Print throttled progress lines to stderr during cold CLI runs (font
  scanning, page extraction, and OCR) unless `--quiet` is passed, leaving
  stdout as Markdown or JSON.
- Speed up `--analyze` by sharing a single page read, capping glyph replay on
  large streams, and assessing only the pages selected by `--pages`. Also
  include `page_count` in `--analyze` JSON output.
- Fix CLI and Python API option parity, shorten `--help` output, reduce
  unnecessary Markdown escaping, strip stray zero-width spaces, and refine
  rule-band table header detection.
- Improve error reporting: include per-page warning counts on total failure,
  fall back to the exception class name when an error message is empty, and
  use consistent prefixes for locked-PDF errors.
- Add a [troubleshooting guide for slow, hung, or crashing PDFs](https://github.com/MattBetancourt/pypdftomd/blob/main/docs/troubleshooting-hung-pdfs.md)
  and update `skills/pypdftomd/SKILL.md` with dense-artwork inspection and
  `failed_pages` recovery steps.

## 0.4.1 - 2026-12-02

- Refresh PyPI and GitHub presentation: add an above-the-fold Quickstart,
  include the `Models / Runtime` column in the benchmark comparison table,
  replace the raw Mermaid block with a PyPI-compatible text pipeline diagram,
  and ensure all README links are absolute.
- Update PyPI package metadata (`description`, `keywords`, `classifiers`, and
  `[project.urls]`, including the verified `pypdftomd-bench` repository link).
- Add repository community health and hygiene files (`CODE_OF_CONDUCT.md`,
  feature request and issue chooser templates, `.gitignore`, `.gitattributes`),
  and document `--tables-output` in `skills/pypdftomd/SKILL.md` compatibility.
- No extraction-pipeline or CLI behavior changes from `0.4.0`.

## 0.4.0 - 2026-12-01

- Publish as `pypdftomd` on PyPI and GitHub Releases for Python 3.12 and later,
  with bounded runtime dependency ranges and headless OpenCV (`opencv-python-headless`)
  for `[ocr-rapid]`.
- Update runtime dependencies: `Pillow` (`12.2.0` -> `13.0.0`) and `pypdf`
  (`6.12.1` -> `6.21.4`).
- Install the `pypdftomd` skill (`skills/pypdftomd/`, MIT-licensed) in coding
  agents via `gh skill` or `npx skills`.
- Process multiple PDFs and directories, including recursive directory trees,
  with per-document reports or aggregate JSON output.
- Use `--fail-on-warning`, `--quiet`, and `--version` for scripted workflows.
  Batch processing continues after a document fails and reports failures through
  its exit status.
- Check OCR backend availability with `--check-ocr`, configure the Tesseract
  timeout, and control result caching with `--cache-dir` or `--no-cache`
  (`PYPDFTOMD_CACHE_DIR`).
