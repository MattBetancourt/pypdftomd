# Changelog

User-facing changes and release history for pypdftomd.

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
