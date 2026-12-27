# pypdftomd

Local-first Python library and CLI for converting PDFs into layout-aware Markdown.

[![PyPI](https://img.shields.io/pypi/v/pypdftomd?style=flat-square&color=334155)](https://pypi.org/project/pypdftomd/)
[![GitHub Release](https://img.shields.io/github/v/release/MattBetancourt/pypdftomd?style=flat-square&color=334155)](https://github.com/MattBetancourt/pypdftomd/releases)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-1e293b?style=flat-square&logo=python&logoColor=cbd5e1)](https://www.python.org/downloads/)
[![License: AGPL-3.0-or-later](https://img.shields.io/badge/license-AGPL--3.0--or--later-475569?style=flat-square)](https://github.com/MattBetancourt/pypdftomd/blob/main/LICENSE)
[![Packaging CI](https://img.shields.io/github/actions/workflow/status/MattBetancourt/pypdftomd/ci.yml?style=flat-square&label=ci&branch=main)](https://github.com/MattBetancourt/pypdftomd/actions/workflows/ci.yml)

[Quickstart](#quickstart) · [Benchmarks](#benchmarks-and-trade-offs) · [Architecture](#architecture) · [Output](#what-the-output-looks-like) · [Install](#install) · [Agent skill](#coding-agent-skill) · [Usage](#usage) · [Limitations](#limitations) · [Changelog](https://github.com/MattBetancourt/pypdftomd/blob/main/CHANGELOG.md) · [Contributing](#contributing-and-security) · [License](#license)

## Overview

pypdftomd converts digital PDFs into structured Markdown on local CPU using deterministic PyMuPDF geometry, built for RAG ingestion and privacy-sensitive document pipelines.

- pypdftomd reconstructs multi-column reading order, headings, lists, and tables directly from embedded PDF geometry without external APIs, GPUs, or neural layout models.
- Inline `<!-- extraction-warning: ... -->` HTML comments and CLI `stderr` summaries flag pages where Type3 fonts, unmapped glyphs, chart grids, unaligned numeric tables, or OCR failures make content unreliable.
- External HTTP(S) PDF annotations carry over as Markdown links, baseline-shifted superscripts and subscripts decode to Unicode (digits and signs) or to `<sup>` and `<sub>` tags (runs with letters), and TeX/AMS math font families are handled natively.
- The `--analyze` flag inspects page text quality and `--metadata` checks encryption and font risk up front, with selective whole-page OCR fallback via local Tesseract or RapidOCR.

## Quickstart

Requires Python 3.12 or newer.

```sh
# Run without installing permanently
uvx pypdftomd report.pdf

# Or install the CLI and Python library with pip
pip install pypdftomd
```

```python
from pathlib import Path
from pypdftomd import extract_text_from_pdf

markdown = extract_text_from_pdf(Path("report.pdf"))
```

## Benchmarks and trade-offs

Quality scores on the full 200-document [OpenDataLoader benchmark](https://github.com/opendataloader-project/opendataloader-bench) (`200` NID, `42` TEDS, `107` MHS; zero missing predictions; `0` to `1`, higher is better; column leaders in bold), measured on `0.4.0` (see [pypdftomd-bench](https://github.com/MattBetancourt/pypdftomd-bench) for pinned reproduction commits). These are quality scores only; runtime and memory depend on document layout and worker count.

| Extractor | Models / Runtime | Overall | NID | NID-S | TEDS | TEDS-S | MHS | MHS-S |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **pypdftomd 0.4.0** | None (text-layer, PyMuPDF) | **0.902** | **0.926** | **0.928** | 0.845 | 0.861 | **0.850** | **0.913** |
| Docling 2.155.0 | Heron + TableFormer + RapidOCR (CPU) | 0.892 | 0.906 | 0.859 | **0.925** | **0.944** | 0.830 | 0.905 |
| Liteparse 2.21.5 | None (text-layer, PDFium) | 0.891 | 0.918 | 0.922 | 0.823 | 0.841 | 0.838 | 0.901 |
| OpenDataLoader hybrid 2.5.24 | JRE + Docling + EasyOCR (CPU) | 0.880 | 0.920 | 0.910 | 0.676 | 0.911 | 0.823 | 0.888 |
| pdf-inspector 1.27.0 | None (text-layer, Rust) | 0.870 | 0.911 | 0.901 | 0.800 | 0.842 | 0.777 | 0.859 |
| OpenDataLoader plain 2.5.24 | None (JRE rules) | 0.843 | 0.913 | 0.917 | 0.483 | 0.506 | 0.757 | 0.837 |

<details>
<summary>Benchmark pins, metric definitions, and peer settings</summary>

- Corpus and evaluator pins: `opendataloader-bench` commit `7af1d8f4d0c09f51ea1a5c6ba5f66e993286d109`, evaluator digest `99c22bd79c2fe4ada21c86c57f4ddc174a8c862f59a41f7d6635d31ce7a22942`. Full-corpus rows cover the same 200 PDFs with zero missing predictions (`200` NID/NID-S, `42` reference-table TEDS/TEDS-S, `107` MHS/MHS-S).
- pypdftomd 0.4.0 configuration: `ocr_fallback=False`, `cache_dir=None`, `page_breaks=False`, `workers=1` on PyMuPDF 2.2 (verified 2026-12-02 on the full 200-PDF corpus with zero byte diffs across repeated runs; 1 false table). Peer rows use pinned releases from a frozen peer comparison under their recorded extraction settings (including model and OCR differences where enabled) to compare as-run output quality.
- Metrics (0 to 1, higher is better): Overall is the per-document mean of available NID, TEDS, and MHS scores averaged across all 200 documents (not the mean of the three column means). NID measures normalized text sequence similarity across the full Markdown output, and NID-S measures the same comparison after removing tables. TEDS measures table structure and cell text similarity, and TEDS-S measures table structure without cell text. MHS measures heading and content grouping similarity, and MHS-S measures that grouping structure without text; the evaluator treats all heading levels (`#`, `##`, etc.) as equivalent.
- Partial and separate peer runs (not ranked above): Marker 2.0.0 was evaluated only on a 68-document hard subset (42 TEDS, 36 MHS) and cannot be ranked against full-corpus rows. PyMuPDF4LLM 2.1 was evaluated separately in a pairwise 200-document comparison against an earlier baseline on the same corpus and evaluator and was not rerun on 0.4.0.
- Peer settings: Docling (`DocumentConverter().convert(...).document.export_to_markdown()`, native text plus conditional OCR) and OpenDataLoader hybrid (`hybrid='docling-fast'` with Docling 2.155.0 CPU backend, 97/200 routed) ran on CPU with layout and table models. Liteparse (`ocr` off, `extract_links` false), pdf-inspector, and OpenDataLoader plain (`table_method='cluster'`) ran rule-based extraction without models.

</details>

### When to use pypdftomd

| Workload | Recommended path |
|---|---|
| Digital reports, papers, and multi-column PDFs | Default native mode (`pypdftomd report.pdf -o report.md`) |
| Unknown or mixed digital/scanned batches | Preflight with `--analyze`, then extract with `--ocr-fallback` |
| High-throughput text and tables without heading reflow | Fast mode (`--fast`) |
| Heavy borderless/multi-span tables or degraded scans | Consider neural layout models such as Docling |

pypdftomd leads all full-corpus peers on Overall (0.902 vs. Docling 0.892), text reading order (`NID`/`NID-S`), and heading grouping (`MHS`/`MHS-S`) using CPU geometry alone, without neural layout models, weight downloads, or a GPU. Preserving native HTTP(S) links as `[label](<url>)` carries a small measured NID cost because the evaluator counts link syntax as text difference, a trade-off accepted for link fidelity.

Docling 2.155.0 leads on table structure (TEDS 0.925 vs. 0.845), and OpenDataLoader hybrid also edges ahead on `TEDS-S`. Neural table models outperform rule-based grids on borderless, multi-span, and tight-gutter layouts. Region-level OCR and semantic heading models also outperform whole-page OCR fallback and font-tier heuristics on scanned pages and unstyled headings.

Rerun every score above from pinned versions with the [benchmark reproduction repository](https://github.com/MattBetancourt/pypdftomd-bench) (verified at commit [`945b64b`](https://github.com/MattBetancourt/pypdftomd-bench/commit/945b64be450806366b95822d571d1564b4b2d1e3); pinned dependencies and evaluation scripts, without redistributing third-party corpus PDFs).

## Architecture

Each page runs through a region-first pipeline so tables, figures, equations, and prose claim words exclusively before Markdown assembly:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/MattBetancourt/pypdftomd/main/docs/assets/architecture-pipeline-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/MattBetancourt/pypdftomd/main/docs/assets/architecture-pipeline-light.svg">
  <img alt="pypdftomd region-first architecture pipeline: Preflight and Page Selection, Single-Pass Geometry, Region Typing, Exclusive Word Ownership, Region Interpretation, Reading-Order Flow and Emission, with an opt-in --ocr-fallback branch to Local OCR Merge." src="https://raw.githubusercontent.com/MattBetancourt/pypdftomd/main/docs/assets/architecture-pipeline-light.svg" width="100%">
</picture>

| Element | Mechanism |
|---|---|
| Headings | Document-wide font-tier clustering with bold/TeX-bold detection, numbered-sequence and sidebar promotion, and heading vetoes for captions, lists, TOC entries, and prose fragments. |
| Multi-column reading order | Recursive layout cuts (`GUTTER_EM` gutters), column splitting with untouched-order preservation, and unified reading-order flow across regions. |
| Tables | Stroked frames, painted fill/shading rules, booktabs rule bands, and aligned borderless runs; one page analysis feeds both inline GFM tables and CSV/bbox exports. |
| Math and scripts | Detection of TeX/AMS/Symbol math fonts (Computer Modern and Latin Modern `cmmi`/`cmsy`/`cmex` and `lmmi`/`lmsy`/`lmex`, NewTX/TX and PX `txmi`/`txsy`/`txex` and `pxmi`/`pxsy`/`pxex`, AMS `msam`/`msbm`, Euler `eufm`/`eusm`, `rsfs`, `esint`, `texcm`, and fonts named `math`, `symbol` or `standardsyml`), recovery of glyph-named TeX math symbols and Adobe private-use extensible math pieces, remapping of malformed `TeXCMMathsSymbols` operators, and conversion of baseline-shifted or flagged runs to Unicode superscripts/subscripts when they hold digits and signs, or to `<sup>`/`<sub>` tags when they hold letters. |
| Native links | External HTTP(S) PDF link annotations mapped onto decoded word spans as Markdown `[label](<url>)` links. |
| Running furniture | Suppression of 3+-page repeating margin headers and footers at consistent vertical positions while preserving the first occurrence. |
| Figures and vector art | Filtering of raster icons smaller than 30 units, bounded vector-path inspection so complex drawings do not stall text extraction, and cropped PNG exports for clustered dense vector figures when `--images-output` is set. |

## What the output looks like

With `--include-summary`, line 1 records a machine-readable verdict alongside 1-indexed page markers, inline GFM tables, preserved links, sub/superscripts, and page warnings:

```markdown
<!-- extraction-summary: pages_with_warnings=[2] warning_counts={unmapped_glyphs:1} -->

<!-- Page 1 -->

## Quarterly Summary

Revenue rose 12 percent under the [Q4 filing](<https://example.com/q4>) with variance σ² ≤ 0.04 across sites

| Region | Units | Margin |
| --- | --- | --- |
| North | 1,420 | 31.4% |
| South | 1,185 | 28.9% |

---

<!-- Page 2 -->

<!-- extraction-warning: page contains 1 block(s) with unmapped glyphs (font lacks ToUnicode mapping; renderer shows �); equations/tables on this page may be corrupt — visually verify against the rendered page image -->

Appendix notes with partial glyph decoding.
```

See the [warning-key glossary](https://github.com/MattBetancourt/pypdftomd/blob/main/docs/behavior-and-limits.md#warning-keys-warning_counts) for all 15 `warning_counts` keys, inline sentinel formats, and `failed_pages` semantics.

## Install

Published on [PyPI](https://pypi.org/project/pypdftomd/) and [GitHub Releases](https://github.com/MattBetancourt/pypdftomd/releases).

For a persistent global CLI install with [uv](https://docs.astral.sh/uv/getting-started/installation/), or to include an optional local OCR backend:

```sh
# Global CLI install
uv tool install pypdftomd

# Ephemeral run with local Tesseract OCR (uses system `tesseract` binary directly)
uvx pypdftomd report.pdf --ocr-fallback

# Optional RapidOCR extra via pip (`[ocr-tesseract]` is an empty compatibility extra)
pip install "pypdftomd[ocr-rapid]"
```

If `pypdftomd` is not on your `PATH` after `uv tool install`, run `uv tool update-shell` and restart your shell.

<details>
<summary>GitHub Releases wheel fallback, source checkout, and OCR prerequisites</summary>

- Download `pypdftomd-<version>-py3-none-any.whl` from [GitHub Releases](https://github.com/MattBetancourt/pypdftomd/releases) and install it with `pip install ./pypdftomd-<version>-py3-none-any.whl` or `uv tool install --python 3.12 <wheel-url>`.
- From a source checkout, run `pip install .` (or `pip install ".[ocr-rapid]"` for RapidOCR).
- The base package depends only on `PyMuPDF` and `Pillow` (no `pypdf`).
- Tesseract support calls the system `tesseract` binary directly via subprocess with no extra Python packages (`[ocr-tesseract]` is kept as an empty compatibility extra). Make sure `tesseract` is on `PATH` or set `TESSERACT_CMD`.
- Installing `pypdftomd[ocr-rapid]` pulls in `rapidocr` and `opencv-python-headless` (`onnxruntime` already comes with PyMuPDF) for detection-first PP-OCRv6, which works well on photo pages or sparse captions and is weaker on dense equations.

</details>

### Coding agent skill

Install the [pypdftomd skill](https://github.com/MattBetancourt/pypdftomd/blob/main/skills/pypdftomd/SKILL.md) in any coding agent that supports the [Agent Skills format](https://agentskills.io/specification):

```sh
gh skill install MattBetancourt/pypdftomd pypdftomd
npx skills add MattBetancourt/pypdftomd --skill pypdftomd
```

For a manual install, copy the `skills/pypdftomd` folder into your agent's skill directory (`.agents/skills/` in the project for Codex, or `.claude/skills/` for Claude Code), or print the version-matched bundled copy directly with `pypdftomd --skill`. Make sure `pypdftomd` (or `uvx pypdftomd`) is runnable in the environment the agent uses to run commands.

Try asking your agent: "Use the pypdftomd skill to convert pages 3-7 of `report.pdf` to `report.md`."

## Usage

### CLI

```sh
# Extract Markdown to stdout or a file
pypdftomd report.pdf
pypdftomd report.pdf -o report.md

# Select pages, tune workers, and enable selective OCR fallback
pypdftomd report.pdf --pages 1-5 --workers 2 --ocr-fallback -o report.md

# Process a directory tree, or emit structured reports for several PDFs
pypdftomd ./incoming --recursive --output-dir ./reports
pypdftomd first.pdf second.pdf --json

# Check the selected local OCR backend before processing
pypdftomd --check-ocr --ocr-engine rapid

# Export images, contact sheet, and CSV tables in one run
pypdftomd report.pdf --images-output ./images --contact-sheet sheet.png --tables-output ./tables -o report.md
```

Common flags:

| Flag | Effect |
|---|---|
| `-o`, `--output PATH` | Write UTF-8 LF Markdown for one PDF to `PATH` (default: `stdout`); `-o -` explicitly selects stdout. |
| `--output-dir DIR` | Write a source-qualified Markdown or JSON report per PDF; required for multi-PDF Markdown. Mutually exclusive with `-o`. |
| `--pages SPEC` | 1-indexed page selection, e.g. `1-3,7` (default: all pages). |
| `--ocr-fallback` / `--force-ocr` | Opt-in OCR on unreliable/wordless pages, or force whole-page OCR (mutually exclusive). |
| `--json` | Emit structured reports with Markdown, page/warning details (`failed_pages`), and artifact paths. Multi-PDF stdout contains a `documents` array. |
| `--analyze` / `--metadata` / `--list-images` / `--find QUERY` / `--toc` | Print JSON routing verdict (`--analyze`), full metadata/font-risk assessment (`--metadata`), embedded image inventory (`--list-images`), text-layer search matches (`--find`), or embedded outline (`--toc`) and exit (`--analyze` and `--metadata` honor `--workers`). |
| `--images-output DIR` | Export embedded rasters (`>=30` units) and dense vector PNGs (pair with `--contact-sheet PATH`); add `-o`, `--output-dir`, `-o -`, or `--json` to also emit a report. |
| `--tables-output DIR` | Export detected tables as collision-safe CSV files (honors `--workers`, as does `--render-pages`); add `-o`, `--output-dir`, `-o -`, or `--json` to also emit a report. |

Run `pypdftomd --help` (or `python -m pypdftomd --help`) for the full option list.

### Preflight and selective OCR

Run `--analyze` on unknown batches (optionally bounded with `--pages` on large PDFs) to check whether pages are `text_based`, `needs_ocr`, or `mixed` and spot dense-artwork or tabular pages before paying OCR cost. Use `--metadata` for encryption and font-risk checks, or `--toc` and `--find QUERY` to locate pages before extracting:

```sh
pypdftomd batch_doc.pdf --analyze
pypdftomd batch_doc.pdf --metadata
```

OCR replaces embedded text on OCRed pages (losing native table and body structure, though uniquely matched native headings keep their `#` markup), saves fallback page images when an output file or images directory is set, and exits with code `1` on pure scans when the requested OCR backend is missing. See [docs/behavior-and-limits.md](https://github.com/MattBetancourt/pypdftomd/blob/main/docs/behavior-and-limits.md) for details.

### Python API

```python
from pathlib import Path
from pypdftomd import ExtractionOptions, extract_text_from_pdf

options = ExtractionOptions(ocr_fallback=True, workers=2, include_summary=True)
markdown = extract_text_from_pdf(Path("report.pdf"), options=options)
```

Preflight inspection and structured table extraction share the same page analysis and bounding boxes:

```python
from pathlib import Path
from pypdftomd import extract_tables_with_bboxes, get_pdf_metadata

meta = get_pdf_metadata(Path("report.pdf"))
if not meta["needs_password"]:
    routing = meta["extraction_assessment"]["routing"]
    tables = extract_tables_with_bboxes(Path("report.pdf"), pages="1-3")
```

Pass either `options=ExtractionOptions(...)` or individual keyword arguments to `extract_text_from_pdf`; when `options` is provided, scalar keyword arguments are ignored.

The package ships `py.typed` type annotations; inspect `pypdftomd.__all__` and `ExtractionOptions` via `help(pypdftomd)` for the full public API and default option values.

### Caching

Result caching is opt-in and disabled by default when `PYPDFTOMD_CACHE_DIR` is unset (pass `cache_dir=None` to force-disable it). Enable it per call via `cache_dir`, on the CLI via `--cache-dir`, or process-wide via `PYPDFTOMD_CACHE_DIR`:

```sh
export PYPDFTOMD_CACHE_DIR=./.cache/pypdftomd
```

- `--cache-dir` overrides `PYPDFTOMD_CACHE_DIR`, and `--no-cache` disables caching. Set the environment variable before the first process-wide cache use.
- Entries use the `pypdftomd-` prefix, are capped at 128 entries, and key on document bytes, selected pages, extraction options (excluding `cache_dir`, `include_summary`, and `ocr_timeout`), the package version and source, and backend versions.
- Requests that write side-effect files (`images_output`, `output_file`, or CLI `-o PATH` / `--output-dir DIR`) skip cache lookup and writes (`-o -` writes to stdout and remains cacheable); runs that execute OCR fallback or hit degraded, empty-OCR, low-confidence, or failed extraction skip writing to the cache. Cache I/O errors and corrupt entries never fail extraction.

## Limitations

- Image-only pages require `--ocr-fallback` or `--force-ocr`, which replaces embedded text on whole pages.
- Ruled and shaded grids work best; borderless or multi-span tables, charts, and uniform-font headings may need visual verification (`--render-pages`) or a neural layout model.
- Non-HTTP(S) links keep readable text without targets, and password-protected PDFs must be decrypted before extraction.

For detailed per-feature quirks, sentinel formats, and the complete warning-marker glossary, see [docs/behavior-and-limits.md](https://github.com/MattBetancourt/pypdftomd/blob/main/docs/behavior-and-limits.md). For slow, hung, or worker-crashing PDFs, see the [hung/slow PDF troubleshooting guide](https://github.com/MattBetancourt/pypdftomd/blob/main/docs/troubleshooting-hung-pdfs.md).

## Contributing and security

Bug reports, feature requests, and pull requests for documentation, the agent skill, and packaging are welcome. See [CONTRIBUTING.md](https://github.com/MattBetancourt/pypdftomd/blob/main/CONTRIBUTING.md) or open an issue via the [issue tracker](https://github.com/MattBetancourt/pypdftomd/issues/new/choose). Participation is governed by the [Code of Conduct](https://github.com/MattBetancourt/pypdftomd/blob/main/CODE_OF_CONDUCT.md).

Please report suspected security vulnerabilities privately following [SECURITY.md](https://github.com/MattBetancourt/pypdftomd/blob/main/SECURITY.md) rather than opening a public issue.

## License

- The library and CLI are licensed under `AGPL-3.0-or-later`; see [LICENSE](https://github.com/MattBetancourt/pypdftomd/blob/main/LICENSE). `PyMuPDF` is used under its GNU AGPL-3.0 license rather than an Artifex commercial license, so `pypdftomd` retains `AGPL-3.0-or-later` copyleft obligations for distribution and network-service use (Section 13).
- [THIRD_PARTY_NOTICES.md](https://github.com/MattBetancourt/pypdftomd/blob/main/THIRD_PARTY_NOTICES.md) documents adapted upstream mechanisms (`liteparse`, `pdf-inspector`, `Docling`, and the `Adobe Glyph List`) and the AGPL-3.0 PyMuPDF license note. Both files are installed in the wheel's `licenses` metadata directory (along with the skill license below).
- The coding agent skill in [skills/pypdftomd/](https://github.com/MattBetancourt/pypdftomd/tree/main/skills/pypdftomd) and the bundled package copy (`src/pypdftomd/skill/SKILL.md` and `src/pypdftomd/skill/LICENSE`, also installed in the wheel's `licenses` metadata directory) are separately licensed under the [MIT License](https://github.com/MattBetancourt/pypdftomd/blob/main/skills/pypdftomd/LICENSE).
