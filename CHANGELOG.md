# Changelog

User-facing changes and release history for pypdftomd.

## 0.7.0 - 2026-12-27

- Keep same-script span runs within a single word joined across normal kerning overlaps (`<= 50%` horizontal overlap) and sub-word sidebearings (`< 0.1 em`), fixing mid-word spaces on Chromium/Skia alternating-Type3 PDFs and small-caps kerning splits while preserving spaces on heavy overdraw, vertical separation, and real word gaps.
- Add an advisory `large_image_pages` diagnostic to `--analyze` / `get_pdf_metadata` (`extraction_assessment["large_image_pages"]`) flagging text-based pages that embed substantial non-background raster figures, and update `SKILL.md` guidance to warn against `--force-ocr` on mixed-content pages (preferring `--render-pages` or `--images-output`).
- Resolve named unreadable slot glyphs (`C0` `−`, `C6` `±`, `C17` `≡`, `C20` `≤`, `C21` `≥`, and `C138` `]`) in `TeXCMMathsSymbols` and `TeX_CM_Maths_Symbols` subsets when `/ToUnicode` maps them to `U+FFFD` or a C1 control code, clearing false unmapped-glyph warnings while leaving correctly named TeX fonts and valid authored `/ToUnicode` entries untouched.
- Eliminate false-positive `hidden_text` warnings on visible white text drawn over multi-rectangle table header paths, curved filled shapes (charts and panels), and multi-cell text runs, and ignore concentric even-odd hollow border frames when checking same-color text backgrounds.
- Render visible PDF comment annotations (`Text`, `Highlight`, `Underline`, `Squiggly`, `StrikeOut`, `Caret`) as `> [Note: ...]` blockquotes, emit `FreeText` annotation contents when absent from the page stream, wrap `StrikeOut`-annotated text in GFM `~~...~~`, deduplicate identical small-offset fake-bold overprints, and warn with `hidden_text` (while retaining all text) when a page contains invisible, white-on-white, same-color, or opaque-box-covered text (legitimate invisible OCR text layers stay quiet).
- Extract visible AcroForm field values as body blocks without heading or fenced-code promotion, keep form-field font sizes out of document heading statistics, render checkbox and radio states as `[x]` / `[ ]` instead of ZapfDingbats `3` or missing markers, recover text and combobox `/V` values when appearance streams are absent, and skip hidden, no-view, and password widgets.
- Render table-of-contents and index entries as separate Markdown blocks instead of collapsing them into a single paragraph, preserving titles, page numbers, reading order, headings, and external links while keeping genuine data tables intact.
- Exclude `list_like` bullet-column regions from fenced code-block capture so monospace bulleted lists render as paired list items, and tighten `Hack` monospace font-family matching to avoid substring false positives.
- Render runs of two or more consecutive all-monospace lines as fenced Markdown code blocks (preserving relative leading indentation and internal multi-space alignment, without heading promotion, line-end dehyphenation, or list splitting). Single isolated monospace lines and monospace lines carrying external hyperlinks remain plain paragraphs.
- Join hanging-indent continuation lines into their list item under block-voted alignment, preserve list nesting with two spaces per 12 pt indent step while keeping the page's own marker, and pair bullet markers drawn in their own column with their same-baseline item text (dash-led columns remain unsplit).
- Join wrapped Chinese and Japanese lines without inserting a space inside words in paragraphs, headings, captions, and linked inline text. Line boundaries beside Latin text, digits, or Korean Hangul keep their space.
- Print a raised or lowered run that holds a letter as `<sub>…</sub>` or `<sup>…</sup>`, once for the whole run (`V<sub>ref</sub>`, `k<sub>B</sub>`, `1<sup>st</sup>`), instead of Unicode script letters mixed with plain letters that have no script form (`Vᵣₑf`, `e¹ /ᵏᴮ`). Runs of digits and signs stay in Unicode (`x²`, `10⁻⁶`, `H₂O`). Table values returned by `extract_tables_from_pdf` and written to CSV carry the run's letters without tags, and a `<sub>` drawn on the page stays escaped in table cells.
- Warn when a page loses its content. A page that draws images, gradients or vector graphics but has no text now carries `no_text_layer`, a page whose content is missing, cut off or damaged in the file carries `damaged_page` (also under `--force-ocr`), and a page whose layout stage failed carries `layout_fallback`, each naming the page. These pages previously reported no warning, so `--fail-on-warning` now exits `3` on them, and `layout_fallback` results are not cached.
- Print consecutive list items at one indent as separate paragraphs instead of one run-together paragraph, with the marker the page draws: bullets (`•`), numbers (`1.`, `1)`, `(1)`), letters and roman numerals. Numbers, letters and roman numerals need at least two items that count up by one, so a wrapped line that starts `2019. The`, `13. The` or `A. Smith` stays in its paragraph. A middle dot `·` starts an item only when a second `·` line follows at the same indent, because it is also a product sign and a name separator. Lines led by a dash are not split.
- Keep a hyphen at a line end when it belongs to the text: in URLs, email addresses, paths and option flags, beside digits (`2019-2020`), before `and`, `or` and `to` (`pre- and post-war`), before a capital (`Smith-Jones`), and in compounds the rest of the document spells with a hyphen or shows as two words, also in columns drawn row by row. A word the document spells joined still joins before `and`, `or` or `to` (`Toron-`/`to`). Ordinary broken words still join, and a soft hyphen at a line end no longer stays in the text; beside a digit or in an address it prints as a hyphen. `--find` still searches text with line-end hyphens removed.
- Print the drawn character for misnamed glyphs of the `TeXCMMathsSymbols` font (`→` instead of `!`, `∈` instead of `2`, `|` instead of `j`) and the `TeXCMMathsItalic` font (`.` instead of `:`, `,` instead of `;`, `/` instead of `=`), which some publishers' PDFs carry; correctly named TeX fonts are unchanged.
- Repair misnamed glyphs in the `TeX_CM_Maths_Symbols` math font that some publishers' PDFs carry, matching the existing `TeXCMMathsSymbols` repair, and read the `½` slot of that font as `[` instead of `-`, matching the drawn page.
- Read Adobe's 23 private-use extensible math pieces (`U+F8E5..U+F8E7`, `U+F8EB..U+F8FE`) as Unicode math pieces in extraction and `--analyze`, so readable math pages stay native. The pieces appear as separate Unicode characters, not one assembled fence.
- Recognize Latin Modern, NewTX/TX, PX, Euler, Ralph Smith script and `esint` math fonts, including subset-tagged names, when separating equations from prose.
- Recover TeX math glyphs that a PDF draws by glyph name (n-ary operators such as `summationtext`, size-suffixed delimiters such as `parenleftbig`, and a bounded set of AMS, Computer Modern and TX symbols such as `lessorequalslant`, `unionsq`, `simequal` and `nequal`) when the font's `/ToUnicode` map lacks them, in extraction and in `--analyze` and `--ocr-fallback` routing. An authored `/ToUnicode` entry still wins, and multi-row extensible pieces drawn by name stay unmapped.
- Update the bundled skill version and its RapidOCR `uvx` install pin to `0.7.0`.

## 0.6.3 - 2026-12-21

- Improve heading recognition, preserve repeated numbered headings, and recognize table-of-contents leaders in linear time.
- Prefer more readable OCR output, keep sidebar text outside recovered tables, and handle slightly skewed horizontal lines when splitting words.
- Remove duplicate clip-mode text from extraction and preflight while preserving clip-only characters that lack a visible twin.
- Update the bundled skill version and its RapidOCR install pin to `0.6.3`.

## 0.6.2 - 2026-12-21

- Speed up layout and table analysis on dense pages by indexing hyperlink annotation matching, banded-line region scans, and vertical-rule intersection checks, reusing the page line map across recursive region interpretation, and eliminating quadratic string joining during paragraph assembly.
- Reduce per-page MuPDF and font-inspection overhead by enabling `TEXT_PRESERVE_IMAGES` on `rawdict` only when image bytes are actually collected (reading image bounding boxes via `extractBLOCKS()` otherwise) and caching per-document indirect font-object checks (`xref > 0`) across pages.
- Parallelize preflight assessment and metadata inspection (`--analyze` / `--metadata` / `get_pdf_metadata`), table-only extraction (`--tables-output` / `extract_tables_from_pdf`), and page rendering (`--render-page-images` / `render_page_images`), adding optional `workers` support to those Python APIs and wiring CLI `--workers` through to each mode.
- Speed up local OCR and page rendering pipelines by caching RapidOCR engines per process (PID-keyed and thread-safe), passing uncompressed BMP images to Tesseract subprocesses (falling back to PNG for non-BMP modes), skipping redundant PDF unlock checks when already verified by the caller, periodically shrinking MuPDF's internal store during page rendering, and reporting clean render-specific errors on worker crashes.
- Update `skills/pypdftomd/SKILL.md` version stamp and RapidOCR `uvx` pin to `0.6.2`.

## 0.6.1 - 2026-12-19

- Eliminate quadratic regex backtracking (ReDoS) in `neutralize_marker_lookalikes` by replacing the backtracking regex with a linear-time per-line scanner that splits strictly on `\r\n`, `\r`, and `\n`.
- Stop `publish_output` from copying file permissions through a destination symlink when `follow_symlinks=False` (such as `--output-dir`), so replaced outputs keep the process `umask` mode instead of inheriting a symlink target's mode; regular-file and explicit `-o` symlink mode preservation are unchanged.
- Validate `--contact-sheet` destinations before extraction (rejecting existing directories or paths that alias the source PDF), scope contact-sheet images to the current run's exported images, and treat a closed downstream `stdout` or `stderr` pipe (`BrokenPipeError` / Windows `ERROR_NO_DATA`) on single-document runs as a normal end of output while preserving published files.
- Reject `--contact-sheet` without `--images-output` before any work (exit `2`, nothing written) instead of warning and skipping the sheet, and reject `-o`/`--output`, `--images-output` and `--contact-sheet` on `--check-ocr` (exit `2`). The usage error for a run with no input now names the input-free modes `--check-ocr` and `--skill`.
- Update `skills/pypdftomd/SKILL.md` and CLI `--help`: pin the RapidOCR `uvx` example to the package version, note that directory outputs replace same-named files on re-runs, align `--help` and skill notes with runtime behavior (including `severe_unmapped_glyph_pages` under `--analyze`), and tighten the skill against the Agent Skills best-practices guide.

## 0.6.0 - 2026-12-17

- Bundle the MIT-licensed agent skill (`pypdftomd/skill/SKILL.md`) in the package and print it with standalone `pypdftomd --skill` (exits `0`).
- Base `--analyze` and `--ocr-fallback` routing on the same post-glyph-recovery text-layer view, and make `--analyze` and `--metadata` honor `--no-heuristics`. Under `--ocr-fallback`, pages with isolated unmapped glyphs on readable prose or math stay native; broadly unmapped pages (`> 5%` suspect characters or no readable words) route to local OCR with an updated `unmapped_glyphs` warning.
- Validate `--pages` before dispatch (rejecting non-ASCII or oversized digits) and reject unused output-path flags (`-o`, `--output-dir`, `--images-output`, `--contact-sheet`) on `--render-pages` and inspection modes (`--metadata`, `--analyze`, `--list-images`, `--find`, `--toc`); both now exit `2`.
- Print `Wrote <path>` for files saved under `--images-output` and list them under `artifacts.images` in `--json` output. Emit at most one visual-fallback PNG per page when both unmapped-glyph and OCR fallbacks apply.
- Update `skills/pypdftomd/SKILL.md` (version stamp, `--skill` fallback on version mismatch, `uvx pypdftomd@latest`, comma-separated `--pages`, `<!-- Page N -->` markers, and figure-rendering notes) and `docs/behavior-and-limits.md` for the updated unmapped-glyph OCR routing.

## 0.5.3 - 2026-12-14

- Raise the minimum Pillow dependency from `>=12.0,<14` to `>=13.0,<14` to drop vulnerable Pillow 12.x image decoders.
- Apply the same 5,000-op dense-vector cap to glyph-evidence replay during normal extraction that `--analyze` uses, so dense-vector pages with suspect glyphs or math fonts do not stall.
- Harden the opt-in result cache: require 64-character hex keys in `ResultCache.get()` and `ResultCache.put()` so malformed keys cannot escape `cache_dir`, and check entries with `lstat()` during pruning and stale-file sweeps so symlinks are not followed.
- Fix two page-assembly bugs: when a partially overlapping heading is rejected, release its words back into visual order with any wrapped followers, and return `None` when paragraph-line staging fails so the `paragraph_evidence_failure` fallback runs.
- Stop `is_tabular_page` from counting a single 4+-column horizontal strip as multiple 3-column rows, and mark running header/footer detection as failed if reading a page's height raises during the font pre-pass.
- In Tesseract OCR, skip extra PSM retries after orientation recovery when TSV confidence is unmeasured, and return `"unknown"` from `tesseract_binary_version` when `tesseract --version` exits non-zero.
- Deduplicate page numbers in `assessment_failed_pages` when both image inspection and a later assessment step fail on the same page.
- Make `find_in_pdf` reject non-integer `context_chars` values (such as floats) with `ValueError`.

## 0.5.2 - 2026-12-09

- Keep the low-confidence OCR marker on one line: percent-encode `%`, `<`, `>`, line and paragraph separators, and other control characters in the fallback image filename it names (exposed as `pypdftomd.markers.sanitize_marker_text`). Treat link targets that contain any Unicode control character or a line or paragraph separator (U+2028, U+2029) as unsupported, so their label stays plain text, as targets with ASCII control characters already were.
- On pages whose text OCR replaces, carry over only the generated `Visual fallback` image links for unmapped glyphs, not native text lines that merely mention `unmapped_fallback`.
- Make `pypdftomd.metadata.parse_page_range` raise `ValueError` for a range that ends above 1,000,000.
- Harden Tesseract resolution: use `TESSERACT_CMD` only when it is a path to an existing executable file (a bare command name is looked up on `PATH`), otherwise fall back to `tesseract` on `PATH`, and never resolve the command from the current directory. A Tesseract executable that cannot start (for example, a file that is not a runnable program) now fails recognition for that page with the `ocr_timeout` warning instead of aborting the document; a `FileNotFoundError` at launch (such as a command removed after resolution) still aborts.
- Harden the opt-in result cache: treat symlinked, non-regular, foreign-owned (POSIX) and oversized (over 256 MiB) entries as misses, create a missing cache directory with mode `0o700` on POSIX (existing directories keep their mode), and keep pruning when a cache entry's metadata file is malformed or unreadable.
- On rotated pages, crop images that have no extractable encoded data (such as inline images on OCR-routed pages) in the displayed orientation and dimensions, as dense vector figures already were; images saved from their encoded bytes keep their stored orientation. Save the OCR visual-fallback image in the orientation OCR adopted after an orientation correction.
- Make `--tables-output` honor `--fail-on-warning` when no report is written: the run now extracts the selected pages, exits `3` with the extraction summary on `stderr` when any page has a warning, and exits `1` when the selection has no extractable text. The written CSV files and runs without the flag are unchanged.

## 0.5.1 - 2026-12-08

- Fall back from `Global\` to `Local\` directory mutexes on Windows when non-elevated accounts hit `ERROR_ACCESS_DENIED`, and overwrite locked output files atomically with `Path.replace`.
- Export `Assessment`, `RoutingVerdict`, `BBox`, and `UNALIGNED_TABLE_WARNING` at the top level of `pypdftomd`, add `neutralize_marker_lookalikes` (keeping `neutralise_marker_lookalikes` as an alias), and cache PEP 562 `__getattr__` lookups in `pypdftomd.__init__`.
- Make `parallel_process_pages` generic so embedded page extraction is typed as `list[PageResult]`, and return `NotImplemented` for foreign types in `PageResult.__eq__`.
- Return exit code `2` for post-`argparse` flag validation errors to match `docs/behavior-and-limits.md`, warn when saving extracted images fails instead of dropping them silently, and clean up CLI `stderr` wording.
- Rename internal `artefacts` modules and helpers to `artifacts`, drop the deprecated PEP 639 `License ::` classifier and redundant sdist excludes, tighten release workflow checkout and draft-notes handling, and expand public synthetic smoke tests.

## 0.5.0 - 2026-12-05

- **Output stability:** `0.5.0` intentionally changes Markdown output on multi-page PDFs with repeating running headers/footers (3+ pages), adds the `unaligned_table` warning on unaligned numeric tables, tightens Unicode subscript/superscript guards, and fails loud instead of returning marker-only output on scans with a missing OCR backend; cache keys roll forward automatically.
- **3+-page running header and footer suppression:** suppress margin-band headers and footers repeating across `max(3, 30% of pages)` distinct pages at consistent vertical positions while preserving the first occurrence (lowest page number).
- **Leaner dependencies (`pypdf` and `pytesseract` removed):** base installs now depend only on `PyMuPDF` and `Pillow`. Tesseract OCR invokes the system `tesseract` executable directly via subprocess with zero extra Python packages (`pypdftomd[ocr-tesseract]` is retained as an empty compatibility extra).
- **Missing-OCR abstention and `unaligned_table` warning:** raise an error instead of returning warning-only Markdown when a scan has no recoverable embedded text and the requested OCR backend is unavailable (mixed PDFs still salvage text-bearing pages with `ocr_backend_unavailable`). Emit `unaligned_table` (`pypdftomd.markers.UNALIGNED_TABLE_WARNING`) when an abstained numeric table or side-by-side split label/value columns risk row de-sync, and expand `--analyze` tabular detection to recognize financial/currency tables without misclassifying two-column prose.
- **Subscript/superscript guards:** prevent false Unicode subscript/superscript conversion on mixed-size headings and prose runs while keeping punctuation-delimited math scripts eligible.
- **Public behavior docs and issue template:** add [docs/behavior-and-limits.md](https://github.com/MattBetancourt/pypdftomd/blob/main/docs/behavior-and-limits.md) (quirks, warning-marker glossary, and sentinel formats), ship an expanded bug-report template with a shareable-reproducer mandate, and refresh `README.md`, `skills/pypdftomd/SKILL.md`, `docs/troubleshooting-hung-pdfs.md`, and `THIRD_PARTY_NOTICES.md`.

## 0.4.6 - 2026-12-03

- **Location probes (`--find` and `--toc`):** add `--find QUERY` (`find_in_pdf`)
  for case-insensitive, whitespace-normalized text-layer search with whole-word
  snippets, `matched_pages`, and range-compressed `searchable_pages` /
  `non_searchable_pages` reporting, and `--toc` (`get_pdf_toc`) for reading
  embedded PDF outlines with 1-indexed physical pages. Both honor `--pages`,
  support batch inputs, emit raw UTF-8 JSON without writing files, and are
  exported from the top-level `pypdftomd` package (`__all__`, 41 exports).
- **`--analyze` upgrades:** surface `tabular_pages_needing_visual_verification`
  directly in `--analyze` JSON output and compress `assessed_pages` to `--pages`
  range notation (e.g., `"1-93"` instead of a per-page array).
- **Short-PDF font-scan progress cadence:** use a 4-page minimum stride for
  stderr font-scan progress lines so short PDFs emit cleaner progress matching
  4-page extraction chunks.
- **Agent skill & docs alignment:** update `skills/pypdftomd/SKILL.md`,
  `README.md`, and `docs/troubleshooting-hung-pdfs.md` for `--find`, `--toc`,
  `confidence`, `reasons`, `tabular_pages_needing_visual_verification`, and
  range-compressed `assessed_pages`.

## 0.4.5 - 2026-12-03

- **Drop `pdfminer.six` runtime dependency:** vendor the Adobe Glyph List 2.0
  table (`src/pypdftomd/glyph_list.py`, BSD-3-Clause) so base installs no
  longer pull `pdfminer.six`, `cryptography`, or `charset-normalizer`.
- **Input & resource bounds:** validate `--pages` endpoints before range
  expansion, reject user-password-locked PDFs during preflight before cache or
  directory setup, and bound single-page raster allocations to 128 MiB.
- **OCR, cache & artifact hardening:**
  - Scope OCR cache fingerprints to the selected engine so Tesseract lookups
    never import or spawn RapidOCR (and vice versa).
  - Publish cache payloads and metadata sidecars atomically with strict file
    descriptor ownership and temp-file cleanup.
  - Preserve Tesseract TSV word alignment on malformed, CRLF, or embedded-tab
    rows; deliver RapidOCR inputs cleanly and read result containers safely.
  - Scope forced-OCR embedded fallback retries to failed pages only while
    retaining embedded warnings.
  - Write pixmap fallback images and suffixless contact sheets as `.png`.
- **Diagnostics & typed public surface:** keep warnings and MuPDF diagnostics
  off `stdout` when `sys.stderr` is absent, tighten warning marker prefix
  matching, ship `py.typed` with reconciled `__all__` / `__dir__()` exports, and
  document `options=` precedence over scalar keyword arguments.
- **CI & documentation:** pin GitHub Actions to commit SHAs with
  `persist-credentials: false`, pin `twine==7.0.0`, add Python 3.13 to CI,
  expand installed-wheel smoke and release-note tests, and align `README.md`,
  `skills/pypdftomd/SKILL.md`, and `docs/troubleshooting-hung-pdfs.md` with the
  shipped CLI and Python API.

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
