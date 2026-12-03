"""Exercise an installed pypdftomd wheel outside its source tree, with base deps."""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import pymupdf
from PIL import Image

import pypdftomd

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def check_batch(cli: str, work: Path, source: Path, env: dict[str, str]) -> None:
    """Exercise directory reports and partial JSON results in the installed CLI."""
    inbox = work / "inbox"
    inbox.mkdir()
    first = Path(shutil.copyfile(source, inbox / "a.pdf"))
    second = inbox / "b.pdf"
    with pymupdf.open() as document:
        document.new_page().insert_text((72, 72), "Second document body.")
        document.save(second)

    reports = work / "reports"
    flags = ["--workers", "1", "--no-cache"]
    written = subprocess.run(
        [cli, str(inbox), "--output-dir", str(reports), *flags],
        cwd=work,
        env=env,
        check=False,
        capture_output=True,
        encoding="utf-8",
    )
    assert written.returncode == 0, written.stderr
    names = sorted(reports.glob("*.md"))
    assert [path.name.split("_")[0] for path in names] == ["a", "b"], names
    assert "Portable document page 1" in names[0].read_text(encoding="utf-8")
    assert "Second document body." in names[1].read_text(encoding="utf-8")

    broken = work / "broken.pdf"
    broken.write_bytes(b"not a PDF")
    batch = subprocess.run(
        [cli, str(first), str(broken), str(second), "--json", *flags],
        cwd=work,
        env=env,
        check=False,
        capture_output=True,
        encoding="utf-8",
    )
    assert batch.returncode == 1 and "broken.pdf" in batch.stderr, batch.stderr
    documents = json.loads(batch.stdout)["documents"]
    assert [Path(item["source"]).name for item in documents] == ["a.pdf", "b.pdf"]
    assert "Second document body." in documents[1]["markdown"]


def check_inspection_and_artifacts(cli: str, work: Path, env: dict[str, str]) -> None:
    """Exercise --metadata, --analyze, --tables-output, --images-output, --render-pages."""
    patch_png = work / "patch.png"
    Image.new("RGB", (120, 120), color=(40, 120, 200)).save(patch_png)

    rich_pdf = work / "rich.pdf"
    with pymupdf.open() as document:
        page1 = document.new_page()
        page1.insert_text((72, 72), "Quarterly Summary", fontsize=18)
        page1.insert_text((72, 100), "Body paragraph with normal readable text.")
        x0, y0, col_w, row_h = 72, 140, 120, 24
        rows = [
            ["Region", "Units", "Revenue"],
            ["North", "120", "$2400"],
            ["South", "95", "$1900"],
        ]
        for row_idx in range(len(rows) + 1):
            page1.draw_line(
                (x0, y0 + row_idx * row_h),
                (x0 + 3 * col_w, y0 + row_idx * row_h),
            )
        for col_idx in range(4):
            page1.draw_line(
                (x0 + col_idx * col_w, y0),
                (x0 + col_idx * col_w, y0 + len(rows) * row_h),
            )
        for row_idx, row in enumerate(rows):
            for col_idx, cell in enumerate(row):
                page1.insert_text(
                    (x0 + col_idx * col_w + 6, y0 + row_idx * row_h + 16),
                    cell,
                    fontsize=10,
                )

        page2 = document.new_page()
        page2.insert_text((72, 72), "Visual Appendix", fontsize=16)
        page2.insert_image(pymupdf.Rect(72, 110, 222, 260), filename=str(patch_png))
        document.save(rich_pdf)

    metadata_run = subprocess.run(
        [cli, str(rich_pdf), "--metadata"],
        cwd=work,
        env=env,
        check=False,
        capture_output=True,
        encoding="utf-8",
    )
    assert metadata_run.returncode == 0, metadata_run.stderr
    metadata = json.loads(metadata_run.stdout)
    assert metadata["page_count"] == 2
    assert metadata["is_encrypted"] is False
    assert metadata["needs_password"] is False
    assessment = metadata["extraction_assessment"]
    assert assessment["routing"]["verdict"] in {"text_based", "mixed", "needs_ocr"}
    assert assessment["dense_vector_pages"] == []
    assert assessment["dense_image_pages"] == []

    analyze_run = subprocess.run(
        [cli, str(rich_pdf), "--analyze", "--pages", "1"],
        cwd=work,
        env=env,
        check=False,
        capture_output=True,
        encoding="utf-8",
    )
    assert analyze_run.returncode == 0, analyze_run.stderr
    analysis = json.loads(analyze_run.stdout)
    assert analysis["page_count"] == 2
    assert analysis["assessed_pages"] == "1"
    assert analysis["verdict"] == "text_based"
    assert analysis["pages_needing_ocr"] == []
    assert analysis["dense_vector_pages"] == []
    assert analysis["dense_image_pages"] == []
    assert isinstance(analysis["tabular_pages_needing_visual_verification"], list)

    find_run = subprocess.run(
        [cli, str(rich_pdf), "--find", "Quarterly Summary"],
        cwd=work,
        env=env,
        check=False,
        capture_output=True,
        encoding="utf-8",
    )
    assert find_run.returncode == 0, find_run.stderr
    found = json.loads(find_run.stdout)
    assert found["page_count"] == 2
    assert found["searched_pages"] == "1-2"
    assert found["searchable_pages"] == "1-2"
    assert found["non_searchable_pages"] == ""
    assert found["matched_pages"] == "1"
    assert found["total_matches"] == 1
    assert found["matches"][0]["page"] == 1

    toc_run = subprocess.run(
        [cli, str(rich_pdf), "--toc"],
        cwd=work,
        env=env,
        check=False,
        capture_output=True,
        encoding="utf-8",
    )
    assert toc_run.returncode == 0, toc_run.stderr
    toc = json.loads(toc_run.stdout)
    assert toc["page_count"] == 2
    assert toc["has_outline"] is False
    assert toc["entries"] == []
    assert "note" in toc

    toc_pdf = work / "with_toc.pdf"
    with pymupdf.open() as document:
        document.new_page().insert_text((72, 72), "Intro")
        document.new_page().insert_text((72, 72), "Results")
        document.set_toc([[1, "Intro", 1], [1, "Results", 2]])
        document.save(toc_pdf)
    toc_filtered = subprocess.run(
        [cli, str(toc_pdf), "--toc", "--pages", "2"],
        cwd=work,
        env=env,
        check=False,
        capture_output=True,
        encoding="utf-8",
    )
    assert toc_filtered.returncode == 0, toc_filtered.stderr
    toc_data = json.loads(toc_filtered.stdout)
    assert toc_data["has_outline"] is True
    assert toc_data["selected_pages"] == "2"
    assert toc_data["entries"] == [{"level": 1, "title": "Results", "page": 2}]

    tables_dir = work / "tables"
    tables_run = subprocess.run(
        [cli, str(rich_pdf), "--tables-output", str(tables_dir)],
        cwd=work,
        env=env,
        check=False,
        capture_output=True,
        encoding="utf-8",
    )
    assert tables_run.returncode == 0, tables_run.stderr
    assert "Wrote " in tables_run.stdout, tables_run.stdout
    csv_files = sorted(tables_dir.glob("*.csv"))
    assert csv_files, "Expected --tables-output to export at least one CSV"
    csv_text = csv_files[0].read_text(encoding="utf-8")
    assert "Region,Units,Revenue" in csv_text, csv_text
    assert "North,120,$2400" in csv_text, csv_text
    assert "South,95,$1900" in csv_text, csv_text

    images_dir = work / "images"
    images_run = subprocess.run(
        [
            cli,
            str(rich_pdf),
            "--images-output",
            str(images_dir),
            "--no-cache",
            "--workers",
            "1",
        ],
        cwd=work,
        env=env,
        check=False,
        capture_output=True,
        encoding="utf-8",
    )
    assert images_run.returncode == 0, images_run.stderr
    assert images_run.stdout == "", images_run.stdout
    exported_images = sorted(images_dir.glob("*.png"))
    assert exported_images, "Expected --images-output to export at least one PNG"
    assert exported_images[0].read_bytes().startswith(_PNG_SIGNATURE)

    rendered_dir = work / "rendered"
    render_run = subprocess.run(
        [
            cli,
            str(rich_pdf),
            "--render-pages",
            str(rendered_dir),
            "--pages",
            "1",
            "--dpi",
            "72",
        ],
        cwd=work,
        env=env,
        check=False,
        capture_output=True,
        encoding="utf-8",
    )
    assert render_run.returncode == 0, render_run.stderr
    assert "Wrote " in render_run.stdout, render_run.stdout
    rendered_files = sorted(rendered_dir.glob("*.png"))
    assert len(rendered_files) == 1, rendered_files
    assert rendered_files[0].read_bytes().startswith(_PNG_SIGNATURE)


def check_diagnostics(cli: str, work: Path, source: Path, env: dict[str, str]) -> None:
    """Exercise --include-summary, --quiet, and --fail-on-warning in the installed CLI."""
    flags = ["--workers", "1", "--no-cache"]

    summary_run = subprocess.run(
        [cli, str(source), "--pages", "1", "--include-summary", *flags],
        cwd=work,
        env=env,
        check=False,
        capture_output=True,
        encoding="utf-8",
    )
    assert summary_run.returncode == 0, summary_run.stderr
    first_line = summary_run.stdout.splitlines()[0]
    assert first_line == (
        "<!-- extraction-summary: pages_with_warnings=[] warning_counts={} -->"
    ), first_line

    clean_warn_run = subprocess.run(
        [cli, str(source), "--pages", "1", "--fail-on-warning", *flags],
        cwd=work,
        env=env,
        check=False,
        capture_output=True,
        encoding="utf-8",
    )
    assert clean_warn_run.returncode == 0, clean_warn_run.stderr
    assert not clean_warn_run.stdout.startswith("<!-- extraction-summary:")

    quiet_out = work / "quiet.md"
    quiet_run = subprocess.run(
        [cli, str(source), "--pages", "1", "-o", str(quiet_out), "--quiet", *flags],
        cwd=work,
        env=env,
        check=False,
        capture_output=True,
        encoding="utf-8",
    )
    assert quiet_run.returncode == 0, quiet_run.stderr
    assert quiet_run.stdout == "", quiet_run.stdout
    assert quiet_run.stderr == "", quiet_run.stderr
    assert "Portable document page 1" in quiet_out.read_text(encoding="utf-8")

    # Image-only second page with --ocr-fallback triggers ocr_backend_unavailable
    # warning on the base-only wheel (pytesseract is not installed).
    scan_patch = work / "scan_patch.png"
    Image.new("RGB", (120, 120), color=(20, 20, 20)).save(scan_patch)
    mixed_pdf = work / "mixed_warn.pdf"
    with pymupdf.open() as document:
        page1 = document.new_page()
        page1.insert_text((72, 72), "Readable First Page", fontsize=16)
        page1.insert_text((72, 110), "This page has native readable text.")
        page2 = document.new_page()
        page2.insert_image(pymupdf.Rect(72, 72, 472, 472), filename=str(scan_patch))
        document.save(mixed_pdf)

    warn_run = subprocess.run(
        [
            cli,
            str(mixed_pdf),
            "--ocr-fallback",
            "--fail-on-warning",
            "--include-summary",
            "--quiet",
            *flags,
        ],
        cwd=work,
        env=env,
        check=False,
        capture_output=True,
        encoding="utf-8",
    )
    assert warn_run.returncode == 3, (warn_run.returncode, warn_run.stderr)
    expected_summary = (
        "pages_with_warnings=[2] warning_counts={ocr_backend_unavailable:1}"
    )
    assert warn_run.stdout.startswith(f"<!-- extraction-summary: {expected_summary} -->"), (
        warn_run.stdout
    )
    assert "Readable First Page" in warn_run.stdout
    assert "<!-- extraction-warning: OCR backend 'tesseract' unavailable" in warn_run.stdout
    assert f"extraction-summary: {expected_summary}" in warn_run.stderr
    assert "Scanning document fonts:" not in warn_run.stderr
    assert "Extracting PDF:" not in warn_run.stderr


def main() -> None:
    """Smoke public API, CLI, module, native worker imports and cache identity."""
    from pypdftomd import extract_text_from_pdf, find_in_pdf, get_pdf_toc
    from pypdftomd.concurrency import ProcessPoolExecutor

    assert callable(find_in_pdf) and callable(get_pdf_toc)
    assert pypdftomd.__version__ == importlib.metadata.version("pypdftomd")
    assert importlib.util.find_spec("pdf_text_extractor") is None
    assert importlib.util.find_spec("pytesseract") is None
    assert shutil.which("pypdftomd") is not None
    assert "site-packages" in str(Path(pypdftomd.__file__).resolve())
    with tempfile.TemporaryDirectory(prefix="pypdftomd-smoke-") as temporary:
        work = Path(temporary)
        pdf = work / "report.pdf"
        with pymupdf.open() as document:
            for number in range(1, 9):
                page = document.new_page()
                page.insert_text(
                    (72, 72), f"Portable document page {number}", fontsize=18
                )
                page.insert_text(
                    (72, 110), f"This is native readable text for smoke page {number}."
                )
            document.save(pdf)
        single = extract_text_from_pdf(pdf, workers=1, cache_dir=None)
        with patch(
            "pypdftomd.concurrency.ProcessPoolExecutor", wraps=ProcessPoolExecutor
        ) as pool:
            parallel = extract_text_from_pdf(pdf, workers=2, cache_dir=None)
            assert pool.call_count > 0, (
                "Parallel request never constructed a process pool"
            )
        assert single == parallel
        for number in range(1, 9):
            assert f"Portable document page {number}" in single
        env = dict(os.environ)
        env["PYTHONUTF8"] = "1"
        env["PYPDFTOMD_CACHE_DIR"] = str(work / "cache")
        commands = [
            [
                str(
                    Path(sys.executable).with_name(
                        "pypdftomd.exe" if os.name == "nt" else "pypdftomd"
                    )
                ),
                str(pdf),
                "--workers",
                "2",
            ],
            [sys.executable, "-m", "pypdftomd", str(pdf), "--workers", "2"],
        ]
        for command in commands:
            result = subprocess.run(
                command,
                cwd=work,
                env=env,
                check=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
            )
            assert result.stdout.strip() == single.strip(), result.stderr
            assert "sequential" not in result.stderr.lower(), result.stderr
        cache_files = sorted((work / "cache").glob("pypdftomd-*.md"))
        assert cache_files, (
            "Public environment variable/namespace did not produce a cache entry"
        )
        assert not list((work / "cache").glob("pte-*"))
        before = {path.name: path.stat().st_mtime_ns for path in cache_files}
        subprocess.run(commands[1], cwd=work, env=env, check=True, capture_output=True)
        assert before == {path.name: path.stat().st_mtime_ns for path in cache_files}
        for command in (
            [commands[0][0], "--help"],
            [sys.executable, "-m", "pypdftomd", "--help"],
        ):
            subprocess.run(command, cwd=work, env=env, check=True, capture_output=True)
        output_file = work / "report.md"
        subprocess.run(
            [commands[0][0], str(pdf), "-o", str(output_file), "--workers", "2"],
            cwd=work,
            env=env,
            check=True,
            capture_output=True,
        )
        assert output_file.read_text(encoding="utf-8").strip() == single.strip()
        check_batch(commands[0][0], work, pdf, env)
        check_inspection_and_artifacts(commands[0][0], work, env)
        check_diagnostics(commands[0][0], work, pdf, env)
        version = subprocess.check_output(
            [commands[0][0], "--version"], cwd=work, env=env, encoding="utf-8"
        )
        assert version.strip() == f"pypdftomd {pypdftomd.__version__}"
        preflight = subprocess.run(
            [commands[0][0], "--check-ocr"],
            cwd=work,
            env=env,
            check=False,
            capture_output=True,
            encoding="utf-8",
        )
        assert preflight.returncode == 1, preflight.stderr
        report = json.loads(preflight.stdout)
        assert report["selected_engine"] == "tesseract" and not report["available"]
        assert (
            "pypdftomd[ocr-tesseract]"
            in report["backends"]["tesseract"]["message"]
        )
        assert "PDFtoMD.git" not in report["backends"]["tesseract"]["message"]
        print(
            json.dumps(
                {
                    "version": pypdftomd.__version__,
                    "python": sys.version,
                    "installed": pypdftomd.__file__,
                    "pages": 8,
                    "workers": 2,
                    "markdown_sha256": hashlib.sha256(single.encode()).hexdigest(),
                    "cache_entries": len(cache_files),
                    "checks": (
                        "API sequential/parallel; CLI stdout/file/batch; "
                        "inspection (--metadata/--analyze); "
                        "artifacts (--tables-output/--images-output/--render-pages); "
                        "diagnostics (--fail-on-warning/--include-summary/--quiet); "
                        "module; help; version; OCR preflight; cache reuse; no aliases; base-only"
                    ),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
