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

import pypdftomd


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


def main() -> None:
    """Smoke public API, CLI, module, native worker imports and cache identity."""
    from pypdftomd import extract_text_from_pdf
    from pypdftomd.concurrency import ProcessPoolExecutor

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
                    "checks": "API sequential/parallel; CLI stdout/file/batch; module; help; version; OCR preflight; cache reuse; no aliases; base-only",
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
