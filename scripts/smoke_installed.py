"""Smoke-test an installed pypdftomd wheel outside its source tree (base deps only).

Verifies wheel packaging, install isolation, distribution metadata, base-only
dependency closure, cache reuse, OCR preflight reporting, and cross-OS CLI
and worker entrypoints.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pymupdf

import pypdftomd


def _canonical(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _check_distribution_metadata() -> None:
    """Verify installed distribution metadata, extras, base-only closure, and py.typed."""
    assert pypdftomd.__version__ == importlib.metadata.version("pypdftomd")
    assert shutil.which("pypdftomd") is not None

    pkg_file = Path(pypdftomd.__file__).resolve()
    assert "site-packages" in str(pkg_file), pkg_file
    assert (pkg_file.parent / "py.typed").is_file(), "py.typed marker missing from wheel"
    assert (pkg_file.parent / "skill" / "SKILL.md").is_file(), "bundled SKILL.md missing from wheel"
    assert (pkg_file.parent / "skill" / "LICENSE").is_file(), "bundled skill LICENSE missing from wheel"

    core_exports = {
        "__version__",
        "ExtractionOptions",
        "extract_text_from_pdf",
        "get_pdf_metadata",
        "find_in_pdf",
        "get_pdf_toc",
        "main",
    }
    exported = set(pypdftomd.__all__)
    assert core_exports <= exported, f"missing core exports: {core_exports - exported}"
    for name in pypdftomd.__all__:
        assert hasattr(pypdftomd, name), f"broken __all__ export: {name}"

    dist = importlib.metadata.distribution("pypdftomd")
    extras = {_canonical(e) for e in dist.metadata.get_all("Provides-Extra", [])}
    promised_extras = {"ocr-tesseract", "ocr-rapid"}
    assert promised_extras <= extras, f"missing advertised OCR extras: {extras}"

    core_deps: set[str] = set()
    optional_deps: dict[str, set[str]] = {extra: set() for extra in promised_extras}
    for raw in dist.requires or []:
        req, _, marker = raw.partition(";")
        dep = _canonical(re.split(r"[\s(\[<>=!~@]", req.strip(), maxsplit=1)[0])
        selected = set(re.findall(r"""extra\s*==\s*['"]([^'"]+)['"]""", marker))
        if not selected:
            core_deps.add(dep)
        for extra in selected & optional_deps.keys():
            optional_deps[extra].add(dep)
    # `ocr-tesseract` is an empty compatibility extra (direct `tesseract` binary
    # invocation needs no Python wrapper); `ocr-rapid` declares its optional stack.
    assert not optional_deps["ocr-tesseract"], (
        f"ocr-tesseract should be an empty compatibility extra: {optional_deps['ocr-tesseract']}"
    )
    assert optional_deps["ocr-rapid"], "ocr-rapid advertises no optional dependencies"

    ocr_deps = {
        "pytesseract",
        "rapidocr",
        "onnxruntime",
        "opencv-python",
        "opencv-python-headless",
    }
    ocr_backends = {
        "pytesseract",
        "rapidocr",
        "opencv-python",
        "opencv-python-headless",
    }
    assert not (core_deps & ocr_deps), f"OCR deps in core metadata: {core_deps & ocr_deps}"
    assert "pdfminer-six" not in core_deps, "pdfminer.six should not be a runtime dependency"
    assert "pypdf" not in core_deps, "pypdf should not be a runtime dependency"
    installed = {
        _canonical(d.metadata["Name"]) for d in importlib.metadata.distributions()
    }
    assert not (installed & ocr_backends), (
        f"OCR backends installed in base environment: {installed & ocr_backends}"
    )

    requires_python = dist.metadata["Requires-Python"]
    assert requires_python and "<" not in requires_python, (
        f"unexpected Requires-Python: {requires_python!r}"
    )


def main() -> None:
    """Smoke installed wheel metadata, API/worker spawn, CLI entrypoints, and cache."""
    _check_distribution_metadata()

    from pypdftomd import extract_text_from_pdf, find_in_pdf, get_pdf_toc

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

        # Single-worker vs. multi-worker spawn/pickle parity in an installed wheel.
        single = extract_text_from_pdf(pdf, workers=1, cache_dir=None)
        parallel = extract_text_from_pdf(pdf, workers=2, cache_dir=None)
        assert single == parallel
        for number in range(1, 9):
            assert f"Portable document page {number}" in single

        # Smoke probe entrypoints against the installed wheel.
        assert find_in_pdf(pdf, "smoke page 3", pages="1-4")["matched_pages"] == "3"
        assert get_pdf_toc(pdf)["page_count"] == 8

        cli = str(
            Path(sys.executable).with_name(
                "pypdftomd.exe" if os.name == "nt" else "pypdftomd"
            )
        )
        env = dict(os.environ)
        env["PYTHONUTF8"] = "1"
        env["PYPDFTOMD_CACHE_DIR"] = str(work / "cache")

        # Exercise both console script and `python -m pypdftomd` entrypoints.
        commands = [
            [cli, str(pdf), "--workers", "2"],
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

        # Verify cache namespace and cache hit reuse.
        cache_files = sorted((work / "cache").glob("pypdftomd-*.md"))
        assert cache_files, "PYPDFTOMD_CACHE_DIR did not produce a pypdftomd-* entry"
        before = {path.name: path.stat().st_mtime_ns for path in cache_files}
        subprocess.run(commands[1], cwd=work, env=env, check=True, capture_output=True)
        assert before == {path.name: path.stat().st_mtime_ns for path in cache_files}

        # Smoke --help, --version, and -o file write.
        for command in (
            [cli, "--help"],
            [sys.executable, "-m", "pypdftomd", "--help"],
        ):
            subprocess.run(command, cwd=work, env=env, check=True, capture_output=True)

        version = subprocess.check_output(
            [cli, "--version"], cwd=work, env=env, encoding="utf-8"
        )
        assert version.strip() == f"pypdftomd {pypdftomd.__version__}"

        skill_text = subprocess.check_output(
            [cli, "--skill"], cwd=work, env=env, encoding="utf-8"
        )
        assert "name: pypdftomd" in skill_text
        assert f'pypdftomd-version: "{pypdftomd.__version__}"' in skill_text

        output_file = work / "report.md"
        subprocess.run(
            [cli, str(pdf), "-o", str(output_file), "--workers", "2"],
            cwd=work,
            env=env,
            check=True,
            capture_output=True,
        )
        assert output_file.read_text(encoding="utf-8").strip() == single.strip()

        # Verify base-only --check-ocr reporting and public package install hint.
        rapid_preflight = subprocess.run(
            [cli, "--check-ocr", "--ocr-engine", "rapid"],
            cwd=work,
            env=env,
            check=False,
            capture_output=True,
            encoding="utf-8",
        )
        assert rapid_preflight.returncode == 1, rapid_preflight.stderr
        rapid_report = json.loads(rapid_preflight.stdout)
        assert rapid_report["selected_engine"] == "rapid" and not rapid_report["available"]
        rapid_msg = rapid_report["backends"]["rapid"]["message"]
        assert "pypdftomd[ocr-rapid]" in rapid_msg

        tess_preflight = subprocess.run(
            [cli, "--check-ocr", "--ocr-engine", "tesseract"],
            cwd=work,
            env=env,
            check=False,
            capture_output=True,
            encoding="utf-8",
        )
        tess_report = json.loads(tess_preflight.stdout)
        assert tess_report["selected_engine"] == "tesseract"
        if tess_report["available"]:
            assert tess_preflight.returncode == 0, tess_preflight.stderr
        else:
            assert tess_preflight.returncode == 1, tess_preflight.stderr
            tess_msg = tess_report["backends"]["tesseract"]["message"]
            assert "TESSERACT_CMD" in tess_msg
            assert "pytesseract" not in tess_msg

        print(
            json.dumps(
                {
                    "version": pypdftomd.__version__,
                    "python": sys.version,
                    "installed": pypdftomd.__file__,
                    "markdown_sha256": hashlib.sha256(single.encode()).hexdigest(),
                    "cache_entries": len(cache_files),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
