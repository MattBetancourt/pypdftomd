"""Synthetic public contract smoke tests for pypdftomd.

Runs in full inside environments where pypdftomd and PyMuPDF are installed
(such as CI's installed-wheel venv) and skips gracefully in bare Python
environments without runtime dependencies.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_REQUIRE_CONTRACT_TESTS = bool(
    os.environ.get("PYPDFTOMD_REQUIRE_CONTRACT_TESTS") or os.environ.get("CI")
)

try:
    import pymupdf

    import pypdftomd
except ModuleNotFoundError:  # pragma: no cover - bare non-wheel environment
    if _REQUIRE_CONTRACT_TESTS:
        raise
    pymupdf = None
    pypdftomd = None


def _build_text_pdf(path: Path) -> None:
    """Create a minimal synthetic single-page PDF with embedded text."""
    assert pymupdf is not None
    with pymupdf.open() as doc:
        page = doc.new_page(width=612, height=792)
        page.insert_text((72, 72), "Quarterly Overview", fontsize=18)
        page.insert_text(
            (72, 110),
            "Embedded text extraction remains deterministic across runs.",
            fontsize=11,
        )
        doc.save(path)


def _build_bordered_table_pdf(path: Path) -> None:
    """Create a synthetic single-page PDF with a bordered 3x3 table."""
    assert pymupdf is not None
    rows = [
        ["Region", "Quarter", "Revenue"],
        ["North", "Q1", "120"],
        ["South", "Q2", "185"],
    ]
    x_edges = [72.0, 212.0, 352.0, 492.0]
    y_edges = [100.0, 128.0, 156.0, 184.0]

    with pymupdf.open() as doc:
        page = doc.new_page(width=612, height=792)
        page.insert_text((72, 72), "Regional Summary", fontsize=16)

        shape = page.new_shape()
        for y in y_edges:
            shape.draw_line((x_edges[0], y), (x_edges[-1], y))
        for x in x_edges:
            shape.draw_line((x, y_edges[0]), (x, y_edges[-1]))
        shape.finish(color=(0, 0, 0), width=1.0)
        shape.commit()

        for row_idx, row in enumerate(rows):
            baseline_y = y_edges[row_idx] + 19.0
            for col_idx, cell in enumerate(row):
                page.insert_text(
                    (x_edges[col_idx] + 10.0, baseline_y),
                    cell,
                    fontsize=11,
                )
        doc.save(path)


@unittest.skipIf(
    pymupdf is None or pypdftomd is None,
    "pymupdf and pypdftomd must be installed to run public contract smoke tests",
)
class PublicSmokeContractTests(unittest.TestCase):
    """Verify core public API and CLI contracts on synthetic PDFs."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory(prefix="pypdftomd-contract-")
        self.addCleanup(self._tmpdir.cleanup)
        self.work = Path(self._tmpdir.name)
        self.env = dict(os.environ)
        self.env["PYTHONUTF8"] = "1"

    def test_embedded_text_extraction(self) -> None:
        assert pypdftomd is not None
        pdf = self.work / "text.pdf"
        _build_text_pdf(pdf)

        markdown = pypdftomd.extract_text_from_pdf(pdf, workers=1, cache_dir=None)
        self.assertIn("Quarterly Overview", markdown)
        self.assertIn(
            "Embedded text extraction remains deterministic across runs.",
            markdown,
        )

    def test_bordered_table_to_markdown(self) -> None:
        assert pypdftomd is not None
        pdf = self.work / "table.pdf"
        _build_bordered_table_pdf(pdf)

        markdown = pypdftomd.extract_text_from_pdf(pdf, workers=1, cache_dir=None)
        self.assertIn("| Region | Quarter | Revenue |", markdown)
        self.assertIn("| --- |", markdown)
        self.assertIn("| North | Q1 | 120 |", markdown)
        self.assertIn("| South | Q2 | 185 |", markdown)

    def test_cli_analyze_json_output(self) -> None:
        pdf = self.work / "analyze.pdf"
        _build_text_pdf(pdf)

        proc = subprocess.run(
            [sys.executable, "-m", "pypdftomd", "--analyze", str(pdf)],
            cwd=self.work,
            env=self.env,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["page_count"], 1)
        self.assertEqual(payload["assessed_pages"], "1")
        self.assertIn("dense_vector_pages", payload)
        self.assertIn("dense_image_pages", payload)
        self.assertIn("tabular_pages_needing_visual_verification", payload)

    def test_cli_version(self) -> None:
        assert pypdftomd is not None
        proc = subprocess.run(
            [sys.executable, "-m", "pypdftomd", "--version"],
            cwd=self.work,
            env=self.env,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        self.assertEqual(proc.stdout.strip(), f"pypdftomd {pypdftomd.__version__}")

    def test_cli_json_schema_v1(self) -> None:
        assert pypdftomd is not None
        pdf = self.work / "json_mode.pdf"
        _build_text_pdf(pdf)

        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "pypdftomd",
                "--json",
                "--workers",
                "1",
                "--no-cache",
                str(pdf),
            ],
            cwd=self.work,
            env=self.env,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["schema_version"], 1)
        self.assertEqual(payload["version"], pypdftomd.__version__)
        self.assertIn("Quarterly Overview", payload["markdown"])
        self.assertFalse(payload["has_warnings"])
        self.assertEqual(payload["pages_with_warnings"], [])

    def test_cli_invalid_args_exit_code_2_no_writes(self) -> None:
        before = sorted(p.name for p in self.work.iterdir())
        proc = subprocess.run(
            [sys.executable, "-m", "pypdftomd", "--definitely-not-a-flag"],
            cwd=self.work,
            env=self.env,
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        self.assertEqual(proc.returncode, 2)
        after = sorted(p.name for p in self.work.iterdir())
        self.assertEqual(after, before)

    def test_cli_batch_output_dir(self) -> None:
        in_dir = self.work / "inputs"
        out_dir = self.work / "outputs"
        in_dir.mkdir()
        _build_text_pdf(in_dir / "a.pdf")
        _build_bordered_table_pdf(in_dir / "b.pdf")

        subprocess.run(
            [
                sys.executable,
                "-m",
                "pypdftomd",
                "--workers",
                "1",
                "--no-cache",
                "--output-dir",
                str(out_dir),
                str(in_dir / "a.pdf"),
                str(in_dir / "b.pdf"),
            ],
            cwd=self.work,
            env=self.env,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        md_files = sorted(out_dir.glob("*.md"))
        self.assertEqual(len(md_files), 2)
        a_files = sorted(out_dir.glob("a*.md"))
        b_files = sorted(out_dir.glob("b*.md"))
        self.assertEqual(len(a_files), 1)
        self.assertEqual(len(b_files), 1)
        self.assertIn("Quarterly Overview", a_files[0].read_text(encoding="utf-8"))
        self.assertIn(
            "| Region | Quarter | Revenue |",
            b_files[0].read_text(encoding="utf-8"),
        )

    def test_cli_tables_output_and_fail_on_warning(self) -> None:
        pdf = self.work / "table_export.pdf"
        tables_dir = self.work / "tables"
        _build_bordered_table_pdf(pdf)

        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "pypdftomd",
                "--workers",
                "1",
                "--no-cache",
                "--tables-output",
                str(tables_dir),
                "--fail-on-warning",
                str(pdf),
            ],
            cwd=self.work,
            env=self.env,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        csv_files = sorted(tables_dir.glob("*.csv"))
        self.assertEqual(len(csv_files), 1)
        self.assertIn(str(csv_files[0]), proc.stdout)
        csv_text = csv_files[0].read_text(encoding="utf-8")
        self.assertIn("Region,Quarter,Revenue", csv_text)
        self.assertIn("North,Q1,120", csv_text)


if __name__ == "__main__":
    unittest.main()
