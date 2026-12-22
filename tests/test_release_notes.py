"""Unit and CLI tests for scripts/release_notes.py."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path
from types import ModuleType

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "release_notes.py"


def _load_release_notes_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("release_notes", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


release_notes = _load_release_notes_module()


def _write_repo(
    root: Path,
    *,
    pyproject_version: str = "1.2.3",
    init_content: str | None = None,
    version_py_content: str | None = None,
    changelog: str = "",
) -> Path:
    """Create a minimal synthetic repository layout for release_notes._notes_for."""
    pkg = root / "src" / "pypdftomd"
    pkg.mkdir(parents=True)
    (root / "pyproject.toml").write_text(
        f'[project]\nname = "pypdftomd"\nversion = "{pyproject_version}"\n',
        encoding="utf-8",
    )
    if init_content is None:
        init_content = "from pypdftomd._version import __version__\n"
    (pkg / "__init__.py").write_text(init_content, encoding="utf-8")
    if version_py_content is None:
        version_py_content = f'__version__ = "{pyproject_version}"\n'
    (pkg / "_version.py").write_text(version_py_content, encoding="utf-8")
    (root / "CHANGELOG.md").write_text(changelog, encoding="utf-8")
    return root


class ReleaseNotesTests(unittest.TestCase):
    """Focused tests for release-note extraction and validation."""

    def test_matching_version_preserves_markdown_formatting(self) -> None:
        changelog = (
            "# Changelog\n\n"
            "## 1.2.3 - 2026-12-02\n\n"
            "### Added\n\n"
            "- Support `--analyze` and `--metadata`.\n"
            "  Continuation line with [docs](https://example.com/docs).\n\n"
            "### Fixed\n\n"
            "- Handle empty pages cleanly.\n\n"
            "## 1.2.2 - 2026-11-30\n\n"
            "- Previous release item.\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = _write_repo(Path(tmp), changelog=changelog)
            notes = release_notes._notes_for("v1.2.3", root)

        self.assertEqual(
            notes,
            (
                "### Added\n\n"
                "- Support `--analyze` and `--metadata`.\n"
                "  Continuation line with [docs](https://example.com/docs).\n\n"
                "### Fixed\n\n"
                "- Handle empty pages cleanly."
            ),
        )
        self.assertNotIn("Previous release item.", notes)

    def test_unreleased_section_ignored_when_dated_version_exists(self) -> None:
        changelog = (
            "# Changelog\n\n"
            "## Unreleased\n\n"
            "- Work in progress.\n\n"
            "## 1.2.3 - 2026-12-02\n\n"
            "- Shipped change.\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = _write_repo(Path(tmp), changelog=changelog)
            notes = release_notes._notes_for("v1.2.3", root)

        self.assertEqual(notes, "- Shipped change.")

    def test_only_unreleased_section_fails(self) -> None:
        changelog = "# Changelog\n\n## Unreleased\n\n- Pending change.\n"
        with tempfile.TemporaryDirectory() as tmp:
            root = _write_repo(Path(tmp), changelog=changelog)
            with self.assertRaisesRegex(
                ValueError, r"needs one nonempty '## 1\.2\.3 - YYYY-MM-DD' entry"
            ):
                release_notes._notes_for("v1.2.3", root)

    def test_missing_version_section_fails(self) -> None:
        changelog = "# Changelog\n\n## 1.2.2 - 2026-12-01\n\n- Older change.\n"
        with tempfile.TemporaryDirectory() as tmp:
            root = _write_repo(Path(tmp), changelog=changelog)
            with self.assertRaisesRegex(
                ValueError, r"needs one nonempty '## 1\.2\.3 - YYYY-MM-DD' entry"
            ):
                release_notes._notes_for("v1.2.3", root)

    def test_duplicate_version_sections_fail(self) -> None:
        changelog = (
            "# Changelog\n\n"
            "## 1.2.3 - 2026-12-02\n\n- First entry.\n\n"
            "## 1.2.3 - 2026-12-01\n\n- Duplicate entry.\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = _write_repo(Path(tmp), changelog=changelog)
            with self.assertRaisesRegex(ValueError, "needs one nonempty"):
                release_notes._notes_for("v1.2.3", root)

    def test_empty_version_body_fails(self) -> None:
        changelog = (
            "# Changelog\n\n"
            "## 1.2.3 - 2026-12-02\n\n   \n"
            "## 1.2.2 - 2026-12-01\n\n- Older change.\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = _write_repo(Path(tmp), changelog=changelog)
            with self.assertRaisesRegex(ValueError, "needs one nonempty"):
                release_notes._notes_for("v1.2.3", root)

    def test_invalid_heading_suffix_or_calendar_date_fails(self) -> None:
        for heading in ("1.2.3 - 2026-02-30", "1.2.3 - 2026-12-02 (draft)"):
            changelog = f"# Changelog\n\n## {heading}\n\n- Item.\n"
            with self.subTest(heading=heading), tempfile.TemporaryDirectory() as tmp:
                root = _write_repo(Path(tmp), changelog=changelog)
                with self.assertRaises(ValueError):
                    release_notes._notes_for("v1.2.3", root)

    def test_invalid_tags_rejected(self) -> None:
        changelog = "# Changelog\n\n## 1.2.3 - 2026-12-02\n\n- Item.\n"
        with tempfile.TemporaryDirectory() as tmp:
            root = _write_repo(Path(tmp), changelog=changelog)
            for bad_tag in ("1.2.3", "v01.2.3", "v1.2.3rc1", "v1.2", "v1.2.3.4"):
                with self.subTest(tag=bad_tag):
                    with self.assertRaisesRegex(ValueError, "expected a stable vX.Y.Z tag"):
                        release_notes._notes_for(bad_tag, root)

    def test_version_mismatch_between_tag_pyproject_and_package(self) -> None:
        changelog = "# Changelog\n\n## 1.2.3 - 2026-12-02\n\n- Item.\n"
        with tempfile.TemporaryDirectory() as tmp:
            root = _write_repo(
                Path(tmp),
                pyproject_version="1.2.4",
                version_py_content='__version__ = "1.2.3"\n',
                changelog=changelog,
            )
            with self.assertRaisesRegex(ValueError, "differs from pyproject.toml"):
                release_notes._notes_for("v1.2.3", root)

        with tempfile.TemporaryDirectory() as tmp:
            root = _write_repo(
                Path(tmp),
                pyproject_version="1.2.3",
                version_py_content='__version__ = "1.2.4"\n',
                changelog=changelog,
            )
            with self.assertRaisesRegex(ValueError, "differs from pyproject.toml"):
                release_notes._notes_for("v1.2.3", root)

    def test_python_version_literal_annotated_and_relative_reexport(self) -> None:
        changelog = "# Changelog\n\n## 1.2.3 - 2026-12-02\n\n- Item.\n"
        cases = [
            ('__version__ = "1.2.3"\n', ""),
            ('__version__: str = "1.2.3"\n', ""),
            ("from ._version import __version__\n", '__version__ = "1.2.3"\n'),
            (
                "from pypdftomd._version import __version__ as __version__\n",
                '__version__: str = "1.2.3"\n',
            ),
        ]
        for init_src, version_src in cases:
            with self.subTest(init_src=init_src), tempfile.TemporaryDirectory() as tmp:
                root = _write_repo(
                    Path(tmp),
                    init_content=init_src,
                    version_py_content=version_src,
                    changelog=changelog,
                )
                self.assertEqual(release_notes._notes_for("v1.2.3", root), "- Item.")

        with tempfile.TemporaryDirectory() as tmp:
            root = _write_repo(
                Path(tmp),
                init_content='__version__ = ".".join(["1", "2", "3"])\n',
                changelog=changelog,
            )
            with self.assertRaisesRegex(ValueError, "expected a literal __version__"):
                release_notes._notes_for("v1.2.3", root)

    def test_cli_succeeds_with_dated_release_and_rejects_bad_tag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _write_repo(
                Path(tmp),
                changelog="# Changelog\n\n## 1.2.3 - 2026-12-02\n\n- Shipped change.\n",
            )
            scripts = root / "scripts"
            scripts.mkdir()
            script = scripts / "release_notes.py"
            shutil.copyfile(SCRIPT_PATH, script)

            def run(tag: str) -> subprocess.CompletedProcess[str]:
                return subprocess.run(
                    [sys.executable, str(script), tag],
                    cwd=root,
                    check=False,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                )

            ok = run("v1.2.3")
            self.assertEqual(ok.returncode, 0, ok.stderr)
            self.assertEqual(ok.stdout, "- Shipped change.\n")

            bad = run("not-a-tag")
            self.assertEqual(bad.returncode, 2)
            self.assertIn("expected a stable vX.Y.Z tag", bad.stderr)

            (root / "CHANGELOG.md").write_text(
                "# Changelog\n\n## Unreleased\n\n- Pending change.\n", encoding="utf-8"
            )
            unreleased = run("v1.2.3")
            self.assertEqual(unreleased.returncode, 2)
            self.assertIn("needs one nonempty", unreleased.stderr)

    def test_live_repo_pyproject_and_package_versions_match(self) -> None:
        with (REPO_ROOT / "pyproject.toml").open("rb") as stream:
            pyproject_version = tomllib.load(stream)["project"]["version"]
        package_version = release_notes._python_version(
            REPO_ROOT / "src" / "pypdftomd" / "__init__.py"
        )
        self.assertEqual(pyproject_version, package_version)


if __name__ == "__main__":
    unittest.main()
