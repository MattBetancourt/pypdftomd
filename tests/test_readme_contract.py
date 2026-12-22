"""Contract tests verifying README.md stays aligned with pypdftomd.

Pure standard-library tests (no PyMuPDF/Pillow runtime dependency required)
that check README CLI flags, Python API imports, warning_counts key counts,
referenced SVG assets, and repository links against the live source tree.
"""

from __future__ import annotations

import ast
import importlib.util
import re
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from types import ModuleType

REPO_ROOT = Path(__file__).resolve().parents[1]
README_PATH = REPO_ROOT / "README.md"
CLI_PATH = REPO_ROOT / "src" / "pypdftomd" / "cli.py"
INIT_PATH = REPO_ROOT / "src" / "pypdftomd" / "__init__.py"
MARKERS_PATH = REPO_ROOT / "src" / "pypdftomd" / "markers.py"
TYPES_PATH = REPO_ROOT / "src" / "pypdftomd" / "types.py"

# Flags belonging to external tools mentioned in install/setup examples
# (e.g., `uv tool install --python 3.12 ...`).
_EXTERNAL_TOOL_FLAGS: frozenset[str] = frozenset({"--python"})
_VALID_SVG_ROOT_TAGS: frozenset[str] = frozenset(
    {"svg", "{http://www.w3.org/2000/svg}svg"}
)

_LONG_FLAG_RE = re.compile(r"(?<![A-Za-z0-9_-])--[a-z][a-z0-9-]*(?![A-Za-z0-9_-])")
_PYTHON_FENCE_RE = re.compile(r"```python\s*\n(.*?)```", re.DOTALL)
_SVG_ASSET_RE = re.compile(r"docs/assets/[A-Za-z0-9._-]+\.svg")
_WARNING_COUNT_CLAIM_RE = re.compile(r"\ball\s+(\d+)\s+`warning_counts`\s+keys\b")
_REPO_MAIN_LINK_RE = re.compile(
    r"https://github\.com/MattBetancourt/pypdftomd/(blob|tree)/main/([^)#\s]+)"
)


def _load_markers_module() -> ModuleType:
    """Load zero-dependency markers.py directly without importing PyMuPDF."""
    spec = importlib.util.spec_from_file_location("_pypdftomd_markers", MARKERS_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _is_suppressed_help(call: ast.Call) -> bool:
    """Return True if an `add_argument(...)` call passes `help=argparse.SUPPRESS`."""
    for kw in call.keywords:
        if kw.arg != "help":
            continue
        if (
            isinstance(kw.value, ast.Attribute)
            and isinstance(kw.value.value, ast.Name)
            and kw.value.value.id == "argparse"
            and kw.value.attr == "SUPPRESS"
        ):
            return True
        if isinstance(kw.value, ast.Name) and kw.value.id == "SUPPRESS":
            return True
    return False


def _extract_cli_long_flags(cli_source: str) -> set[str]:
    """Extract documented `--flag` options registered via `add_argument` in cli.py."""
    tree = ast.parse(cli_source)
    flags: set[str] = {"--help"}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_argument"
        ):
            if _is_suppressed_help(node):
                continue
            for arg in node.args:
                if (
                    isinstance(arg, ast.Constant)
                    and isinstance(arg.value, str)
                    and arg.value.startswith("--")
                ):
                    flags.add(arg.value)
    return flags


def _extract_public_all(init_source: str) -> set[str]:
    """Extract the literal string entries of `__all__` from `__init__.py`."""
    tree = ast.parse(init_source)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "__all__":
                    if isinstance(node.value, (ast.List, ast.Tuple)):
                        return {
                            elt.value
                            for elt in node.value.elts
                            if isinstance(elt, ast.Constant)
                            and isinstance(elt.value, str)
                        }
    raise ValueError("Could not find literal __all__ definition in __init__.py")


def _is_classvar_annotation(annotation: ast.expr) -> bool:
    """Return True when a type annotation is `ClassVar` or `ClassVar[...]`."""
    target = annotation.value if isinstance(annotation, ast.Subscript) else annotation
    if isinstance(target, ast.Name) and target.id == "ClassVar":
        return True
    if isinstance(target, ast.Attribute) and target.attr == "ClassVar":
        return True
    return False


def _is_init_false_field(value: ast.expr | None) -> bool:
    """Return True when a dataclass default is `field(..., init=False)`."""
    if not isinstance(value, ast.Call):
        return False
    is_field_call = (isinstance(value.func, ast.Name) and value.func.id == "field") or (
        isinstance(value.func, ast.Attribute) and value.func.attr == "field"
    )
    if not is_field_call:
        return False
    return any(
        kw.arg == "init"
        and isinstance(kw.value, ast.Constant)
        and kw.value.value is False
        for kw in value.keywords
    )


def _extract_extraction_option_fields(types_source: str) -> set[str]:
    """Extract init-accepted dataclass field names from `ExtractionOptions`."""
    tree = ast.parse(types_source)
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "ExtractionOptions":
            return {
                stmt.target.id
                for stmt in node.body
                if isinstance(stmt, ast.AnnAssign)
                and isinstance(stmt.target, ast.Name)
                and not _is_classvar_annotation(stmt.annotation)
                and not _is_init_false_field(stmt.value)
            }
    raise ValueError("Could not find ExtractionOptions class in types.py")


def _find_unknown_readme_flags(
    readme_text: str,
    valid_flags: set[str],
    *,
    external_allowlist: frozenset[str] = _EXTERNAL_TOOL_FLAGS,
) -> list[str]:
    """Return sorted `--flag` tokens in README text absent from `valid_flags`."""
    referenced = set(_LONG_FLAG_RE.findall(readme_text))
    return sorted(referenced - valid_flags - external_allowlist)


def _find_unexported_readme_imports(
    readme_text: str,
    public_all: set[str],
) -> list[str]:
    """Return sorted `from pypdftomd import ...` names missing from `__all__`."""
    missing: set[str] = set()
    for block in _PYTHON_FENCE_RE.findall(readme_text):
        tree = ast.parse(block)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "pypdftomd":
                for alias in node.names:
                    if alias.name not in public_all:
                        missing.add(alias.name)
    return sorted(missing)


def _find_unknown_extraction_option_kwargs(
    readme_text: str,
    valid_fields: set[str],
) -> list[str]:
    """Return sorted `ExtractionOptions(...)` keyword args absent from `valid_fields`."""
    unknown: set[str] = set()
    for block in _PYTHON_FENCE_RE.findall(readme_text):
        tree = ast.parse(block)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            is_options_call = (
                isinstance(node.func, ast.Name) and node.func.id == "ExtractionOptions"
            ) or (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "ExtractionOptions"
            )
            if is_options_call:
                for kw in node.keywords:
                    if kw.arg is not None and kw.arg not in valid_fields:
                        unknown.add(kw.arg)
    return sorted(unknown)


def _find_mismatched_warning_counts(
    readme_text: str,
    expected_count: int,
) -> list[int]:
    """Return stated `warning_counts` key counts that disagree with `expected_count`."""
    claims = [
        int(match.group(1)) for match in _WARNING_COUNT_CLAIM_RE.finditer(readme_text)
    ]
    if not claims:
        raise ValueError(
            "Expected at least one 'all N `warning_counts` keys' claim in README"
        )
    return [count for count in claims if count != expected_count]


def _validate_svg_assets(readme_text: str, repo_root: Path) -> list[str]:
    """Verify every referenced `docs/assets/*.svg` exists and parses as valid SVG XML."""
    svg_paths = sorted(set(_SVG_ASSET_RE.findall(readme_text)))
    if not svg_paths:
        return ["No docs/assets/*.svg references found in README"]
    errors: list[str] = []
    for rel_path in svg_paths:
        asset_path = repo_root / rel_path
        if not asset_path.is_file():
            errors.append(f"Missing SVG asset: {rel_path}")
            continue
        try:
            root = ET.fromstring(asset_path.read_text(encoding="utf-8"))
        except ET.ParseError as exc:
            errors.append(f"Invalid SVG XML in {rel_path}: {exc}")
            continue
        if root.tag not in _VALID_SVG_ROOT_TAGS:
            errors.append(f"Unexpected root element {root.tag!r} in {rel_path}")
    return errors


def _find_broken_repo_links(readme_text: str, repo_root: Path) -> list[str]:
    """Return sorted `blob/main/` or `tree/main/` links that fail type/existence checks."""
    broken: set[str] = set()
    for kind, raw_path in _REPO_MAIN_LINK_RE.findall(readme_text):
        rel_path = raw_path.split("?", 1)[0]
        target = repo_root / rel_path
        if kind == "blob" and not target.is_file():
            broken.add(f"blob/main/{rel_path}")
        elif kind == "tree" and not target.is_dir():
            broken.add(f"tree/main/{rel_path}")
    return sorted(broken)


class ReadmeContractTests(unittest.TestCase):
    """Verify live README.md claims stay synchronized with the codebase."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.readme_text = README_PATH.read_text(encoding="utf-8")
        cls.cli_flags = _extract_cli_long_flags(CLI_PATH.read_text(encoding="utf-8"))
        cls.public_all = _extract_public_all(INIT_PATH.read_text(encoding="utf-8"))
        cls.option_fields = _extract_extraction_option_fields(
            TYPES_PATH.read_text(encoding="utf-8")
        )
        cls.markers = _load_markers_module()

    def test_readme_cli_flags_exist_in_parser(self) -> None:
        unknown = _find_unknown_readme_flags(self.readme_text, self.cli_flags)
        self.assertEqual(unknown, [], f"README references unknown CLI flags: {unknown}")

    def test_readme_python_imports_exist_in_public_all(self) -> None:
        missing = _find_unexported_readme_imports(self.readme_text, self.public_all)
        self.assertEqual(missing, [], f"README imports unexported symbols: {missing}")

    def test_readme_extraction_options_kwargs_exist(self) -> None:
        unknown = _find_unknown_extraction_option_kwargs(
            self.readme_text, self.option_fields
        )
        self.assertEqual(
            unknown, [], f"README passes unknown ExtractionOptions kwargs: {unknown}"
        )

    def test_readme_warning_counts_claim_matches_markers(self) -> None:
        expected = len(self.markers._WARNING_TYPE_MARKERS)
        mismatched = _find_mismatched_warning_counts(self.readme_text, expected)
        self.assertEqual(
            mismatched,
            [],
            f"README warning_counts key count mismatch (expected {expected}): {mismatched}",
        )

    def test_readme_svg_assets_exist_and_parse_as_svg_xml(self) -> None:
        errors = _validate_svg_assets(self.readme_text, REPO_ROOT)
        self.assertEqual(errors, [], f"README SVG asset errors: {errors}")

    def test_readme_repository_links_resolve_in_tree(self) -> None:
        broken = _find_broken_repo_links(self.readme_text, REPO_ROOT)
        self.assertEqual(broken, [], f"README links to missing repo paths: {broken}")


class ReadmeContractValidatorSelfTests(unittest.TestCase):
    """Prove each README contract validator catches real drift."""

    def test_detects_unknown_and_suppressed_cli_flags(self) -> None:
        cli_src = (
            "parser.add_argument('--pages')\n"
            "parser.add_argument('--hidden-alias', help=argparse.SUPPRESS)\n"
        )
        flags = _extract_cli_long_flags(cli_src)
        self.assertEqual(flags, {"--help", "--pages"})
        sample = (
            "Run `pypdftomd report.pdf --nonexistent-flag --hidden-alias --pages 1-2`."
        )
        unknown = _find_unknown_readme_flags(sample, flags)
        self.assertEqual(unknown, ["--hidden-alias", "--nonexistent-flag"])

    def test_detects_unexported_python_import(self) -> None:
        sample = (
            "```python\nfrom pypdftomd import extract_text_from_pdf, ghost_api\n```"
        )
        missing = _find_unexported_readme_imports(sample, {"extract_text_from_pdf"})
        self.assertEqual(missing, ["ghost_api"])

    def test_detects_unknown_extraction_option_kwargs_and_excludes_non_init_fields(
        self,
    ) -> None:
        types_src = (
            "class ExtractionOptions:\n"
            "    workers: int = 1\n"
            "    SHARED: ClassVar[int] = 1\n"
            "    computed: str = field(init=False, default='')\n"
        )
        fields = _extract_extraction_option_fields(types_src)
        self.assertEqual(fields, {"workers"})
        sample = (
            "```python\n"
            "ExtractionOptions(workers=2, bogus_flag=True)\n"
            "pypdftomd.ExtractionOptions(SHARED=1, computed='x')\n"
            "```"
        )
        unknown = _find_unknown_extraction_option_kwargs(sample, fields)
        self.assertEqual(unknown, ["SHARED", "bogus_flag", "computed"])

    def test_detects_mismatched_warning_count(self) -> None:
        sample = "See the glossary for all 9 `warning_counts` keys."
        self.assertEqual(_find_mismatched_warning_counts(sample, 11), [9])

    def test_detects_missing_and_invalid_svg_assets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            assets = root / "docs" / "assets"
            assets.mkdir(parents=True)
            (assets / "broken.svg").write_text(
                "<svg><unclosed></svg>", encoding="utf-8"
            )
            (assets / "wrong-root.svg").write_text("<not-svg/>", encoding="utf-8")
            sample = (
                "docs/assets/missing.svg "
                "docs/assets/broken.svg "
                "docs/assets/wrong-root.svg"
            )
            errors = _validate_svg_assets(sample, root)
        self.assertEqual(len(errors), 3)
        self.assertTrue(any("Missing SVG asset" in err for err in errors))
        self.assertTrue(any("Invalid SVG XML" in err for err in errors))
        self.assertTrue(any("Unexpected root element" in err for err in errors))

    def test_detects_broken_and_mismatched_repo_links(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "LICENSE").write_text("AGPL", encoding="utf-8")
            (root / "docs").mkdir()
            sample = (
                "[ok-file](https://github.com/MattBetancourt/pypdftomd/blob/main/LICENSE?plain=1) "
                "[ok-dir](https://github.com/MattBetancourt/pypdftomd/tree/main/docs) "
                "[wrong-blob-dir](https://github.com/MattBetancourt/pypdftomd/blob/main/docs) "
                "[wrong-tree-file](https://github.com/MattBetancourt/pypdftomd/tree/main/LICENSE) "
                "[missing](https://github.com/MattBetancourt/pypdftomd/blob/main/docs/missing.md#sec)"
            )
            broken = _find_broken_repo_links(sample, root)
        self.assertEqual(
            broken,
            [
                "blob/main/docs",
                "blob/main/docs/missing.md",
                "tree/main/LICENSE",
            ],
        )


if __name__ == "__main__":
    unittest.main()
