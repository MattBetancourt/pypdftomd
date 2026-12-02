"""Validate a release version and print its changelog section."""

from __future__ import annotations

import argparse
import ast
import re
import tomllib
from datetime import date
from pathlib import Path

_VERSION = r"(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){2}"
_RELEASE_HEADING = re.compile(rf"({_VERSION}) - (\d{{4}}-\d{{2}}-\d{{2}})")


def _python_version(path: Path) -> str:
    """Read the package's literal version or its explicit _version re-export."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        if (
            path.name == "__init__.py"
            and isinstance(node, ast.ImportFrom)
            and (node.module, node.level) in {("pypdftomd._version", 0), ("_version", 1)}
            and any(
                name.name == "__version__" and name.asname in (None, "__version__")
                for name in node.names
            )
        ):
            return _python_version(path.with_name("_version.py"))
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign):
            targets, value = [node.target], node.value
        else:
            continue
        if any(
            isinstance(target, ast.Name) and target.id == "__version__"
            for target in targets
        ):
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                return value.value
            break
    raise ValueError(f"{path}: expected a literal __version__ or an explicit re-export")


def _notes_for(tag: str, root: Path) -> str:
    """Require matching tag, runtime version, and one dated changelog entry."""
    version = tag.removeprefix("v")
    if not tag.startswith("v") or not re.fullmatch(_VERSION, version):
        raise ValueError(f"expected a stable vX.Y.Z tag, got {tag!r}")
    with (root / "pyproject.toml").open("rb") as stream:
        metadata_version = tomllib.load(stream)["project"]["version"]
    runtime_version = _python_version(root / "src/pypdftomd/__init__.py")
    if version != metadata_version or version != runtime_version:
        raise ValueError(
            f"{tag} differs from pyproject.toml ({metadata_version}) "
            f"or the package version ({runtime_version})"
        )

    changelog = (root / "CHANGELOG.md").read_text(encoding="utf-8")
    sections = re.split(r"^## ", changelog, flags=re.MULTILINE)
    notes = []
    for section in sections[1:]:
        heading, _, body = section.partition("\n")
        entry = _RELEASE_HEADING.fullmatch(heading)
        if entry and entry[1] == version:
            date.fromisoformat(entry[2])
            notes.append(body.strip())
    if len(notes) != 1 or not notes[0]:
        raise ValueError(
            f"CHANGELOG.md needs one nonempty '## {version} - YYYY-MM-DD' entry"
        )
    return notes[0]


def main() -> None:
    """Print the release notes for a tag or report a validation error."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", help="stable release tag, for example v0.4.0")
    args = parser.parse_args()
    try:
        notes = _notes_for(args.tag, Path(__file__).resolve().parents[1])
    except (KeyError, OSError, SyntaxError, ValueError) as exc:
        parser.error(str(exc))
    print(notes)


if __name__ == "__main__":
    main()
