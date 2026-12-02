"""Keep implicit parent VCS ignore files outside the proposed source archive."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class CustomBuildHook(BuildHookInterface):
    """Remove backend-generated VCS ignore additions from the sdist allowlist."""

    def initialize(self, version: str, build_data: dict[str, Any]) -> None:
        """Retain explicit package inputs while excluding VCS ignore files."""
        force_include: dict[str, str] = build_data["force_include"]
        for source, destination in list(force_include.items()):
            if Path(destination).name in {".gitignore", ".hgignore"}:
                del force_include[source]
