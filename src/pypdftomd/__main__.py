"""Executable module entry point for python -m pypdftomd."""

from __future__ import annotations

import sys

from pypdftomd.cli import main

if __name__ == "__main__":
    sys.exit(main())
