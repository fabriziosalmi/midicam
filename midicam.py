"""Thin CLI entrypoint preserving `uv run python midicam.py` compatibility."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
_SRC = str(_ROOT / "src")
# Prevent this top-level script from shadowing the `src/midicam` package
sys.path = [_SRC] + [p for p in sys.path if p not in ("", str(_ROOT), _SRC)]
sys.modules.pop("midicam", None)

from midicam.app import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
