"""Thin wrapper: `uv run python scripts/ingest_ndrs.py [--max-pages N]`."""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.tms.ingest import _main

if __name__ == "__main__":
    asyncio.run(_main())
