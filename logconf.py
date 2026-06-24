"""Logging configuration shared by the CLI entry points.

Stdlib only (no heavy imports), so `plots.py` / `select_best.py` can use it without pulling
torch. Each entry point calls `setup_logging()` once in main(); modules log via the
`logging` module functions. Level comes from the LOGLEVEL env var (default INFO).
"""
from __future__ import annotations

import logging
import os


def setup_logging(level: str | None = None) -> None:
    logging.basicConfig(
        level=level or os.environ.get("LOGLEVEL", "INFO"),
        format="%(asctime)s %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
