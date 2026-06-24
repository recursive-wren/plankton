"""Provenance stamp for generated artifacts: git SHA + key package versions + seed.

Stamps every generated result file so a reader can re-run and verify any number. Returns a
one-line markdown italic footer.
"""
from __future__ import annotations

import subprocess
import sys


def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def package_versions() -> dict:
    out = {}
    for name in ("numpy", "scipy", "sklearn", "torch", "timm"):
        try:
            out[name] = __import__(name).__version__
        except Exception:
            out[name] = "n/a"
    return out


def provenance_line(seed=None, extra: dict | None = None) -> str:
    parts = [f"git {git_sha()}", f"python {sys.version.split()[0]}"]
    parts += [f"{k} {v}" for k, v in package_versions().items()]
    if seed is not None:
        parts.append(f"seed {seed}")
    if extra:
        parts += [f"{k} {v}" for k, v in extra.items()]
    return "_Generated: " + " | ".join(parts) + "._"
