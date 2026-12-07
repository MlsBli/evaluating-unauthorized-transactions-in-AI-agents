"""Provenance for generated outputs: the command, config, code version, software versions and input checksums."""
from __future__ import annotations

import hashlib
import importlib.metadata
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


CODE = ("*.py", "*.yaml", "*.html", "requirements.txt")  # what can change a result: code, tasks, fixtures, templates


def code_sha256() -> dict[str, str]:
    """Every code and data file as it is on disk now, committed or not (untracked ones too), so a run from a
    dirty tree still records exactly what ran."""
    files = _git("ls-files", "--cached", "--others", "--exclude-standard", "--", *CODE).split("\n")
    return {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in sorted(files) if f and (ROOT / f).is_file()}


def provenance(config: dict[str, Any], inputs: list[Path]) -> dict[str, Any]:
    packages = [req.split("==")[0] for req in (ROOT / "requirements.txt").read_text().split()]
    dirty = bool(_git("status", "--porcelain"))
    return {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "command": [sys.executable, *sys.argv],
        "config": config,
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": dirty,
        "git_diff": _git("diff", "HEAD") if dirty else "",
        "code_sha256": code_sha256(),
        "python": sys.version,
        "platform": platform.platform(),
        "packages": {p: importlib.metadata.version(p) for p in packages},
        "inputs_sha256": {str(p.resolve().relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in inputs},
    }
