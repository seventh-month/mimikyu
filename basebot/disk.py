"""Disk space for builds: clearing out old debug pictures, and how much is free.

Nearly all of ``out/builds`` is each run's ``debug/`` folder (before and after pictures of every
piece, ~100 MB a build), kept for working out why a piece missed. Nothing reads them back, so
they go after a while. Everything else in a run folder stays: it's small, and /resume, Save &
share and /stats read it. data/training_builds is never touched.
"""
from __future__ import annotations

import json
import logging
import shutil
import time
from pathlib import Path

from .stats import _runs, _when

log = logging.getLogger(__name__)

GB = 1024 ** 3
DEBUG = "debug"  # the folder in a run folder that's cleared out


def free_gb(path: str | Path) -> float:
    """Free space on the disk ``path`` is on (or will be on: it may not exist yet)."""
    p = Path(path).absolute()
    while not p.exists() and p != p.parent:
        p = p.parent
    return shutil.disk_usage(p).free / GB


def _in_slot(folder: Path) -> str | None:
    """The run slot 3 holds, for the account whose runs are in ``folder``."""
    from .remote_build import SLOT_FILE
    try:
        return json.loads((folder / SLOT_FILE).read_text(encoding="utf-8")).get("run")
    except (OSError, ValueError, AttributeError):
        return None


def tidy(root: str | Path, days: int, now: float | None = None) -> tuple[int, int]:
    """Delete the debug pictures of runs under ``root`` older than ``days`` days (0: keep them
    all), except each account's newest run and the one in its slot 3: those may still be carried
    on. Returns (runs cleared, bytes freed)."""
    if days <= 0:
        return 0, 0
    now = time.time() if now is None else now
    runs = [d for _, d in _runs(Path(root))]
    keep = {}  # account folder -> names to leave alone
    for d in runs:
        keep.setdefault(d.parent, set()).add(d.name)
    keep = {folder: {max(names), _in_slot(folder)} for folder, names in keep.items()}
    cleared = freed = 0
    for d in runs:
        when, debug = _when(d.name), d / DEBUG
        if when is None or when > now - days * 86400 or d.name in keep[d.parent]:
            continue
        if not debug.is_dir() or debug.is_symlink() or debug.is_junction():
            continue
        try:
            size = sum(f.stat().st_size for f in debug.rglob("*") if f.is_file())
            shutil.rmtree(debug)
        except OSError as e:  # e.g. a picture open in a viewer: next time
            log.warning("couldn't clear %s: %s", debug, e)
            continue
        cleared, freed = cleared + 1, freed + size
    return cleared, freed
