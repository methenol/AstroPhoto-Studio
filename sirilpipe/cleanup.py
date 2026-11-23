"""Intermediate files: what a finished job leaves behind, removed so that processing a session does not keep
gigabytes of scratch (stack parameter ``cleanup_intermediates``; the agent's setting of the same name).

Measured 2026-11-23: the session folders held 154 GB, the agent's task folders 575 GB (two tasks over 200 GB: 284
registered frames in ``work/process`` and another 284 in Siril's ``drizztmp``).

Two levels for a session:

* ``scratch`` - after every successful job: the restoration's and the finishing chain's step files
  (``process/restore``, ``process/finish``: rewritten by every run, read by nothing after it), the uncropped
  ``stack_raw.fit`` and its rejection maps (stack.fits, coverage.fits and rejection_map.fits are the kept products),
  registered ``r_*`` frames and Siril's ``drizztmp`` (normally deleted by the stage already; a cancelled run leaves them).
* ``calibrated`` - after a complete run (Run everything, mosaic): also the calibrated subs and their registered
  sequence (``process/<seq>_NNNNN.fit``, unit folders, links, the star lists).  The next stack calibrates and
  registers again (minutes); the frame selection and its overrides (frames.json, overrides.json) are kept, and an
  ImageMM restore re-registers by itself (Session._imagemm_stage).

Kept always: stack.fits, linear / starless / stars.fits, the exports, every *.json, logs and scripts, thumbnails,
previews.  An agent task keeps everything but its Siril sequences' frames and ``drizztmp`` (single images, scripts,
logs, captures and exports stay); it can rebuild a sequence from the raw subs if it is continued."""
from __future__ import annotations

import glob
import logging
import os
import re
import shutil

log = logging.getLogger(__name__)

_FRAME = re.compile(r"^(?P<seq>.+?)_?(?P<num>\d{5})\.(fit|fits|fz|fit\.fz)$", re.IGNORECASE)


def _size(path: str) -> int:
    try:
        if os.path.islink(path):
            return 0
        if os.path.isdir(path):
            return sum(_size(os.path.join(r, f)) for r, _, fs in os.walk(path) for f in fs)
        return os.path.getsize(path)
    except OSError:
        return 0


def _rm(path: str) -> int:
    n = _size(path)
    try:
        if os.path.isdir(path) and not os.path.islink(path):
            shutil.rmtree(path, ignore_errors=True)
        else:
            os.remove(path)
    except OSError:
        return 0
    return n


def _fits_in(folder: str) -> int:
    """Remove the FITS files under ``folder`` (any depth), keeping logs/ and scripts/ and every other file."""
    freed = 0
    for root, dirs, files in os.walk(folder):
        dirs[:] = [d for d in dirs if d not in ("logs", "scripts")]
        for f in files:
            if f.lower().endswith((".fit", ".fits", ".fz", ".npy")):
                freed += _rm(os.path.join(root, f))
    return freed


def session_scratch(session_dir: str) -> int:
    """The ``scratch`` level (module docstring).  Returns the bytes freed."""
    process = os.path.join(session_dir, "process")
    if not os.path.isdir(process):
        return 0
    freed = 0
    for sub in ("restore", "finish"):
        if os.path.isdir(os.path.join(process, sub)):
            freed += _fits_in(os.path.join(process, sub))
    for pat in ("stack_raw*.fit*", "*rejmap*.fit*", "stack_raw_g*.fit*", "stack_sub_*.fit*", "r_*.fit", "r_*.seq"):
        for p in glob.glob(os.path.join(process, pat)):
            freed += _rm(p)
    if os.path.isdir(os.path.join(process, "drizztmp")):
        freed += _rm(os.path.join(process, "drizztmp"))       # (process/imagemm: the stage removes it itself, unless a kept dev store)
    return freed


def session_calibrated(session_dir: str) -> int:
    """The ``calibrated`` level on top of ``scratch``: the calibrated subs and their sequence (the registration cache).
    Returns the bytes freed."""
    from . import workflow
    process = os.path.join(session_dir, "process")
    if not os.path.isdir(process):
        return 0
    freed = session_scratch(session_dir)
    before = _size(process)
    workflow.clean_process_dir(process)          # sequences, frames, links, src/u*/cache folders; logs and scripts kept
    return freed + max(0, before - _size(process))


def agent_task(task_dir: str) -> int:
    """An agent task's Siril sequences (every ``<name>_.seq`` with its ``<name>_NNNNN`` frames and star lists) and
    ``drizztmp`` folders under ``work/``.  Returns the bytes freed."""
    work = os.path.join(task_dir, "work")
    if not os.path.isdir(work):
        return 0
    freed = 0
    for root, dirs, files in os.walk(work, topdown=True):
        if "drizztmp" in dirs:
            freed += _rm(os.path.join(root, "drizztmp"))
            dirs.remove("drizztmp")
        seqs = {f[:-len("_.seq")] for f in files if f.endswith("_.seq")}
        if not seqs:
            continue
        for f in files:
            m = _FRAME.match(f)
            if f.endswith("_.seq") or (m and (m.group("seq") in seqs or m.group("seq").rstrip("_") in seqs)):
                freed += _rm(os.path.join(root, f))
        cache = os.path.join(root, "cache")
        if os.path.isdir(cache):
            for f in os.listdir(cache):
                m = _FRAME.match(f.replace(".lst", ".fit"))
                if f.endswith(".lst") and m and m.group("seq").rstrip("_") in seqs:
                    freed += _rm(os.path.join(cache, f))
    return freed


def human(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{n} B"
        n /= 1024.0
    return f"{n:.1f} TB"
