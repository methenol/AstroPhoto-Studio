"""Intermediate files: what a finished job leaves behind, removed so that processing a session does not keep
gigabytes of scratch (stack parameter ``cleanup_intermediates``; the agent's setting of the same name).

Measured 2026-11-23: the session folders held 154 GB, the agent's task folders 575 GB (two tasks over 200 GB: 284
registered frames in ``work/process`` and another 284 in Siril's ``drizztmp``).

Two levels for a session:

* ``scratch`` - after a successful Calibrate or Analyse job (the steps that lead to a stack keep what the stack reads):
  the restoration's and the finishing chain's step files and step pictures (``process/restore``, ``process/finish``:
  rewritten by every run, read by nothing after it), the uncropped ``stack_raw.fit`` and its rejection maps (stack.fits, coverage.fits and
  rejection_map.fits are the kept products), registered ``r_*`` frames and Siril's ``drizztmp``.
* ``calibrated`` - after every other job, and after any job that fails, is cancelled or is interrupted by a server
  stop (2026-12-14: only successful complete runs were cleaned, and failed / cancelled runs left 365 GB of calibrated,
  background-subtracted and registered frames): also the calibrated subs and their registered sequence
  (``process/<seq>_NNNNN.fit``, unit folders, links, the star lists).  The next stack calibrates and registers again;
  the frame selection and its overrides (frames.json, overrides.json) are kept, and an ImageMM restore re-registers by
  itself (Session._ensure_calibrated_for_imagemm).

Kept always: stack.fits, linear / starless / stars.fits, the exports, every *.json, logs and scripts, thumbnails,
previews.  An agent task keeps its task record, conversation, captures and outputs; every image in its ``work`` folder
(the agent's step images and Siril sequences) is removed once it is finished - its saved outputs are already in the
dataset's exports (or the task's ``outputs`` folder), and a continued task rebuilds what it needs from the raw subs and
the dataset's stack.
"""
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
    """Remove the images under ``folder`` (any depth: FITS, arrays, and the finishing chain's step pictures
    ``finish/steps/NN_<step>.png``, which only the export's sidecar names - 45 GB of them over 200 sessions,
    2026-12-14), keeping logs/ and scripts/ and every other file."""
    freed = 0
    for root, dirs, files in os.walk(folder):
        dirs[:] = [d for d in dirs if d not in ("logs", "scripts")]
        for f in files:
            if f.lower().endswith((".fit", ".fits", ".fz", ".npy", ".png", ".tif", ".tiff")):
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


_IMAGE_EXT = (".fit", ".fits", ".fz", ".npy", ".npz", ".tif", ".tiff", ".xisf")


def agent_task(task_dir: str) -> int:
    """Every image under an agent task's ``work/`` folder (step images, Siril sequences and their frames, ``drizztmp``)
    plus the sequences' ``.seq`` files and star lists.  Scripts, logs and every other file stay; the task record,
    conversation, captures and ``outputs`` live outside ``work/``.  Returns the bytes freed."""
    work = os.path.join(task_dir, "work")
    if not os.path.isdir(work):
        return 0
    freed = 0
    for root, dirs, files in os.walk(work, topdown=True):
        if "drizztmp" in dirs:
            freed += _rm(os.path.join(root, "drizztmp"))
            dirs.remove("drizztmp")
        for f in files:
            low = f.lower()
            if low.endswith(_IMAGE_EXT) or low.endswith("_.seq") or (os.path.basename(root) == "cache" and low.endswith(".lst")):
                freed += _rm(os.path.join(root, f))
    return freed


def session_dirs(output_root: str) -> list[str]:
    """The session folders directly under the output folder (those with a ``process`` folder): not the agent's, the
    uploads, or hidden / dev folders."""
    out = []
    try:
        names = os.listdir(output_root)
    except OSError:
        return out
    for name in sorted(names):
        if name.startswith((".", "dev_")) or name in ("agent", "uploads"):
            continue
        p = os.path.join(output_root, name)
        if os.path.isdir(os.path.join(p, "process")) and not os.path.islink(p):
            out.append(p)
    return out


def human(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{n} B"
        n /= 1024.0
    return f"{n:.1f} TB"
