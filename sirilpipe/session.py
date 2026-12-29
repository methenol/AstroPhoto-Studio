"""Session: the object the web server / v1 API / CLI drive (DESIGN section 2).

One Session = one dataset (one folder, or several night folders of the same target) with its cache
directory ``<workdir>/<slug>/`` (DESIGN section 3).  Siril does the pre-processing; the post-stack
stages (restore, star removal, auto-finish, export, preview) live in ``sirilpipe.post`` and are imported
lazily so this module works (and is testable) without it.

Progress: every long step calls ``progress(i, n, msg)``; the stage names are DESIGN section 2's list.
Cancel / pause: cooperative through ``checkpoint()`` (called by every progress callback and by the Siril
runner while it streams output; it kills the child process through ``Cancelled``).
"""
from __future__ import annotations

import collections
import contextlib
import glob
import hashlib
import logging
import math
import os
import re
import shutil
import statistics
import threading
import time
import uuid
from datetime import datetime

import numpy as np

from . import __version__, calibration, chanalign, darkscale, dataset, defects, fitsio, stackpost, tools, workflow
from .dataset import Frame, FrameSet
from .siril import SirilError, SirilRunner, parse_seq, quote
from .util import (Cancelled, clean_json, dataset_slug, read_json, restoration_done, slugify, split_folders,  # noqa: F401
                   write_json)

log = logging.getLogger("sirilpipe")

SESSION_FORMAT = 1
# Siril's dark optimisation (calibrate -opt: the dark's thermal part scaled to minimise the noise of light - dark; needs a bias of
# the lights' own offset).  Off by default: it has not been validated on a dataset here - DWARF 3's only bias (made for its flats,
# 200 ADU) is above its darks (190) and lights (198), so the optimisation is refused for it (``_bias_fits_dark``) and the k = 1.25 it
# produced with that bias (IC 1805, 2026-11-30) measured nothing.
DARK_OPT_DEFAULT = False
# Warm / cold pixels found on the lights (sirilpipe.defects) by default.  IC 1805 (DWARF 3, 144 x 30 s, 2026-11-30): 0.43 % of the
# sensor flagged; the linear stack's sky noise 3.6-5.6 % lower per channel, the compare-warp transients 1.45 % -> 0.58 % of the
# pixel-frames, star photometry unchanged at every brightness (only a constant per-channel factor from the re-measured normalisation).
DEFECT_MAP_DEFAULT = True
# The master dark's pixel pattern scaled to what the lights hold of it (sirilpipe.darkscale; needs no bias, unlike -opt).  Pattern left
# in held-out raw subs, rms ADU without a dark / with the master as it is / scaled (DWARF 3, 2026-12-24): C 31 30 s, dark 13 C too warm
# 44.8 / 84.9 / 29.4 (k 0.30); C 34 90 s, 8 C too warm 79.4 / 94.7 / 38.2 (k 0.45); Sh2-134 60 s, 1 C 19.5 / 8.6 / 8.1 (k 0.86).
DARK_SCALING_DEFAULT = True
# Red and blue put on the green of every sub in the registration's resampling (sirilpipe.chanalign): atmospheric dispersion.  Sh2-132
# (DWARF 3 dual-band, 2026-12-24): red 0.31 px from green in the stack, 0.01 px after; star flux unchanged at every brightness.
CHANNEL_ALIGNMENT_DEFAULT = True
SWAP_NAME = "stack_original.fits"        # stack.fits while post.restore reads imagemm.fits in its place
_IMAGEMM_WARNED = False                  # log "ImageMM unavailable" once per process
STAGES = ["Scanning frames", "Calibrating", "Registering (pass 1/2)", "Registering (pass 2/2)",
          "Applying registration", "Stacking", "Cropping", "Plate solving"]


class PreviewSuperseded(Cancelled):
    """A newer preview of the dataset was requested while this one waited for the render lock or rendered (a ``Cancelled``, so the steps
    that re-raise a cancel stop for it too)."""


def read_seq_nums(path: str) -> list[int]:
    """The file number of each image of a Siril sequence."""
    from .imagemm_stage import read_seq
    return read_seq(path)["nums"]


def local_copy_enabled() -> bool:
    """``ASTROPHOTO_LOCAL_COPY``: jobs read the subs from a local copy (Session.local_copy)."""
    return os.environ.get("ASTROPHOTO_LOCAL_COPY", "").strip().lower() in ("1", "true", "yes", "on")


def local_copy_dir(workdir: str) -> str:
    """``ASTROPHOTO_LOCAL_DIR``, else ``<workdir>/.local_copy``.  Shared by the jobs on that output volume; each job
    gets a folder of its own under it (``Session.local_copy``), so the root is a location, never a working set."""
    return os.path.abspath(os.environ.get("ASTROPHOTO_LOCAL_DIR") or os.path.join(workdir, ".local_copy"))


LOCAL_STALE_SECONDS = 12 * 3600.0     # a job's copy older than this is not being copied into any more


def _reap_local_copies(root: str) -> None:
    """Delete what a dead job left in the copy root, and nothing that belongs to a job still running.

    A job's folder is named ``<session>-<pid>-<token>`` (``Session.local_copy``), so its owner is knowable: the
    folder goes when that pid no longer answers, or when the folder is older than ``LOCAL_STALE_SECONDS`` even if it
    does -- a container restart recycles pids, and a copy that old is not being written into (the measured copy of a
    session's subs takes well under a minute).  Anything not in that shape is debris from the time the root itself
    was the working folder.  Deleting a live job's copy is the bug this guards: that is what a second job entering
    the shared root used to do to a running one."""
    now = time.time()
    for name in os.listdir(root) if os.path.isdir(root) else []:
        p = os.path.join(root, name)
        pid = None
        parts = name.rsplit("-", 2)
        if len(parts) == 3 and len(parts[2]) == 8:
            try:
                pid = int(parts[1])
            except ValueError:
                pid = None
        alive = False
        if pid:
            try:
                os.kill(pid, 0)
                alive = True
            except ProcessLookupError:
                alive = False
            except PermissionError:                       # someone else's process: it answers, so it is alive
                alive = True
        if alive:
            try:
                alive = now - os.path.getmtime(p) < LOCAL_STALE_SECONDS
            except OSError:
                alive = False
        if alive:
            continue
        if os.path.isdir(p) and not os.path.islink(p):
            shutil.rmtree(p, ignore_errors=True)
        else:
            with contextlib.suppress(OSError):
                os.remove(p)


_ORIENTATIONS = {"identity": lambda a: a, "rot180": lambda a: a[:, ::-1, ::-1], "flipud": lambda a: a[:, ::-1, :], "fliplr": lambda a: a[:, :, ::-1]}


def _integer_offset(ref: np.ndarray, img: np.ndarray, win: int = 768) -> tuple[int, int, float]:
    """Where ``ref``'s pixel (0, 0) lies in ``img`` (both (3, h, w), one pixel grid up to a whole-pixel shift): the peak of the normalised
    cross-correlation (cv2.TM_CCOEFF_NORMED) of ``ref``'s central window, log-scaled green plane, searched over all of ``img``."""
    import cv2
    def lg(a):
        g = np.asarray(a[1], np.float32)
        return np.ascontiguousarray(np.log(np.maximum(g, 1e-5)), dtype=np.float32)
    R, I = lg(ref), lg(img)
    h, w = R.shape
    s = min(win, h // 2, w // 2)
    y0, x0 = h // 2 - s // 2, w // 2 - s // 2
    res = cv2.matchTemplate(I, R[y0:y0 + s, x0:x0 + s], cv2.TM_CCOEFF_NORMED)
    _, mx, _, loc = cv2.minMaxLoc(res)
    return int(loc[0] - x0), int(loc[1] - y0), float(mx)


def place_on(ref: np.ndarray, img: np.ndarray) -> tuple[np.ndarray, dict]:
    """``img`` (a stack of the same registration, any canvas) on ``ref``'s pixel grid: the orientation (plate solving turns an upside-down
    stack north-up, so stack.fits may be turned against Siril's raw output) and the whole-pixel offset with the best template match."""
    best = None
    for name, f in _ORIENTATIONS.items():
        o = np.ascontiguousarray(f(img))
        dx, dy, sc = _integer_offset(ref, o)
        if best is None or sc > best[0]:
            best = (sc, name, dx, dy, o)
    sc, name, dx, dy, o = best
    if sc >= 0.98:
        return stackpost.paste(o, ref.shape[1:], -dx, -dy), {"orientation": name, "offset": [dx, dy], "match": round(sc, 4)}
    # not the same pixel grid: a stack registered again picked another reference frame (two nights' field rotation, IC 1805: a trial's stack at
    # 13-17 px FWHM against the held-out's 6) - registered by its stars (astroalign similarity on the brightest point sources), Lanczos warp
    import astroalign as aa
    import cv2
    from .lab.objectives import star_points
    try:
        hw = lambda a_: np.ascontiguousarray(np.moveaxis(a_, 0, -1))
        tf, _ = aa.find_transform(star_points(hw(img)), star_points(hw(ref)), max_control_points=120)
        M = tf.params[:2].astype(np.float64)
        H, W = ref.shape[1:]
        out = np.stack([cv2.warpAffine(np.ascontiguousarray(img[c], dtype=np.float32), M, (W, H), flags=cv2.INTER_LANCZOS4, borderValue=0.0)
                        for c in range(img.shape[0])])
        return np.clip(out, 0.0, None), {"orientation": "registered", "match_integer": round(sc, 4), "rotation_deg": round(float(np.degrees(tf.rotation)), 4),
                                         "scale": round(float(tf.scale), 6), "translation": [round(float(v), 2) for v in tf.translation]}
    except Exception as e:                                       # noqa: BLE001
        return stackpost.paste(o, ref.shape[1:], -dx, -dy), {"orientation": name, "offset": [dx, dy], "match": round(sc, 4), "register_error": str(e)[:200]}


class Session:
    """All state for one dataset.  Thread-safe for the server's pattern (one job at a time per dataset;
    status/frames reads from request threads)."""

    def __init__(self, folders: str | list[str], workdir: str = "output", limit: int | None = None):
        self.folders = split_folders(folders)
        if not self.folders:
            raise ValueError("no dataset folder given")
        self.folder = os.pathsep.join(self.folders)
        self.workdir = os.path.abspath(workdir)
        self.dir = os.path.join(self.workdir, dataset_slug(self.folders))
        os.makedirs(self.dir, exist_ok=True)
        self.process = os.path.join(self.dir, "process")
        self.calib_dir = os.path.join(self.dir, "calib")
        self.limit = limit                       # development option: only the first N subs
        self.fs: FrameSet | None = None
        self.infos: list[Frame] = []
        self.analysis: dict | None = read_json(self._p("analysis.json"))
        self.overrides: dict[str, bool] = read_json(self._p("overrides.json"), {}) or {}
        self.calib_report: dict | None = None
        self.calib_candidates: list = []
        self.calib_error: str | None = None
        self.lock = threading.RLock()
        self.cancel_flag = threading.Event()
        self.pause_flag = threading.Event()
        self.preview_lock = threading.Lock()     # one preview render at a time (they share process/preview)
        self._local: dict[str, str] = {}         # original path -> local copy while local_copy() is active
        self._local_root: str | None = None      # the local copy's folder while local_copy() is active
        self._local_progress = None
        self.timings: dict[str, float] = read_json(os.path.join(self.process, "timings.json"), {}) or {}
        self._rows: list[dict] | None = None
        self._units: list[workflow.Unit] = []

    # ------------------------------------------------------------------ helpers
    def _p(self, *names: str) -> str:
        return os.path.join(self.dir, *names)

    @property
    def cancel_requested(self) -> bool:
        return self.cancel_flag.is_set()

    @property
    def meta(self) -> dict:
        return read_json(self._p("stack_meta.json"), {}) or {}

    def checkpoint(self) -> bool:
        """Called between units of work: waits while paused, raises ``Cancelled`` once cancelled."""
        while self.pause_flag.is_set() and not self.cancel_flag.is_set():
            time.sleep(0.25)
        if self.cancel_flag.is_set():
            raise Cancelled()
        return False

    def _cb(self, progress):
        """A progress callback that also polls cancel/pause (the server relies on that)."""
        def f(i, n, msg):
            if progress:
                progress(i, n, msg)
            self.checkpoint()
        return f

    def _runner(self, progress) -> SirilRunner:
        os.makedirs(self.process, exist_ok=True)
        return SirilRunner(self.process, progress=self._cb(progress), checkpoint=self.checkpoint)

    def _time(self, stage: str, seconds: float) -> None:
        self.timings[stage] = round(seconds, 1)
        try:
            write_json(os.path.join(self.process, "timings.json"), self.timings)
        except OSError:
            pass

    def _path(self, f: Frame) -> str:
        return self._local.get(f.path, f.path)

    # ------------------------------------------------------------------ scanning / calibration
    @property
    def calib_prefs(self) -> dict:
        return {**calibration.DEFAULT_PREFS, **(read_json(self._p("calib_prefs.json"), {}) or {})}

    def set_calib_prefs(self, prefs: dict) -> dict:
        new = {**self.calib_prefs, **{k: v for k, v in (prefs or {}).items() if k in calibration.DEFAULT_PREFS}}
        write_json(self._p("calib_prefs.json"), new)
        return new

    def scan(self, progress=None) -> list[Frame]:
        """Read the headers, classify, and choose calibration masters."""
        with self.lock:
            p = self._cb(progress)
            p(0, 1, "Scanning frames")
            fs = dataset.scan(self.folders, limit=self.limit, progress=p)
            if not fs:
                raise RuntimeError(f"No light frames (FITS) found in {', '.join(self.folders)}")
            self.fs = fs
            self.infos = fs.frames
            self.calib_error = None
            self.calib_report, self.calib_candidates = calibration.find_and_choose(fs, self.calib_prefs)
            note = next((n for n in self.calib_report.get("notes", []) if "unreadable" in n), None)
            self.calib_error = note
            p(1, 1, f"Scanning frames ({len(fs.frames)} subs)")
            return self.infos

    def _calib_signature(self, report: dict | None):
        if not report:
            return None
        return [(report.get(k) or {}).get("path") for k in ("dark", "flat", "bias")]

    def run_calibration(self, progress=None) -> dict:
        """Find the masters, build the ones that come as raw frames, record the choice.  ``changed_analysis``
        is True when the chosen masters differ from the ones the registration was made with (the registration
        is then stale and dropped)."""
        with self.lock:
            before = read_json(self._p("calibration.json"), {}) or {}
            self.scan(progress)
            units = self._make_units(debayer=False)
            self._ensure_masters(units, progress)
            after = self._calib_signature(self.calib_report)
            changed = bool(self._rows is not None or os.path.exists(self._p("frames.json"))) and \
                self._calib_signature(before.get("report")) != after
            if changed:
                self._drop_analysis()
            info = self.calibration_info(with_candidates=False)
            write_json(self._p("calibration.json"), info)
            return {"changed_analysis": changed, "summary": (self.calib_report or {}).get("summary")}

    def _drop_analysis(self) -> None:
        self.analysis = None
        self._rows = None
        for f in ("frames.json", "analysis.json"):
            if os.path.exists(self._p(f)):
                os.remove(self._p(f))
        st = os.path.join(self.process, "state.json")
        if os.path.exists(st):
            os.remove(st)

    def calibration_info(self, with_candidates: bool = True) -> dict:
        """What the calibration panel shows: the rig, the lights' settings, the masters chosen and the ones that
        would fit (``candidates``)."""
        if self.fs is None:
            self.scan()
        fs, f0 = self.fs, self.fs.first
        profile = {"telescope": f0.telescope or f0.instrument or "", "instrument": f0.instrument,
                   "sensor": fs.sensor, "bayer": f0.bayer, "focallen": f0.focallen, "pixsize": f0.pixsize,
                   "width": f0.width, "height": f0.height, "camera_slot": f0.camera_slot, "bit_depth": 16,
                   "device_rejected": sum(1 for f in fs.frames + [f for g in fs.exposure_groups for f in g.frames] if f.device_rejected),
                   "kind": fs.kind}
        out = {"profile": profile, "n_lights": len(fs.frames), "prefs": self.calib_prefs,
               "env": os.environ.get("ASTROPHOTO_CALIB", ""), "error": self.calib_error,
               "report": self.calib_report}
        if with_candidates:
            out["candidates"] = calibration.candidate_listing(self.calib_candidates)
        return clean_json(out)

    def set_calibration(self, prefs: dict) -> dict:
        """Alias of ``set_calib_prefs`` (DESIGN section 2 name)."""
        return self.set_calib_prefs(prefs)

    # ------------------------------------------------------------------ units & masters
    @staticmethod
    def _exposure_combine(stack_params: dict | None) -> str:
        """How the exposure groups of a dataset are combined (stack parameter ``exposure_combine``):

        * ``blend`` (default): groups within ``dataset.HDR_RATIO`` of each other are one Siril stack, groups that far
          apart or more are stacked apart and HDR-blended (``stackpost.hdr_blend``: A. Knagg-Baugh's HDR_Blender, the
          inverse-variance MLE in radiance, which keeps the star cores the long subs clip);
        * ``joint``: every exposure in one Siril stack (additive + scale normalisation onto the reference frame; the
          long subs' clipped cores are averaged with the short subs' measured ones).
        ``hdr: false`` (the old key) means ``joint``."""
        sp = stack_params or {}
        v = str(sp.get("exposure_combine") or "").lower()
        if v in dataset.EXPOSURE_COMBINE:
            return v
        return "joint" if sp.get("hdr", True) in (False, 0, "false", "off") else "blend"

    @staticmethod
    def _normalisation(stack_params: dict | None) -> str:
        """How the frames are put on one scale before Siril integrates them (stack parameter ``normalisation``):
        ``photometric`` (default) = each frame's channels scaled by the flux ratio of common stars (photonorm), Siril
        then matching the sky pedestal (``-norm=add``); ``addscale`` = Siril's own location + dispersion scale."""
        v = str((stack_params or {}).get("normalisation") or "photometric").lower()
        return v if v in workflow.NORMALISATIONS else "photometric"

    def _photometric(self, seq: str, rows: list[dict], inc: list[int], sp: dict, rs: dict, medf, progress,
                     tiers: dict[int, int] | None = None, tier_refs: dict[int, list[int]] | None = None) -> tuple[str, dict]:
        """Photometric normalisation of the registered frames (``photonorm``) when the setting asks for it: returns
        (Siril ``-norm=`` for the stack, report).  Frames that do not allow it (too few common stars) keep Siril's
        addscale for the whole stack - recorded, not hidden."""
        from . import photonorm
        if self._normalisation(sp) != "photometric":
            return "addscale", {"method": "addscale", "applied": False, "why": "normalisation = addscale (setting)"}
        from .imagemm_stage import read_seq
        t0 = time.time()
        src_nums = read_seq(os.path.join(self.process, f"{seq}_.seq"))["nums"]
        radius = float(np.clip(2.0 * float(medf or 3.0) * float(rs.get("scale", 1.0)), 3.0, 12.0))
        rep = photonorm.normalise_sequence(self.process, seq, rows, inc, src_nums, radius, tiers=tiers, tier_refs=tier_refs,
                                           progress=self._cb(progress))
        self._time("photometric_normalisation", time.time() - t0)
        if not rep.get("applied"):
            log.warning("photometric normalisation not applied (%s): Siril addscale", rep.get("why"))
            return "addscale", {"method": "addscale", **rep}
        return "add", {"method": "photometric", **rep}

    def _hdr_wanted(self, stack_params: dict | None = None) -> bool:
        """An HDR blend: the dataset's exposures span more than one blend tier and ``exposure_combine`` is ``blend``."""
        return bool(self.fs and len(set(self.fs.blend_tiers())) > 1 and self._exposure_combine(stack_params) == "blend")

    def _assign_tiers(self, rows: list[dict], stack_params: dict | None) -> bool:
        """Set every row's ``tier`` (the stack it goes into) from its exposure; True when there is more than one (HDR)."""
        tier_of: dict[tuple, int] = {}
        if self._hdr_wanted(stack_params):
            for g, t in zip(self.fs.hdr_groups(), self.fs.blend_tiers()):
                tier_of[(round(g.exptime, 2), round(g.gain, 1))] = t
        for r in rows:
            r["tier"] = tier_of.get((round(r.get("exptime") or 0.0, 2), round(r.get("gain") or 0.0, 1)), 0)
        return len({r["tier"] for r in rows}) > 1

    def _make_units(self, debayer: bool, hdr: bool = False) -> list[workflow.Unit]:
        """One unit per (exposure group x night folder), each with its own calibration masters (a 60 s dark
        for the 60 s subs), whether the groups are later blended or stacked together.  A single unit works in the
        process dir itself.  (``hdr`` is kept for the callers; the units do not depend on it.)"""
        fs = self.fs
        groups = fs.hdr_groups() or [None]
        spec: list[tuple[int, str, list[Frame]]] = []
        for gi, g in enumerate(groups):
            frames = g.frames if g is not None else fs.frames
            for folder in fs.folders:
                frs = [f for f in frames if f.folder == folder]
                if frs:
                    spec.append((gi, folder, frs))
        # Siril makes no sequence of a single image ("No sequence `light' found" in calibrate): a night folder that
        # holds one sub of a group (the DWARF rejected the rest as failed_) cannot be calibrated as a unit of its
        # own.  It is left out when other units carry the stack; a dataset of one sub fails in _ensure_registered.
        self.dropped_subs = []
        if len(spec) > 1:
            keep = [s for s in spec if len(s[2]) >= 2]
            if keep:
                self.dropped_subs = [f.name for s in spec if len(s[2]) < 2 for f in s[2]]
                if self.dropped_subs:
                    log.warning("leaving out %d sub(s) alone in their night folder (Siril cannot calibrate a "
                                "one-image sequence): %s", len(self.dropped_subs), ", ".join(self.dropped_subs))
                spec = keep
        units: list[workflow.Unit] = []
        for k, (gi, folder, frs) in enumerate(spec):
            single = len(spec) == 1
            d = self.process if single else os.path.join(self.process, f"u{k + 1}")
            if single:
                rep = self.calib_report or {}
            else:
                sub = FrameSet(folders=[folder], frames=frs, kind=fs.kind, sensor=fs.sensor,
                               calibration_files=fs.calibration_files)
                rep = calibration.choose(sub, self.calib_candidates, self.calib_prefs)
            units.append(workflow.Unit(index=k, dir=d, frames=frs, calib=rep, group=gi))
        return units

    def _ensure_masters(self, units: list[workflow.Unit], progress=None, dark_opt: bool = False, dark_scaling: bool = False) -> None:
        """Build raw-frame masters through Siril (cached by name = hash of the frames) and calibrate DWARF-style
        flat masters with the bias.  Fills ``unit.masters`` with the file names to pass to Siril.  ``dark_scaling``: the dark's
        pixel pattern scaled to each unit's lights (``darkscale``; the scaled master is a file of the session, the original stays)."""
        runner = None
        for u in units:
            rep = u.calib or {}
            if not rep.get("enabled", True):
                continue
            paths: dict[str, str] = {}
            for kind in ("bias", "dark", "flat"):
                c = rep.get(kind)
                if not c:
                    continue
                if c.get("raw_frames"):
                    target = os.path.join(self.calib_dir, c["master_name"])
                    if not os.path.exists(target):
                        runner = runner or self._runner(progress)
                        work = os.path.join(self.calib_dir, "work_" + c["master_name"].rsplit(".", 1)[0])
                        shutil.rmtree(work, ignore_errors=True)
                        os.makedirs(os.path.join(work, "src"))
                        for i, src in enumerate(c["raw_frames"], 1):
                            os.symlink(src, os.path.join(work, "src", f"{kind}_{i:05d}.fit"))
                        bias = paths.get("bias") if kind == "flat" else None
                        t0 = time.time()
                        runner.run(workflow.master_script(kind, work, target[:-4], bias),
                                   f"master_{kind}", expect=[target],
                                   label=f"Calibrating: master {kind} ({len(c['raw_frames'])} frames)")
                        self._time(f"master_{kind}", time.time() - t0)
                        shutil.rmtree(work, ignore_errors=True)
                    paths[kind] = target
                else:
                    paths[kind] = c["path"]
            fb = rep.get("flat_bias")
            if paths.get("flat") and paths.get("bias") and fb and not (rep["flat"] or {}).get("raw_frames"):
                # an already-stacked flat master still carries the bias pedestal
                stem = os.path.splitext(os.path.basename(paths["flat"]))[0]
                bstem = os.path.splitext(os.path.basename(paths["bias"]))[0]
                prefix = f"cal_{hashlib.sha1(bstem.encode()).hexdigest()[:6]}_"
                out = os.path.join(self.calib_dir, f"{prefix}{stem}.fit")
                if not os.path.exists(out):
                    os.makedirs(self.calib_dir, exist_ok=True)
                    runner = runner or self._runner(progress)
                    runner.run(workflow.flat_bias_script(self.calib_dir, paths["flat"], paths["bias"], prefix),
                               "flat_bias", expect=[out], label="Calibrating: flat master")
                paths["flat"] = out
            if paths.get("dark") and paths.get("bias") and dark_opt and self._bias_fits_dark(paths["bias"], paths["dark"], u):
                # dark optimisation keeps the bias: Siril takes it out of the lights AND the dark before scaling the dark's
                # thermal signal (calibrate -opt needs both masters), so it is not subtracted twice
                u.dark_opt = True
            elif paths.get("dark"):
                paths.pop("bias", None)               # never bias + dark on lights (it would be subtracted twice)
                if dark_scaling:
                    paths["dark"] = self._scaled_dark(u, paths["dark"], progress)
            u.masters = paths

    def _scaled_dark(self, u: workflow.Unit, dark: str, progress=None) -> str:
        """The unit's dark with its pattern scaled to the unit's lights, or ``dark`` itself (``u.dark_scale`` says which and why)."""
        t0 = time.time()
        if progress:
            progress(0, 1, "Calibrating: fitting the dark to the subs")
        try:
            path, u.dark_scale = darkscale.scaled_master(dark, [self._path(f) for f in u.frames], self.calib_dir, self.checkpoint,
                                                         names=[f.path for f in u.frames])
        except (OSError, ValueError, StopIteration) as e:
            path, u.dark_scale = dark, {"applied": False, "k": 1.0, "why": f"not measured: {e}"}
            log.warning("dark scaling: %s", u.dark_scale["why"])
        self._time("dark_scaling", time.time() - t0)
        return path

    # ------------------------------------------------------------------ registration / analysis
    @staticmethod
    def _banding_param(sp: dict | None) -> bool | None:
        """The stack parameter (``pattern_correction``, the API contract's key; ``banding`` as an alias): None = not given."""
        sp = sp or {}
        v = sp.get("pattern_correction", sp.get("banding"))
        return None if v is None else v not in (False, 0, "false", "off")

    @staticmethod
    def _frame_bkg_param(sp: dict | None) -> bool | None:
        """The stack parameter ``local_norm`` (per-frame background, workflow.FRAME_BKG_*): None = not given."""
        v = (sp or {}).get("local_norm")
        return None if v is None else v not in (False, 0, "false", "off")

    def _frame_bkg_unit(self, u: workflow.Unit, seq: str, pattern: str | None, progress) -> None:
        """Siril ``seqsubsky`` on the calibrated subs of one unit (workflow.frame_bkg_script), installed over ``<seq>_NNNNN.fit``."""
        n = len(u.frames)
        prefix = workflow.frame_bkg_prefix(pattern)
        r = SirilRunner(self.process, progress=self._cb(progress), checkpoint=self.checkpoint)
        r.run(workflow.frame_bkg_script(u, seq, pattern), f"frame_bkg_{u.index + 1}", expect=[os.path.join(u.dir, f"{prefix}{seq}_{n:05d}.fit")],
              count_glob=os.path.relpath(os.path.join(u.dir, f"{prefix}{seq}_[0-9]*.fit"), self.process), total=n,
              label="Per-frame background (Siril seqsubsky)")
        if pattern is not None:
            workflow.banding_cleanup(u.dir, seq, ("CFA", "bkg_CFA"))
        if workflow.banding_install(u.dir, seq, prefix) != n:
            raise SirilError(f"per-frame background: {n} subs expected in {u.dir}")
        if pattern is not None:
            workflow.banding_cleanup(u.dir, seq, ("mCFA_bkg_CFA",))
        else:
            seqf = os.path.join(u.dir, f"bkg_{seq}_.seq")
            if os.path.exists(seqf):
                os.remove(seqf)

    def _banding_on(self, units: list[workflow.Unit], debayer: bool, banding: bool) -> str | None:
        """Bayer pattern to de-band with (None: switched off, demosaic path, or not a Bayer mosaic: mono data are not touched)."""
        pat = (units[0].frames[0].bayer or "").upper() if units and units[0].frames else ""
        return pat if banding and not debayer and pat in workflow.BANDING_PATTERNS else None

    def _band_unit(self, u: workflow.Unit, seq: str, pattern: str, progress) -> None:
        """Row-noise removal on the calibrated CFA subs of one unit: each Bayer plane less its sky row offsets (``workflow.deband_sub``), in place."""
        from concurrent.futures import ThreadPoolExecutor
        paths = sorted(glob.glob(os.path.join(u.dir, f"{seq}_[0-9]*.fit")))
        if not paths:
            raise SirilError(f"banding: no calibrated subs in {u.dir}")
        cb = self._cb(progress)                                        # also polls cancel / pause
        with ThreadPoolExecutor(max(1, min(8, os.cpu_count() or 1))) as ex:
            for i, _ in enumerate(ex.map(workflow.deband_sub, paths)):
                cb(i + 1, len(paths), f"Banding (sky row offsets, {i + 1}/{len(paths)})")

    def _defect_map(self, seq: str, seqd, units: list[workflow.Unit], debayer: bool, progress) -> dict:
        """Warm / cold pixels found on the calibrated subs themselves (``sirilpipe.defects``), session by session, and corrected in place
        by Siril's ``seqcosme_cfa`` with each session's own list - after the registration (whose transforms tell where the sky moved under
        each pixel), before it is applied."""
        if debayer:
            return {"applied": False, "why": "debayered subs (the defects are found per Bayer lattice of CFA subs)"}
        t0 = time.time()
        fr = [f for f in seqd.frames if f.H is not None and f.fwhm]
        paths = [os.path.join(self.process, f"{seq}_{f.filenum:05d}.fit") for f in fr]
        if len(paths) < 8 or not all(os.path.exists(p) for p in paths):
            return {"applied": False, "why": f"{len(paths)} registered subs on disk (needs 8 to tell persistence)"}
        from astropy.io import fits as _f
        sizes = {tuple(_f.getheader(p).get(k) for k in ("NAXIS1", "NAXIS2")) for p in paths[:: max(1, len(paths) // 16)]}
        if len(sizes) > 1:
            return {"applied": False, "why": "subs of different sizes (binning): one sensor map cannot cover them"}
        # the session (calibration unit) of every frame of the merged sequence, which holds them unit by unit
        of = [k for k, u in enumerate(units) for _ in u.frames]
        if len(of) != len(seqd.frames):
            of = [0] * len(seqd.frames)
        of_frame = {f.filenum: k for f, k in zip(seqd.frames, of)}
        try:
            maps, rep = defects.find_units(paths, [f.H for f in fr], float(np.median([f.fwhm for f in fr])), [of_frame[f.filenum] for f in fr],
                                           progress=self._cb(progress))
        except Exception as e:                                        # noqa: BLE001  the stack goes on without it, recorded
            log.warning("defect map not made: %s", e)
            return {"applied": False, "why": f"measurement failed: {e}"}
        for r in rep.get("units", []):
            u = units[r["unit"]].frames[0]
            r["unit"] = f"{os.path.basename(os.path.dirname(u.path))} {u.exptime} s gain {u.gain}"
        if not any((m != 0).any() for m in maps.values()):
            return {**rep, "applied": False, "why": "no persistent defect found"}
        runner = self._runner(progress)
        several = len(set(of)) > 1
        for k, m in maps.items():
            if not (m != 0).any():
                continue
            nums = [n for n, j in of_frame.items() if j == k]
            lst = os.path.join(self.process, f"defects_from_lights{f'_{k + 1}' if several else ''}.lst")
            defects.write_list(m, lst)
            # one session of the merged sequence: a sequence of links to its frames, which Siril reads and writes anew as dm_*
            sub = f"dmu{k + 1}" if several else seq
            if several:
                for i, n in enumerate(nums, 1):
                    os.symlink(f"{seq}_{n:05d}.fit", os.path.join(self.process, f"{sub}_{i:05d}.fit"))
            try:
                runner.run(f"cd {quote(self.process)}\nseqcosme_cfa {sub} {quote(lst)} -prefix=dm_\n", f"defect_map{f'_{k + 1}' if several else ''}",
                           expect=[f"dm_{sub}_{i:05d}.fit" for i in ((1, len(nums)) if several else (nums[0],))],
                           count_glob=f"dm_{sub}_[0-9]*.fit", total=len(nums), label="Correcting warm / cold pixels found on the lights")
                for i, n in enumerate(nums, 1):
                    os.replace(os.path.join(self.process, f"dm_{sub}_{i if several else n:05d}.fit"), os.path.join(self.process, f"{seq}_{n:05d}.fit"))
            finally:
                for f in glob.glob(os.path.join(self.process, f"dm_{sub}_*")) + (glob.glob(os.path.join(self.process, f"{sub}_*")) if several else []):
                    os.remove(f)
        self._time("defect_map", time.time() - t0)
        return {**rep, "applied": True, "command": f"seqcosme_cfa {seq} defects_from_lights.lst" + (" (one list per session)" if several else ""),
                "method": "persistent outliers over same-colour neighbours in sensor coordinates, session by session (sirilpipe.defects)"}

    def _bias_fits_dark(self, bias: str, dark: str, unit) -> bool:
        """A dark is the bias plus thermal signal, so a bias whose level is above the dark's is not these frames' offset (another
        gain or offset setting: DWARF 3's only bias, made for its flats, reads 200 ADU against a 30 s gain-60 dark of 190 and raw
        lights of 198 - with it ``calibrate -opt`` scaled a negative 'thermal' frame and left the subs at -240 ADU).  Recorded on the
        unit (``dark_opt_refused``) when refused."""
        try:
            from astropy.io import fits as _f
            lb = float(np.median(np.asarray(_f.getdata(bias), dtype=np.float64)[::8, ::8]))
            ld = float(np.median(np.asarray(_f.getdata(dark), dtype=np.float64)[::8, ::8]))
        except Exception as e:                                        # noqa: BLE001
            unit.dark_opt_refused = f"bias / dark not readable: {e}"
            return False
        if lb > ld:
            unit.dark_opt_refused = (f"the bias master ({os.path.basename(bias)}, median {lb:g}) is above the dark ({os.path.basename(dark)}, "
                                     f"median {ld:g}): not these frames' offset, so the dark's thermal part cannot be scaled")
            return False
        return True

    @staticmethod
    def _dark_scaling_report(units: list[workflow.Unit], asked: bool) -> dict:
        """What the dark scaling did, one entry per unit with a dark."""
        if not asked:
            return {"applied": False, "why": "dark_scaling = off (setting)"}
        reps = [{"exptime": u.frames[0].exptime, "gain": u.frames[0].gain, "subs": len(u.frames),
                 **(u.dark_scale or {"applied": False, "why": "dark_optimisation (calibrate -opt) scales this dark"})}
                for u in units if u.masters.get("dark") and u.frames]
        if not reps:
            return {"applied": False, "why": "no dark master"}
        return {"applied": any(r["applied"] for r in reps), "method": "glow and pixel pattern of the master scaled to the raw subs' (sirilpipe.darkscale)", "units": reps}

    def _dark_opt_coefficients(self) -> dict | None:
        """{min, median, max} of the dark coefficients Siril's ``calibrate -opt`` logged ("Dark optimization of image N: k0=..."),
        from the newest calibrate logs; None when none were logged."""
        ks = []
        newest: dict[str, str] = {}                      # one log per unit: the newest (older runs' logs stay in logs/)
        for f in sorted(glob.glob(os.path.join(self.process, "logs", "calibrate_*.log")), key=os.path.getmtime):
            newest[os.path.basename(f).split("-")[0]] = f
        for f in newest.values():
            try:
                with open(f, encoding="utf-8", errors="replace") as fh:
                    ks += [float(m) for m in re.findall(r"Dark optimization of image \d+: k0=([0-9.eE+-]+)", fh.read())]
            except (OSError, ValueError):
                pass
        if not ks:
            return None
        return {"min": round(min(ks), 4), "median": round(float(np.median(ks)), 4), "max": round(max(ks), 4), "frames": len(ks)}

    @staticmethod
    def _defect_map_param(sp: dict | None) -> bool | None:
        """The stack parameter ``defect_map`` (warm / cold pixels from the lights): None = not given."""
        v = (sp or {}).get("defect_map")
        return None if v is None else v not in (False, 0, "false", "off")

    @staticmethod
    def _dark_opt_param(sp: dict | None) -> bool | None:
        """The stack parameter ``dark_optimisation`` (Siril calibrate -opt): None = not given."""
        v = (sp or {}).get("dark_optimisation")
        return None if v is None else v not in (False, 0, "false", "off")

    @staticmethod
    def _dark_scaling_param(sp: dict | None) -> bool | None:
        """The stack parameter ``dark_scaling`` (the dark's pattern scaled to the lights): None = not given."""
        v = (sp or {}).get("dark_scaling")
        return None if v is None else v not in (False, 0, "false", "off")

    def _signature(self, units: list[workflow.Unit], debayer: bool, banding: str | None = None, frame_bkg: bool = False,
                   defect_map: bool = False) -> dict:
        h = hashlib.sha1()
        for u in units:
            for f in u.frames:
                try:
                    st = os.stat(f.path)
                    h.update(f"{f.path}:{st.st_size}:{int(st.st_mtime)}".encode())
                except OSError:
                    h.update(f.path.encode())
            for k in sorted(u.masters):
                p = u.masters[k]
                h.update(f"{k}:{p}:{os.path.getmtime(p) if os.path.exists(p) else 0}".encode())
        h.update(("|".join(f"g{u.group}" for u in units)).encode())
        h.update(("|".join(f"o{int(u.dark_opt)}" for u in units)).encode())
        return {"format": SESSION_FORMAT, "frames": h.hexdigest(), "debayer": debayer,
                "register": workflow.REGISTER_ARGS, "n": sum(len(u.frames) for u in units),
                "banding": ["sky_rows", workflow.SKY_ROW_BLOCKS, workflow.SUB_SKY_SIGMAS, banding] if banding else None,
                **({"frame_bkg": workflow.FRAME_BKG_DEGREE} if frame_bkg else {}),
                **({"defect_map": [defects.Z_LIM, defects.PERSIST, defects.MAX_SKY_REPEAT, "per unit"]} if defect_map else {})}

    def _ordered_frames(self, units: list[workflow.Unit]) -> list[Frame]:
        return [f for u in units for f in u.frames]

    def _debayer(self, stack_params: dict | None) -> bool:
        return str((stack_params or {}).get("mode", "auto")).lower() == "demosaic"

    def _ensure_registered(self, progress, sensitivity: float, debayer: bool = False, force: bool = False,
                           hdr: bool | None = None, banding: bool | None = None, frame_bkg: bool | None = None,
                           dark_opt: bool | None = None, defect_map: bool | None = None, dark_scaling: bool | None = None) -> dict:
        """Calibrate + 2-pass registration unless the process dir already holds a registration of exactly
        these inputs.  Returns the state dict."""
        if self.fs is None:
            self.scan(progress)
        hdr = self._hdr_wanted() if hdr is None else hdr
        units = self._make_units(debayer, hdr)
        n_subs = sum(len(u.frames) for u in units)
        if n_subs < dataset.MIN_STACK_SUBS:
            # (Siril would fail on it with "No sequence `light' found": it makes no sequence of a single image)
            raise RuntimeError(f"only {n_subs} sub(s) in this dataset; at least {dataset.MIN_STACK_SUBS} are needed to "
                               f"register and stack")
        st_path = os.path.join(self.process, "state.json")
        state = read_json(st_path, {}) or {}
        # dark_opt=None (analysis, ImageMM's re-calibration): keep what the registered state was made with
        dopt = bool(state.get("dark_opt_requested", DARK_OPT_DEFAULT) if dark_opt is None else dark_opt)
        # (a state from before the option was made without it)
        dscale = bool(state.get("dark_scaling_requested", DARK_SCALING_DEFAULT if not state else False) if dark_scaling is None else dark_scaling)
        self._ensure_masters(units, progress, dark_opt=dopt, dark_scaling=dscale)
        # banding=None (analysis): keep what the registered state was made with (default on), so analysing never re-registers
        band = self._banding_on(units, debayer, state.get("banding_requested", True) if banding is None else banding)
        fbkg = bool(state.get("frame_bkg_requested", True) if frame_bkg is None else frame_bkg)
        dmap = bool(state.get("defect_map_requested", DEFECT_MAP_DEFAULT) if defect_map is None else defect_map)
        sig = self._signature(units, debayer, band, fbkg, dmap)
        seq = workflow.seq_name(units, debayer)
        seqfile = os.path.join(self.process, f"{seq}_.seq")
        if not force and state.get("signature") == sig and os.path.exists(seqfile) and \
                parse_seq(seqfile).registered_layer is not None:
            self._units = units
            rows = self._load_rows()
            if rows is None or [r["name"] for r in rows] != [f.name for f in self._ordered_frames(units)]:
                self._build_rows(parse_seq(seqfile), units, sensitivity)      # frames.json lost or stale
            return state
        runner = self._runner(progress)
        n = sum(len(u.frames) for u in units)
        workflow.clean_process_dir(self.process)
        for u in units:
            if u.dir != self.process:
                shutil.rmtree(u.dir, ignore_errors=True)
        t0 = time.time()
        done = 0
        self._localise([f for u in units for f in u.frames])
        for u in units:
            workflow.stage_inputs(u, [self._path(f) for f in u.frames])
            pre = seq
            off = done

            def prog(i, n_, msg, off=off, nu=len(u.frames)):        # aggregate the counter over several units
                if progress and len(units) > 1 and n_ == nu:
                    progress(off + i, n, f"Calibrating ({off + i}/{n})")
                elif progress:
                    progress(i, n_, msg)
            r = SirilRunner(self.process, progress=self._cb(prog), checkpoint=self.checkpoint)
            r.run(workflow.calibrate_script(u, debayer, force=(seq == "pp_light")), f"calibrate_{u.index + 1}", expect=[os.path.join(u.dir, f"{pre}_00001.fit")],
                  count_glob=os.path.relpath(os.path.join(u.dir, f"{pre}_[0-9]*.fit"), self.process),
                  total=len(u.frames), label="Calibrating")
            done += len(u.frames)
        self._time("calibrate", time.time() - t0)
        band_info = None
        if band:
            t0 = time.time()
            # measured first (calibrated subs, the same numbers as the report): Seestar M 27 (IMX585) measures 0.98 and keeps its 16-bit subs untouched
            meas = [workflow.row_banding_ratio(sorted(glob.glob(os.path.join(u.dir, f"{seq}_[0-9]*.fit"))), band) for u in units]
            band_info = {"measured": meas, "applied": any(m["banded"] for m in meas)}
            for u, m in zip(units, meas):
                if m["banded"]:
                    self._band_unit(u, seq, band, progress)
            self._time("banding", time.time() - t0)
        if fbkg:
            t0 = time.time()
            pat = (units[0].frames[0].bayer or "").upper() if units and units[0].frames else ""
            pat = pat if not debayer and pat in workflow.BANDING_PATTERNS else None
            for u in units:
                self._frame_bkg_unit(u, seq, pat, progress)
            self._time("frame_background", time.time() - t0)
        if len(units) > 1:
            if len({(u.frames[0].width, u.frames[0].height) for u in units if u.frames}) > 1:
                # nights of different frame sizes (one binned 2 x 2): one sequence of mixed sizes, which merge refuses
                runner.run(workflow.link_units(units, self.process, seq), "merge", expect=[f"{seq}_.seq"],
                           label="Calibrating (joining nights of different binning)")
            else:
                runner.run(workflow.merge_script(units, self.process, seq), "merge", expect=[f"{seq}_.seq"],
                           label="Calibrating (merging nights)")
        t0 = time.time()
        runner.run(workflow.register_script(self.process, seq, n), "register", expect=[f"{seq}_.seq"],
                   label="Registering (pass 1/2)", markers=[(r"Trial #|choosing image|Matching stars", "Registering (pass 2/2)")])
        self._time("register", time.time() - t0)
        opt_units = [u for u in units if u.dark_opt]
        seqd = parse_seq(seqfile)
        defect_info = self._defect_map(seq, seqd, units, debayer, progress) if dmap else {"applied": False, "why": "defect_map = off (setting)"}
        state = {"signature": sig, "seq": seq, "n": n, "debayer": debayer, "hdr": hdr, "created": time.time(), "banding_requested": band is not None,
                 "dark_opt_requested": dopt, "defect_map_requested": dmap, "defect_map": defect_info,
                 "dark_optimisation": ({"command": "calibrate -bias -dark -opt", "units": len(opt_units), "of": len(units),
                                        "coefficients": self._dark_opt_coefficients()} if opt_units else
                                       {"applied": False, "why": next((u.dark_opt_refused for u in units if getattr(u, "dark_opt_refused", None)),
                                                                       "no bias master next to the dark (calibrate -opt needs both)")
                                        if dopt and any(u.masters.get("dark") for u in units) else
                                        ("no dark master" if dopt else "dark_optimisation = off (setting)")}),
                 "dark_scaling_requested": dscale, "dark_scaling": self._dark_scaling_report(units, dscale),
                 "frame_bkg_requested": fbkg,
                 "frame_background": {"command": f"seqsubsky <{'Bayer plane' if not debayer else 'sequence'}> {workflow.FRAME_BKG_DEGREE}",
                                      "source": "Siril OSC_Preprocessing_BackgroundExtraction script"} if fbkg else None,
                 "left_out_single_subs": list(getattr(self, "dropped_subs", []) or []),
                 "banding": {"command": "sky row offsets per Bayer plane (workflow.deband_sub)", "method": "sky_rows",
                             "source": "row-by-row median of masked background pixels common to column blocks (JWST NIRCam 1/f, Schlawin et al. 2020; "
                                       "HST/ACS striping, Grogin et al. 2011)", "pattern": band, "sequence": seq, **band_info} if band else None}
        if len(seqd.frames) != n:
            raise SirilError(f"registration produced {len(seqd.frames)} frames for {n} subs (see {self.process}/logs)")
        write_json(st_path, state)
        self._units = units
        self._build_rows(seqd, units, sensitivity)
        return state

    def _build_rows(self, seqd, units: list[workflow.Unit], sensitivity: float) -> None:
        """frames.json from the registration data + selection rules + user overrides."""
        frames = self._ordered_frames(units)
        groups = [u.group for u in units for _ in u.frames]
        stats = []
        for f, sf in zip(frames, seqd.frames):
            stats.append({"registered": bool(sf.included) and sf.fwhm is not None and sf.H is not None,
                          "nbstars": sf.nbstars, "roundness": sf.roundness, "wfwhm": sf.wfwhm, "fwhm": sf.fwhm,
                          "bkg": sf.background, "quality": sf.quality, "H": sf.H})
        rows = []
        # FWHM on one grid: Siril measures each frame in its own pixels, and a 2 x 2-binned frame's stars are half as many
        # pixels wide - the selection would have taken a full-resolution session for blurred (mixed binning, ``dataset.Frame.group_key``)
        fine = min((f.binning for f in frames), default=1)
        for i, (f, s) in enumerate(zip(frames, stats)):
            k = (f.binning or 1) / max(fine, 1)
            rows.append({"idx": i, "group": groups[i], "name": f.name, "path": f.path, "folder": f.folder, "time": f.date_obs, "date": f.date_obs,
                         "exptime": f.exptime, "gain": f.gain, "temp": f.temp, "binning": f.binning,
                         "registered": s["registered"], "fwhm": s["fwhm"] * k if s["fwhm"] else s["fwhm"],
                         "wfwhm": s["wfwhm"] * k if s["wfwhm"] else s["wfwhm"],
                         "roundness": s["roundness"], "elongation": (1.0 / s["roundness"]) if s["roundness"] else None,
                         "bkg": s["bkg"], "background": s["bkg"], "nbstars": s["nbstars"], "n_stars": s["nbstars"],
                         "quality": s["quality"], "H": s["H"], "is_reference": i == max(seqd.reference, 0),
                         "device_rejected": bool(f.device_rejected), "transparency": None, "obstructed": None, "reg_rms": None,
                         "anomaly": None, "tile_mask": None, "noise": None})
        self._rows = rows
        self._apply_selection(sensitivity)
        ok = [r for r in rows if r["registered"] and r["fwhm"]]
        self.analysis = {"sensitivity": sensitivity, "n": len(rows), "created": time.time(),
                         "medians": {"fwhm": statistics.median([r["fwhm"] for r in ok]) if ok else None,
                                     "wfwhm": statistics.median([r["wfwhm"] for r in ok]) if ok else None,
                                     "roundness": statistics.median([r["roundness"] for r in ok if r["roundness"]]) if ok else None,
                                     "nbstars": statistics.median([r["nbstars"] for r in ok if r["nbstars"] is not None]) if ok else None,
                                     "background": statistics.median([r["bkg"] for r in ok if r["bkg"] is not None]) if ok else None}}
        write_json(self._p("analysis.json"), self.analysis)

    def _apply_selection(self, sensitivity: float) -> None:
        rows = self._rows or []
        reasons: list[list[str]] = [[] for _ in rows]
        # wFWHM ranks are only comparable within an exposure - and within a binning: Siril weights the FWHM by the stars it
        # detects, and a 2 x 2-binned frame detects twice as many (IC 434 2026-11-05: the full-resolution night, sharper at
        # 4.2 px against 5.8, lost 25 of its 37 frames to the binned night's cut)
        for g in sorted({(r.get("group", 0), r.get("binning") or 1) for r in rows}):
            idx = [i for i, r in enumerate(rows) if (r.get("group", 0), r.get("binning") or 1) == g]
            for i, why in zip(idx, workflow.select_frames([rows[i] for i in idx], sensitivity)):
                reasons[i] = why
        wmin = min([r["wfwhm"] for r in rows if r.get("wfwhm")] or [1.0])
        for r, why in zip(rows, reasons):
            r["auto_accepted"] = not why
            r["overridden"] = r["name"] in self.overrides
            acc = (not why)
            if r["overridden"]:
                acc = bool(self.overrides[r["name"]]) and r["registered"]
            r["accepted"] = r["included"] = acc
            r["reasons"] = why
            r["reason"] = "; ".join(why) if why else ("accepted by hand" if r["overridden"] and acc else None)
            r["weight"] = (wmin / r["wfwhm"]) if (acc and r.get("wfwhm")) else 0.0
        write_json(self._p("frames.json"), [{k: v for k, v in r.items() if k != "H"} for r in rows])

    def _load_rows(self) -> list[dict] | None:
        """Rows from memory, else frames.json (+ the homographies from the .seq when present)."""
        if self._rows is None:
            rows = read_json(self._p("frames.json"))
            if rows is None:
                return None
            st = read_json(os.path.join(self.process, "state.json"), {}) or {}
            seqfile = os.path.join(self.process, f"{st.get('seq', 'pp_light')}_.seq")
            if os.path.exists(seqfile):
                sq = parse_seq(seqfile)
                if len(sq.frames) == len(rows):
                    for r, sf in zip(rows, sq.frames):
                        r["H"] = sf.H
            self._rows = rows
        return self._rows

    def run_analysis(self, sensitivity: float = 1.0, progress=None, stack_params: dict | None = None) -> dict:
        """Scan, calibrate, register (2-pass) and measure every sub: ``frames.json`` with fwhm / wfwhm /
        roundness / background / nbstars and the ``included`` flag; stops before any resampling."""
        with self.lock:
            t0 = time.time()
            self.scan(progress)
            self._rows = None
            self._ensure_registered(progress, float(sensitivity), banding=self._banding_param(stack_params), frame_bkg=self._frame_bkg_param(stack_params),
                                    dark_opt=self._dark_opt_param(stack_params), dark_scaling=self._dark_scaling_param(stack_params),
                                    defect_map=self._defect_map_param(stack_params))
            self._load_rows()
            self._apply_selection(float(sensitivity))
            self.analysis = {**(self.analysis or read_json(self._p("analysis.json"), {}) or {}),
                             "sensitivity": float(sensitivity)}
            write_json(self._p("analysis.json"), self.analysis)
            self._time("analysis", time.time() - t0)
            return {"n": len(self.infos)}

    def reselect(self, sensitivity: float) -> list[dict]:
        """Re-run the selection rules with another ``sensitivity`` (no re-measurement)."""
        with self.lock:
            if self._load_rows() is None:
                return []
            self._apply_selection(float(sensitivity))
            self.analysis = {**(self.analysis or {}), "sensitivity": float(sensitivity)}
            write_json(self._p("analysis.json"), self.analysis)
            return self.frames_table()

    def set_override(self, name: str, accepted: bool | None) -> list[dict]:
        """Force a sub in (True) or out (False); None clears the override.  Reaches Siril as select/unselect."""
        with self.lock:
            if accepted is None:
                self.overrides.pop(name, None)
            else:
                self.overrides[name] = bool(accepted)
            write_json(self._p("overrides.json"), self.overrides)
            if self._load_rows() is not None:
                self._apply_selection((self.analysis or {}).get("sensitivity", 1.0))
            return self.frames_table()

    def frames_table(self) -> list[dict]:
        rows = self._load_rows()
        return clean_json([{k: v for k, v in r.items() if k != "H"} for r in rows]) if rows else []

    def frames(self) -> dict:
        """DESIGN section 2: the frames payload (rows, medians, sensitivity)."""
        a = self.analysis or {}
        return clean_json({"frames": self.frames_table(), "medians": a.get("medians"),
                           "sensitivity": a.get("sensitivity", 1.0)})

    # ------------------------------------------------------------------ thumbnails
    def frame_thumbnail(self, name: str, size: int = 360, out_path: str | None = None) -> bytes:
        """JPEG of one raw sub: 2x2 super-pixel debayer + autostretch (cached)."""
        import cv2
        from astropy.io import fits
        f = next((x for x in self.infos if x.name == name), None)
        if f is None:
            raise KeyError(name)
        cache = out_path or self._p("thumbs", f"{name}_{size}.jpg")
        if os.path.exists(cache):
            return open(cache, "rb").read()
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        raw = np.asarray(fits.getdata(self._path(f)), np.float32)
        img = _superpixel(raw, f.bayer)
        img = _autostretch(img)
        h, w = img.shape[:2]
        s = size / max(h, w)
        img = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", (img[..., ::-1] * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 85])
        with open(cache, "wb") as fh:
            fh.write(buf.tobytes())
        return buf.tobytes()

    # ------------------------------------------------------------------ stack
    def run_stack(self, stack_params: dict | None = None, progress=None) -> dict:
        """Apply the registration (Bayer drizzle), stack, crop by coverage -> ``stack.fits`` + ``stack_meta.json``."""
        with self.lock:
            sp = dict(stack_params or {})
            sens = float(sp.get("sensitivity", 1.0) or 1.0)
            debayer = self._debayer(sp)
            t_all = time.time()
            if self.fs is None:
                self.scan(progress)
            state = self._ensure_registered(progress, sens, debayer, banding=self._banding_param(sp), frame_bkg=self._frame_bkg_param(sp), dark_opt=self._dark_opt_param(sp), dark_scaling=self._dark_scaling_param(sp), defect_map=self._defect_map_param(sp))
            rows = self._load_rows()
            if (self.analysis or {}).get("sensitivity") != sens:
                self._apply_selection(sens)
                self.analysis = {**(self.analysis or {}), "sensitivity": sens}
                write_json(self._p("analysis.json"), self.analysis)
            seq, n = state["seq"], state["n"]
            inc = [i for i, r in enumerate(rows) if r["included"]]
            if len(inc) < 3:
                why: dict[str, int] = {}
                for r in rows:
                    if not r["included"]:
                        k = (r.get("reasons") or ["excluded by override"])[0].split(" (")[0]
                        why[k] = why.get(k, 0) + 1
                raise RuntimeError(f"only {len(inc)} usable frames of {len(rows)} after selection; need at least 3 ("
                                   + "; ".join(f"{v} x {k}" for k, v in sorted(why.items(), key=lambda kv: -kv[1])) + ")")
            hdr_dropped = None
            hdr_on = self._assign_tiers(rows, sp)
            if hdr_on:
                # an exposure group is stacked on its own and needs 3+ usable frames; when fewer than two groups have
                # them there is nothing to blend: the stack is the viable group's alone (Sh2-132: of the 60 s night's
                # six subs, most of them live-stack rejects, too few registered), the other frames are left out
                n_of: dict[int, int] = {}
                for i in inc:
                    n_of[rows[i].get("tier", 0)] = n_of.get(rows[i].get("tier", 0), 0) + 1
                viable = [g for g, c in n_of.items() if c >= 3]
                if len(viable) < 2 and viable:
                    keep_g = max(viable, key=lambda g: n_of[g])
                    hdr_dropped = [{"group": g, "exptime": rows[next(i for i in inc if rows[i].get("tier", 0) == g)]["exptime"],
                                    "n": c, "why": "fewer than 3 usable frames: no HDR blend"} for g, c in n_of.items() if g != keep_g]
                    inc = [i for i in inc if rows[i].get("tier", 0) == keep_g]
                    log.warning("HDR: only one exposure group has 3+ usable frames; stacking it alone (%s left out)", hdr_dropped)
                if len(inc) < 3:
                    raise RuntimeError(f"no exposure group has 3 usable frames after selection")
            inc_set = set(inc)
            excluded = [i for i in range(len(rows)) if i not in inc_set]
            medf = statistics.median([rows[i]["fwhm"] for i in inc if rows[i].get("fwhm")] or [0.0]) or None
            rs = workflow.decide_resampling(sp, len(inc), medf, cfa=True)
            rej = workflow.rejection(sp, rs)
            runner = self._runner(progress)
            workflow.clean_registered(self.process)
            t0 = time.time()
            # mixed binning: the output takes the grid of the best frame at the finest binning (``-2pass`` picks its reference by
            # quality, a binned one as often as not, and every full-resolution frame was then binned onto its grid)
            fine = min((rows[i].get("binning") or 1 for i in inc), default=1)
            ref_fine = None
            if any((rows[i].get("binning") or 1) != fine for i in inc):
                ref_fine = max((i for i in inc if (rows[i].get("binning") or 1) == fine), key=lambda i: rows[i].get("weight") or 0.0)
            if ref_fine is None:
                ref_fine = self._applied_reference(seq, rows, inc)
            runner.run(workflow.apply_script(self.process, seq, n, excluded, rs, reference=ref_fine), "apply_registration",
                       expect=[f"r_{seq}_.seq"], count_glob=f"r_{seq}_[0-9]*.fit", total=len(inc),
                       label="Applying registration")
            if workflow.unstackable_max_framing(os.path.join(self.process, f"r_{seq}_.seq")):
                # every frame at offset 0 of the max canvas but one a row short: Siril cannot stack that (see
                # workflow.unstackable_max_framing); the reference frame's framing is the same grid at one size
                log.info("registered frames all at offset 0 with differing sizes: applying again with -framing=current")
                rs = {**rs, "framing": "current"}
                workflow.clean_registered(self.process)
                runner.run(workflow.apply_script(self.process, seq, n, excluded, rs, reference=ref_fine), "apply_registration",
                           expect=[f"r_{seq}_.seq"], count_glob=f"r_{seq}_[0-9]*.fit", total=len(inc),
                           label="Applying registration")
            self._time("apply_registration", time.time() - t0)
            align_info = self._align_channels(runner, seq, rows, inc, rs, ref_fine, sp, debayer, progress)
            groups = sorted({rows[i].get("tier", 0) for i in inc})
            hdr_stack = bool(hdr_on and len(groups) > 1)
            norm, norm_info = self._photometric(seq, rows, inc, sp, rs, medf, progress,
                                                *(self._tier_refs(rows, inc) if hdr_stack else (None, None)))
            cw_info = self._compare_warp(seq, rows, inc, rs, progress, hdr_stack) if rej.get("compare_warp") else None
            t0 = time.time()
            hdr_info = None
            if hdr_stack:
                arr, hdr, hdr_info = self._stack_hdr(runner, seq, rows, inc, groups, rs, rej, progress, weight=workflow.weighting(sp), norm=norm)
            else:
                runner.run(workflow.stack_script(self.process, seq, rej, len(inc), weight=workflow.weighting(sp), norm=norm), "stack", expect=["stack_raw.fit"],
                           label="Stacking")
                arr, hdr = fitsio.read_rgb(os.path.join(self.process, "stack_raw.fit"))
            self._time("stack", time.time() - t0)
            meta = self._finish_stack(arr, hdr, sp, rs, rej, inc, rows, medf, progress, hdr_info)
            if cw_info is not None:
                meta["artifact_rejection"] = cw_info
            meta["channel_alignment"] = align_info
            meta["normalisation"] = norm_info.get("method", "addscale")
            meta["normalisation_info"] = {k: v for k, v in norm_info.items() if k != "factors"}
            if hdr_dropped:
                meta["hdr_left_out"] = hdr_dropped
            workflow.clean_registered(self.process)
            self._time("run_stack_total", time.time() - t_all)
            meta["timings"] = dict(self.timings)
            write_json(self._p("stack_meta.json"), meta)
            self._invalidate_after_stack()
            return clean_json(meta)

    def _align_channels(self, runner, seq: str, rows: list[dict], inc: list[int], rs: dict, ref_idx: int | None, sp: dict, debayer: bool, progress) -> dict:
        """The registered frames' red and blue planes put on the green one (``chanalign``); what was measured and done, for stack_meta.
        ``ref_idx``: the row of the frame whose grid the frames were applied on (None: the registration's own reference)."""
        v = sp.get("channel_alignment", CHANNEL_ALIGNMENT_DEFAULT)
        if v in (False, 0, "false", "off"):
            return {"applied": False, "why": "channel_alignment = off (setting)"}
        pattern = (self.fs.bayer or "").upper()
        if not debayer and sorted(pattern) != sorted("RGGB"):
            return {"applied": False, "why": "no Bayer mosaic: the subs have no colour channels to align"}
        t0 = time.time()
        m = chanalign.of_session(self.process, seq, rows, inc, None if debayer else pattern, self._cb(progress), self.checkpoint)
        shifts = m.pop("shifts")
        if m["applied"]:
            nums = read_seq_nums(os.path.join(self.process, f"{seq}_.seq"))
            ref = ref_idx if ref_idx is not None else self._reference_index(seq, rows)
            if ref is None:
                m.update(applied=False, why="the registration's reference frame is not known")
            else:
                m.update(chanalign.apply(runner, self.process, seq, [nums[i] for i in inc], nums[ref], workflow.apply_args(rs), shifts, progress=self._cb(progress)))
        self._time("channel_alignment", time.time() - t0)
        return m

    def _compare_warp(self, seq: str, rows: list[dict], inc: list[int], rs: dict, progress, hdr_stack: bool) -> dict:
        """Compare-warp artifact rejection on the registered frames (``sirilpipe.compare_warp``), one blend tier at a time (the
        photometric normalisation puts each tier on its own reference's scale).  The transient footprints become no-data (0) in
        the frames; the canvas map of the share of frames clipped is kept for the Diagnostics tab's rejection map."""
        from . import compare_warp
        from .imagemm_stage import read_seq
        t0 = time.time()
        src = read_seq(os.path.join(self.process, f"{seq}_.seq"))["nums"]
        seq_file = os.path.join(self.process, f"r_{seq}_.seq")
        fine = min((rows[i].get("binning") or 1 for i in inc), default=1)
        scale = float(rs.get("scale", 1.0) or 1.0)
        frames, fw, tier = {}, {}, {}
        for i in inc:
            p = os.path.join(self.process, f"r_{seq}_{src[i]:05d}.fit")
            if os.path.exists(p):
                frames[src[i]] = p
                f = rows[i].get("fwhm")
                fw[src[i]] = float(f) * scale * float(rows[i].get("binning") or 1) / float(fine) if f else 0.0
                tier[src[i]] = rows[i].get("tier", 0) if hdr_stack else 0
        reps, share = [], None
        if len(frames) < 3:
            self._cw_rejmap = None
            return {"applied": False, "why": f"{len(frames)} registered frames on disk: nothing to compare (Siril's linear mean, no rejection)"}
        for g in sorted(set(tier.values())):
            sub = {k: v for k, v in frames.items() if tier[k] == g}
            rep = compare_warp.run(seq_file, sub, fw, progress=self._cb(progress))
            m = rep.pop("rejection_map", None)
            if m is not None:
                share = m if share is None else np.maximum(share, m)
            reps.append({"tier": g, **rep})
        self._cw_rejmap = share
        self._time("compare_warp", time.time() - t0)
        if len(reps) == 1:
            return {k: v for k, v in reps[0].items() if k != "tier"}
        return {"method": reps[0].get("method"), "tiers": reps}

    def _reference_index(self, seq: str, rows: list[dict]) -> int | None:
        """The row index of the frame the registration made its reference (its homography the identity)."""
        try:
            for fr in parse_seq(os.path.join(self.process, f"{seq}_.seq")).frames:
                if fr.H and len(fr.H) == 9 and max(abs(a - b) for a, b in zip(fr.H, (1, 0, 0, 0, 1, 0, 0, 0, 1))) < 1e-9 and fr.index < len(rows):
                    return fr.index
        except (OSError, ValueError):
            pass
        return None

    def _reference_name(self, seq: str, rows: list[dict]) -> str | None:
        """The file name of the frame the registration made its reference (its homography the identity)."""
        i = self._reference_index(seq, rows)
        return rows[i].get("name") if i is not None else None

    def _applied_reference(self, seq: str, rows: list[dict], applied: list[int] | set[int]) -> int | None:
        """The ``setref`` frame for ``seqapplyreg`` of ``applied`` (row indices), or None to keep the registration's own reference.
        Siril aborts the apply when its reference frame is not among the frames applied ("The reference image has a null matrix and
        was not previously aligned"): the registration picks its reference before the frame selection runs, and the selection may
        then reject it (Ced 19l 2026-11-10: the reference frame's roundness 0.71 < 0.79).  The output then takes the grid of the
        best applied frame (highest selection weight, as Siril's own reference choice is its best frame)."""
        applied = set(applied)
        ref = self._reference_index(seq, rows)
        if ref is None or ref in applied or not applied:
            return None
        best = max(applied, key=lambda i: (rows[i].get("weight") or 0.0, -(rows[i].get("fwhm") or 1e9)))
        log.info("registration reference %s is not among the frames applied (excluded by selection); applying relative to %s",
                 rows[ref].get("name"), rows[best].get("name"))
        return best

    def stack_subsets(self, subsets: dict, progress=None, stack_params: dict | None = None, place: bool = True, ref_frame: str | None = None) -> dict:
        """Stacks of subsets of the stacked frames, on ``stack.fits``'s pixel grid: {name: [row indices]} -> {name: (3, h, w) array}.
        The registration is applied once to every stacked frame with the stack's resampling, as ``run_stack`` does; each subset is then stacked
        from that one registered sequence with the stack's rejection and weighting (``workflow.subset_stack_script``) - all of its frames lie on
        the one -framing=max canvas, so a subset stack cut to the stack's crop has the stack's pixel grid, without any resampling or offset to
        estimate.  Used by the experiments' held-out validation (lab.tasks.RestoreTask): independent frames carry independent noise.  An HDR
        (multi-exposure) session stacks each subset as the stack is stacked: each exposure group of the subset on its own, blended (_stack_hdr).
        ``stack_params``: stack with these settings instead of the stack's (frame selection included: a subset
        keeps its frames that the selection accepts); ``place=False``: return each subset stack on its own canvas (no stack.fits needed)."""
        with self.lock:
            meta = read_json(self._p("stack_meta.json"), {}) or {}
            sp = dict(stack_params if stack_params is not None else (meta.get("params") or {}))
            if stack_params is None and "channel_alignment" not in meta:
                sp["channel_alignment"] = False                       # a stack from before the alignment: its subsets are made as it was
            sens = float(sp.get("sensitivity", 1.0) or 1.0)
            state = self._ensure_registered(progress, sens, self._debayer(sp), banding=self._banding_param(sp), frame_bkg=self._frame_bkg_param(sp), dark_opt=self._dark_opt_param(sp), dark_scaling=self._dark_scaling_param(sp), defect_map=self._defect_map_param(sp))
            if stack_params is not None and (self.analysis or {}).get("sensitivity") != sens:
                self._apply_selection(sens)
                self.analysis = {**(self.analysis or {}), "sensitivity": sens}
                write_json(self._p("analysis.json"), self.analysis)
            rows = self._load_rows()
            hdr_on = self._assign_tiers(rows, sp)
            seq, n = state["seq"], state["n"]
            inc = [i for i, r in enumerate(rows) if r["included"]]
            medf = statistics.median([rows[i]["fwhm"] for i in inc if rows[i].get("fwhm")] or [0.0]) or None
            rs = workflow.decide_resampling(sp, len(inc), medf, cfa=True)       # the stack's own decision (it depends on the frame count)
            if meta.get("framing") and stack_params is None:
                rs = {**rs, "framing": meta["framing"]}
            rej = workflow.rejection(sp, rs)
            main = fitsio.read_rgb(self._p("stack.fits"))[0] if place else None
            shifts = {}
            runner = self._runner(progress)
            workflow.clean_registered(self.process)
            # every stacked frame, not only the subsets': seqapplyreg aborts when the registration's reference frame is not among those applied
            # ("the reference image has a null matrix") - and a half of alternate frames lacks it every second time
            # ``ref_frame`` (a frame's file name): the registration applied relative to that frame, whatever reference this registration chose -
            # the experiments' stacks then share one grid (two IC 1805 nights: a registration of other settings chose another reference and its
            # stack came out 0.2 degrees rotated against the held-out stack).  It is applied even when no subset stacks it.
            ref_idx = next((i for i, r in enumerate(rows) if ref_frame and r.get("name") == ref_frame and r.get("registered")), None)
            applied = set(inc) | ({ref_idx} if ref_idx is not None else set())
            if ref_idx is None:
                ref_idx = self._applied_reference(seq, rows, applied)
            self.last_reference = rows[ref_idx]["name"] if ref_idx is not None else self._reference_name(seq, rows)
            runner.run(workflow.apply_script(self.process, seq, n, [i for i in range(len(rows)) if i not in applied], rs, reference=ref_idx), "apply_registration",
                       expect=[f"r_{seq}_.seq"], count_glob=f"r_{seq}_[0-9]*.fit", total=len(inc), label="Applying registration (frame subsets)")
            self._align_channels(runner, seq, rows, inc, rs, ref_idx, sp, self._debayer(sp), progress)
            sub_hdr = bool(hdr_on and len({rows[i].get("tier", 0) for i in inc}) > 1)
            norm, _ = self._photometric(seq, rows, inc, sp, rs, medf, progress, *(self._tier_refs(rows, inc) if sub_hdr else (None, None)))
            if rej.get("compare_warp"):
                # transients are found against every stacked frame (each frame's artifacts are its own), then each subset is the
                # linear mean of its frames, as the stack is
                self._compare_warp(seq, rows, inc, rs, progress, sub_hdr)
                self._cw_rejmap = None
            rseq = parse_seq(os.path.join(self.process, f"r_{seq}_.seq"))
            pos_all = {sf.filenum - 1: k + 1 for k, sf in enumerate(rseq.frames)}             # frame index -> 1-based position in the r_ sequence
            pos_of = {i: p_ for i, p_ in pos_all.items() if i in set(inc)}                    # the stacked frames among them
            n_reg = len(rseq.frames)
            out = {}
            try:
                for name, members in subsets.items():
                    members = [i for i in members if i in pos_of]
                    if len(members) < 3:
                        raise RuntimeError(f"subset {name}: {len(members)} registered frames, need 3")
                    mset = set(members)
                    o = f"stack_sub_{name}"
                    groups = sorted({rows[i].get("tier", 0) for i in members})
                    if hdr_on and len(groups) > 1:
                        a, _, _ = self._stack_hdr(runner, seq, rows, members, groups, rs, rej, progress, only_inc=True,
                                                  weight=workflow.weighting(sp), norm=norm)
                    else:
                        others = [p_ for i, p_ in pos_all.items() if i not in mset]          # every registered frame not in the subset
                        ref = min(members, key=lambda i: rows[i].get("wfwhm") or rows[i].get("fwhm") or 1e9)
                        runner.run(workflow.subset_stack_script(self.process, seq, n_reg, others, pos_of[ref], rej, o, len(members), weight=workflow.weighting(sp),
                                                                norm=norm),
                                   "stack", expect=[f"{o}.fit"], label=f"Stacking ({name}: {len(members)} frames)")
                        a, _ = fitsio.read_rgb(os.path.join(self.process, f"{o}.fit"))
                    # -maximize sizes the canvas to the frames stacked, so the subset's canvas is shifted against the stack's by a whole number of
                    # pixels (one registration, one grid), and plate solving may have turned stack.fits north-up: both found exactly (place_on)
                    if place:
                        out[name], shifts[name] = place_on(main, a)
                    else:
                        out[name] = np.ascontiguousarray(a)
                        shifts[name] = {"frames": len(members)}
                    with contextlib.suppress(OSError):
                        os.remove(os.path.join(self.process, f"{o}.fit"))
            finally:
                workflow.clean_registered(self.process)
            log.info("frame-subset stacks placed: %s", shifts)
            self.last_subsets = shifts
            return out

    @staticmethod
    def _tier_refs(rows: list[dict], inc: list[int]) -> tuple[dict[int, int], dict[int, list[int]]]:
        """(row -> blend tier, tier -> its reference candidates): the frames of the tier's longest exposure, best wFWHM
        first - the frame ``_stack_hdr`` stacks each tier onto (the tier stack is in that exposure's units)."""
        tiers = {i: rows[i].get("tier", 0) for i in inc}
        refs = {}
        for g in set(tiers.values()):
            mem = [i for i in inc if tiers[i] == g]
            t_ref = max(float(rows[i]["exptime"]) for i in mem)
            refs[g] = sorted((i for i in mem if float(rows[i]["exptime"]) == t_ref), key=lambda i: rows[i].get("wfwhm") or 1e9)
        return tiers, refs

    def _stack_hdr(self, runner: SirilRunner, seq: str, rows: list[dict], inc: list[int], groups: list[int], rs: dict,
                   rej: dict, progress, only_inc: bool = False, weight: str = "noise", norm: str = "addscale"):
        """Stack each blend tier (``dataset.FrameSet.blend_tiers``: the exposure groups within ``HDR_RATIO`` of each
        other) of the one registered sequence, then blend them (workflows.md 9.2).

        All groups were registered together (one reference, one pixel grid).  Each tier is stacked on its own with
        a reference frame of its longest exposure (see ``workflow.group_stack_script``: the additive + scale
        normalisation puts its shorter subs on that frame's scale, so the tier stack is in that exposure's units,
        the exposure the blend divides by); the tier stacks have the canvases of
        their own frames, so they are placed on the union canvas (offset from the projected frame outlines, refined
        by phase correlation to a whole pixel) and blended with inverse-variance weights."""
        rseq = parse_seq(os.path.join(self.process, f"r_{seq}_.seq"))
        pos_of = {sf.filenum - 1: k + 1 for k, sf in enumerate(rseq.frames)}      # frame index -> 1-based position
        n_reg = len(rseq.frames)
        stacks: list[np.ndarray] = []
        headers = []
        exps: list[float] = []
        gidx: list[int] = []
        info: dict = {"groups": []}
        for g in groups:
            members = [i for i in inc if rows[i].get("tier", 0) == g]
            if len(members) < 3:
                info.setdefault("dropped", []).append({"group": g, "n": len(members), "why": "fewer than 3 frames"})
                continue
            # every other frame of the registered sequence left out: the other groups' - and, for a frame subset (only_inc), the frames the
            # subset does not hold, which the sequence carries too (without it each half of an HDR held-out split stacked all its group's frames)
            mem = set(members)
            others = [p_ for i, p_ in pos_of.items() if i not in mem] if only_inc else [pos_of[i] for i in inc if rows[i].get("tier", 0) != g]
            t_ref = max(float(rows[i]["exptime"]) for i in members)
            best = min((i for i in members if float(rows[i]["exptime"]) == t_ref), key=lambda i: rows[i].get("wfwhm") or 1e9)
            mix = sorted({float(rows[i]["exptime"]) for i in members})
            out = f"stack_raw_g{g}"
            runner.run(workflow.group_stack_script(self.process, seq, n_reg, others, pos_of[best], rej, out, len(members), weight=weight, norm=norm),
                       f"stack_group{g}", expect=[f"{out}.fit"],
                       label=f"Stacking ({' + '.join(f'{t:g}' for t in mix)} s group)")
            a, h = fitsio.read_rgb(os.path.join(self.process, f"{out}.fit"))
            stacks.append(a)
            headers.append(h)
            exps.append(t_ref)
            gidx.append(g)
            info["groups"].append({"group": g, "exptime": t_ref, "exptimes": mix, "n": len(members),
                                   "live_time": float(sum(rows[i]["exptime"] for i in members)), "reference": rows[best]["name"]})
        return self._blend_groups(stacks, headers, exps, gidx, rows, inc, rs, info, self._registered_at(seq, inc))

    def _aperture(self, rs: dict) -> float:
        """Photometry aperture radius (stack px) for the group gain: ~3 FWHM of the registered subs."""
        try:
            fw = [r["fwhm"] for r in self._load_rows() if r.get("included") and r.get("fwhm")]
            return float(np.clip(3.0 * statistics.median(fw) * float(rs.get("scale", 1.0)), 6.0, 16.0))
        except Exception:
            return 8.0

    def _registered_at(self, seq: str, inc: list[int]) -> dict[int, tuple[int, int]] | None:
        """row -> (x, y) of its registered frame on the canvas of all of them, from the sequence Siril stacked (``r_<seq>_.seq``: every frame's size and
        translation).  Projecting the frames' outlines through their homographies missed by 35 x 89 px where frames of two sizes (binned and full
        resolution) were registered together.  None when the sequence is gone or does not hold every frame."""
        from . import photonorm
        try:
            places, _ = photonorm._placements(os.path.join(self.process, f"r_{seq}_.seq"))
            return {i: places[i + 1][:2] for i in inc}
        except (OSError, KeyError, ValueError, IndexError, RuntimeError, StopIteration) as e:
            log.warning("registered frames' places not read (%s: %s): the exposure stacks are placed by the frames' projected outlines", type(e).__name__, e)
            return None

    def _blend_groups(self, stacks: list[np.ndarray], headers: list, exps: list[float], gidx: list[int],
                      rows: list[dict], inc: list[int], rs: dict, info: dict, frames_at: dict | None = None):
        """Place the group stacks on the union canvas (geometry + whole-pixel refinement) and blend them."""
        if len(stacks) < 2:
            raise RuntimeError("HDR needs at least two exposure groups with 3+ usable frames each")
        f0 = self.fs.first
        scale = float(rs.get("scale", 1.0))
        hm_all = [rows[i]["H"] for i in inc]
        sz_all = self._row_sizes(rows, inc)
        offs = []
        conv = None
        for g, a in zip(gidx, stacks):
            ig = [i for i in inc if rows[i].get("tier", 0) == g]
            if frames_at:
                # the group stack's canvas is the box of its own frames, whose places Siril wrote: read, not predicted
                offs.append([min(frames_at[i][k] for i in ig) for k in (0, 1)])
                continue
            hm_g = [rows[i]["H"] for i in ig]
            dx, dy, conv = stackpost.group_offset(a, hm_g, hm_all, sz_all, scale, conv, group_size=self._row_sizes(rows, ig))
            offs.append([dx, dy])
        canvas = (max(o[1] + a.shape[1] for o, a in zip(offs, stacks)), max(o[0] + a.shape[2] for o, a in zip(offs, stacks)))
        placed = [stackpost.paste(a, canvas, o[0], o[1]) for a, o in zip(stacks, offs)]
        ref = int(np.argmax(exps))
        info["groups"][ref]["offset"] = offs[ref]
        for k in range(len(placed)):
            if k == ref:
                continue
            rx, ry, info["groups"][k]["placement"] = stackpost.place(placed[ref], placed[k])
            if rx or ry:
                offs[k][0] += rx
                offs[k][1] += ry
                placed[k] = stackpost.paste(stacks[k], canvas, offs[k][0], offs[k][1])
            info["groups"][k]["placed_by"] = "Siril's registered sequence" if frames_at else "projected frame outlines"
            info["groups"][k]["offset"] = offs[k]
            info["groups"][k]["residual_shift"] = [rx, ry]
        valids = [stackpost.valid_mask(p) for p in placed]
        sats = [[stackpost.saturation_level(p[c], v) for c in range(p.shape[0])] for p, v in zip(placed, valids)]   # before any resampling
        for k in range(len(placed)):                    # sub-pixel (per channel) registration + PSF matching onto the longest
            if k == ref:
                continue
            placed[k], valids[k], info["groups"][k]["subpixel"] = stackpost.align_to_reference(
                placed[ref], placed[k], valids[ref], valids[k], sats[ref], sats[k])
            placed[k], valids[k], info["groups"][k]["psf_sigma"] = stackpost.match_psf(
                placed[ref], placed[k], valids[ref], valids[k], sats[ref], sats[k])
        blend, rep = stackpost.hdr_blend(placed, exps, valids, radius=self._aperture(rs), saturation=sats)
        bg_valid = np.any(np.stack(valids), axis=0)
        self._hdr_footprint = np.logical_and.reduce(valids)       # where every group has data (the crop stays inside)
        info["rgb_equal"] = stackpost.equalize_backgrounds(blend, bg_valid & stackpost.valid_mask(blend))
        info["blend"] = rep
        hdr = headers[ref].copy()
        hdr["STACKCNT"] = sum(g["n"] for g in info["groups"])
        hdr["LIVETIME"] = float(sum(g["live_time"] for g in info["groups"]))
        return blend, hdr, info

    def _row_sizes(self, rows: list[dict], idx: list[int]) -> list[tuple[int, int]]:
        """Each row's own frame size (width, height): nights of different binning give frames of different sizes, and
        the projected frame outlines (crop, coverage map, HDR group placement) must be drawn at each frame's own.  Every
        exposure group's frames (``all_frames``): looked up in the main group only, IC 410's 30 s frames (2026-12-11) all
        took the first frame's size - a binned 60 s one - and the 30 s group stack was placed 2008 px off the 60 s one,
        the blend joined two different star fields (sharp blue stars beside yellow-green blobs).  A row no frame matches
        takes the first frame's size only when every frame has that size."""
        frames = self.fs.all_frames
        by_path = {f.path: (f.width, f.height) for f in frames}
        by_name = {f.name: (f.width, f.height) for f in frames}
        f0 = self.fs.first
        one = len({(f.width, f.height) for f in frames}) == 1
        out = []
        for i in idx:
            sz = by_path.get(rows[i].get("path")) or by_name.get(rows[i].get("name"))
            if sz is None:
                if not one:
                    raise RuntimeError(f"frame size unknown for {rows[i].get('name')!r}: the dataset's frames differ in size "
                                       f"(binning), so its outline cannot be drawn - rescan the dataset")
                sz = (f0.width, f0.height)
            out.append(sz)
        return out

    def _finish_stack(self, arr: np.ndarray, hdr, sp: dict, rs: dict, rej: dict, inc: list[int], rows: list[dict],
                      medf, progress, hdr_info: dict | None = None) -> dict:
        """Crop the raw stack by coverage, write ``stack.fits`` and build the metadata."""
        cb = self._cb(progress)
        cb(0, 1, "Cropping")
        t0 = time.time()
        H, W = arr.shape[1:]
        do_crop = bool(sp.get("crop", True))
        thr = float(sp.get("crop_threshold", 1.0) or 1.0)          # 1.0: the area every frame covers (Siril's minimum framing) - no rim seams
        hgroups = hgroup_sizes = None
        if hdr_info and hdr_info.get("groups"):          # HDR: crop to where every group has data, else a seam (M 45: 15 s group alone) shows
            gidx = [[i for i in inc if rows[i].get("tier", 0) == g["group"] and rows[i].get("H")] for g in hdr_info["groups"]]
            hgroups = [[rows[i]["H"] for i in gi] for gi in gidx]
            hgroup_sizes = [self._row_sizes(rows, gi) for gi in gidx]
        f0 = self.fs.first
        info: dict = {"method": "off"}
        box = (0, 0, W, H)
        if do_crop:
            hm = [rows[i]["H"] for i in inc if rows[i].get("H")]
            box, info = stackpost.auto_crop(arr, hm if len(hm) == len(inc) else None, self._row_sizes(rows, inc),
                                            float(rs.get("scale", 1.0)), thr, hgroups,
                                            getattr(self, "_hdr_footprint", None) if hdr_info else None, hgroup_sizes)
        x, y, w, h = box
        out = np.ascontiguousarray(arr[:, y:y + h, x:x + w])
        scale = float(rs.get("scale", 1.0))
        band = (read_json(os.path.join(self.process, "state.json"), {}) or {}).get("banding")
        hdr = hdr.copy() if hasattr(hdr, "copy") else hdr
        if band and band.get("applied") and hasattr(hdr, "add_history"):
            hdr.add_history(f"AstroPhoto Studio: {band['command']} on {band['pattern']} subs")
        fitsio.write_rgb(self._p("stack.fits"), out, fitsio.strip_wcs(hdr))   # the inherited WCS no longer fits
        self._write_maps(box, inc, rows, self._row_sizes(rows, inc), scale, (W, H), info)
        self._time("crop", time.time() - t0)
        cb(1, 1, "Cropping")
        valid = out[:, ::4, ::4]
        sat = float((out >= 0.999).mean())
        ps = self.fs.pixel_scale
        wf = [rows[i]["wfwhm"] for i in inc if rows[i].get("wfwhm")]
        total_exp = sum(rows[i]["exptime"] or 0 for i in inc)
        masters = {}
        for u in getattr(self, "_units", []):
            for k, v in u.masters.items():
                masters.setdefault(k, os.path.basename(v))
        rep = self.calib_report or {}
        meta = {
            "mode": rs["mode"], "scale": scale, "object": self.fs.object, "filter": self.fs.filter,
            "is_dualband": self.fs.is_dualband, "kind": self.fs.kind, "bayer": self.fs.bayer, "sensor": self.fs.sensor,
            "n_frames": len(inc), "n_total": len(rows), "total_exposure": total_exp,
            "exptime": f0.exptime, "gain": f0.gain,
            "drizzle": {"scale": scale, "pixfrac": rs.get("pixfrac"), "kernel": rs.get("kernel")} if rs["mode"] == "drizzle" else None,
            "resampling_reason": rs["reason"],
            "rejection": {"type": rej["name"], "low": rej["low"], "high": rej["high"]},
            "weights": workflow.weighting(sp) or "none", "normalisation": "addscale", "framing": rs.get("framing", "max"),
            "crop": [x, y, w, h], "crop_info": info, "shape": [w, h], "stack_canvas": [W, H],
            "pixel_scale": (ps / scale) if ps else None,
            "fwhm_px": (medf * scale) if medf else None,
            "saturation": sat,
            "created": datetime.now().isoformat(timespec="seconds"),
            "calibration": {"dark": masters.get("dark"), "flat": masters.get("flat"), "bias": masters.get("bias"),
                            "cc": "dark 3 3" if masters.get("dark") else None, "summary": rep.get("summary"),
                            "dark_scaling": self._dark_scaling_report(getattr(self, "_units", []), bool((read_json(os.path.join(self.process, "state.json"), {}) or {}).get("dark_scaling_requested")))},
            "banding": band,
            "siril_version": "1.4.4", "sirilpipe_version": __version__,
            "params": sp, "local_norm": bool((read_json(os.path.join(self.process, "state.json"), {}) or {}).get("frame_bkg_requested")), "sensor_pattern": None, "split": None,
            "nights": [{"folder": d, "n": c} for d in self.fs.folders if (c := sum(1 for i in inc if rows[i]["folder"] == d))],
            "exposure_combine": self._exposure_combine(sp),
            "exposures": [{"exptime": t, "gain": gn, "n": c, "tier": tr} for (t, gn, tr), c in sorted(
                collections.Counter((rows[i]["exptime"], rows[i]["gain"], rows[i].get("tier", 0)) for i in inc).items())],
            "plate_solve": None,
        }
        if hdr_info:
            meta["hdr"] = hdr_info
            meta["exptime"] = max(g["exptime"] for g in hdr_info["groups"])
            meta["weights"] = f"{workflow.weighting(sp) or 'none'} (per group); groups blended by inverse variance"
        return meta

    def _write_maps(self, box, inc: list[int], rows: list[dict], sub_size, scale: float, canvas, info: dict) -> None:
        """The Diagnostics tab's maps, cropped like the stack: ``coverage.fits`` (frames covering each pixel, from the registration homographies) and
        ``rejection_map.fits`` (Siril's ``-rejmap`` of the integration: the share of frames rejected per pixel - satellites, planes, cosmic rays)."""
        from astropy.io import fits as _fits
        x, y, w, h = box
        try:
            hm = [rows[i]["H"] for i in inc if rows[i].get("H")]
            if len(hm) == len(inc) and hm:
                conv = (info or {}).get("convention") or "FHF"
                cov, _ = stackpost.frame_coverage(hm, 0, 0, scale, canvas, conv, down=1, sizes=stackpost.frame_sizes(sub_size, len(hm)))
                cov = cov[y:y + h, x:x + w].astype(np.float32)
                _fits.PrimaryHDU(cov).writeto(self._p("coverage.fits"), overwrite=True)
        except Exception as e:                                        # noqa: BLE001  a missing map never fails the stack
            log.warning("coverage map not written: %s", e)
        try:
            # Siril 1.4.4 names the merged map "<out>_low+high_rejmap.fit" (-rejmap); older builds "rejmap_<out>.fit"
            cands = sorted(set(glob.glob(os.path.join(self.process, "stack_raw*rejmap*.fit*")) + glob.glob(os.path.join(self.process, "*rejmap*.fit*"))))
            cw = getattr(self, "_cw_rejmap", None)
            if cw is not None:
                # compare-warp: Siril rejected nothing (rej n); the map is the share of frames whose transient footprints were taken out.
                # Its canvas is the -framing=max box with row 0 at the bottom, as Siril's own map
                rm = cw[y:y + h, x:x + w] if cw.shape[0] >= y + h and cw.shape[1] >= x + w else cw
                _fits.PrimaryHDU(np.ascontiguousarray(rm, dtype=np.float32)).writeto(self._p("rejection_map.fits"), overwrite=True)
                self._cw_rejmap = None
                for f in cands:
                    os.remove(f)
                cands = []
            if cands:
                rm = _fits.getdata(cands[-1]).astype(np.float32)
                if rm.ndim == 3:
                    rm = rm.max(0)
                rm = rm[y:y + h, x:x + w] if rm.shape[0] >= y + h and rm.shape[1] >= x + w else rm
                _fits.PrimaryHDU(rm).writeto(self._p("rejection_map.fits"), overwrite=True)
                for f in cands:
                    os.remove(f)
        except Exception as e:                                        # noqa: BLE001
            log.warning("rejection map not written: %s", e)

    def _invalidate_after_stack(self) -> None:
        """A new stack makes every later product stale (restore, star removal, auto-finish)."""
        for f in ("linear.fits", "starless.fits", "stars.fits", "restore_meta.json", "starnet_meta.json", "autofinish.json",
                  "imagemm.fits", "imagemm_meta.json"):
            if os.path.exists(self._p(f)):
                os.remove(self._p(f))

    # ------------------------------------------------------------------ plate solving
    def plate_solve(self, progress=None) -> dict | None:
        """``platesolve -force`` on stack.fits; a failure is recorded in the meta and does not raise (SPCC then
        falls back to background neutralisation)."""
        with self.lock:
            stack = self._p("stack.fits")
            if not os.path.exists(stack):
                raise RuntimeError("no stack to plate-solve")
            cb = self._cb(progress)
            cb(0, 1, "Plate solving")
            meta = self.meta
            f0 = self.fs.first if self.fs else None
            scale = float((meta.get("drizzle") or {}).get("scale", 1.0) or 1.0) if meta.get("drizzle") else 1.0
            fr = f0
            if f0 is not None and scale != 1.0:
                import dataclasses
                fr = dataclasses.replace(f0, pixsize=(f0.pixsize / scale) if f0.pixsize else None)
            t0 = time.time()
            res: dict
            try:
                runner = SirilRunner(self.dir, progress=self._cb(progress), checkpoint=self.checkpoint)
                tmp = self._p("stack_solved.fit")
                local = tools.gaia_astro.ensure(self._cb(progress), self.checkpoint)      # the local catalogue first: VizieR times out
                for lines in ([tools.gaia_astro.siril_lines()] if local else []) + [None]:
                    for stale in (tmp, self._p("stack.fit")):
                        if os.path.exists(stale):
                            os.remove(stale)
                    try:
                        runner.run(workflow.platesolve_script(self.dir, "stack", fr, catalog_lines=lines), "platesolve", expect=[tmp],
                                   label="Plate solving" + (" (local Gaia catalogue)" if lines else ""))
                        break
                    except SirilError:
                        if lines is None:
                            raise
                _, h = fitsio.read_fits(tmp)
                res = _wcs_summary(h)
                if res.get("ok"):
                    os.replace(tmp, stack)
                else:
                    os.remove(tmp)
                res["seconds"] = round(time.time() - t0, 1)
            except Cancelled:
                raise
            except Exception as e:
                log.warning("plate solving failed: %s", str(e).splitlines()[0])
                res = {"ok": False, "error": str(e).splitlines()[0][:300], "seconds": round(time.time() - t0, 1)}
            self._time("platesolve", time.time() - t0)
            meta["plate_solve"] = res
            if res.get("ok"):
                meta["wcs"] = True
            if meta:
                write_json(self._p("stack_meta.json"), meta)
            cb(1, 1, "Plate solving")
            return clean_json(res)

    # ------------------------------------------------------------------ post-stack stages (sirilpipe.post)
    def run_denoise(self, stack_params: dict | None = None, progress=None, params: dict | None = None) -> dict:
        """"Restore": linear post-processing -> linear.fits (gradient, colour calibration, deconvolution, denoise).

        ImageMM chosen for the objects and / or the stars (``deconv_method`` / ``deconv_stars_method`` "imagemm"; "auto" =
        BlurXTerminator when licensed, else GraXpert, else Siril RL): the registered frames are restored jointly by ``imagemm_stage``
        first (``imagemm.fits``, same grid as stack.fits) and ``post.restore`` then works on that instead of stack.fits -
        without its own deconvolution of ImageMM's region(s), ImageMM being one; with ImageMM for one region only, the
        other comes from stack.fits through the star mask and is deconvolved by its own tool (post.Restorer).  Without torch, or if ImageMM fails, the job fails with the reason
        (restore_meta.json: ``imagemm`` "unavailable" / "failed") - no BlurXTerminator in ImageMM's place."""
        from sirilpipe import post
        with self.lock:
            sp = dict(stack_params or {})
            # the processing setting ``restored_resolution`` is ImageMM's super-resolution factor r (api-contract: 1..3) unless imagemm_r was set explicitly
            try:
                rr = int(round(float((params or {}).get("restored_resolution", 1.0))))
                if "imagemm_r" not in sp and rr > 1:
                    sp["imagemm_r"] = rr
            except (TypeError, ValueError):
                pass
            self._recover_stack_swap()
            used, info = False, None
            if "imagemm" in post.deconv_choice(sp):
                used, info = self._imagemm_stage(sp, progress)
                if not used:
                    # (ImageMM was chosen: a run that cannot do it fails with the reason - falling back to
                    # BlurXTerminator handed back a BXT image under ImageMM's name, 2026-10-24: Siril out of disk)
                    self._record_imagemm({}, False, info)
                    raise RuntimeError(f"ImageMM {info['state']}: {info.get('reason') or 'unknown reason'} - "
                                       "not restored (no BlurXTerminator fallback)")
            if used:
                out = self._restore_from(post, "imagemm.fits", info, sp, params, progress)
            else:
                out = post.restore(self.dir, self.meta, sp, params or {}, self._cb(progress), self.checkpoint)
            if info is not None:
                out = self._record_imagemm(out, used, info, post.deconv_choice(sp))
            self._apply_roi(sp, progress)
            return out

    def _apply_roi(self, sp: dict, progress=None) -> dict | None:
        """The region of interest: ``roi_crop_percent`` of the frame's width and height, or ``roi_crop_arcmin`` = the size on the sky of the
        crop's short side (the frame's proportions kept; it wins over the percentage, which then only serves an image without a known
        pixel scale: ``_roi_percent_of``), cut from the restored ``linear.fits`` around the
        target (``roi_center`` "target", the default: the plate solution places the target's catalogue position - the dataset's object,
        or ``roi_target`` - and the crop is centred there, so a goto that landed a little off is undone; ``_roi_target_centre``) or around
        the frame's centre (``roi_center`` "frame", and whenever the target cannot be placed: the reason is in ``roi.center``).  After the restoration on purpose: the gradient model and the colour calibration need the sky and the stars of
        the whole frame, and a tight crop around a nebula has neither.  ``stack.fits`` stays whole, so restoring again (with another
        percentage) starts from the full frame; every later product (star removal, auto-finish, export) is made from the crop."""
        meta = self.meta
        try:
            pct = float(sp.get("roi_crop_percent") or 0.0)
        except (TypeError, ValueError):
            pct = 0.0
        try:
            arcmin = float(sp.get("roi_crop_arcmin") or 0.0)
        except (TypeError, ValueError):
            arcmin = 0.0
        if not (math.isfinite(arcmin) and arcmin > 0):
            arcmin = 0.0
        if not 0 < pct < 100 and not arcmin:
            if meta.pop("roi", None) is not None:
                write_json(self._p("stack_meta.json"), meta)
            return None
        cb = self._cb(progress)
        cb(0, 1, "Cropping to the region of interest")
        path = self._p("linear.fits")
        arr, hdr = fitsio.read_rgb(path)
        H, W = arr.shape[1:]
        by_size = _roi_percent_of(arcmin, hdr, W, H, meta.get("pixel_scale")) if arcmin else None
        if by_size is not None:
            pct = by_size
        elif not 0 < pct < 100:
            log.warning("ROI crop of %g' left out: the image has no pixel scale", arcmin)
            if meta.pop("roi", None) is not None:
                write_json(self._p("stack_meta.json"), meta)
            return None
        x, y, w, h = stackpost.roi_box(W, H, pct)
        info = {"percent": round(pct, 2), "box": [x, y, w, h], "frame": [W, H]}
        if by_size is not None:
            info["arcmin"] = arcmin
        if str(sp.get("roi_center") or "target").lower() == "target":
            centre = _roi_target_centre(hdr, W, H, pct, str(sp.get("roi_target") or "").strip() or str(meta.get("object") or ""),
                                        keep_size=by_size is not None)
            info["center"] = centre
            if centre.get("box"):
                x, y, w, h = centre.pop("box")
                info["box"] = [x, y, w, h]
            else:
                log.warning("ROI crop centred on the frame: %s", centre.get("reason"))
        else:
            info["center"] = {"on": "frame", "reason": "roi_center = frame"}
        if (w, h) != (W, H):
            hdr = hdr.copy()
            for key, off in (("CRPIX1", x), ("CRPIX2", y)):          # the plate solution follows the crop (SIP terms are relative to CRPIX)
                if key in hdr:
                    hdr[key] = float(hdr[key]) - off
            fitsio.write_rgb(path, np.ascontiguousarray(arr[:, y:y + h, x:x + w]), hdr)
            for name in ("starless.fits", "stars.fits", "starnet_meta.json", "autofinish.json"):   # made from the whole frame
                if os.path.exists(self._p(name)):
                    os.remove(self._p(name))
        meta["roi"] = info
        write_json(self._p("stack_meta.json"), meta)
        cb(1, 1, "Cropping to the region of interest")
        return info

    def _ensure_calibrated_for_imagemm(self, progress) -> None:
        """ImageMM restores the calibrated subs on the stack's registration.  The calibrated subs are removed after a complete
        run (``cleanup_intermediates``, sirilpipe.cleanup): calibrate and register again with the stack's own settings - the same
        inputs and options give Siril's same registration, and the stage's origin search verifies the frames land on stack.fits'
        pixels (it refuses them otherwise)."""
        state = read_json(os.path.join(self.process, "state.json"), {}) or {}
        seq = state.get("seq")
        if not seq or not os.path.exists(self._p("stack.fits")):
            return                                   # never registered / stacked: the stage says so itself
        if os.path.exists(os.path.join(self.process, f"{seq}_.seq")) and glob.glob(os.path.join(self.process, f"{seq}_[0-9]*.fit*")):
            return
        sp = dict((self.meta or {}).get("params") or {})
        log.info("ImageMM: the calibrated subs were removed after the last run - calibrating and registering again")
        self._ensure_registered(progress, float(sp.get("sensitivity", 1.0) or 1.0), self._debayer(sp), force=True,
                                banding=self._banding_param(sp), frame_bkg=self._frame_bkg_param(sp), dark_opt=self._dark_opt_param(sp), dark_scaling=self._dark_scaling_param(sp), defect_map=self._defect_map_param(sp))

    def _imagemm_stage(self, sp: dict, progress) -> tuple[bool, dict]:
        """Run the ImageMM stage.  Returns (imagemm.fits is usable, record for restore_meta.json)."""
        global _IMAGEMM_WARNED
        from sirilpipe import imagemm_stage
        av = imagemm_stage.available()
        if not av["ok"]:
            if not _IMAGEMM_WARNED:
                _IMAGEMM_WARNED = True
                log.warning("ImageMM is not available (%s)", av["reason"])
            return False, {"state": "unavailable", "reason": av["reason"]}
        try:
            self._ensure_calibrated_for_imagemm(progress)
            return True, {"state": "ran", **imagemm_stage.run(self.dir, self.meta, sp, self._cb(progress), self.checkpoint,
                                                              local=self._local_paths)}
        except Cancelled:
            raise
        except Exception as e:
            log.warning("ImageMM failed (%s)", str(e).splitlines()[0])
            return False, {"state": "failed", "reason": str(e).splitlines()[0][:400]}

    def _restore_from(self, post, name: str, info: dict, sp: dict, params, progress) -> dict:
        """``post.restore`` on ``name`` (a file of the session with stack.fits' header) instead of stack.fits.

        post.py honours ``stack_meta['restore_source']`` (or a ``restore_input`` argument) when it knows it;
        otherwise stack.fits is swapped for ``name`` while it runs and put back whatever happens.  The
        deconvolution of ImageMM's region(s) is off for it: ImageMM is the deconvolution there."""
        import inspect
        meta = dict(self.meta)
        r = int(info.get("r") or 1)
        if r != 1:
            meta.update(scale=float(meta.get("scale") or 1.0) * r, shape=[int(v) for v in info["shape"]],
                        pixel_scale=(meta["pixel_scale"] / r) if meta.get("pixel_scale") else None)
        meta.update(restore_source=name, imagemm_r=r, imagemm_offset=[int(v) for v in (info.get("region_offset") or (0, 0))])
        sp2 = dict(sp)
        cb = self._cb(progress)
        kw: dict = {}
        takes = "restore_input" in inspect.signature(post.restore).parameters
        if takes:
            kw["restore_input"] = name
        try:
            honours = "restore_source" in inspect.getsource(post)
        except (TypeError, OSError):
            honours = False
        if takes or honours:
            return post.restore(self.dir, meta, sp2, params or {}, cb, self.checkpoint, **kw)
        with self._stack_as(name):
            return post.restore(self.dir, meta, sp2, params or {}, cb, self.checkpoint)

    @contextlib.contextmanager
    def _stack_as(self, name: str):
        stack, keep = self._p("stack.fits"), self._p("process", SWAP_NAME)
        os.replace(stack, keep)
        try:
            shutil.copyfile(self._p(name), stack)
            yield
        finally:
            os.replace(keep, stack)

    def _recover_stack_swap(self) -> None:
        """A crash inside ``_stack_as`` leaves the real stack under ``process/``: put it back."""
        keep = self._p("process", SWAP_NAME)
        if os.path.exists(keep):
            os.replace(keep, self._p("stack.fits"))

    def _record_imagemm(self, out: dict, used: bool, info: dict, regions: tuple[str, str] = ("imagemm", "imagemm")) -> dict:
        """What ImageMM did, in restore_meta.json (and the returned meta): ``imagemm`` = ran | unavailable | failed."""
        path = self._p("restore_meta.json")
        rm = read_json(path, None)
        if rm is None:
            rm = dict(out or {})
        rec = {"imagemm": info["state"]}
        if used:
            rec["imagemm_info"] = {k: v for k, v in info.items() if k not in ("state", "frames", "frames_skipped")}
            # the star layer's ImageMM handling (post.remove_stars) is for ImageMM's stars only
            rec["deconvolution_by"] = "imagemm" if regions[1] == "imagemm" else "imagemm_objects"
        else:
            rec["imagemm_reason"] = info.get("reason")
        rm.update(rec)
        write_json(path, rm)
        out = dict(out or {})
        out.update(rec)
        return out

    def train_star_remover(self, params: dict | None = None, stack_params: dict | None = None, progress=None) -> dict:
        """Star removal -> starless.fits + stars.fits."""
        from sirilpipe import post
        with self.lock:
            return post.remove_stars(self.dir, self.meta, params or {}, stack_params or {}, self._cb(progress), self.checkpoint)

    def autofinish(self, params: dict | None = None, progress=None) -> dict:
        """Tune the processing params from image statistics.  Returns ``{"params", "report"}`` and also nested
        under ``"autofinish"`` (DESIGN section 2 wording) so both server conventions work."""
        from sirilpipe import post
        with self.lock:
            res = post.autofinish(self.dir, self.meta, params or {}, self._cb(progress), self.checkpoint)
            out = dict(res)
            out["autofinish"] = {"params": res.get("params"), "report": res.get("report")}
            return out

    def export(self, params: dict | None = None, progress=None, quality: int = 95, upscale: float = 1.0,
               tiff: bool = True) -> dict:
        from sirilpipe import post
        with self.lock:
            opts = {"quality": quality, "upscale": upscale, "tiff": tiff}
            return post.export(self.dir, self.meta, params or {}, opts, self._cb(progress), self.checkpoint)

    def preview_jpeg(self, params: dict | None = None, max_side: int = 1600, superseded=None) -> bytes:
        """One render at a time per dataset: every render works in ``process/preview`` with the same file names, and two at once (a slider
        moved while the last preview still rendered) overwrote each other's Siril inputs - a failure at whatever stage met the other render's
        files ("Local contrast", "stretch-fit0_p3", ...).  ``superseded``: called once the lock is held and then by the chain's checkpoints while it
        renders (Siril polls them twice a second); True = a newer preview was asked for meanwhile, this one stops (PreviewSuperseded) and the
        steps it finished stay in the step memo for the newer one."""
        from sirilpipe import post

        def checkpoint():
            if superseded is not None and superseded():
                raise PreviewSuperseded()
        with self.preview_lock:
            checkpoint()
            return post.preview_jpeg(self.dir, self.meta, params or {}, max_side=max_side, checkpoint=checkpoint)

    def run_all(self, stack_params: dict | None = None, params: dict | None = None, export_opts: dict | None = None,
                progress=None) -> dict:
        """analysis -> stack -> plate solve -> restore -> (star removal) -> (auto-finish) -> export.  ``hypertune`` in the stack params: every stage
        tuned first by a study of it (sirilpipe.hypertune, ``hypertune_trials`` trials each)."""
        sp, pr, eo = dict(stack_params or {}), dict(params or {}), dict(export_opts or {})
        if sp.get("hypertune"):
            from sirilpipe import hypertune
            with self.local_copy(progress):
                return hypertune.run_all(self, sp, pr, eo, progress, int(sp.get("hypertune_trials") or hypertune.DEFAULT_TRIALS), workdir=self.workdir)
        t0 = time.time()
        with self.local_copy(progress):              # the stages that read the subs
            self.run_analysis(float(sp.get("sensitivity", 1.0) or 1.0), progress, sp)
            self.run_stack(sp, progress)
            self.plate_solve(progress)
            self.run_denoise(sp, progress, pr)
        if sp.get("star_remover", True):
            self.train_star_remover(pr, sp, progress)
        fin = None
        if sp.get("autofinish", True):
            fin = self.autofinish(pr, progress)
            pr = fin.get("params") or pr
        res = dict(self.export(pr, progress=progress, **eo))
        if fin:
            res["autofinish"] = {"params": fin.get("params"), "report": fin.get("report")}
        res["seconds"] = round(time.time() - t0, 1)
        return res

    # ------------------------------------------------------------------ local copy
    @contextlib.contextmanager
    def local_copy(self, progress=None):
        """Read the subs from a local copy for the duration of a job (``ASTROPHOTO_LOCAL_COPY``), for a library
        on a NAS.  Each job copies into a folder of its own under the root (``ASTROPHOTO_LOCAL_DIR``, default
        ``<workdir>/.local_copy``), because the root is shared by every job on that output volume: with one shared
        folder, a second job entering while the first was still copying deleted the first's copies under it and the
        first died renaming a ``.part`` file.  The subs are copied into the folder the first time a stage reads them
        (``_localise``: calibration staging, ImageMM's raw saturation pass; a registration that is reused reads no
        sub and copies nothing), and when the job ends, however it ends, the staging symlinks are pointed back at the
        library and the folder is deleted.  What a job that died leaves behind is reaped by the next job to start
        (``_reap_local_copies``).  Frame lists and caches keep the library paths."""
        if not local_copy_enabled() or self._local_root:      # off, or already active (run_all inside a job)
            yield self
            return
        root = local_copy_dir(self.workdir)
        if root in (os.sep, self.workdir) or self.workdir.startswith(root.rstrip(os.sep) + os.sep) or \
                any(f == root or f.startswith(root.rstrip(os.sep) + os.sep) for f in self.folders):
            raise RuntimeError(f"ASTROPHOTO_LOCAL_DIR {root} holds the output or the images: it is deleted after every job")
        _reap_local_copies(root)                              # a dead job's copy, never a live job's
        job = os.path.join(root, f"{os.path.basename(self.dir)}-{os.getpid()}-{uuid.uuid4().hex[:8]}")
        os.makedirs(job, exist_ok=True)
        self._local, self._local_root, self._local_progress = {}, job, progress
        try:
            yield self
        finally:
            back = {v: k for k, v in self._local.items()}
            self._local, self._local_root, self._local_progress = {}, None, None
            if back:
                self._unlocalise_links(back)
            shutil.rmtree(job, ignore_errors=True)
            with contextlib.suppress(OSError):
                os.rmdir(root)                                # ours to remove only while it holds nothing

    def _localise(self, frames: list[Frame]) -> None:
        """Copy ``frames`` into the active local copy (no-op when none is active or they are there already)."""
        root, progress = self._local_root, self._local_progress
        todo = [f for f in frames if f.path not in self._local] if root else []
        if not todo:
            return
        t0 = time.time()
        total = sum(os.path.getsize(f.path) for f in todo)
        done = 0
        for i, f in enumerate(todo, 1):
            d = os.path.join(root, hashlib.sha1(os.path.dirname(f.path).encode()).hexdigest()[:12])
            os.makedirs(d, exist_ok=True)
            dst = os.path.join(d, os.path.basename(f.path))
            shutil.copyfile(f.path, dst + ".part")
            os.replace(dst + ".part", dst)
            self._local[f.path] = dst
            done += os.path.getsize(dst)
            if progress:
                progress(i, len(todo), f"Copying the subs to the local disk ({i}/{len(todo)}, "
                         f"{done / 2**30:.1f} of {total / 2**30:.1f} GB)")
            self.checkpoint()
        self._time("local_copy", time.time() - t0)

    def _local_paths(self, paths: list[str]) -> dict[str, str]:
        """{library path: file to read} for these subs: their local copies while one is active (copied now)."""
        if self.fs is None:
            self.scan()
        want = set(paths)
        self._localise([f for f in self.fs.frames + [f for g in self.fs.exposure_groups for f in g.frames] if f.path in want])
        return {p: self._local.get(p, p) for p in paths}

    def _unlocalise_links(self, back: dict[str, str]) -> None:
        """Point the staging symlinks (``<unit>/src/light_NNNNN.fit``) that lead into the local copy back at the
        library: without masters the registered sequence is Siril's ``link`` of them and outlives the copy."""
        for link in glob.glob(os.path.join(self.process, "src", "*")) + glob.glob(os.path.join(self.process, "u*", "src", "*")):
            try:
                tgt = os.readlink(link)
            except OSError:
                continue
            if tgt in back:
                os.remove(link)
                os.symlink(back[tgt], link)

    def _export_gates(self) -> dict | None:
        """The verdict of the newest export's own quality gates, so a picture that failed them is not handed out silently.

        ``post.export`` measures the gates, prints the table and files the report in the sidecar, and consumes none of
        it: C 20's render shipped with five of the twelve gates failed and nothing on the dataset card said so.  The
        export is still delivered -- a failed gate is a measurement, and withholding the picture would take the choice
        away from the person who set the parameters -- but the card has to say what the pipeline itself measured.
        Nothing here re-judges the picture: it is the verdict the export recorded, with the failing names on top.
        ``error`` is the export's own "the gates never stop an export" exception -- a failure to measure, not a pass."""
        from . import gates                                            # the report's shape is gates' business
        side = sorted(glob.glob(self._p("exports", "*.json")), key=lambda p: (os.path.getmtime(p), p))
        if not side:
            return None
        v = gates.verdict(read_json(side[-1], {}))
        return None if v is None else clean_json({"export": os.path.basename(side[-1]).rsplit(".", 1)[0], **v})


    # ------------------------------------------------------------------ status
    def status(self) -> dict:
        """Everything the UI needs to draw the dataset card and its step ticks (derived from files)."""
        f0 = self.infos[0] if self.infos else None
        fs = self.fs
        meta = self.meta
        exports = sorted(os.path.basename(p) for p in glob.glob(self._p("exports", "*")))
        gates = self._export_gates()
        total_min = round(fs.total_exposure / 60.0, 1) if fs else None
        st = {
            "folder": self.folder, "folders": self.folders, "workdir": self.dir,
            "object": f0.object if f0 else meta.get("object"), "filter": f0.filter if f0 else meta.get("filter"),
            "n_files": len(self.infos) if self.infos else None, "exptime": f0.exptime if f0 else None,
            "total_min": total_min, "instrument": (f0.telescope or f0.instrument) if f0 else None,
            "telescope": (f0.telescope or f0.instrument) if f0 else None,
            "kind": fs.kind if fs else meta.get("kind"), "is_dualband": fs.is_dualband if fs else (dataset.is_dualband(meta.get("filter") or "") or meta.get("is_dualband")),
            "narrowband": fs.is_dualband if fs else (dataset.is_dualband(meta.get("filter") or "") or meta.get("is_dualband")),
            "analysed": self.analysis is not None, "stacked": os.path.exists(self._p("stack.fits")),
            "has_stack": os.path.exists(self._p("stack.fits")), "has_linear": os.path.exists(self._p("linear.fits")),
            "has_starless": os.path.exists(self._p("starless.fits")),
            "has_autofinish": os.path.exists(self._p("autofinish.json")),
            "denoised": restoration_done(self.dir), "deconvolved": os.path.exists(self._p("restore_meta.json")),
            "star_remover": os.path.exists(self._p("starless.fits")), "autofinished": os.path.exists(self._p("autofinish.json")),
            # what of the chosen folders the stack uses and leaves out (the web UI's session tree shows both: a ticked
            # night of another filter, size or camera is not stacked, see ``dataset.scan``)
            "exposure_groups": [g.summary() for g in fs.hdr_groups()] if fs else [],
            "left_out": clean_json(fs.other_groups) if fs else [],
            "exports": exports, "export_gates": gates, "stack_meta": clean_json(meta),
            "calibration_checked": os.path.exists(self._p("calibration.json")),
            "calibration": clean_json({"summary": (self.calib_report or {}).get("summary"), **(self.calib_report or {})})
            if self.calib_report else (read_json(self._p("calibration.json"), {}) or {}).get("report"),
            "tools": self._tool_names(),
            "version": __version__,
        }
        return st

    @staticmethod
    def _tool_names() -> list[str]:
        """Names of the external tools the pipeline can use (status() is polled often: no probing here;
        ``tools.tools_status()`` gives the real state for the Tools panel)."""
        return ["siril", "graxpert", "starnet", "rcastro"]


# ======================================================================= helpers
def _superpixel(raw: np.ndarray, pattern: str) -> np.ndarray:
    pattern = (pattern or "RGGB").upper()
    h, w = raw.shape
    h2, w2 = h // 2 * 2, w // 2 * 2
    out = np.zeros((h2 // 2, w2 // 2, 3), np.float32)
    cnt = [0, 0, 0]
    idx = {"R": 0, "G": 1, "B": 2}
    for k, (dy, dx) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
        c = idx[pattern[k]]
        out[..., c] += raw[dy:h2:2, dx:w2:2]
        cnt[c] += 1
    for c in range(3):
        out[..., c] /= max(cnt[c], 1)
    return out


def _autostretch(img: np.ndarray, target: float = 0.2) -> np.ndarray:
    """Per-channel-linked MTF autostretch for thumbnails."""
    x = img - np.percentile(img, 0.5)
    x = np.clip(x, 0, None)
    hi = np.percentile(x, 99.7) + 1e-9
    x = np.clip(x / hi, 0, 1)
    m = float(np.median(x)) or 1e-3
    mid = np.clip((m * (target - 1)) / (target * (2 * m - 1) - m), 1e-3, 0.999)
    return np.clip(((mid - 1) * x) / (((2 * mid - 1) * x) - mid), 0, 1).astype(np.float32)


def _roi_percent_of(arcmin: float, hdr, width: int, height: int, nominal_scale) -> float | None:
    """The share of this image (percent of each side, at most 100) whose short side spans ``arcmin`` on the sky.  Taken from the image
    itself, not from the camera's frame: the stack is trimmed to the area every sub covers, so it is smaller than the sensor (C 65,
    2026-12-25: 1504 of 2160 px, and 43 % of it held 24' of a 27' galaxy).  The scale is the plate solution's, else ``nominal_scale``
    (arcsec / px, from the optics); None without either."""
    from astropy.wcs.utils import proj_plane_pixel_scales
    from sirilpipe.mosaic import solved_wcs
    wcs = solved_wcs(hdr)
    scale = float(np.mean(proj_plane_pixel_scales(wcs))) * 3600.0 if wcs is not None else float(nominal_scale or 0.0)
    if not (math.isfinite(scale) and scale > 0):
        return None
    return min(100.0, 100.0 * (arcmin * 60.0 / scale) / min(width, height))


def _roi_target_centre(hdr, width: int, height: int, percent: float, target: str, keep_size: bool = False) -> dict:
    """Where the target-centred ROI goes: the plate solution of ``linear.fits`` (``hdr``, the solve of stack.fits carried through the
    restoration) maps the target's catalogue position (sirilpipe.catalog: the dataset's object name, or ``roi_target`` = a name or
    "ra,dec" in degrees) to a pixel, and the box is centred there (stackpost.roi_box_at) - a goto that landed a little off is
    undone.  The result says what was done: {"on": "target", "target", "ra", "dec", "pixel", "offset_px", "fit", "box"}, or
    {"on": "frame", "reason"} when there is no solution, the name is not in the catalogue or the target is outside the frame."""
    from sirilpipe import catalog
    from sirilpipe.mosaic import solved_wcs
    if not target:
        return {"on": "frame", "reason": "the dataset has no object name (set roi_target)"}
    pos = catalog.resolve(target)
    if pos is None:
        return {"on": "frame", "target": target, "reason": f"{target!r} is not in the object catalogue (set roi_target to a name or 'ra,dec')"}
    wcs = solved_wcs(hdr)
    if wcs is None:
        return {"on": "frame", "target": target, "reason": "the image has no plate solution (plate solving failed or was skipped)"}
    try:
        px, py = wcs.all_world2pix(pos["ra"], pos["dec"], 0) if wcs.sip is not None else wcs.wcs_world2pix(pos["ra"], pos["dec"], 0)
        px, py = float(px), float(py)
        box, fit = stackpost.roi_box_at(width, height, percent, px, py, keep_size)
    except Exception as e:
        return {"on": "frame", "target": target, "ra": pos["ra"], "dec": pos["dec"], "reason": f"target not placed in the frame: {e}"}
    return {"on": "target", "target": target, "catalog_id": pos.get("id"), "ra": round(pos["ra"], 6), "dec": round(pos["dec"], 6),
            "pixel": [round(px, 1), round(py, 1)], "offset_px": [round(px - (width - 1) / 2.0, 1), round(py - (height - 1) / 2.0, 1)],
            "fit": fit, "box": list(box)}


def _wcs_summary(h) -> dict:
    """Plate-solution facts from a FITS header written by Siril's platesolve."""
    if "CTYPE1" not in h or "CRVAL1" not in h:
        return {"ok": False, "error": "platesolve finished but the stack has no WCS"}
    cd = np.array([[h.get("CD1_1", 0.0), h.get("CD1_2", 0.0)], [h.get("CD2_1", 0.0), h.get("CD2_2", 0.0)]], float)
    if not cd.any() and "CDELT1" in h:
        pc = np.array([[h.get("PC1_1", 1.0), h.get("PC1_2", 0.0)], [h.get("PC2_1", 0.0), h.get("PC2_2", 1.0)]], float)
        cd = np.diag([h["CDELT1"], h.get("CDELT2", h["CDELT1"])]) @ pc
    scale = float(np.sqrt(abs(np.linalg.det(cd))) * 3600.0)
    rot = float(np.degrees(np.arctan2(cd[0, 1], cd[1, 1]))) if cd.any() else None
    return {"ok": True, "ra": float(h["CRVAL1"]), "dec": float(h["CRVAL2"]), "pixel_scale": scale, "rotation": rot,
            "ctype": h.get("CTYPE1")}
