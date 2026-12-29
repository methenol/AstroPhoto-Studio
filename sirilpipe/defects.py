"""Warm / cold pixels found on the lights themselves and corrected by Siril (``seqcosme_cfa``) before registration is applied.

What it is for: the dark calibration leaves pixels whose dark signal does not match the master dark - above all when the
lights ran warmer than the dark (IC 1805, DWARF 3, 2026-11-30: lights 42-45 C, the nearest dark 39 C; 0.43 % of the sensor's
pixels stood > 4 sigma above their own Bayer-lattice neighbours in at least half of all frames, median excess 5 sigma), and
Siril's ``-cc=dark 3 3`` only lists the pixels the dark itself shows as hot.  A warm pixel is fixed on the sensor while the
sky moves past it, so in the registered frames it is an outlier that every frame puts somewhere else: a linear integration
keeps it as noise (the stack's sky noise 6 % above a winsorized one on that night), a clipping one rejects it pixel by pixel
and, with it, light from the cores of the best-seeing frames' stars (sirilpipe.compare_warp).  Zackay & Ofek (2017, ApJ 836,
188, "How to coadd images II", arXiv:1512.06879) on a linear coadd: "We recommend on detecting these artifacts prior to the
coaddition, and interpolating over the bad pixels."

How it is found: on the calibrated CFA subs, in sensor coordinates, each pixel's excess over the median of its eight lattice
neighbours (its own colour) in units of that frame's robust lattice noise.  A pixel is a defect when it stands beyond
``Z_LIM`` in the same direction in at least ``PERSIST`` of the frames.  Noise cannot do that (a 4-sigma excess has a 3e-5 chance
per frame), and neither can a star, provided the sky moved across the pixel: the registration tells, for every part of the
sensor, which share of the frames saw the same patch of sky within ``STAR_RADIUS_FWHM`` star widths.  Where that share exceeds
``MAX_SKY_REPEAT`` (an unguided, undithered stretch of the session) a star could sit on one pixel in most frames, and nothing
there is flagged.

Sessions are judged one by one (``find_units``): a sensor changes.  Judged over all frames together until 2026-12-27, a pixel had to
be warm in half of the whole project, and the ones a sensor had only since its later nights never were: IC 1805 (DWARF 3, 837 subs of
12 sessions), two pixels normal in the 451 subs of October and +3900 ADU in every one of the 386 since 8 November, absent from the
dark, drew the clusters of coloured dots in the stack; 542 such pixels stood > 25 sigma out.  Where a session cannot tell by itself
(fewer than ``MIN_JUDGE`` subs, or its sky stood still), a pixel must be persistent in it and proven a defect elsewhere: by another
session, or by all the frames together.  Each session's subs are corrected with its own list, so a pixel that was still good keeps its light.

How it is corrected: Siril's own cosmetic correction of a pixel list (``seqcosme_cfa``: the defect replaced by the mean of its
same-colour neighbours), the frames swapped in place, so the registration and everything after it read corrected subs."""
from __future__ import annotations

import logging
import os

import numpy as np

log = logging.getLogger(__name__)

Z_LIM = 4.0                  # sigma: a pixel's excess over its lattice neighbours that counts in a frame
PERSIST = 0.5                # share of frames in which it must count, in the same direction (a majority: never chance or a star)
MAX_SKY_REPEAT = 0.25        # a sensor area whose frames see the same sky patch more often than this is not judged
STAR_RADIUS_FWHM = 2.0       # star widths: "the same sky patch"
MAX_FRAMES = 64              # frames read (spread evenly over the session)
UNIT_FRAMES = 32             # frames read of each session when there are several
MIN_JUDGE = 8                # frames a session needs to call a pixel a defect on its own evidence
WORKERS = 4                  # frames measured at once
GRID = (12, 8)               # sensor points per side at which the registration's sky motion is measured


def _lattice_z(a: np.ndarray) -> np.ndarray:
    """(H, W) CFA -> each pixel's excess over the median of its 3 x 3 same-colour neighbourhood, in units of the lattice's MAD."""
    from scipy.ndimage import median_filter
    z = np.empty(a.shape, np.float32)
    for dy in (0, 1):
        for dx in (0, 1):
            p = a[dy::2, dx::2].astype(np.float32)
            e = p - median_filter(p, size=3, mode="reflect")
            s = 1.4826 * float(np.median(np.abs(e - np.median(e))))
            z[dy::2, dx::2] = e / s if s > 0 else 0.0
    return z


def sky_repeat(Hs: list, size: tuple[int, int], fwhm: float) -> np.ndarray:
    """(GRID[1], GRID[0]) map of the largest share of frames that put one sensor point within STAR_RADIUS_FWHM x ``fwhm`` of the
    same sky position (registration homographies ``Hs``, frame -> reference)."""
    w, h = size
    gx = np.linspace(0.05 * w, 0.95 * w, GRID[0])
    gy = np.linspace(0.05 * h, 0.95 * h, GRID[1])
    Hm = np.array([np.asarray(H, np.float64).reshape(3, 3) for H in Hs])
    Hm = Hm[np.isfinite(Hm).all(axis=(1, 2)) & (np.abs(np.linalg.det(Hm)) > 1e-9)]
    if len(Hm) < 2:
        return np.ones((GRID[1], GRID[0]))
    r = STAR_RADIUS_FWHM * max(float(fwhm or 0.0), 1.0)
    out = np.zeros((GRID[1], GRID[0]))
    for i, y in enumerate(gy):
        for j, x in enumerate(gx):
            v = Hm @ np.array([x, y, 1.0])
            p = v[:, :2] / v[:, 2:3]
            d = np.hypot(p[:, None, 0] - p[None, :, 0], p[:, None, 1] - p[None, :, 1])
            out[i, j] = float((d < r).mean(axis=1).max())
    return out


def _spread(n: int, most: int) -> np.ndarray:
    """At most ``most`` of the indices 0 .. n - 1, evenly spread."""
    return np.unique(np.linspace(0, n - 1, min(most, n)).round().astype(int))


def _count(paths: list[str], tick=None) -> tuple[np.ndarray, np.ndarray]:
    """In how many of the CFA frames ``paths`` each pixel stands beyond Z_LIM: (above, below)."""
    from concurrent.futures import ThreadPoolExecutor
    from astropy.io import fits

    def one(p):
        z = _lattice_z(fits.getdata(p, memmap=False).astype(np.float32))
        return z > Z_LIM, z < -Z_LIM
    hot = cold = None
    with ThreadPoolExecutor(WORKERS) as ex:
        for k in range(0, len(paths), WORKERS):                 # (a few at a time: the masks of all frames are never held together)
            for a, b in ex.map(one, paths[k:k + WORKERS]):
                if hot is None:
                    hot, cold = np.zeros(a.shape, np.int16), np.zeros(a.shape, np.int16)
                hot += a
                cold += b
                if tick:
                    tick()
    return hot, cold


def _signs(hot: np.ndarray, cold: np.ndarray, need: float) -> np.ndarray:
    m = np.zeros(hot.shape, np.int8)
    m[hot >= need] = 1
    m[cold >= need] = -1
    return m


def _unsafe(rep_map: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """The pixels where the sky moved too little to tell a star from a defect."""
    import cv2
    return cv2.resize((rep_map > MAX_SKY_REPEAT).astype(np.uint8), shape[::-1], interpolation=cv2.INTER_NEAREST).astype(bool)


def _numbers(m: np.ndarray) -> dict:
    return {"hot": int((m > 0).sum()), "cold": int((m < 0).sum()), "fraction": round(float((m != 0).mean()), 6)}


def find_units(paths: list[str], Hs: list, fwhm: float, units: list | None = None, progress=None) -> tuple[dict, dict]:
    """Persistent defects of the calibrated CFA frames ``paths`` (one sensor size; ``Hs`` their registration homographies and
    ``units`` the session each belongs to, in the same order; None = one session).  Returns ({unit: int8 map, +1 hot, -1 cold,
    0 good, in the frames' array orientation}, report)."""
    from astropy.io import fits
    by: dict = {}
    for i, u in enumerate(units if units is not None else [0] * len(paths)):
        by.setdefault(u, []).append(i)
    first = fits.getdata(paths[0])
    if first.ndim != 2:
        return {u: np.zeros(first.shape[-2:], np.int8) for u in by}, {"applied": False, "why": "not CFA frames"}
    h, w = first.shape
    most = MAX_FRAMES if len(by) == 1 else UNIT_FRAMES
    pick = {u: [ii[k] for k in _spread(len(ii), most)] for u, ii in by.items()}
    total, done = sum(len(v) for v in pick.values()), [0]

    def tick():
        done[0] += 1
        if progress:
            progress(done[0], total, "Defects from the lights: measuring")
    persistent, own, reps = {}, {}, []
    known = np.zeros((h, w), np.int8)                               # proven a defect by some session (the sign of its excess)
    all_hot, all_cold = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    for u, idx in pick.items():
        hot, cold = _count([paths[k] for k in idx], tick)
        share = len(by[u]) / len(paths) / len(idx)                  # (a session weighs what it has frames, not what was read of them)
        all_hot += hot * np.float32(share)
        all_cold += cold * np.float32(share)
        persistent[u] = m = _signs(hot, cold, PERSIST * len(idx))
        rep_map = sky_repeat([Hs[k] for k in idx], (w, h), fwhm) if Hs else None
        unsafe = _unsafe(rep_map, (h, w)) if rep_map is not None else np.zeros((h, w), bool)
        if len(idx) < MIN_JUDGE and len(by) > 1:
            unsafe[:] = True
        own[u] = np.where(unsafe, 0, m).astype(np.int8)
        known = np.where(known != 0, known, own[u])
        reps.append({"unit": u, "subs": len(by[u]), "frames_measured": len(idx), "unjudged_fraction": round(float(unsafe.mean()), 4) if Hs else None,
                     "sky_repeat_max": round(float(rep_map.max()), 3) if rep_map is not None else None})
    if len(by) > 1:
        # all frames together: sessions of a few subs each, or whose sky moved only from one to the next
        idx = [ii[k] for ii in by.values() for k in _spread(len(ii), max(2, MAX_FRAMES // len(by)))]
        m = _signs(all_hot, all_cold, PERSIST - 1e-6)
        if Hs:
            m[_unsafe(sky_repeat([Hs[k] for k in idx], (w, h), fwhm), (h, w))] = 0
        if len(idx) >= MIN_JUDGE:
            known = np.where(known != 0, known, m)
    out = {}
    for u, r in zip(pick, reps):
        out[u] = np.where((own[u] != 0) | ((known != 0) & (persistent[u] == known)), persistent[u], 0).astype(np.int8)
        r.update(_numbers(out[u]))
    some = np.zeros((h, w), np.int8)
    for m in out.values():
        some = np.where(some != 0, some, m)
    rep = {"frames_measured": total, **_numbers(some), "z_lim": Z_LIM, "persist": PERSIST,
           "unjudged_fraction": min(r["unjudged_fraction"] for r in reps) if Hs else None,
           "sky_repeat_max": max(r["sky_repeat_max"] for r in reps) if Hs else None}
    if len(by) > 1:
        rep["units"] = reps
    return out, rep


def find(paths: list[str], Hs: list, fwhm: float, progress=None) -> tuple[np.ndarray, dict]:
    """``find_units`` for the frames of one session: (its map, report)."""
    m, rep = find_units(paths, Hs, fwhm, None, progress)
    return m[0], rep


def write_list(m: np.ndarray, path: str) -> int:
    """Siril cosmetic list ("P x y H|C", x = column, y = rows counted from the array's last row - measured on Siril 1.4.4:
    ``P 100 50`` changed array row H - 1 - 50, column 100)."""
    h = m.shape[0]
    ys, xs = np.nonzero(m)
    with open(path, "w", encoding="utf-8") as f:
        for y, x in zip(ys, xs):
            f.write(f"P {int(x)} {int(h - 1 - y)} {'H' if m[y, x] > 0 else 'C'}\n")
    return int(len(ys))
