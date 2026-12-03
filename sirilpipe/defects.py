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


def find(paths: list[str], Hs: list, fwhm: float, progress=None) -> tuple[np.ndarray, dict]:
    """Persistent defects of calibrated CFA frames ``paths`` (one sensor size; ``Hs`` their registration homographies, the
    same order).  Returns (int8 map: +1 hot, -1 cold, 0 good, in the frames' array orientation; report)."""
    from astropy.io import fits
    idx = np.unique(np.linspace(0, len(paths) - 1, min(MAX_FRAMES, len(paths))).round().astype(int))
    first = fits.getdata(paths[idx[0]])
    if first.ndim != 2:
        return np.zeros(first.shape[-2:], np.int8), {"applied": False, "why": "not CFA frames"}
    h, w = first.shape
    hot = np.zeros((h, w), np.int16)
    cold = np.zeros((h, w), np.int16)
    for n, k in enumerate(idx):
        z = _lattice_z(fits.getdata(paths[k]).astype(np.float32))
        hot += z > Z_LIM
        cold += z < -Z_LIM
        if progress:
            progress(n + 1, len(idx), "Defects from the lights: measuring")
    need = PERSIST * len(idx)
    m = np.zeros((h, w), np.int8)
    m[hot >= need] = 1
    m[cold >= need] = -1
    rep_map = sky_repeat([Hs[k] for k in idx], (w, h), fwhm) if Hs else None
    unsafe = None
    if rep_map is not None:
        import cv2
        unsafe = cv2.resize((rep_map > MAX_SKY_REPEAT).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
        m[unsafe] = 0
    return m, {"frames_measured": int(len(idx)), "hot": int((m > 0).sum()), "cold": int((m < 0).sum()),
               "fraction": round(float((m != 0).mean()), 6), "z_lim": Z_LIM, "persist": PERSIST,
               "unjudged_fraction": round(float(unsafe.mean()), 4) if unsafe is not None else None,
               "sky_repeat_max": round(float(rep_map.max()), 3) if rep_map is not None else None}


def write_list(m: np.ndarray, path: str) -> int:
    """Siril cosmetic list ("P x y H|C", x = column, y = rows counted from the array's last row - measured on Siril 1.4.4:
    ``P 100 50`` changed array row H - 1 - 50, column 100)."""
    h = m.shape[0]
    ys, xs = np.nonzero(m)
    with open(path, "w", encoding="utf-8") as f:
        for y, x in zip(ys, xs):
            f.write(f"P {int(x)} {int(h - 1 - y)} {'H' if m[y, x] > 0 else 'C'}\n")
    return int(len(ys))
