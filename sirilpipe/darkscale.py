"""Dark pattern scaling: the master dark's thermal signal scaled to what the lights hold of it.

A master dark is a level (offset, mean dark current) plus the sensor's glow (smooth) and a pixel pattern (every pixel's own dark
current).  The pattern follows the sensor's temperature, so a master taken warmer than the lights subtracts more of
it than the lights hold: its surplus is added to every sub as fixed noise, which no number of subs averages out
while the field does not move.  The lights say how much of the pattern they hold: the least-squares factor k of the
dark's pattern in the mean pattern of the raw subs.

    scaled dark = level + k x (dark - level)          level = the median of each Bayer plane

It needs no bias master (Siril's ``calibrate -opt`` does, and takes the bias's own level for the offset).  k is fitted on
the pixel pattern alone: the glow has the sky's own scale in the lights, so they cannot tell the two apart.  The glow is
thermal like the pattern and takes the pattern's k.  Left at its full strength (until 2026-12-26) a 39 C master printed its
glow as a negative into 16 C lights, the same dark and bright patches in every target.  Smooth structure left in the mean
sub, rms ADU full / x k: Sh2-223 (16 C) 0.172 / 0.116, SNR G180.0-01.7 (27 C) 0.162 / 0.098, LBN 791 (21 C) 0.251 / 0.251,
Sh2-134 (38 C, matched) 0.190 / 0.200.

k is cross-validated: fitted on every second sub, it must leave less of the other subs' pattern than the master as it
is does, both ways round.  Otherwise the master is used unchanged.  Every number is recorded.
"""
from __future__ import annotations

import hashlib
import os

import numpy as np

from .util import read_json, write_json

VERSION = 3                      # in the cache key: a change of the method measures again
SUBS = 16                        # raw subs measured, spread over the unit
MIN_SUBS = 4                     # two for each half of the cross-validation
STAR_SIGMA = 30.0                # pattern pixels brighter than this are stars or defects (Siril's -cc=dark mends those): not fitted
K_MAX = 1.5                      # a dark far too cold is not blown up beyond this: its own noise is scaled with it
K_MIN = 0.05                     # never 0: Siril's -cc=dark finds the hot pixels in this master (at 0.05 the pattern adds 0.1 % of its variance)


def read_adu(path: str) -> np.ndarray:
    """The (H, W) frame in ADU (Siril's float files hold 0..1 = 0..65535)."""
    from astropy.io import fits
    with fits.open(path, memmap=False) as h:
        hdu = next(x for x in h if x.data is not None)
        a, floating = np.asarray(hdu.data), hdu.header["BITPIX"] < 0
    if a.ndim == 3 and a.shape[0] == 1:
        a = a[0]
    if a.ndim != 2:
        raise ValueError(f"{os.path.basename(path)}: not a raw frame (shape {a.shape})")
    return a.astype(np.float32) * (65535.0 if floating and np.nanmax(a) <= 2.0 else 1.0)


def smooth(a: np.ndarray) -> np.ndarray:
    """The smooth level: the 5 x 5 median over neighbours of the same colour (each of the 2 x 2 Bayer planes)."""
    import cv2
    out = np.empty_like(a, dtype=np.float32)
    for y in (0, 1):
        for x in (0, 1):
            out[y::2, x::2] = cv2.medianBlur(np.ascontiguousarray(a[y::2, x::2], np.float32), 5)
    return out


def scale(dark: np.ndarray, k: float) -> np.ndarray:
    """``dark`` with everything but its level (the median of each of the 2 x 2 Bayer planes) scaled by ``k``."""
    out = np.empty_like(dark, dtype=np.float32)
    for y in (0, 1):
        for x in (0, 1):
            p = dark[y::2, x::2]
            level = float(np.median(p))
            out[y::2, x::2] = level + k * (p - level)
    return out


def _fit(pat: np.ndarray, mean: np.ndarray, ok: np.ndarray) -> float:
    """The slope of ``mean`` on ``pat``, with an intercept: the pattern is skewed (few warm pixels, many cool ones), so the median taken as its
    level sits off its mean, by another amount in the noisier subs."""
    d, m = pat[ok].astype(np.float64), mean[ok].astype(np.float64)
    d -= d.mean()
    den = float(d @ d)
    return float(np.clip((d @ (m - m.mean())) / den, 0.0, K_MAX)) if den > 0 else 1.0


def _left(pat: np.ndarray, mean: np.ndarray, ok: np.ndarray, k: float) -> float:
    return float(np.std(mean[ok].astype(np.float64) - k * pat[ok]))


def measure(dark: np.ndarray, subs: list[str], checkpoint=None) -> dict:
    """k of ``dark``'s pattern in the raw ``subs`` and its cross-validation: {"applied", "k", "why", ...}.
    ``left_adu``: rms pattern left in the mean of the held-out subs with {no dark, the master as it is, the scaled one}."""
    n = len(subs)
    if n < MIN_SUBS:
        return {"applied": False, "k": 1.0, "why": f"{n} subs: at least {MIN_SUBS} are needed to measure the pattern"}
    subs = [subs[i] for i in np.unique(np.linspace(0, n - 1, min(n, SUBS)).round().astype(int))]
    pat = dark - smooth(dark)
    half, count = [np.zeros(dark.shape, np.float32), np.zeros(dark.shape, np.float32)], [0, 0]
    for i, p in enumerate(subs):
        if checkpoint:
            checkpoint()
        a = read_adu(p)
        if a.shape != dark.shape:
            return {"applied": False, "k": 1.0, "why": f"the dark is {dark.shape[1]} x {dark.shape[0]}, the subs {a.shape[1]} x {a.shape[0]}"}
        half[i % 2] += a - smooth(a)
        count[i % 2] += 1
    half = [h / c for h, c in zip(half, count)]
    ok = np.ones(dark.shape, bool)
    for h in half:
        s = 1.4826 * float(np.median(np.abs(h[::3, ::3])))
        ok &= np.abs(h) < STAR_SIGMA * max(s, 1e-6)
    ks = [_fit(pat, h, ok) for h in half]
    left = {name: float(np.mean([_left(pat, half[1 - i], ok, k) for i, k in enumerate(kk)]))
            for name, kk in (("no_dark", (0.0, 0.0)), ("as_is", (1.0, 1.0)), ("scaled", ks))}
    better = all(_left(pat, half[1 - i], ok, k) < _left(pat, half[1 - i], ok, 1.0) for i, k in enumerate(ks))
    out = {"k_halves": [round(k, 4) for k in ks], "left_adu": {a: round(b, 3) for a, b in left.items()}, "subs_measured": len(subs)}
    if not better:
        return {"applied": False, "k": 1.0, "why": "no factor leaves less pattern in the held-out subs than the master as it is", **out}
    k = _fit(pat, 0.5 * (half[0] + half[1]), ok)
    return {"applied": True, "k": round(max(k, K_MIN), 4), **out}


def scaled_master(dark: str, subs: list[str], out_dir: str, checkpoint=None, names: list[str] | None = None) -> tuple[str, dict]:
    """(the master to calibrate with, the report).  The scaled master and its report are kept in ``out_dir`` under a name
    made of the dark, the subs and the method, so asking again measures nothing.  ``dark`` itself is never written.
    ``names``: what identifies the subs (their original paths) when ``subs`` are local copies."""
    st = os.stat(dark)
    key = hashlib.sha1("|".join([f"{VERSION}:{SUBS}:{STAR_SIGMA}:{K_MAX}:{K_MIN}", f"{dark}:{st.st_size}:{int(st.st_mtime)}",
                                 *(names or subs)]).encode()).hexdigest()[:10]
    target, rep_path = os.path.join(out_dir, f"dark_scaled_{key}.fit"), os.path.join(out_dir, f"dark_scaled_{key}.json")
    rep = read_json(rep_path, None)
    if rep and (not rep.get("applied") or os.path.exists(target)):
        return (target if rep.get("applied") else dark), rep
    from astropy.io import fits
    d = read_adu(dark)
    rep = {"dark": os.path.basename(dark), **measure(d, subs, checkpoint)}
    os.makedirs(out_dir, exist_ok=True)
    if rep["applied"]:
        with fits.open(dark, memmap=False) as h:
            hdr = next(x for x in h if x.data is not None).header.copy()
        for c in ("BZERO", "BSCALE", "BLANK", "DATAMIN", "DATAMAX", "CHECKSUM", "DATASUM", "EXTEND", "XTENSION", "PCOUNT", "GCOUNT"):
            hdr.remove(c, ignore_missing=True, remove_all=True)
        hdr["DARKSCAL"] = (rep["k"], "glow and pixel pattern scaled to the lights")
        # float 0..1, Siril's own 32-bit scale: 16-bit integers would round a scaled pattern of a few ADU
        fits.PrimaryHDU((scale(d, rep["k"]) / 65535.0).astype(np.float32), hdr).writeto(target + ".tmp", overwrite=True)
        os.replace(target + ".tmp", target)
        os.utime(target, (st.st_atime, int(st.st_mtime)))     # the registration's signature holds the master's time: made again, it is the same master
    write_json(rep_path, rep)
    return (target if rep["applied"] else dark), rep
