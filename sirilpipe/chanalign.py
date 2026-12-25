"""Per-channel alignment: the red and blue light of every sub put on its green, in the one resampling of the registration.

The atmosphere refracts blue more than red, so away from the zenith a star's red, green and blue images lie apart, by an
amount and in a direction (on the sensor) that change through the night.  One homography per frame registers the three as
one image: the channels stay apart in the stack, stars get coloured rims and an Ha structure sits beside its own OIII.

Measured, not predicted: in a spread of the calibrated subs every isolated star is fitted (Gaussian + background on that
colour's own Bayer pixels, nothing interpolated) in R, G and B; a sub's shift is the robust mean of its stars'
differences.  Shifts are smoothed over the neighbouring subs, no further than the error asks for.

Applied where the frames are resampled anyway: ``seqapplyreg`` runs once more for red and once for blue, on the same subs with
homographies H x T(-shift), and the frames take their R and B planes from those runs.  No pixel is interpolated twice.
With them go the planes of Siril's drizzle weights (``drizztmp/``): its stack is their weighted mean, and at 1x the weights hold
the sub-pixel position - with the old weights the stack kept three quarters of the red's shift (Sh2-132, 2026-12-24).
Siril applies a homography relative to its reference frame's, which would cancel the reference's own shift: the channel
runs get a second copy of the reference frame, with its unchanged homography, as their reference.
"""
from __future__ import annotations

import glob
import logging
import math
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

log = logging.getLogger("sirilpipe")

MAX_MEASURED = 48                # subs measured per unit, spread evenly; the others' shifts are interpolated
MIN_STARS = 12                   # stars with a fit in both colours, or the sub is not measured
TARGET_ERR = 0.02                # px: neighbouring subs are averaged until the shift's standard error is this
MAX_ERR = 0.10                   # px: a unit whose shift is known no better than this over all its subs is not aligned
NEGLIGIBLE = 0.05                # px: when no sub's shift is larger, the extra resampling is not worth its time
MAX_SHIFT = 4.0                  # px: a fit further off than this found another star
CHUNK = 40                       # frames resampled at a time (disk: a registered frame is 100 MB at 4K)
WORKERS = 4
CHANNELS = {"R": 0, "B": 2}


# --------------------------------------------------------------------------- measuring
def colour_masks(shape: tuple[int, int], pattern: str) -> dict[str, np.ndarray]:
    """{"R" | "G" | "B": bool (H, W)}: the pixels of each colour, ``pattern`` read from the array's row 0."""
    out = {c: np.zeros(shape, bool) for c in "RGB"}
    for i, c in enumerate(pattern.upper()):
        out[c][i // 2::2, i % 2::2] = True
    return out


def array_pattern(header, height: int, pattern: str) -> str:
    """The Bayer pattern as seen from the array's row 0: BAYERPAT names the top-left pixel of a TOP-DOWN file's row 0
    and of a BOTTOM-UP file's last row (Siril's convention), so an even height swaps the rows there."""
    p = pattern.upper()
    if str(header.get("ROWORDER") or "").strip().upper() == "BOTTOM-UP" and height % 2 == 0:
        return p[2:] + p[:2]
    return p


def fit_stars(img: np.ndarray, mask: np.ndarray | None, stars: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """((n, 2) x, y; (n,) 1-sigma error per axis) of a Gaussian of width ``sigma`` + a constant fitted to the pixels of ``mask`` round each
    (x, y) of ``stars`` (Gauss-Newton, all stars at once); NaN where it does not converge."""
    H, W = img.shape
    R = int(math.ceil(2.5 * sigma)) + 1
    n = len(stars)
    pos, err = np.full((n, 2), np.nan), np.full(n, np.nan)
    c = np.round(stars).astype(int)
    keep = np.nonzero((c[:, 0] > R) & (c[:, 1] > R) & (c[:, 0] < W - R - 1) & (c[:, 1] < H - R - 1))[0]
    if not len(keep):
        return pos, err
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
    iy, ix = c[keep, 1][:, None, None] + yy, c[keep, 0][:, None, None] + xx
    d = img[iy, ix].astype(np.float64).reshape(len(keep), -1)
    w = (np.ones_like(d) if mask is None else mask[iy, ix].reshape(len(keep), -1).astype(np.float64)) * (d != 0)
    fx, fy = xx.ravel()[None].astype(np.float64), yy.ravel()[None].astype(np.float64)
    p = (stars[keep] - c[keep]).astype(np.float64)
    good = np.ones(len(keep), bool)
    for _ in range(8):
        g = np.exp(-((fx - p[:, :1]) ** 2 + (fy - p[:, 1:]) ** 2) / (2 * sigma ** 2))
        # amplitude and background are linear: solved for this position, then one step of the position with them
        sw, sg, sgg = w.sum(1), (w * g).sum(1), (w * g * g).sum(1)
        sd, sgd = (w * d).sum(1), (w * g * d).sum(1)
        det = sw * sgg - sg ** 2
        good &= det > 1e-9
        det = np.where(good, det, 1.0)
        a, b = (sw * sgd - sg * sd) / det, (sgg * sd - sg * sgd) / det
        good &= a > 0
        a = np.where(good, a, 1.0)
        J = np.stack([a[:, None] * g * (fx - p[:, :1]) / sigma ** 2, a[:, None] * g * (fy - p[:, 1:]) / sigma ** 2, g, np.ones_like(g)], 1)
        r = d - a[:, None] * g - b[:, None]
        N = np.einsum("nip,np,njp->nij", J, w, J) + np.eye(4)[None] * 1e-18
        good &= np.linalg.cond(N) < 1e14
        N[~good] = np.eye(4)
        Ninv = np.linalg.inv(N)
        step = np.einsum("nij,nj->ni", Ninv, np.einsum("nip,np,np->ni", J, w, r))[:, :2]
        p = p + np.clip(np.where(good[:, None], step, 0.0), -1.0, 1.0)
        good &= np.hypot(*(p - (stars[keep] - c[keep])).T) < MAX_SHIFT
    s2 = (w * r * r).sum(1) / np.maximum(w.sum(1) - 4, 1)
    good &= np.hypot(*step.T) < 0.02
    e = np.sqrt(np.maximum(s2 * 0.5 * (Ninv[:, 0, 0] + Ninv[:, 1, 1]), 0.0))
    pos[keep[good]], err[keep[good]] = (p + c[keep])[good], e[good]
    return pos, err


def robust_mean(v: np.ndarray, e: np.ndarray) -> tuple[np.ndarray, float]:
    """((x, y), standard error per axis) of the vectors ``v`` (n, 2) with errors ``e``: outliers beyond 3 robust sigma of the median dropped,
    then weighted by the errors with their real scatter added."""
    m = np.median(v, 0)
    for _ in range(3):
        d = np.hypot(*(v - m).T)
        s = max(float(np.median(d)) / 1.1774, 1e-4)              # (median radius of a 2-D Gaussian)
        k = d < 3.0 * s
        w = 1.0 / (e[k] ** 2 + s ** 2)
        m = (v[k] * w[:, None]).sum(0) / w.sum()
    se = math.sqrt(float((w ** 2 * (d[k] ** 2) / 2).sum())) / float(w.sum())
    return m, max(se, 1e-4)


def measure_sub(path: str, pattern: str | None, fwhm: float) -> dict | None:
    """{"R": ((dx, dy), error), "B": ..., "stars": n} of one calibrated sub in its own array pixels (the colour's star minus the green
    one), or None with too few stars.  ``pattern``: the Bayer pattern of a mosaic; None for a debayered sub."""
    from astropy.io import fits
    from .photonorm import _read, detect_stars
    try:
        img = _read(path)
    except (OSError, TypeError) as e:                       # (Siril's next stage reports a broken file)
        log.warning("channel alignment: %s not readable (%s)", os.path.basename(path), e)
        return None
    if img.shape[0] == 1 and pattern:
        a = img[0]
        pat = array_pattern(fits.getheader(path), a.shape[0], pattern)
        masks = colour_masks(a.shape, pat)
        h, w = a.shape[0] // 2 * 2, a.shape[1] // 2 * 2
        pl = {c: [a[i // 2:h:2, i % 2:w:2] for i, q in enumerate(pat) if q == c] for c in "RGB"}
        cube, k, src = np.stack([np.mean(pl[c], 0) for c in "RGB"]), 2.0, {c: a for c in "RGB"}
    elif img.shape[0] == 3:
        cube, k, src, masks = img, 1.0, dict(zip("RGB", img)), {c: None for c in "RGB"}
    else:
        return None
    st = np.array(detect_stars(cube, max(3.0, 1.5 * fwhm / k)), np.float64).reshape(-1, 2) * k + (k - 1) / 2
    if len(st) < MIN_STARS:
        return None
    sigma = max(fwhm / 2.3548, 0.8)
    f = {c: fit_stars(src[c], masks[c], st, sigma) for c in "RGB"}
    out: dict = {"stars": len(st)}
    for c in CHANNELS:
        d, e = f[c][0] - f["G"][0], np.hypot(f[c][1], f["G"][1])
        ok = np.isfinite(e) & (np.hypot(*np.nan_to_num(d, nan=9e9).T) < MAX_SHIFT)
        if ok.sum() < MIN_STARS:
            return None
        out[c] = robust_mean(d[ok], e[ok])
    return out


def smooth(at: np.ndarray, v: np.ndarray, e: np.ndarray, want: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Shifts at the positions ``want`` from the measurements (``at``, ``v`` (n, 2), ``e``): the weighted median-clipped mean of the nearest
    ones, as many as bring the standard error to TARGET_ERR (at least 3, so one bad sub does not decide)."""
    out, oe = np.zeros((len(want), 2)), np.zeros(len(want))
    for i, t in enumerate(want):
        o = np.argsort(np.abs(at - t), kind="stable")
        m = min(3, len(o))
        while m < len(o) and 1.0 / math.sqrt(float((1.0 / e[o[:m]] ** 2).sum())) > TARGET_ERR:
            m += 1
        j = o[:m]
        med = np.median(v[j], 0)
        d = np.hypot(*(v[j] - med).T)
        j = j[d <= max(3.0 * float(np.median(d)), 3.0 * float(np.median(e[j])))]
        w = 1.0 / e[j] ** 2
        out[i], oe[i] = (v[j] * w[:, None]).sum(0) / w.sum(), 1.0 / math.sqrt(float(w.sum()))
    return out, oe


def measure(subs: list[dict], pattern: str | None, progress=None, checkpoint=None) -> dict:
    """The shifts of the subs: {"applied", "shifts": {number: {"R": [dx, dy], "B": [dx, dy]}}, "units": [...]}.  ``subs``: {"num", "path", "unit",
    "fwhm" (px of the sub)} in time order within a unit (a unit = one night and exposure: its subs are smoothed together)."""
    by: dict = {}
    for s in subs:
        by.setdefault(s["unit"], []).append(s)
    shifts: dict[int, dict] = {}
    reps = []
    for u, ss in by.items():
        pick = np.unique(np.linspace(0, len(ss) - 1, min(len(ss), MAX_MEASURED)).round().astype(int))
        got = {}
        with ThreadPoolExecutor(WORKERS) as ex:
            for i, m in zip(pick, ex.map(lambda i: measure_sub(ss[i]["path"], pattern, float(ss[i]["fwhm"] or 3.0)), pick)):
                if checkpoint:
                    checkpoint()
                if progress:
                    progress(len(got), len(pick), "Channel alignment: measuring the stars")
                if m:
                    got[int(i)] = m
        rep = {"unit": u, "subs": len(ss), "measured": len(got)}
        reps.append(rep)
        if len(got) < 3:
            rep.update(aligned=False, why=f"only {len(got)} subs with {MIN_STARS}+ stars measurable in all three colours")
            continue
        at = np.array(sorted(got), float)
        res = {}
        for c in CHANNELS:
            v, e = np.array([got[int(i)][c][0] for i in at]), np.array([got[int(i)][c][1] for i in at])
            res[c] = smooth(at, v, e, np.arange(len(ss), dtype=float))
            r = np.hypot(*res[c][0].T)
            rep[c] = {"px": [round(float(x), 3) for x in np.median(res[c][0], 0)], "smallest": round(float(r.min()), 3), "largest": round(float(r.max()), 3),
                      "error": round(float(res[c][1].max()), 3)}
        worst = max(rep[c]["error"] for c in CHANNELS)
        if worst > MAX_ERR:
            rep.update(aligned=False, why=f"the shift is known to {worst:.2f} px only")
            continue
        rep["aligned"] = True
        for k, s in enumerate(ss):
            shifts[s["num"]] = {c: [float(x) for x in res[c][0][k]] for c in CHANNELS}
    largest = max((math.hypot(*s[c]) for s in shifts.values() for c in CHANNELS), default=0.0)
    out = {"applied": bool(shifts) and largest >= NEGLIGIBLE, "largest_px": round(largest, 3), "units": reps, "shifts": shifts}
    if not out["applied"]:
        out["why"] = (f"the channels are within {NEGLIGIBLE} px of each other" if shifts else "no unit could be measured: "
                      + "; ".join(sorted({r["why"] for r in reps if r.get("why")})))
    return out


def of_session(process: str, seq: str, rows: list[dict], inc: list[int], pattern: str | None, progress=None, checkpoint=None) -> dict:
    """``measure`` on the calibrated subs of the rows ``inc`` (a unit: the subs of one night, exposure and gain).  The stack and ImageMM ask
    with the same subs and get the same shifts."""
    from .imagemm_stage import read_seq
    src = read_seq(os.path.join(process, f"{seq}_.seq"))
    nums, width = src["nums"], int(src["S"][5])
    subs = [{"num": nums[i], "path": os.path.join(process, f"{seq}_{nums[i]:0{width}d}.fit"), "fwhm": rows[i].get("fwhm"),
             "unit": f"{os.path.basename(str(rows[i].get('folder') or ''))} {rows[i].get('exptime')} s gain {rows[i].get('gain')}"} for i in inc]
    return measure(subs, pattern, progress, checkpoint)


# --------------------------------------------------------------------------- applying
def channel_lines(src: dict, shifts: dict[int, dict], channel: str, nums: list[int], ref: int, name: str, extra: int) -> list[str]:
    """The ``.seq`` of a channel run: the frames ``nums`` of the registered sequence ``src`` (``read_seq``) with H x T(-shift) of ``channel``, and as
    number ``extra`` a copy of the frame ``ref`` with its own H, the reference.  (Siril's y runs up the display: against the array's rows.)"""
    I = {int(ln.split()[1]): ln.split() for ln in src["lines"] if ln.startswith("I ")}
    layer, rl = next((k, v) for k, v in sorted(src["R"].items()) if len(v) == len(src["nums"]))
    reg = dict(zip(src["nums"], rl))
    S = src["S"][2:]                                             # start, images, selected, fixed length, reference, version, variable size, fz, drizzle
    S = [str(nums[0]), str(len(nums) + 1), str(len(nums) + 1), S[3], str(len(nums)), *S[5:]]
    out = [f"S '{name}_' " + " ".join(S)] + [ln for ln in src["lines"] if ln.startswith("L ")]
    out += [" ".join(["I", str(k), "1", *I[n][3:]]) for k, n in [(n, n) for n in nums] + [(extra, ref)]]
    for n in nums:
        head, h = reg[n].split(" H ")
        dx, dy = shifts.get(n, {}).get(channel, (0.0, 0.0))
        H = np.array(h.split()[:9], float).reshape(3, 3) @ np.array([[1, 0, -dx], [0, 1, dy], [0, 0, 1.0]])
        out.append(f"{head} H " + " ".join(f"{x:.10g}" for x in H.ravel()))
    return out + [reg[ref]]


def _paste(dst: str, src: str, c: int, off: tuple[int, int]) -> None:
    """Plane ``c`` of the frame ``dst`` replaced by that of ``src``, whose pixel (0, 0) is ``dst``'s pixel ``off`` (x, y); no data (0) beyond ``src``."""
    from astropy.io import fits
    new = fits.getdata(src, memmap=False)[c]
    with fits.open(dst, mode="update", memmap=False) as hdul:
        a = hdul[0].data
        if a.dtype != new.dtype:
            raise RuntimeError(f"{os.path.basename(dst)} holds {a.dtype}, {os.path.basename(src)} {new.dtype}")
        H, W = a.shape[-2:]
        plane = np.zeros((H, W), a.dtype)
        x, y = off
        h, w = new.shape
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
        plane[y0:y1, x0:x1] = new[y0 - y:y1 - y, x0 - x:x1 - x]
        a[c] = plane


def _box(seq: dict) -> dict[int, tuple[int, int, int, int]]:
    """{number: (left, bottom, w, h)} of a registered sequence's frames from the corner of the box round them all, in the arrays' rows."""
    size = {int(p[1]): tuple(int(v) for v in p[3].split(",")) if len(p) > 3 and "," in p[3] else None for p in (ln.split() for ln in seq["lines"] if ln.startswith("I "))}
    rl = next((v for _, v in sorted(seq["R"].items()) if len(v) == len(seq["nums"])), None)
    out = {}
    for i, n in enumerate(seq["nums"]):
        h = [float(v) for v in rl[i].split(" H ")[1].split()[:9]] if rl else [1, 0, 0, 0, 1, 0]
        w_, h_ = size[n] or (0, 0)
        out[n] = (int(round(h[2])), -int(round(h[5])) - h_, w_, h_)
    return out


def apply(runner, process: str, seq: str, nums: list[int], ref: int, reg_args: str, shifts: dict[int, dict], out_seq: str | None = None, progress=None) -> dict:
    """Give the registered frames ``<out_seq>_NNNNN.fit`` (default ``r_<seq>``: the ``seqapplyreg <seq> <reg_args>`` of the frames ``nums`` on the
    grid of the frame number ``ref``) their aligned red and blue planes.  ``shifts``: ``measure``'s."""
    from .imagemm_stage import read_seq
    from .siril import quote
    out_seq = out_seq or f"r_{seq}"
    src = read_seq(os.path.join(process, f"{seq}_.seq"))
    base = _box(read_seq(os.path.join(process, f"{out_seq}_.seq")))
    width = int(src["S"][5])
    todo = [n for n in nums if n in shifts and n in base]
    done = 0

    def clean():
        for f in glob.glob(os.path.join(process, "chal*")) + glob.glob(os.path.join(process, "r_chal*")) + \
                glob.glob(os.path.join(process, "drizztmp", "r_chal*")):
            os.remove(f)
    try:
        for ch, c in CHANNELS.items():
            for k in range(0, len(todo), CHUNK):
                part = todo[k:k + CHUNK]
                extra = max(src["nums"]) + 1
                clean()
                for n in [*part, extra]:
                    os.symlink(f"{seq}_{ref if n == extra else n:0{width}d}.fit", os.path.join(process, f"chal_{n:0{width}d}.fit"))
                with open(os.path.join(process, "chal_.seq"), "w", encoding="utf-8") as f:
                    f.write("\n".join(channel_lines(src, shifts, ch, part, ref, "chal", extra)) + "\n")
                runner.run(f"cd {quote(process)}\nseqapplyreg chal {reg_args}\n", f"channel_alignment_{ch}", expect=["r_chal_.seq"],
                           count_glob="r_chal_[0-9]*.fit", total=len(part) + 1, label="Applying registration: aligning the channels")
                box = _box(read_seq(os.path.join(process, "r_chal_.seq")))
                # Siril counts positions from the corner of the box round the frames of that run: another corner for every part of the
                # sequence.  The unshifted copy of the reference is the same footprint in all of them.
                ox, oy = base[ref][0] - box[extra][0], base[ref][1] - box[extra][1]
                for n in part:
                    for d in (process, os.path.join(process, "drizztmp")):       # (the frame, and its drizzle weights when there are any)
                        dst = os.path.join(d, f"{out_seq}_{n:0{width}d}.fit")
                        if d == process or os.path.exists(dst):
                            _paste(dst, os.path.join(d, f"r_chal_{n:0{width}d}.fit"), c, (box[n][0] + ox - base[n][0], box[n][1] + oy - base[n][1]))
                    done += 1
                    if progress:
                        progress(done, 2 * len(todo), "Applying registration: aligning the channels")
    finally:
        clean()
    return {"frames": len(todo), "command": f"seqapplyreg {reg_args} per channel, H x T(-shift)"}
