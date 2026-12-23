"""Photometric normalisation of the registered frames before Siril integrates them.

Siril's ``stack -norm=addscale`` matches each frame to the reference by location (IKSS) and *scale* - the scale being
a dispersion estimate of the frame's pixel distribution (Siril docs, "Normalization").  On a sky-dominated frame that
dispersion is the sky's shot noise, not the transmission: M 81, 2026-11-23, three nights of 60 s (Seestar S50 Pro):

    night   sky (ADU)   sigma   dispersion factor   signal factor (core aperture flux)
    11-20      2 536      102        1.000               1.000
    11-22      3 638      175        0.585               0.968
    11-23      8 264      384        0.266               0.773

The brighter night's frames were scaled ~3x too far down against their real signal; in the galaxy cores the nights then
disagreed by tens of percent, winsorized rejection dropped 30-40 % of the 260 frames per pixel (3 % on the sky),
different frames per channel, and both cores came out in magenta speckles.  One night alone (one sky) was clean.

The scale a stack needs is the frames' *photometric* one: the flux ratio of the same stars (PixInsight's
NormalizeScaleGradient, J. Murphy 2021, and LocalNormalization's scale; the principle of differential photometry).
Siril has no such normalisation for stacking (``-norm`` = add | mul | addscale | mulscale, all dispersion-based), so it
is measured here and applied to the registered frames, and Siril then stacks them with ``-norm=add``: the location
(sky pedestal) matched by Siril, the scale by the stars.

Per channel: stars detected on the reference frame (isolated, unsaturated, well above the noise), aperture photometry
with a local sky annulus on every frame at the same canvas position (the frames are registered), the frame's factor
the median of F_ref / F_frame.  Frame groups (HDR blend tiers) are each scaled to their own reference: the tier's
exposure scale is what the blend combines."""
from __future__ import annotations

import logging
import os

import cv2
import numpy as np

log = logging.getLogger(__name__)

MIN_STARS = 15               # fewer common stars than this: no photometric factor for that frame (Siril's addscale for all)
MAX_STARS = 300
SNR_MIN = 20.0               # detection: peak above the local background, in noise sigmas
PEAK_MAX = 0.6               # any channel's peak above this (Siril [0, 1] units): saturated or non-linear, not used
ISOLATION = 2.5              # x the aperture radius: no other detected star that close
MIN_VALID = 0.2              # an aperture needs this fraction of its pixels with data (Bayer drizzle holes are 0): the flux is the mean
                             # of the valid pixels x the aperture's area.  A 1x Bayer drizzle's identity frame (the registration's
                             # reference) holds red / blue in 25 % of its pixels - at 0.6 it had no factor and the whole M 81 stack fell
                             # back to addscale (2026-11-23)
CONFIRM_FRAMES = 6           # frames the stars are looked for in: one is a star when at least half of those that cover it show it
CONFIRM_TOL = 2.5            # px on the canvas
MIN_STARS_RETRY = 3          # a frame short of MIN_STARS common stars: its factor from this many, else no photometric normalisation


def _placements(seq_file: str) -> tuple[dict[int, tuple[int, int, int, int]], tuple[int, int]]:
    """{file number: (ox, oy, w, h)} of a registered sequence on its -framing=max canvas, and the canvas (W, H)."""
    from .imagemm_stage import read_seq, sequence_placements
    seq = read_seq(seq_file)
    if all(len(ln.split()) < 4 for ln in seq["lines"] if ln.startswith("I ")):
        # one framing for every frame (-framing=current / min / cog): Siril writes no size per frame, and each covers the whole canvas
        from astropy.io import fits
        base = os.path.join(os.path.dirname(seq_file), f"{os.path.basename(seq_file)[:-4]}{seq['nums'][0]:05d}")
        hdr = fits.getheader(next(p for e in (".fit", ".fits", ".fts") if os.path.exists(p := base + e)))
        W, H = int(hdr["NAXIS1"]), int(hdr["NAXIS2"])
        return {k: (0, 0, W, H) for k in seq["nums"]}, (W, H)
    sizes = {tuple(int(v) for v in ln.split()[3].split(",")) for ln in seq["lines"] if ln.startswith("I ")}
    if len(sizes) == 1:
        try:                                          # (one size, e.g. -framing=current: the canvas is the frame)
            W, H = next(iter(sizes))
            return sequence_placements(seq_file, (W, H)), (W, H)
        except RuntimeError:
            pass
    pl = sequence_placements(seq_file, (0, 0))
    W = max(ox + w for ox, oy, w, h in pl.values())
    H = max(-oy for ox, oy, w, h in pl.values())
    return sequence_placements(seq_file, (W, H)), (W, H)


def _read(path: str, rows: slice | None = None) -> np.ndarray:
    """A registered frame (C, h, w) float32 in Siril units."""
    from astropy.io import fits
    from .imagemm_stage import siril_units
    with fits.open(path, memmap=True, do_not_scale_image_data=True) as hdul:
        d = hdul[0].data
        a, b = siril_units(hdul[0].header)
        arr = np.array(d if rows is None else d[..., rows, :], dtype=np.float32)
    if (a, b) != (1.0, 0.0):
        arr = arr * np.float32(a) + np.float32(b)
    return arr[None] if arr.ndim == 2 else arr


def detect_stars(img: np.ndarray, radius: float) -> list[tuple[float, float]]:
    """(x, y) of isolated, unsaturated stars of a frame (C, h, w), brightest first, at most MAX_STARS: local maxima of
    the smoothed green (or mono) plane above SNR_MIN x the background noise, every channel's peak under PEAK_MAX,
    no other star within ISOLATION x radius, the whole aperture + annulus inside the frame's data."""
    g = img[1] if img.shape[0] == 3 else img[0]
    have = np.all(img != 0, axis=0)
    gf = np.where(have, g, np.median(g[have]) if have.any() else 0).astype(np.float32)
    bkg = cv2.medianBlur(cv2.resize(gf, (max(8, gf.shape[1] // 16), max(8, gf.shape[0] // 16)), interpolation=cv2.INTER_AREA), 5)
    bkg = cv2.resize(bkg, (gf.shape[1], gf.shape[0]), interpolation=cv2.INTER_LINEAR)
    res = gf - bkg
    noise = 1.4826 * float(np.median(np.abs(res[have] - np.median(res[have])))) if have.any() else 0.0
    if noise <= 0:
        return []
    sm = cv2.GaussianBlur(res, (0, 0), 1.0)
    k = max(3, int(2 * radius) | 1)
    peaks = (sm == cv2.dilate(sm, np.ones((k, k), np.uint8))) & (sm > SNR_MIN * noise / 2.0) & have
    ys, xs = np.nonzero(peaks)
    if not len(xs):
        return []
    order = np.argsort(-sm[ys, xs])
    ys, xs = ys[order], xs[order]
    edge = int(np.ceil(radius + 12))
    # the frame's border and its large gaps, not single pixels: a dark-subtracted short sub holds scattered pixels at exactly 0 (= "no data"), and one
    # of them anywhere in the box refused the star - C 20's 15 s reference gave 0 stars, so no frame could be normalised (331 of 331, 2026-12-18) and
    # the outlier rejection worked on unscaled frames.  aperture_fluxes leaves such pixels out of each measurement itself (MIN_VALID)
    solid = cv2.morphologyEx(have.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    good = cv2.erode(solid, np.ones((2 * edge + 1, 2 * edge + 1), np.uint8)).astype(bool)
    peak_all = cv2.dilate(img.max(axis=0), np.ones((5, 5), np.uint8))
    iso = ISOLATION * radius
    out: list[tuple[float, float]] = []
    allp = np.stack([xs, ys], 1).astype(np.float32)
    for x, y in zip(xs, ys):
        if not good[y, x] or peak_all[y, x] >= PEAK_MAX:
            continue
        d2 = (allp[:, 0] - x) ** 2 + (allp[:, 1] - y) ** 2
        if int((d2 < iso * iso).sum()) > 1:                 # (itself at 0)
            continue
        out.append((float(x), float(y)))
        if len(out) >= MAX_STARS * 2:
            break
    # the brightest few are the most likely to be non-linear: leave the top 5 % out
    out = out[len(out) // 20:]
    return out[:MAX_STARS]


def aperture_fluxes(img: np.ndarray, stars: list[tuple[float, float]], radius: float) -> np.ndarray:
    """(n_stars, C) background-subtracted aperture fluxes of ``img`` (C, h, w) at the (x, y) positions (frame pixels);
    NaN where the aperture lacks data (holes, edge) or the annulus is too thin."""
    C, h, w = img.shape
    r_in, r_out = radius + 3.0, radius + 9.0
    R = int(np.ceil(r_out)) + 1
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
    out = np.full((len(stars), C), np.nan, np.float64)
    for n, (x, y) in enumerate(stars):
        xi, yi = int(round(x)), int(round(y))
        if xi - R < 0 or yi - R < 0 or xi + R >= w or yi + R >= h:
            continue
        cut = img[:, yi - R:yi + R + 1, xi - R:xi + R + 1]
        d = np.hypot(xx - (x - xi), yy - (y - yi))
        ap, an = d <= radius, (d >= r_in) & (d <= r_out)
        for c in range(C):
            v = cut[c]
            ok = v != 0
            if ok[ap].mean() < MIN_VALID or ok[an].sum() < 20:
                continue
            sky = float(np.median(v[an & ok]))
            out[n, c] = float((v[ap & ok] - sky).mean()) * float(ap.sum())
    return out


def confirmed_stars(frames: dict[int, str], places: dict, ref: int, radius: float, refs: dict[int, int] | None = None) -> list[tuple[float, float]]:
    """(x, y) on the canvas of the stars the photometry uses: detected in the group references and a spread of other frames, and kept when at least
    half of the frames that cover the position show them.  The sky stays where it is in the registered frames; a hot pixel moves with the dither.
    The list used to be one frame's detections: on C 20 the 15 s reference's were hot pixels, its frames were scaled by 0.15 to 14.6, and the
    exposure blend put a green disc on every bright star (2026-12-23).  With too few frames to compare (one), that frame's own."""
    first = [ref] + sorted(set((refs or {}).values()) - {ref})
    rest = [k for k in sorted(frames) if k not in first]
    more = max(0, CONFIRM_FRAMES - len(first))
    picks = [k for k in first if k in frames] + ([rest[int(i)] for i in np.unique(np.linspace(0, len(rest) - 1, more).round())] if rest and more else [])
    found = {}
    for k in picks:
        ox, oy = places[k][:2]
        found[k] = np.array([(x + ox, y + oy) for x, y in detect_stars(_read(frames[k]), radius)], np.float64).reshape(-1, 2)
    if len(picks) < 2:
        return [tuple(p) for p in found[ref]]
    margin = radius + 13.0
    out: list[tuple[float, float]] = []
    for k in sorted(picks, key=lambda k: -len(found[k])):           # the deepest frame's list first, the others add what it lacks
        for x, y in found[k]:
            if out and np.min(np.hypot(*(np.array(out) - (x, y)).T)) < ISOLATION * radius:
                continue
            seen = cover = 0
            for j in picks:
                px, py, pw, ph = places[j]
                if not (px + margin <= x < px + pw - margin and py + margin <= y < py + ph - margin):
                    continue
                cover += 1
                f = found[j]
                seen += bool(len(f) and np.min(np.hypot(f[:, 0] - x, f[:, 1] - y)) <= CONFIRM_TOL)
            if seen >= 2 and seen >= 0.5 * cover:
                out.append((float(x), float(y)))
        if len(out) >= MAX_STARS:
            break
    return out[:MAX_STARS]


def measure(seq_file: str, frames: dict[int, str], ref: int, radius: float,
            groups: dict[int, int] | None = None, refs: dict[int, int] | None = None, progress=None) -> dict:
    """Photometric factors of the registered frames: {"factors": {file number: [k per channel] or None}, "stars",
    "scatter": {file number: robust scatter of the log ratios}, "reference": ref, ...}.  ``frames``: file number ->
    registered frame path; ``ref``: the reference frame (its pixels must hold data - not a Bayer-lattice frame);
    ``groups`` / ``refs``: frame -> group and group -> its own reference (each group scaled to its reference)."""
    places, canvas = _placements(seq_file)
    stars_c = confirmed_stars(frames, places, ref, radius, refs)    # canvas coordinates
    fl: dict[int, np.ndarray] = {}
    n = len(frames)
    for i, (num, path) in enumerate(sorted(frames.items())):
        if progress:
            progress(i, n, "Photometric normalisation: measuring the stars")
        px, py, pw, ph = places[num]
        img = _read(path)
        fl[num] = aperture_fluxes(img, [(x - px, y - py) for x, y in stars_c], radius)
    groups = groups or {k: 0 for k in frames}
    refs = refs or {g: ref for g in set(groups.values())}
    factors, scatter, few = {}, {}, []
    for num in frames:
        r_num = refs.get(groups.get(num, 0), ref)
        if r_num not in fl:
            factors[num] = None
            continue
        a, b = fl[r_num], fl[num]
        ks, sc = [], []
        need = MIN_STARS
        oks = [np.isfinite(a[:, c]) & np.isfinite(b[:, c]) & (a[:, c] > 0) & (b[:, c] > 0) for c in range(a.shape[1])]
        if min(int(o.sum()) for o in oks) < MIN_STARS:
            need = MIN_STARS_RETRY                                  # (a frame with few stars: cloud, haze) recorded below
            few.append(num)
        for c in range(a.shape[1]):
            ok = oks[c]
            if ok.sum() < need:
                ks = None
                break
            lr = np.log(a[ok, c] / b[ok, c])
            m = float(np.median(lr))
            ks.append(float(np.exp(m)))
            sc.append(float(1.4826 * np.median(np.abs(lr - m))))
        factors[num] = ks
        scatter[num] = sc if ks else None
    return {"factors": factors, "scatter": scatter, "few_stars": few, "stars": len(stars_c), "reference": ref, "radius_px": round(radius, 2),
            "canvas": list(canvas), "groups_references": {str(g): r for g, r in refs.items()}}


def typical_scale(factors: dict[int, list[float]], groups: dict[int, int], exptimes: dict[int, float | None], refs: dict[int, int]) -> dict[int, list[float]]:
    """Each group's factors divided, per channel, by their median over its frames of the reference's exposure: the group lands at the brightness of its
    typical sub instead of its reference's.  The reference is the sharpest sub, and a hazy one with few stars left can be that (C 20 2026-12-23: 50 stars
    against 125; its group came out 5 - 8 x too faint for its exposure, which is what the HDR blend reads its radiance from)."""
    out = {}
    for g, r in refs.items():
        own = [k for k in factors if groups.get(k, 0) == g]
        like = [factors[k] for k in own if exptimes.get(k) == exptimes.get(r)] or [factors[k] for k in own]
        if like:
            m = np.median(np.array(like, np.float64), axis=0)
            out.update({k: [float(x) for x in np.array(factors[k]) / m] for k in own})
    return {k: out.get(k, v) for k, v in factors.items()}


def apply(frames: dict[int, str], factors: dict[int, list[float] | None], progress=None) -> int:
    """Multiply each registered frame's channels by its factors, in place (32-bit float frames).  Returns the number
    of frames scaled.  Pixels without data (0) stay 0."""
    from astropy.io import fits
    n = 0
    items = [(k, p) for k, p in sorted(frames.items()) if factors.get(k)]
    for i, (num, path) in enumerate(items):
        if progress:
            progress(i, len(items), "Photometric normalisation: scaling the frames")
        k = np.asarray(factors[num], np.float32)
        with fits.open(path, mode="update", memmap=True, do_not_scale_image_data=True) as hdul:
            d = hdul[0].data
            if int(hdul[0].header.get("BITPIX", -32)) > 0:
                raise RuntimeError(f"{os.path.basename(path)}: integer frame, cannot scale in place")
            if d.ndim == 2:
                d *= k[0]
            else:
                for c in range(d.shape[0]):
                    d[c] *= k[min(c, len(k) - 1)]
            hdul.flush()
        n += 1
    return n


def normalise_sequence(process: str, seq: str, rows: list[dict], inc: list[int], src_nums: list[int], radius: float,
                       tiers: dict[int, int] | None = None, tier_refs: dict[int, list[int]] | None = None, progress=None) -> dict:
    """Measure and apply the photometric factors to ``process/r_<seq>_NNNNN.fit`` (the registration just applied).
    ``inc``: the stacked rows; ``src_nums``: the calibrated sequence's file number of every row (the registered frames
    keep them); ``tiers``: row -> blend tier (HDR: each tier scaled to its own reference); ``tier_refs``: tier -> the
    rows that may be its reference, in order (HDR: its longest exposure's best frames - the tier stack is in that
    exposure's units).  Without them the best-weighted frame of the tier.  Returns the report; its
    "applied" is False (and nothing changed) when the frames do not allow it - the stack then uses Siril's addscale."""
    from .imagemm_stage import frame_fill
    seq_file = os.path.join(process, f"r_{seq}_.seq")
    frames = {src_nums[i]: os.path.join(process, f"r_{seq}_{src_nums[i]:05d}.fit") for i in inc}
    frames = {k: p for k, p in frames.items() if os.path.exists(p)}
    if len(frames) < 2:
        return {"applied": False, "why": "fewer than two registered frames"}
    row_of = {src_nums[i]: i for i in inc}
    groups = {k: (tiers or {}).get(row_of[k], 0) for k in frames}

    def best_of(keys):
        # the best-weighted frame whose pixels hold data (a 1x Bayer drizzle's identity frame is one colour per pixel)
        order = sorted(keys, key=lambda k: -(rows[row_of[k]].get("weight") or 0.0))
        for k in order[:12]:
            if frame_fill(frames[k]) >= 0.9:
                return k
        return None
    refs = {}
    for g in sorted(set(groups.values())):
        if tier_refs and tier_refs.get(g):
            cands = [src_nums[i] for i in tier_refs[g] if src_nums[i] in frames]
            r = next((k for k in cands[:12] if frame_fill(frames[k]) >= 0.9), None)
        else:
            r = best_of([k for k in frames if groups[k] == g])
        if r is None:
            return {"applied": False, "why": f"no frame of group {g} with data in every pixel to measure against"}
        refs[g] = r
    ref = refs[min(refs)]
    try:
        rep = measure(seq_file, frames, ref, radius, groups, refs, progress)
    except Exception as e:                                                  # noqa: BLE001
        log.warning("photometric normalisation not measured: %s", e)
        return {"applied": False, "why": f"measurement failed: {e}"}
    missing = [k for k, v in rep["factors"].items() if not v]
    if rep["stars"] < MIN_STARS or missing:
        return {"applied": False, "stars": rep["stars"],
                "why": (f"{len(missing)} frame(s) with fewer than {MIN_STARS_RETRY} measurable common stars: "
                        + ", ".join(str(rows[row_of[k]].get("name")) for k in missing[:5])) if missing
                else f"only {rep['stars']} stars on the reference frame"}
    rep["factors"] = typical_scale(rep["factors"], groups, {k: rows[row_of[k]].get("exptime") for k in frames}, refs)
    apply(frames, rep["factors"], progress)
    ks = np.array([v for v in rep["factors"].values()])
    sc = np.array([v for v in rep["scatter"].values() if v])
    return {"applied": True, "method": "aperture photometry of common stars, median flux ratio per channel (stacked with -norm=add)",
            "stars": rep["stars"], "radius_px": rep["radius_px"], "reference_frame": rows[row_of[ref]].get("name"),
            "group_references": {str(g): rows[row_of[r]].get("name") for g, r in refs.items()},
            "frames_with_few_stars": [rows[row_of[k]].get("name") for k in rep.get("few_stars") or []],
            "factor_range": [[round(float(ks[:, c].min()), 4), round(float(ks[:, c].max()), 4)] for c in range(ks.shape[1])],
            "scatter_median": [round(float(np.median(sc[:, c])), 4) for c in range(sc.shape[1])] if sc.size else None,
            "factors": {rows[row_of[k]].get("name"): [round(x, 4) for x in v] for k, v in rep["factors"].items()}}
