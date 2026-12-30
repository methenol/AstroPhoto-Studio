"""The SII of a dual-band picture, from a broadband (UV/IR cut) stack of the same field.

A dual-band filter blocks the [SII] doublet (671.6 / 673.1 nm); a UV/IR cut filter records it in red, with Ha, OIII, H-beta and starlight.  With
both stacks every place has six numbers (R, G, B through two filters), and what each feature adds to each number follows from the sensor's and the
filters' curves (Siril's SPCC database, ``haleak.response``): Ha with the other lines of hydrogen and helium, SII, OIII, and starlight between white and blue (dust scatters blue
light: with white starlight only, M 42's SII came out negative).

The scale between the two stacks (exposure, aperture, air) comes from the stars of both: SPCC leaves a star of the white reference's colour equal
in R, G and B, so the flux ratio at that colour is the scale of all three channels.  A star's flux does not depend on the pixel size, a nebula's
light per pixel does: stacks made at another scale are brought together by the pixel areas.

The six numbers are read from ``stack.fits``, before the background removal: that knows nothing of SII and takes part of it for sky (IC 1848: the red of
the broadband stack kept 0.35 of its SII).  The sky's own gradients are therefore still in, and SII is a small rest of large numbers, so the plane is
SII = (SII / Ha of the field) x Ha + departures.  The ratio's significance comes from structure of middling size (no sky level, no gradient); a field whose
ratio is not itself significant has no measured SII (``SiiError``).  The broad departures are most of what SII has to say (IC 1848: SII / Ha is 0.3 of the
field's mean in the OIII cavity, 1.7 on the rims): the sky's gradient, a quadratic, is fitted together with SII per Ha and per OIII and taken off
(``_sky_gradient``).  Every other departure counts for as much as it stands above the error, and the error is what the same scales hold where there is no Ha, hence
no SII (``_weigh``): judged by the pixel noise alone, haloes and glow passed for SII in faint places and the stretch made purple patches of them, others with
every broadband stack.  A stack whose glow outweighs the SII is refused.  Near bright stars nothing is measured (the haloes of the two filters differ:
measured closer, the error grew from 0.22 to 0.62 of the SII); the holes are filled from around (``_bridge``).

Two filters cannot say all of it.  SII is 2 % of the red light: a scale between the stacks wrong by 1 % leaves half as much Ha in it, a glow in either night is as
broad as the nebula, and in a few hours of broadband the noise forces the departures to so little that rims and cavity come out alike (C 49: SII / Ha 0.73 - 1.39 of the mean where
it is 0.60 - 1.99, a violet core and brown rims).  So, as the background removal does with Ha and OIII, the broad structure is taken from the calibrated sky survey
(``skyref``: NSNS, its SII map): it says how much Ha and glow are in the plane (``_anchor``) and what the SII is above SURVEY_FROM; its amount and
the finer detail are the two stacks'.  Without the survey (offline, field not covered, SII not found in the stacks) the measurement stands on its own as above.

Both stacks must come from the same telescope: filters are combined here, not devices (``device``).
"""
from __future__ import annotations

import json
import os
import threading

import cv2
import numpy as np

from . import finish, fitsio, haleak, photonorm, skyref
from .dataset import is_dualband

SYNTHETIC = "synthetic"                       # the setting's value for "no measured SII"
# features and their lines {nm: share of the flux}; the doublet ratio is the low-density limit (1.4 : 1, Osterbrock & Ferland 2006), OIII is 3 : 1 by its transition rates
LINES = {"Ha": {656.28: 1.0}, "SII": {671.64: 0.58, 673.08: 0.42}, "OIII": {500.68: 0.75, 495.89: 0.25}}
MIN_STARS = 20
MIN_OVERLAP = 0.5                             # of the picture that the broadband stack must cover
MAX_CHANNEL_SPREAD = 1.25                     # the three channels' scales must agree: they do not when a stack's colours are not calibrated
GRID_PX = 16
# What ionised hydrogen and helium shine besides Ha, {nm: (flux per Ha without dust, A(line) - A(Ha) in A(V))}: H-beta, H-gamma, H-delta, H-epsilon and He I 587.6 / 667.8 /
# 447.1 / 706.5: case B recombination, 10^4 K (Osterbrock & Ferland 2006), helium singly ionised at 0.09 of the hydrogen, extinction of Cardelli, Clayton & Mathis 1989.
# The broadband filter passes them all and the dual-band one only H-beta, as with SII: H-gamma alone put 0.05 x Ha into the SII, a third of what C 49 has, everywhere,
# and its OIII core turned purple (2026-12-29).
WITH_HA = {486.13: (0.350, 0.346), 434.05: (0.164, 0.529), 410.17: (0.0906, 0.614), 397.01: (0.0556, 0.656),
           587.56: (0.0448, 0.110), 667.82: (0.0126, -0.018), 447.15: (0.0157, 0.481), 706.52: (0.0070, -0.078)}
# The dust before it, magnitudes in V: it differs from place to place and the six channels do not tell it, so it is one value for all.  2.5 (E(B-V) = 0.8) gave the least error against the NSNS
# maps over eleven pairs of stacks of C 49, IC 1848, IC 5070 and M 1; between 2 and 3 it hardly matters, with 1.5 the correction is too large for IC 1848
DUST_AV = 2.5
BLUE_K = 20000.0                              # the blue end of the starlight, K; the white end is SPCC's reference
CELL_ARCSEC = 20.0                            # the six numbers are averaged over cells of this size
STAR_SIGMA = 20.0                             # a star layer brighter than this x the pixel noise: the cell average leaves the pixel out ...
HALO_SIGMA, HALO_FWHM = 400.0, 5.5            # ... and round the brightest ones a disc of this diameter, in star widths, growing with the
                                              # root of their brightness: the halo (optics, haze) falls as 1 / r^2 (King 1971), and differs between two filters
SIGNIFICANT = 3.0
SURVEY_FROM = 3                               # layers of detail (``_scales``) that the stacks give; what is broader (some 3 arcmin across) is the survey's.  Finer than this the survey's own
                                              # noise and star residues would show, broader the glow of the nights does
FADES_BELOW = 0.1                             # of the nebula's median Ha: fainter than this the SII goes over to follow Ha
SURVEY_COVERAGE = 0.95                        # of the picture
SURVEY_TIMEOUT = 60.0                         # s
O_SMOOTH = 1.0                                # cells: the part of SII that goes with OIII, without its noise


class SiiError(ValueError):
    """Why no SII can be measured from the chosen stack."""


def _json(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _wcs(header):
    import warnings

    from astropy.wcs import WCS
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        w = WCS(header, naxis=2)
    return w if w.has_celestial else None


def _files(session: str) -> list[str]:
    return [os.path.join(session, f) for f in ("linear.fits", "starless.fits", "stack.fits")]


def _header(session: str):
    from astropy.io import fits
    return fits.getheader(os.path.join(session, "linear.fits"))


def device(header) -> str:
    """The telescope that took a stack, as its header names it (Seestar: model and serial number; DWARF: the model)."""
    return str(header.get("TELESCOP") or header.get("INSTRUME") or "").strip()


def pixel_map(own, other, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Where every pixel of the picture (``own`` WCS, ``shape`` rows x columns) lies in the other stack: x, y (float32).  Exact every GRID_PX pixels,
    linear in between (the plate solution bends by far less than a hundredth of a pixel over that distance)."""
    h, w = shape
    gy, gx = np.arange(0, h + GRID_PX, GRID_PX, dtype=float), np.arange(0, w + GRID_PX, GRID_PX, dtype=float)
    X, Y = np.meshgrid(gx, gy)
    ra, dec = own.all_pix2world(X.ravel(), Y.ravel(), 0)
    ox, oy = other.all_world2pix(ra, dec, 0, quiet=True)
    mx, my = np.meshgrid(np.arange(w, dtype=np.float32) / GRID_PX, np.arange(h, dtype=np.float32) / GRID_PX)
    return tuple(cv2.remap(np.asarray(v, np.float32).reshape(X.shape), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for v in (ox, oy))


def _overlap(own, own_shape, other, other_shape) -> float:
    h, w = own_shape
    X, Y = np.meshgrid(np.linspace(0, w - 1, 25), np.linspace(0, h - 1, 25))
    ra, dec = own.all_pix2world(X.ravel(), Y.ravel(), 0)
    x, y = other.all_world2pix(ra, dec, 0, quiet=True)
    return float(np.mean((x >= 0) & (y >= 0) & (x <= other_shape[1] - 1) & (y <= other_shape[0] - 1)))


def candidates(session: str) -> list[dict]:
    """The finished broadband stacks of the same telescope beside ``session`` that cover at least MIN_OVERLAP of its picture, the deepest first:
    [{"name", "object", "filter", "n_frames", "hours", "overlap", "created"}]."""
    root = os.path.dirname(os.path.abspath(session))
    if not os.path.exists(_files(session)[0]):
        return []
    h0 = _header(session)
    w0 = _wcs(h0)
    if w0 is None:
        return []
    out = []
    with os.scandir(root) as it:
        dirs = [e.path for e in it if e.is_dir() and not e.name.startswith(".")]
    for d in dirs:
        if os.path.abspath(d) == os.path.abspath(session) or not all(map(os.path.exists, _files(d))):
            continue
        m = _json(os.path.join(d, "stack_meta.json"))
        if not m.get("filter") or m.get("is_dualband") or is_dualband(m["filter"]):
            continue
        if not (_json(os.path.join(d, "restore_meta.json")).get("spcc") or {}).get("args"):
            continue
        try:
            h1 = _header(d)
            if device(h1) != device(h0):
                continue
            w1 = _wcs(h1)
            f = _overlap(w0, (h0["NAXIS2"], h0["NAXIS1"]), w1, (h1["NAXIS2"], h1["NAXIS1"])) if w1 is not None else 0.0
        except Exception:                                             # noqa: BLE001  another field's solution need not converge here
            continue
        if f >= MIN_OVERLAP:
            out.append({"name": os.path.basename(d), "object": m.get("object"), "filter": m["filter"], "n_frames": m.get("n_frames"),
                        "hours": round(float(m.get("total_exposure") or 0) / 3600.0, 1), "overlap": round(f, 2), "created": m.get("created")})
    return sorted(out, key=lambda c: (-c["hours"], c["name"]))


def stack_is_current(s) -> bool:
    """Whether the scanned session's stack was made from the subs its folders hold now (a night added, or subs that arrived late, make it old)."""
    rows = s._load_rows()
    if not os.path.exists(s._p("stack.fits")) or not rows or len(rows) != s.meta.get("n_total"):
        return False
    return {r["path"] for r in rows} == {f.path for f in s.fs.frames + [f for g in s.fs.exposure_groups for f in g.frames]}


def prepare(s, stack_params: dict, params: dict | None = None, progress=None) -> dict:
    """Bring the broadband session ``s`` to the stage SII is measured from (stack, restored linear image, star removal), doing only what is missing or old:
    {"name": what ``sii_stack`` takes, "stages": what ran}.  The stack is a normal one, there to be finished in the web UI as well; it stays whole
    (no region of interest: the dual-band picture must lie inside it) and is not exported."""
    sp = {k: v for k, v in stack_params.items() if k not in ("roi_crop_percent", "roi_crop_arcmin", "roi_target", "mosaic", "sii_folders")}
    sp.update(star_remover=True, autofinish=False, hypertune=False)
    p = {k: v for k, v in (params or {}).items() if k not in ("palette", "sii_stack")}
    ran = []

    def prog(i, n, msg):
        if progress:
            progress(i, n, f"Broadband for SII: {msg}")
    s.scan(prog)
    if s.fs.is_dualband:
        raise SiiError(f"the broadband subs were taken through a dual-band filter ({s.fs.filter}): they hold no SII")
    if not stack_is_current(s):
        s.run_analysis(float(sp.get("sensitivity", 1.0) or 1.0), prog, sp)
        s.run_stack(sp, prog)
        s.plate_solve(prog)
        ran.append("stack")
    if not os.path.exists(s._p("linear.fits")) or not (_json(s._p("restore_meta.json")).get("spcc") or {}).get("args") or s.meta.get("roi"):
        s.run_denoise(sp, prog, p)
        ran.append("restore")
    if ran or not os.path.exists(s._p("starless.fits")):
        s.train_star_remover(p, sp, prog)
        ran.append("stars")
    return {"name": os.path.basename(s.dir), "stages": ran}


def star_scale(own: np.ndarray, other: np.ndarray, own_stars: np.ndarray, other_stars: np.ndarray, w_own, w_other, px_own: float, px_other: float, fwhm_own: float, fwhm_other: float) -> dict:
    """The broadband stack's flux over the dual-band one's for a star of the white reference's colour, from the stars of both (linear, SPCC-calibrated).
    They are found on the images and measured on the star layers (image - starless): a bright nebula's curvature inside the aperture is as large as
    a faint star, and differs between the filters.  ln(flux ratio) against the star's colour ln(B/R), a clipped line per channel, read at colour 0."""
    r = max(1.5 * fwhm_own * px_own, 1.5 * fwhm_other * px_other, 4.0 * max(px_own, px_other))        # one aperture on the sky (arcsec)
    stars = photonorm.detect_stars(own, r / px_own)
    if len(stars) < MIN_STARS:
        raise SiiError(f"only {len(stars)} usable stars in this stack (needs {MIN_STARS}): the two filters cannot be put on one scale")
    x, y = np.array(stars, float).T
    ra, dec = w_own.all_pix2world(x, y, 0)
    ox, oy = w_other.all_world2pix(ra, dec, 0, quiet=True)
    a = photonorm.aperture_fluxes(own_stars, stars, r / px_own)
    b = photonorm.aperture_fluxes(other_stars, [(float(i), float(j)) for i, j in zip(ox, oy)], r / px_other)
    h, w = other.shape[1:]
    peak = np.array([float(other[:, max(int(j) - 2, 0):int(j) + 3, max(int(i) - 2, 0):int(i) + 3].max()) if 2 <= i < w - 3 and 2 <= j < h - 3 else 1.0
                     for i, j in zip(ox, oy)])
    ok = np.isfinite(a).all(1) & np.isfinite(b).all(1) & (peak < photonorm.PEAK_MAX)
    ok[ok] = (a[ok] > 0).all(1) & (b[ok] > 0).all(1)
    if ok.sum() < MIN_STARS:
        raise SiiError(f"only {int(ok.sum())} stars measured in both stacks (needs {MIN_STARS}): the two filters cannot be put on one scale")
    a, b = a[ok], b[ok]
    colour = np.log(b[:, 2] / b[:, 0])
    k, scatter = [], []
    for c in range(3):
        v, keep = np.log(b[:, c] / a[:, c]), np.ones(len(a), bool)
        for _ in range(8):
            p = np.polyfit(colour[keep], v[keep], 1)
            res = v - np.polyval(p, colour)
            s = 1.4826 * float(np.median(np.abs(res[keep] - np.median(res[keep]))))
            new = np.abs(res) < 3.0 * max(s, 1e-6)
            if new.sum() < MIN_STARS or (new == keep).all():
                break
            keep = new
        k.append(float(np.exp(p[1])))
        scatter.append(round(s, 3))
    if max(k) > MAX_CHANNEL_SPREAD * min(k):
        raise SiiError(f"the stars give the three channels different scales ({', '.join(f'{v:.3g}' for v in k)}): the colours of the two stacks do not agree")
    return {"k": float(np.median(k)), "channels": [round(v, 4) for v in k], "stars": int(len(a)), "scatter": scatter}


def design(args_other: list[str], args_own: list[str]) -> np.ndarray:
    """(6, 5): what R, G, B of the broadband stack and R, G, B of the dual-band one record of Ha (with the hydrogen and helium lines that come with it), SII, OIII, white and blue
    starlight, on the stars' scale; the lines in units of the red response of the broadband stack to Ha."""
    both = lambda f, x: np.concatenate([f(args_other, x), f(args_own, x)])                       # noqa: E731
    line = {k: both(haleak.response, v) for k, v in LINES.items()}
    unit = line["Ha"][0]
    if unit <= 0:
        raise SiiError("the broadband filter passes no Ha")
    if line["SII"][0] / unit < 0.5:
        raise SiiError("the chosen stack's filter does not pass SII")
    blue = both(haleak.continuum, BLUE_K)
    ha = line["Ha"] + both(haleak.response, {nm: v * 10 ** (-0.4 * a * DUST_AV) for nm, (v, a) in WITH_HA.items()})
    return np.stack([ha / unit, line["SII"] / unit, line["OIII"] / unit, np.ones(6), blue / blue[1]], 1)


def _near(a: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian mean of the finite values; NaN where none is near."""
    ok = np.isfinite(a)
    w = cv2.GaussianBlur(ok.astype(np.float64), (0, 0), sigma)
    v = cv2.GaussianBlur(np.where(ok, a, 0.0).astype(np.float64), (0, 0), sigma)
    return np.where(w > 0.05, v / np.maximum(w, 1e-6), np.nan)


def _scales(a: np.ndarray, n: int) -> list[np.ndarray]:
    """``a`` as n layers of detail, each twice as coarse as the one before, and the smooth rest."""
    out, c = [], a.astype(np.float64)
    for j in range(n):
        s = cv2.GaussianBlur(c, (0, 0), 0.8 * 2 ** j, borderType=cv2.BORDER_REPLICATE)
        out.append(c - s)
        c = s
    return out + [c]


def _sky_gradient(s: np.ndarray, r: np.ndarray, o: np.ndarray | None, use: np.ndarray, part: np.ndarray) -> tuple[float, float, np.ndarray, float, float]:
    """(SII per Ha, SII per OIII, the sky's gradient in ``s``, its error over the SII, SII per Ha with no OIII in the fit): s = a x r + b x o + a quadratic over the frame, clipped at 3 sigma so
    that a region whose SII departs does not bend it.  b is never above 0: where oxygen is doubly ionised sulphur is too, so SII gives way to OIII, and a fit
    that says otherwise has taken a glow of the two filters for it.  The error is the jackknife over ``part`` (median over the field), in units of the
    SII that the ratio gives the field's range of Ha: above 1 the gradient cannot be told from broad SII."""
    h, w = s.shape
    y, x = np.mgrid[:h, :w] / (0.5 * max(h, w))
    x, y = x - x.mean(), y - y.mean()
    sky = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], -1)

    def solve(q, lines):
        A, b = np.concatenate([np.stack([v[q] for v in lines], 1), sky[q]], 1), s[q]
        size = np.maximum(np.abs(A).max(0), 1e-30)
        A, keep = A / size, np.ones(len(b), bool)
        for _ in range(8):
            p = np.linalg.lstsq(A[keep], b[keep], rcond=None)[0]
            d = b - A @ p
            keep = np.abs(d) < 3.0 * 1.4826 * np.median(np.abs(d[keep] - np.median(d[keep]))) + 1e-30
        return p / size
    lines, p = [r], solve(use, [r])
    alone = float(p[0])
    if o is not None:
        q = solve(use, [r, o])
        if q[1] <= 0:
            lines, p = [r, o], q
    n = len(lines)
    fits = np.array([sky @ solve(use & (part != i), lines)[n:] for i in range(36) if (use & (part == i)).sum() > 20])
    span = alone * float(np.subtract(*np.percentile(r[use], [99, 10])))
    error = float("inf") if len(fits) < 4 or span <= 0 else float(np.median(np.sqrt((len(fits) - 1) * fits.var(0))[use])) / span
    return float(p[0]), float(p[1]) if n == 2 else 0.0, sky @ p[n:], error, alone


def _anchor(s: np.ndarray, r: np.ndarray, survey: np.ndarray, use: np.ndarray, part: np.ndarray) -> tuple[float, float, float, np.ndarray]:
    """(units of ``s`` per unit of the survey's SII, its error, the Ha left in ``s`` per unit of ``r``, the sky's gradient): s = a x survey + b x r + a quadratic, clipped
    at 3 sigma of the noise and half of the SII expected; the error is the jackknife over ``part``."""
    h, w = s.shape
    y, x = np.mgrid[:h, :w] / (0.5 * max(h, w))
    x, y = x - x.mean(), y - y.mean()
    A = np.stack([survey, r, np.ones_like(x), x, y, x * x, x * y, y * y], -1)
    size = np.maximum(np.abs(A[use]).max(0), 1e-30)
    level = float(np.median(survey[use])) / size[0]

    def solve(q):
        a, b = A[q] / size, s[q]
        keep = np.ones(len(b), bool)
        for _ in range(8):
            p = np.linalg.lstsq(a[keep], b[keep], rcond=None)[0]
            d = b - a @ p
            # (a place full of SII is no outlier for being half of it off: clipped at the noise alone, a compact bright front was thrown out, and the SII with it)
            keep = np.abs(d) < 3.0 * 1.4826 * np.median(np.abs(d[keep])) + 0.5 * np.abs(p[0] * (a[:, 0] - level)) + 1e-30
        return p / size
    p = solve(use)
    parts = [solve(use & (part != i))[0] for i in range(36) if (use & (part == i)).sum() > 20]
    error = float(np.sqrt((len(parts) - 1) * np.var(parts))) if len(parts) > 3 else float("inf")
    return float(p[0]), error, float(p[1]), A[..., 2:] @ p[2:]


def _weigh(a: np.ndarray, ha: np.ndarray, use: np.ndarray, n: int) -> tuple[list[np.ndarray], list[float]]:
    """``a`` (cells) as its ``n`` layers of detail and the smooth rest, each weighted by what it is worth: signal^2 / (signal^2 + error^2), and those weights
    on the bright cells.  Where there is no Ha there is no SII either, so what a layer holds on the faintest cells is its error, everything counted (noise,
    haloes, glow of either night); the rest of its power on the bright cells is signal, which goes with Ha.  The error is the same all over
    the frame and the signal is not: faint places, where the stretch makes a strong colour of a small error, keep least of it."""
    ha = np.maximum(cv2.GaussianBlur(ha, (0, 0), 1.0), 0.0)
    faint, bright = use & (ha <= np.percentile(ha[use], 30)), use & (ha >= np.percentile(ha[use], 60))
    layers = _scales(a, n)
    # a bright place has more photon noise than the sky: by how much shows the finest layer, single cells, which no nebula fills
    more = max(1.0, float((layers[0][bright] ** 2).mean()) / max(float((layers[0][faint] ** 2).mean()), 1e-30))
    out, weights = [], []
    for layer in layers:
        error = more * float((layer[faint] ** 2).mean())
        signal = max(0.0, float((layer[bright] ** 2).mean()) - error) / max(float((ha[bright] ** 2).mean()), 1e-30) * ha ** 2
        w = signal / np.maximum(signal + error, 1e-30)
        out.append(w * layer)
        weights.append(float(w[bright].mean()))
    return out, weights


def _bridge(a: np.ndarray, good: np.ndarray, guide: np.ndarray | None) -> np.ndarray:
    """``a`` with its unmeasured cells filled: what ``guide`` (planes known everywhere: the picture's own Ha and OIII) explains of it, plus the rest carried
    over from around, from near where cells are near and from ever wider rings where not.  Bright stars leave holes wider than their surroundings
    tell of: with the frame's median in the middle of them a hole beside a pillar of IC 1848 got 2.5 x the SII of its place, a hard-edged pink patch."""
    model = np.zeros_like(a)
    if guide is not None:
        # held to the range the measured cells cover: beyond it (OIII under the very cluster that made the hole) the fit would extrapolate
        A = np.stack([*(np.clip(g, *np.percentile(g[good], [1, 99])) - np.median(g[good]) for g in guide), np.ones_like(a)], -1)
        A /= np.maximum(np.abs(A).max((0, 1)), 1e-30)
        keep = np.ones(int(good.sum()), bool)
        for _ in range(8):
            p = np.linalg.lstsq(A[good][keep], a[good][keep], rcond=None)[0]
            d = a[good] - A[good] @ p
            keep = np.abs(d) < 4.0 * 1.4826 * np.median(np.abs(d[keep] - np.median(d[keep]))) + 1e-30
        model = A @ p
    d = np.where(good, a - model, 0.0)
    out = np.full(a.shape, float(np.median(d[good])))
    for sigma in (48.0, 24.0, 12.0, 6.0, 3.0, 1.5):
        w = cv2.GaussianBlur(good.astype(np.float64), (0, 0), sigma, borderType=cv2.BORDER_CONSTANT)
        v = cv2.GaussianBlur(d, (0, 0), sigma, borderType=cv2.BORDER_CONSTANT) / np.maximum(w, 1e-9)
        c = np.clip(w / 0.25, 0.0, 1.0) ** 2
        out = c * v + (1.0 - c) * out
    return np.where(good, a, model + out)


def combine(sii: np.ndarray, ha: np.ndarray, good: np.ndarray, guide: np.ndarray | None = None, survey: np.ndarray | None = None) -> tuple[float, float, np.ndarray, float, dict]:
    """(k, the error of the field's SII / Ha, the departures: SII = k x Ha + departures, the share of the field that departs, {"broad": the broad
    departures are in, "sky_error": see ``_sky_gradient``, "ratio": the field's SII / Ha, which the error belongs to and k is unless "broad", "glow": the broad SII
    is below zero, "survey": how the plane was anchored, None = it was not}): cells, ``good`` = measured, ``guide``: see ``_bridge``, ``survey``: the sky survey's SII.  The error is a jackknife over
    6 x 6 parts of the field, so it holds what noise alone does not explain."""
    h, w = sii.shape
    fill = lambda a: np.where(good, a, np.nan_to_num(_near(np.where(good, a, np.nan), 3.0), nan=float(np.median(a[good]))))      # noqa: E731
    s, r = fill(sii), fill(ha)
    use = good.copy()
    e = min(6, min(h, w) // 8)
    use[:e] = use[h - e:] = use[:, :e] = use[:, w - e:] = False
    n = max(3, int(np.log2(max(h, w) / 8)) - 1)
    part = (np.arange(h) * 6 // h)[:, None] * 6 + np.arange(w) * 6 // w
    own = r if guide is None else guide[0]                            # (the starless picture's Ha: no star in it)
    own = own - np.percentile(own[use], 10)
    anchor = None
    if survey is not None:
        amount, amount_error, left, glow_of_night = _anchor(s, own, survey, use, part)
        if amount > SIGNIFICANT * amount_error:                       # (the stacks do hold the SII the survey shows)
            s = s - left * own - glow_of_night
            anchor = {"sigma": round(amount / max(amount_error, 1e-30), 1), "ha_left": left}
    ds, dh = (sum(_scales(a, n)[min(2, n - 1):n]) for a in (s, r))

    def slope(q):
        k = 0.0
        for _ in range(8):
            k = max(0.0, float((ds[q] * dh[q]).sum() / max((dh[q] ** 2).sum(), 1e-30)))
            d = np.abs(ds - k * dh)
            q = q & (d < 3.0 * 1.4826 * np.median(d[use]))
        return k
    ratio = slope(use)
    ks = [slope(use & (part != i)) for i in range(36) if (use & (part == i)).sum() > 20]
    error = float(np.sqrt((len(ks) - 1) * np.var(ks))) if len(ks) > 3 else float("inf")
    o = None if guide is None else np.clip(guide[1], guide[1][good].min(), guide[1][good].max())         # (as in ``_bridge``: no further than it was measured)
    o = None if o is None else o - np.median(o[use])
    if anchor:
        # the survey tells how SII goes with Ha and OIII, free of this data's noise; the stacks' own detail is what they show beyond that
        known = amount * survey
        per_ha, per_o, _, sky_error, alone = _sky_gradient(known, own, o, use, part)
        if alone > 0:
            lines = cv2.GaussianBlur((per_ha - alone) * own + per_o * o, (0, 0), O_SMOOTH) if per_o else np.zeros_like(s)
            layers, weights = _weigh(_bridge(s - alone * own - lines, good, guide), own, use, n)
            out = sum(layers[:SURVEY_FROM]) + sum(_scales(known - alone * own - lines, n)[SURVEY_FROM:]) + lines
            # no Ha, no SII: what the survey's sky holds beyond this picture's (its background is another one) would tint the empty sky, 5 % of the nebula on C 49
            shown = cv2.GaussianBlur(own - np.median(own[use & (own <= np.percentile(own[use], 25))]), (0, 0), 2.0)
            out = out * np.clip(shown / max(FADES_BELOW * float(np.median(own[use & (own >= np.percentile(own[use], 65))])), 1e-30), 0.0, 1.0)
            return alone, error, out, max(weights[:SURVEY_FROM]), {"broad": True, "sky_error": round(float(sky_error), 2) if np.isfinite(sky_error) else None, "ratio": ratio, "glow": False, "survey": anchor}
    per_ha, per_o, gradient, sky_error, alone = _sky_gradient(s, own, o, use, part)
    # a glow of either night is as broad as the nebula and can outweigh its SII: the fit then has the nebula take SII away, which no nebula does, while the
    # details, which no glow reaches, still show it (IC 1848, one night of broadband: -0.020 x Ha against 0.027 +- 0.005; six nights: 0.024 against 0.027)
    glow, broad = bool(alone <= 0.0), bool(sky_error < 1.0)
    # what the cells do not resolve follows Ha with the field's own ratio: with the steeper one that goes with the OIII term, whose detail is no finer than a cell,
    # every knot of Ha got too much SII (C 49: purple speckles)
    k, lines = (alone, cv2.GaussianBlur((per_ha - alone) * own + per_o * o, (0, 0), O_SMOOTH) if per_o else 0.0) if broad else (ratio, 0.0)
    layers, weights = _weigh(_bridge(s - (k * own + lines + gradient if broad else k * r), good, guide), own, use, n)
    out = sum(layers if broad else layers[:n])                        # (the smooth rest only where the sky's gradient is known)
    return k, error, out + lines, max(weights if broad else weights[:n]), {"broad": broad, "sky_error": round(float(sky_error), 2) if np.isfinite(sky_error) else None, "ratio": ratio, "glow": glow, "survey": None}


def _raw(session: str, linear: np.ndarray, starless: np.ndarray, w_linear, fwhm: float) -> tuple[np.ndarray, np.ndarray]:
    """``stack.fits`` on the pixels and in the units of the linear image (each channel x the factor its stars got between the two), and where its
    stars are: (3, H, W) and a mask."""
    raw, header = fitsio.read_rgb(os.path.join(session, "stack.fits"))
    raw = np.nan_to_num(raw)
    if raw.shape != linear.shape:                                     # the linear image was made at another scale or crop
        w = _wcs(header)
        if w is None:
            raise SiiError(f"stack.fits of {os.path.basename(session)} has another size than its linear image and no plate solution")
        from astropy.wcs.utils import proj_plane_pixel_scales
        q = float(np.sqrt(np.prod(proj_plane_pixel_scales(w_linear)) / np.prod(proj_plane_pixel_scales(w))))
        mx, my = pixel_map(w_linear, w, linear.shape[1:])
        if q > 1.0:
            raw = np.stack([cv2.GaussianBlur(np.ascontiguousarray(c), (0, 0), 0.42 * float(np.sqrt(q * q - 1.0)) + 1e-3) for c in raw])
        raw = np.stack([cv2.remap(np.ascontiguousarray(c), mx, my, cv2.INTER_LINEAR) for c in raw])
    layer = linear - starless
    stars = photonorm.detect_stars(linear, 1.5 * fwhm)
    if len(stars) < MIN_STARS:
        raise SiiError(f"only {len(stars)} usable stars in {os.path.basename(session)} (needs {MIN_STARS})")
    # (both images hold the nebula under the stars: the star layer does not, and its curvature in the aperture then passed for gain.  + 1 as in ``measure``)
    a, b = photonorm.aperture_fluxes(raw + 1.0, stars, 3.0 * fwhm), photonorm.aperture_fluxes(linear + 1.0, stars, 3.0 * fwhm)
    ok = np.isfinite(a + b).all(1) & (a > 0).all(1) & (b > 0).all(1)
    if ok.sum() < MIN_STARS:
        raise SiiError(f"only {int(ok.sum())} stars of {os.path.basename(session)} measured before and after its calibration (needs {MIN_STARS})")
    raw = raw * np.median(b[ok] / a[ok], 0).astype(np.float32)[:, None, None]
    noise = max(1.4826 * float(np.median(np.abs(c - cv2.GaussianBlur(np.ascontiguousarray(c), (0, 0), 3.0)))) for c in (starless[1], raw[1]))
    top = layer.max(0) / max(noise, 1e-12)
    lit = cv2.dilate((top > STAR_SIGMA).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    level = HALO_SIGMA
    while (top > level).any():
        away = cv2.distanceTransform((top <= level).astype(np.uint8), cv2.DIST_L2, 5)
        lit |= away < 0.5 * HALO_FWHM * fwhm * np.sqrt(level / HALO_SIGMA)
        level *= 2.0
    return raw, lit


def survey_sii(session: str, wcs, shape: tuple[int, int], n: int) -> tuple[np.ndarray, str]:
    """(the sky survey's SII on the cells of ``n`` pixels, where it came from), without the aureoles of bright stars; kept beside the stack like ``skyref.npz``.
    Raises when neither of its servers answers or it covers less than SURVEY_COVERAGE of the picture."""
    path = os.path.join(session, "skyref_sii.npz")
    key = json.dumps([wcs.to_header_string()[:4000], list(shape), skyref.SII, n, skyref.FETCH_VERSION])
    a, source = None, ""
    try:
        with np.load(path) as z:
            if str(z["key"]) == key:
                a, source = z["sii"], str(z["source"])
    except (OSError, KeyError, ValueError):
        pass
    if a is None:
        a, source = skyref.fetch(wcs, shape, n, SURVEY_TIMEOUT, skyref.SII)
        try:
            tmp = path + ".part.npz"
            np.savez_compressed(tmp, key=key, sii=a, source=source)
            os.replace(tmp, path)
        except OSError:                                               # (a folder that cannot be written: fetched again next time)
            pass
    h, w = shape[0] // n, shape[1] // n
    if np.isfinite(a[:h, :w]).mean() < SURVEY_COVERAGE:
        raise SiiError(f"{skyref.NAME} covers {100 * float(np.isfinite(a[:h, :w]).mean()):.0f} % of the picture")
    a, _ = skyref.remove_star_halos(a, skyref.bright_stars(wcs, shape, n))
    a = np.where(np.isfinite(a), a, np.nanmedian(a)).astype(np.float32)[:h, :w, 0]
    return cv2.medianBlur(a, 3).astype(np.float64), source            # (what its star removal left behind)


def measure(session: str, name: str) -> dict:
    """{"sii": the SII plane, "ha": the red it goes with (both linear, sky at 0, on the pixels of ``session``), "covered": where the broadband stack has
    data, "ha_in_red": the red one unit of Ha makes, in the units of "sii", "info"}; ``SiiError`` with the reason when it cannot be measured."""
    if not name or name != os.path.basename(name) or name in (".", ".."):
        raise SiiError(f"{name!r} is not the name of a stack")
    other = os.path.join(os.path.dirname(os.path.abspath(session)), name)
    for d, what in ((session, "this stack"), (other, name)):
        missing = [os.path.basename(f) for f in _files(d) if not os.path.exists(f)]
        if missing:
            raise SiiError(f"{what} has no {' / '.join(missing)}: run its linear stage and star removal first")
    m0, m1 = (_json(os.path.join(d, "stack_meta.json")) for d in (session, other))
    if m1.get("is_dualband") or is_dualband(m1.get("filter") or ""):
        raise SiiError(f"{name} was taken through a dual-band filter ({m1.get('filter')}): it holds no SII")
    args = [(_json(os.path.join(d, "restore_meta.json")).get("spcc") or {}).get("args") for d in (session, other)]
    if not all(args):
        raise SiiError(f"the colours of {'this stack' if not args[0] else name} were not calibrated by SPCC")
    try:
        M = design(args[1], args[0])
    except SiiError:
        raise
    except ValueError as e:
        raise SiiError(str(e)) from None

    lin0, h0 = fitsio.read_rgb(_files(session)[0])
    lin1, h1 = fitsio.read_rgb(_files(other)[0])
    if device(h0) != device(h1):
        raise SiiError(f"{name} was taken with another telescope ({device(h1) or 'not named in its header'}; this stack: {device(h0) or 'not named'}): "
                       "SII is measured between the filters of one telescope")
    w0, w1 = _wcs(h0), _wcs(h1)
    if w0 is None or w1 is None:
        raise SiiError(f"{'this stack' if w0 is None else name} is not plate-solved")
    try:
        overlap = _overlap(w0, lin0.shape[1:], w1, lin1.shape[1:])
    except Exception:                                                 # noqa: BLE001  astropy: the other field is nowhere near
        overlap = 0.0
    if overlap < MIN_OVERLAP:
        raise SiiError(f"{name} covers {100 * overlap:.0f} % of this picture (needs {100 * MIN_OVERLAP:.0f} %)")
    from astropy.wcs.utils import proj_plane_pixel_scales
    px0, px1 = (3600.0 * float(np.sqrt(np.prod(proj_plane_pixel_scales(w)))) for w in (w0, w1))
    own, far = (np.nan_to_num(fitsio.read_rgb(_files(d)[1])[0]) for d in (session, other))
    if own.shape != lin0.shape or far.shape != lin1.shape:
        raise SiiError(f"the starless image of {'this stack' if own.shape != lin0.shape else name} does not match its linear image: run the star removal again")
    lin0, lin1 = np.nan_to_num(lin0), np.nan_to_num(lin1)
    # (+ 1: photonorm takes exactly 0 for "no data", and a star layer is 0 between its stars)
    star = star_scale(lin0, lin1, lin0 - own + 1.0, lin1 - far + 1.0, w0, w1, px0, px1, float(m0.get("fwhm_px") or 3.0), float(m1.get("fwhm_px") or 3.0))
    f0, f1 = (max(float(m.get("fwhm_px") or 3.0), 2.0) for m in (m0, m1))
    raw0, lit0 = _raw(session, lin0, own, w0, f0)
    raw1, lit1 = _raw(other, lin1, far, w1, f1)
    del lin0, lin1, far
    shape = own.shape[1:]
    mx, my = pixel_map(w0, w1, shape)
    covered = (mx >= 0) & (my >= 0) & (mx <= raw1.shape[2] - 1) & (my <= raw1.shape[1] - 1)
    ratio = px0 / px1
    scale = star["k"] / ratio ** 2                                    # a pixel of the broadband stack sees (px1 / px0)^2 of the sky a pixel of this one does
    if ratio > 1.0:                                                   # finer pixels are averaged over the coarser ones they land in
        raw1 = np.stack([cv2.GaussianBlur(np.ascontiguousarray(c), (0, 0), 0.42 * float(np.sqrt(ratio * ratio - 1.0)) + 1e-3) for c in raw1])
    onto = lambda c: cv2.remap(np.ascontiguousarray(c), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)      # noqa: E731
    free = ~(lit0 | (onto(lit1.astype(np.float32)) > 0.01)) & covered
    n = max(4, int(round(CELL_ARCSEC / px0)))
    h, w = shape[0] // n, shape[1] // n
    if min(h, w) < 16:
        raise SiiError("the picture is too small to measure SII in it")
    total = lambda a: a[:h * n, :w * n].reshape(h, n, w, n).sum((1, 3), dtype=np.float64)                               # noqa: E731
    count = total(free)
    cells = np.stack([np.where(count >= n, total(np.where(free, c, 0.0)) / np.maximum(count, 1), np.nan)
                      for c in [onto(c) / np.float32(scale) for c in raw1] + list(raw0)])
    del raw0, raw1
    good = np.isfinite(cells).all(0) & (total(covered) > 0.99 * n * n)
    if good.sum() < 200:
        raise SiiError("too little of the picture is free of stars in both stacks")
    row = np.linalg.pinv(M)[1]
    if np.abs(row @ M - np.eye(5)[1]).max() > 0.01:
        raise SiiError("the curves of the two filters do not tell SII from the other light: both pass it alike")
    known = np.stack([total(own[0]), total(own[1]) + total(own[2])]) / (n * n)     # the starless picture has no holes
    try:
        reference, source = survey_sii(session, w0, shape, n)
        why = f"the stacks do not show the SII of {skyref.NAME}"
    except Exception as e:                                            # noqa: BLE001  no network, not covered: the two stacks alone
        reference, source, why = None, "", str(e)[:200]
    k, error, departs, share, sky_fit = combine(np.tensordot(row, np.nan_to_num(cells), 1), np.nan_to_num(cells[3]), good, known, reference)
    field, anchor = sky_fit.pop("ratio"), sky_fit.pop("survey")
    if anchor:
        anchor = {"name": skyref.NAME, "source": source, "sigma": anchor["sigma"], "ha_left": round(anchor["ha_left"] * float(M[3, 0]), 3), "credit": skyref.CREDIT}
    if not anchor and not field > SIGNIFICANT * error:
        raise SiiError(f"no SII above its error in these two stacks (SII / Ha = {field * M[3, 0]:.2f} +- {error * M[3, 0]:.2f}): it takes deeper data, or nights without haze")
    if sky_fit.pop("glow"):
        raise SiiError("a glow in one of the two stacks (haze, moonlight, dew) hides the SII: over the whole nebula it is not what its details show.  Choose a stack with more nights")
    departs[total(covered) <= 0.99 * n * n] = 0.0
    x, y = ((np.arange(m, dtype=np.float32) + 0.5) / n - 0.5 for m in (shape[1], shape[0]))
    up = cv2.remap(departs.astype(np.float32), *np.meshgrid(x, y), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    sky = finish._sky_mask(finish.luminance(own), edge=min(finish.EDGE_CROP, min(shape) // 8)) & covered
    if sky.sum() < 1000:
        raise SiiError("no sky common to the two stacks")
    ha = own[0] - np.float32(np.median(own[0][sky]))
    s2 = np.float32(k) * ha + up
    s2 -= np.float32(np.median(s2[sky]))                              # (the broad departures have a level of their own)
    s2[~covered] = 0.0
    info = {"stack": name, "filter": m1.get("filter"), "n_frames": m1.get("n_frames"), "covered": round(float(covered.mean()), 4), "star_scale": star,
            "sii_per_ha": round(field * float(M[3, 0]), 3), "sii_per_ha_error": round(error * float(M[3, 0]), 3), "departs": round(share, 3), **sky_fit, "survey": anchor or f"not used: {why}", "cell_px": n,
            "pixel_arcsec": [round(px0, 3), round(px1, 3)], "sb_scale": round(scale, 4),
            "weights": {k_: [round(float(v), 3) for v in row[i:i + 3]] for k_, i in (("broadband RGB", 0), ("dual-band RGB", 3))}}
    return {"sii": s2.astype(np.float32), "ha": ha, "covered": covered, "ha_in_red": float(M[3, 0]), "info": info}


def stamp(session: str, name: str) -> tuple:
    """The state of the files the measurement reads: its cache key."""
    other = os.path.join(os.path.dirname(os.path.abspath(session)), os.path.basename(name or ""))
    return (name,) + tuple(os.stat(f).st_mtime_ns if os.path.exists(f) else 0 for d in (session, other) for f in _files(d) + [os.path.join(d, "restore_meta.json")])


class Source:
    """The measured SII of one session, kept between renders (one chosen stack at a time)."""

    def __init__(self, session: str):
        self.session, self._key, self._value, self._lock = session, None, None, threading.Lock()

    def stamp(self, name: str) -> tuple:
        return stamp(self.session, name)

    def get(self, name: str) -> dict:
        with self._lock:
            k = self.stamp(name)
            if self._key != k:
                self._value = None
                self._value, self._key = measure(self.session, name), k
            return self._value
