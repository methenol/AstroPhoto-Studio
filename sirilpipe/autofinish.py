"""Auto-finish: set every finishing control of the Process panel (the web UI's right-hand side) from measurements of this image, deterministically.

What a finisher does at the sliders, as a fixed procedure: render the candidates of each control through the real chain (``pro.Finisher``, the same
Siril commands the export runs), look at each result as it would be delivered (black point at the STF shadows clip, the sky taken to 0.10), keep
the candidate that shows the most of the data's real structure without breaking a finishing gate, and move on to the next control with that
choice fixed.  Same image + same settings in = same settings out (no random search).  Nothing is fitted to a past render or a reference image.

The objective - structure shown in every tonal zone
---------------------------------------------------
TMQI structural fidelity (Yeganeh & Wang, IEEE TIP 2013; ``lab.objectives.structural_fidelity``, validated as the Finish stage's objective of the
hyper-tune): the share of the linear data's *significant* local structure (above its own noise, Immerkaer) that the finished picture makes visible
(above the display's CSF threshold) with its shape kept (local correlation), over 5 scales.  Here it is read separately in three tonal zones of the
linear image - faint (the 60th - 90th percentile of the smoothed linear luminance: the sky's faint signal and the object's outskirts), mid (90th -
99th) and bright (above the 99th: the cores) - and the score is their geometric mean.  A stretch pushed until the cores go pale or white loses the
bright zone's structure; one held back loses the faint zone's; halos and over-sharpening break the shapes; so every control has an interior best
instead of "as far as the clipping gate allows" (the previous Auto-finish, which drove the Statistical Stretch boost, local contrast and saturation
to the edge of the 0.05 % white-pixel gate and so delivered pale, blown-out subjects).  Ties (score differences below ``SCORE_TIE``) go to the
gentler candidate.

Order and candidates (each control's published range; the chain order of pro.Finisher.run)
-----------------------------------------------------------------------------------------
1. stretch_method + its strength: Statistical Stretch boost 0 / 0.25 / 0.5 / 0.75 / 1, GHS two-pass D 1 / 2.5 / 5 (b 3 / 4 / 5 for the winner),
   autoghs, modasinh, autostretch, VeraLux HMS (their one free value is solved for the 0.10 background) - feasible = the clipping gates pass.
2. hdr 0 / 0.5 / 1 on the chosen stretch (the tool's own highlight protection, Wavescale HDR for the Siril commands).
3. black_point (sky median - 2.8 MADN: PixInsight STF / Siril autostretch shadows clip), sky_levelling to sky_level 0.10 (Brecher), brightness 0.
4. Colour: dual-band with palette auto - the palettes that map the two real lines (HOO classic / improved, Foraxx, HOO warm, NBN 1 / 1.5 / 2):
   the most colourful subject (Hasler & Suesstrunk 2003 colourfulness) whose sky stays neutral (sky_chroma gates); a palette the user picked is
   kept.  synthetic_luminance 0 / 0.5 / 1 by the zone score.  SCNR by the green-cast rule (broadband / Ha-in-green palettes).
5. local_contrast 0 .. 1.5 (Siril clahe, Brecher's LHE) by the zone score, the clipping gates feasible.
6. luminance_denoise (NXT --dn 0.5 .. 0.9, the stretched-starless denoiser that runs in the export) on a 1:1 crop holding subject and sky: the
   gentlest strength whose delivered sky passes the sky_pixel_noise gate (every step of denoise above that only removes structure); chroma_denoise
   0.95 (NXT manual: colour 90 - 100 %).
7. sharpen 0 .. 1.5 (Siril unsharp under the subject mask) on the denoised crop by the zone score, the sky_pixel_noise gate feasible.
8. saturation: the largest GHS saturation factor 1 .. 4 that pushes no more than 0.05 % of the subject to the gamut boundary, keeps the sky
   neutral, keeps the subject's colour noise on the denoised crop below the CIELAB just-noticeable difference (2.3, Sharma 2003), and costs
   no more than 1 % of the zone score (saturating past that point flattens the mid tones: the score falls off a cliff there).
9. Stars: star stretch / colour boost / colour preservation / reduction by the three star gates on the recombined picture (as measured before);
   halo_suppress: the gentlest unpurple amount that takes the blue-purple excess of the star rings below one JND; star_intensity 1.
10. Grade: grade_contrast 0 / 0.15 / 0.3 by the zone score; temperature, tint and the warm / cool hue sectors stay neutral - the white balance is the
   colour calibration's (SPCC) and the palette's, and changing it is a style choice, not a measurement.

The report lists every control with what was tried, what was measured and why the value won (``report.steps``; the web UI renders one row per
control).  The result is written to ``autofinish.json``.
"""
from __future__ import annotations

import os
import time
from datetime import datetime

import cv2
import numpy as np

from . import finish, gates, pro

CLIP_LIMIT = 0.0005                    # 0.05 % (FINISH-SPEC)
SCNR_CAST = 0.01
SCNR_AMOUNT = 0.6
STAR_COLOUR_MIN = 0.10
STAR_BOOSTS = (1.0, 1.5, 2.0)
STAR_STRETCHES = (5.0, 4.0, 3.0, 2.0, 1.0)  # Seti Astro Star Stretch amounts, its default 5 down through its documented range 0 - 8
STAR_REDUCTIONS = (0.6, 0.5, 0.4, 0.3, 0.2)      # published star reduction strengths, strongest first (DSA value 0.2 = 0.6; Brecher 0.4)
SEARCH_STEPS = 5                             # bisection steps of a range search: 1/32 of the range
STF_SHADOWS = 2.8                            # MADN below the median: the shadows clipping of PixInsight's ScreenTransferFunction auto stretch and Siril's autostretch (-2.8)
GAMUT_S = 0.995                              # HSL saturation at the gamut boundary (a channel at 0 or 1)
JND_DE = 2.3                                 # CIELAB Delta E*ab just-noticeable difference (Sharma 2003, Digital Color Imaging Handbook; Mahy et al. 1994)

ZONE_PCTS = (60.0, 90.0, 99.0)               # faint / mid / bright zones: percentiles of the smoothed linear luminance
ZONE_MIN_SIGNIFICANT = 200.0                 # a zone with less significant structure than this (summed visibility, finest scale) is not scored
SCORE_SIDE = 1600                            # the full-frame scores are computed on the frame reduced to this long side
CROP_SIDE = 1024                             # the 1:1 crop for the noise reduction and the sharpening
SCORE_TIE = 0.002                            # score differences below this are ties: the gentler candidate wins
SAT_LOSS = 0.01                              # saturation may cost at most 1 % of the structure the picture shows (relative): the score has a
                                             # cliff where the mid tones flatten (2026-12-04: NGC 1499 0.93 -> 0.73 between 1.3 and 1.45, IC 1848
                                             # 0.90 -> 0.64 between 1.2 and 1.3, M 1 -12 % at 1.45 - the old default)

STAT_BOOSTS = (0.0, 0.25, 0.5, 0.75, 1.0)    # Statistical_Stretch.py curves boost: its slider 0 .. 1
GHS_D2S = (1.0, 2.5, 5.0)                    # GHS pass 2 D (Siril ght -D): small / the recipe's / strong
GHS_BS = (3.0, 4.0, 5.0)                     # GHS pass 2 b: 3 - 5 (ghsastro)
HDR_LEVELS = (0.0, 0.5, 1.0)
LC_LEVELS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5)
DN_LEVELS = (0.5, 0.6, 0.7, 0.8, 0.9)        # NXT --dn around its published 0.6 - 0.85
SHARPEN_LEVELS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5)
HALO_LEVELS = (0.25, 0.5, 0.75, 1.0)
GRADE_CONTRASTS = (0.0, 0.15, 0.3, 0.45, 0.6)
SYNTH_LUM = (0.0, 0.5, 1.0)
AUTO_PALETTES = ("hoo", "hoo_improved", "foraxx", "hoo_warm", "nbn")   # the dual-band palettes that map the two recorded lines (no synthetic SII)
NBN_BOOSTS = (1.0, 1.5, 2.0)
NXT_DC = 0.95


# ------------------------------------------------------------------------------------------------- rules kept from the published-value version

def hdr_rule(clipped: float, white: float) -> bool:
    return clipped > CLIP_LIMIT or white > CLIP_LIMIT


def largest_passing(lo: float, hi: float, passes, steps: int = SEARCH_STEPS) -> tuple[float, bool]:
    """(value, passed): the largest value in [lo, hi] for which ``passes`` holds, assuming it holds below some value and fails above (more stretch, more
    clipping); ``hi`` when it passes there, ``lo`` with passed False when even ``lo`` fails."""
    if passes(hi):
        return hi, True
    if not passes(lo):
        return lo, False
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        if passes(mid):
            lo = mid
        else:
            hi = mid
    return lo, True


def black_point(img: np.ndarray) -> tuple[float, float, float]:
    """(black point, sky median, sky MADN) of a stretched image's lightness over the gates' sky mask: the median - STF_SHADOWS x MADN, at least 0,
    and never so high that the sky falls under SKY_TARGET.  The stretch has set the sky; a black point cut into it had to be lifted back by midtones, a
    curve on each channel that whitens the subject (M 42 2026-12-23: sky 0.05 cut and raised to 0.10, the nebula pink, three gates failed)."""
    lum = finish.luminance(img)
    sm = gates.sky_mask(lum)
    v = lum[sm] if sm.sum() > 100 else finish.sample(lum)
    med, sig = float(np.median(v)), finish.mad_sigma(v)
    t = pro.SKY_TARGET
    return max(0.0, min(med - STF_SHADOWS * sig, (med - t) / (1.0 - t))), med, sig


def sky_goal(sky: float) -> float:
    """The level the finished sky is held at, from its level after the black point: SKY_TARGET at most, and a darker sky stays where the stretch put
    it (raising it whitens the subject: M 42).  A sky that misses the ``sky_median`` gate by no more than SKY_GUARD_MARGIN, which nobody can see, goes
    just inside it: C 49 was held at 0.0792 and every export of it failed at 0.08."""
    lo = gates.LIMITS["sky_median"][0]
    if abs(sky - lo) <= pro.SKY_GUARD_MARGIN:
        return lo + pro.SKY_GUARD_MARGIN
    return min(sky, pro.SKY_TARGET)


def levels_for(img: np.ndarray, bp: float) -> tuple[float, float]:
    """(black point, midtones) that ``pro.Finisher.finalise`` applies with ``sky_levelling``: the black point, then the midtones taking the sky
    (the gates' sky mask) to ``sky_goal``."""
    x = np.clip((np.asarray(img, np.float32) - bp) / max(1.0 - bp, 1e-9), 0.0, 1.0)
    lum = finish.luminance(x)
    sm = gates.sky_mask(lum)
    sky = float(np.median(lum[sm])) if sm.sum() > 100 else float(np.median(lum))
    y = sky_goal(sky)
    if not 1e-5 < sky < 0.999:
        return bp, 0.5
    return bp, float(np.clip(sky * (y - 1.0) / (2.0 * sky * y - sky - y), 0.02, 0.98))


def apply_levels(img: np.ndarray, lv: tuple[float, float]) -> np.ndarray:
    bp, m = lv
    x = np.clip((np.asarray(img, np.float32) - bp) / max(1.0 - bp, 1e-9), 0.0, 1.0)
    return x if abs(m - 0.5) <= 1e-4 else pro.mtf_balance(m, x).astype(np.float32)


def delivered(img: np.ndarray, bp: float) -> np.ndarray:
    """``img`` through the last step's levels as ``pro.Finisher.finalise`` applies them with ``sky_levelling`` - so a gate or a score is measured on
    the picture delivered."""
    return apply_levels(img, levels_for(img, bp))


def gamut_fraction(img: np.ndarray, mask: np.ndarray | None) -> float:
    """The fraction of the subject's pixels at the gamut boundary (HSL saturation >= GAMUT_S)."""
    sat = pro.hsl_saturation(img)
    sel = sat[mask] if mask is not None and mask.sum() > 50 else sat
    return float((sel >= GAMUT_S).mean())


def green_cast(img: np.ndarray, mask: np.ndarray | None) -> float:
    """Median of G - (R + B) / 2 over the subject pixels (display units)."""
    g = img[1] - 0.5 * (img[0] + img[2])
    return float(np.median(g[mask])) if mask is not None and mask.sum() > 100 else float(np.median(g))


def star_boost(sat_after_stretch: float) -> float:
    """Smallest of the Seti colour boosts 1.0 / 1.5 / 2.0 whose (linear) scaling of the flux colour reaches ``STAR_COLOUR_MIN``."""
    for b in STAR_BOOSTS:
        if sat_after_stretch * b >= STAR_COLOUR_MIN:
            return b
    return STAR_BOOSTS[-1]


def colourfulness(img: np.ndarray, mask: np.ndarray | None) -> float:
    """Hasler & Suesstrunk (2003) colourfulness M = sqrt(s_rg^2 + s_yb^2) + 0.3 sqrt(m_rg^2 + m_yb^2) on 0-255, over ``mask``."""
    x = np.clip(img, 0, 1) * 255.0
    rg = x[0] - x[1]
    yb = 0.5 * (x[0] + x[1]) - x[2]
    if mask is not None and mask.sum() > 100:
        rg, yb = rg[mask], yb[mask]
    return float(np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean()))


def reduce(arr: np.ndarray, side: int = SCORE_SIDE) -> np.ndarray:
    """``arr`` (C, H, W) or (H, W) reduced (area average) to the long side ``side``."""
    a = arr if arr.ndim == 3 else arr[None]
    h, w = a.shape[1:]
    if max(h, w) <= side:
        return arr
    s = side / max(h, w)
    size = (max(1, int(round(w * s))), max(1, int(round(h * s))))
    out = np.stack([cv2.resize(np.ascontiguousarray(c, np.float32), size, interpolation=cv2.INTER_AREA) for c in a])
    return out if arr.ndim == 3 else out[0]


# ------------------------------------------------------------------------------------------------- the zone score

def zone_masks(lum_lin: np.ndarray, edges: tuple[float, float, float] | None = None) -> tuple[dict, tuple[float, float, float]]:
    """The faint / mid / bright zones of a linear luminance (percentiles ZONE_PCTS of the luminance smoothed at 2 px, or the given edges)."""
    sm = cv2.GaussianBlur(np.ascontiguousarray(lum_lin, np.float32), (0, 0), 2.0)
    if edges is None:
        edges = tuple(float(v) for v in np.percentile(sm[::2, ::2], ZONE_PCTS))
    e1, e2, e3 = edges
    return {"faint": (sm >= e1) & (sm < e2), "mid": (sm >= e2) & (sm < e3), "bright": sm >= e3}, edges


def zone_fidelity(hdr_lum: np.ndarray, ldr_lum: np.ndarray, zones: dict) -> dict:
    """TMQI structural fidelity ("hits": significant structure of the linear luminance made visible with its shape kept; lab.objectives) read
    per tonal zone: {zone: S}, and "score" = the geometric mean over the zones that hold significant structure."""
    from .lab.objectives import TMQI_WEIGHTS, _normcdf, _tmqi_window, immerkaer_sigma
    w = _tmqi_window()
    neff = 1.0 / float((w ** 2).sum())
    lo, hi = float(np.min(hdr_lum)), float(np.max(hdr_lum))
    a = (np.asarray(hdr_lum, np.float64) - lo) * ((2.0 ** 32 - 1) / max(hi - lo, 1e-30))
    b = np.asarray(ldr_lum, np.float64) * 255.0
    zs = {k: v.astype(np.float64) for k, v in zones.items()}
    hits = {k: 0.0 for k in zs}
    sig0 = {k: 0.0 for k in zs}
    f = 32.0
    for li in range(5):
        f /= 2.0
        mu1, mu2 = cv2.filter2D(a, -1, w, borderType=cv2.BORDER_REFLECT), cv2.filter2D(b, -1, w, borderType=cv2.BORDER_REFLECT)
        s1 = cv2.filter2D(a * a, -1, w, borderType=cv2.BORDER_REFLECT) - mu1 * mu1
        s2 = cv2.filter2D(b * b, -1, w, borderType=cv2.BORDER_REFLECT) - mu2 * mu2
        s12 = cv2.filter2D(a * b, -1, w, borderType=cv2.BORDER_REFLECT) - mu1 * mu2
        e = 5
        sg1, sg2, c12 = np.sqrt(np.maximum(s1, 0))[e:-e, e:-e], np.sqrt(np.maximum(s2, 0))[e:-e, e:-e], s12[e:-e, e:-e]
        u1 = immerkaer_sigma(a) * (1.0 + 3.0 / np.sqrt(2.0 * neff))
        p1 = _normcdf(sg1, u1, u1 / 3.0)
        csf = 100.0 * 2.6 * (0.0192 + 0.114 * f) * np.exp(-(0.114 * f) ** 1.1)
        u2 = 128.0 / (1.4 * csf)
        p2 = _normcdf(sg2, u2, u2 / 3.0)
        hit = p1 * p2 * np.clip((c12 + 10.0) / (sg1 * sg2 + 10.0), 0, 1)
        for k, z in zs.items():
            zc = z[e:-e, e:-e]
            sig = float((p1 * zc).sum())
            if li == 0:
                sig0[k] = sig
            hits[k] += TMQI_WEIGHTS[li] * (float((hit * zc).sum()) / sig if sig > 1e-9 else 0.0)
        k2 = np.ones((2, 2)) / 4.0
        a = cv2.filter2D(a, -1, k2, borderType=cv2.BORDER_REFLECT)[::2, ::2]
        b = cv2.filter2D(b, -1, k2, borderType=cv2.BORDER_REFLECT)[::2, ::2]
        zs = {k: (cv2.filter2D(z, -1, k2, borderType=cv2.BORDER_REFLECT)[::2, ::2] >= 0.5).astype(np.float64) for k, z in zs.items()}
    used = [k for k in hits if sig0[k] >= ZONE_MIN_SIGNIFICANT]
    out = {k: round(hits[k], 4) for k in hits}
    out["score"] = round(float(np.exp(np.mean([np.log(max(hits[k], 1e-6)) for k in used]))) if used else 0.0, 5)
    out["zones_scored"] = used
    return out


def best(cands: list[dict]) -> dict:
    """The feasible candidate with the highest score; among those within SCORE_TIE of the best (indistinguishable in structure) the one that keeps
    the most colour (``chroma``, where the candidates carry it: the stretch tools, which are not ordered by gentleness), else the earliest
    (gentlest) one.  No feasible candidate: the one with the fewest clipped + white pixels."""
    ok = [c for c in cands if c.get("feasible")]
    if not ok:
        return min(cands, key=lambda c: (c.get("clipped") or 0) + (c.get("white") or 0))
    top = max(c["score"] for c in ok)
    tied = [c for c in ok if c["score"] >= top - SCORE_TIE]
    if all(c.get("chroma") is not None for c in tied):
        return max(tied, key=lambda c: c["chroma"])                  # max() keeps the earliest of equal values
    return tied[0]


def hsv_saturation(img: np.ndarray) -> np.ndarray:
    """(max - min) / max per pixel: how far from grey; a linked curve that lifts the bright parts toward 1 drives it down (the "white core")."""
    mx, mn = img.max(0), img.min(0)
    return (mx - mn) / np.maximum(mx, 1e-6)


def subject_crop(lum: np.ndarray, mask: np.ndarray, side: int = CROP_SIDE) -> tuple[int, int, int, int]:
    """(y0, y1, x0, x1): the side x side window (a 64 px grid) holding the most balanced share of subject and sky - max(min(subject, sky))."""
    h, w = lum.shape
    sy, sx = min(side, h), min(side, w)
    m = mask.astype(np.float32)
    ii = cv2.integral(m)
    bestv, box = -1.0, (0, sy, 0, sx)
    for y0 in range(0, h - sy + 1, 64):
        for x0 in range(0, w - sx + 1, 64):
            frac = float(ii[y0 + sy, x0 + sx] - ii[y0, x0 + sx] - ii[y0 + sy, x0] + ii[y0, x0]) / (sy * sx)
            v = min(frac, 1.0 - frac)
            if v > bestv + 1e-9:
                bestv, box = v, (y0, y0 + sy, x0, x0 + sx)
    return box


# ------------------------------------------------------------------------------------------------- the procedure

def run(session: str, meta: dict, params: dict, progress=None, checkpoint=None) -> dict:
    """Tune ``params`` for the image in ``session``; writes and returns ``{"params", "report"}``."""
    from . import post
    from .post import _save_json

    t0 = time.time()
    steps_total = 11
    state = {"i": 0}

    def tick(msg):
        state["i"] += 1
        if checkpoint:
            checkpoint()
        if progress:
            progress(min(state["i"], steps_total), steps_total, f"Auto-finish: {msg}")

    p0 = {**post.DEFAULTS, **post.EXTRA_DEFAULTS, **(params or {})}
    tick("loading")
    layers = post._Layers(session, p0, None)
    dual = post._dual_band(meta, layers.header)
    work = os.path.join(session, "process", "autofinish")
    os.makedirs(work, exist_ok=True)
    tuned: dict = {}
    steps: list[dict] = []

    def decide(key, new, measured, before, target=None, why="", after=None):
        tuned[key] = new
        steps.append({"step": key, "from": p0.get(key), "to": new, "measured": measured, "before": before, "after": after, "target": target, "why": why})

    leak_removed = False

    def F(extra: dict, external: bool = False):
        f = pro.Finisher(work, layers.header, {**p0, **tuned, **extra}, dual, external=external, checkpoint=checkpoint, keep_pictures=False,
                         coverage=getattr(layers, "coverage", None), ha_leak=getattr(layers, "ha_leak", None), sii=getattr(layers, "sii", None))
        f.leak_removed = leak_removed
        return f

    base = layers.base
    lum_lin = finish.luminance(base)
    snr = _snr(session, lum_lin)
    cov = finish.object_coverage(lum_lin)
    zones_full, zone_edges = zone_masks(lum_lin)
    lin_small = reduce(lum_lin)
    zones_small = {k: reduce(v.astype(np.float32)) >= 0.5 for k, v in zones_full.items()}

    upper_small = zones_small["bright"]                           # the cores: where a linked curve whitens (the mid zone gains colour as it leaves the sky)

    def judge(img: np.ndarray, lv: tuple[float, float] | None = None, colour: bool = False) -> dict:
        """The delivered picture of a full-frame candidate: its levels, clipping, zone score (and, for the stretch tools, the colour it keeps in the
        bright zone: the tie-break between tools)."""
        lv = lv or levels_for(img, black_point(img)[0])
        d = apply_levels(img, lv)
        st = pro.level_stats(d)
        ds = reduce(d)
        z = zone_fidelity(lin_small, finish.luminance(ds), zones_small)
        out = {"score": z["score"], "zones": {k: z[k] for k in ("faint", "mid", "bright")}, "clipped": st["clipped"], "white": st["white"],
               "feasible": not hdr_rule(st["clipped"], st["white"]), "levels": lv}
        if colour:
            out["chroma"] = round(float(np.median(hsv_saturation(ds)[upper_small])), 4) if upper_small.any() else 0.0
            # a stretch that bleaches the subject is no candidate, whatever structure it shows (M 31: GHS won on the zone score and delivered 39 % of
            # the core's colour, under the subject_colour gate)
            out["colour_kept"] = gates.colour_kept(d, base)
            out["feasible"] = out["feasible"] and (out["colour_kept"] is None or out["colour_kept"] >= gates.LIMITS["subject_colour"])
        return out

    def image_of(c: dict) -> np.ndarray:
        """A candidate's full-size image: kept when it led, else rendered again from its own recipe (``make``).  Under the tie rule a candidate
        can lead again after a later one raised the top score (A 0.900, B 0.9015 -> A; + C 0.903 -> B), so a dropped image must be re-made."""
        img = c.get("img")
        if img is None:
            img = c["make"]()
            c["img"] = img
        return img

    def keep_best(cs: list[dict]) -> None:
        """Only the current winner keeps its full-size image (a dozen full frames would not fit in memory); the others keep their ``make``."""
        ok = [c for c in cs if "error" not in c]
        w_ = best(ok) if ok else None
        for c in cs:
            if c is not w_:
                c.pop("img", None)

    def brief(c: dict) -> dict:  # noqa: D401  (the report row of a candidate: no image, no recipe)
        return {k: c[k] for k in ("value", "score", "zones", "chroma", "clipped", "white", "feasible", "error") if k in c}

    # ---- 1. stretch tool and strength ------------------------------------------------------------------------------------------------
    tick("stretch tools")
    prepared = F({}).prepare_linear(base)                      # colour gradient / neutralisation / banding: no stretch setting reads them
    if F({}).leak_known():                                     # as Finisher.run does for this palette (palette auto: decided with the palette)
        prepared, leak_removed = F({}).remove_ha_leak(prepared), True

    def render_stretch(extra: dict, src: np.ndarray | None = None) -> np.ndarray:
        f = F({"hdr": 0.0, **extra})
        return f.highlights(f.stretch_prepared(prepared if src is None else src))

    cands: list[dict] = []
    grid = [("statstretch", {"stretch_boost": v}) for v in STAT_BOOSTS] + [("ghs2", {"ghs_d2": v}) for v in GHS_D2S] + \
           [(m, {}) for m in pro.ALT_METHODS]
    for method, extra in grid:
        if checkpoint:
            checkpoint()
        c = {"method": method, "extra": extra, "value": f"{method} " + " ".join(f"{k} {v:g}" for k, v in extra.items()),
             "make": (lambda m=method, e=extra: render_stretch({"stretch_method": m, **e}))}
        try:
            img = c["make"]()
            c.update(judge(img, colour=True), img=img)
        except Exception as e:                                         # noqa: BLE001  a tool that cannot run is a candidate that did not run
            from .util import Cancelled
            if isinstance(e, Cancelled):
                raise
            c.update(feasible=False, score=0.0, error=f"{type(e).__name__}: {str(e)[:160]}")
        cands.append(c)
        keep_best(cands)
    ran = [c for c in cands if "error" not in c]
    if not ran:
        raise RuntimeError("Auto-finish: no stretch tool could run: " + "; ".join(c["error"] for c in cands))
    win = best(ran)
    method, s_extra = win["method"], dict(win["extra"])
    if method == "ghs2":                                               # the GHS pass 2 local intensity b, on the chosen D (the recipe's b first: ties keep it)
        b_used = float(p0.get("contrast", pro.GHS2_B))
        bc = []
        for b in sorted(GHS_BS, key=lambda x: abs(x - pro.GHS2_B)):
            if abs(b - b_used) < 1e-9:
                bc.append({**win, "value": f"b {b:g}", "b": b})
            else:
                mk = (lambda b_=b: render_stretch({"stretch_method": "ghs2", **s_extra, "contrast": b_}))
                img = mk()
                bc.append({"value": f"b {b:g}", "b": b, **judge(img, colour=True), "img": img, "make": mk})
            keep_best(bc)
        wb = best(bc)
        win = {**win, **{k: wb[k] for k in ("score", "zones", "clipped", "white", "feasible", "levels", "make")}, "img": image_of(wb)}
        tuned["contrast"] = wb["b"]
        decide("contrast", wb["b"], "zone structure", [brief(c) for c in bc], None,
               "GHS pass 2 local intensity b (ghsastro 3 - 5): the most structure shown over the faint / mid / bright zones")
    decide("stretch_method", method, "zone structure", [brief(c) for c in cands], None,
           f"{win['value']}: of every stretch tool at its published strengths, the one whose delivered picture shows the most of the linear data's "
           f"significant structure across the faint, mid and bright zones (TMQI structural fidelity per zone, geometric mean {win['score']:.4f}; "
           f"zones {win['zones']}), with no more than {CLIP_LIMIT * 100:.2f} % clipped or white pixels; among tools tied on structure (within {SCORE_TIE}) "
           f"the one keeping the most colour in the bright parts (median HSV saturation {win.get('chroma')}) - no white cores",
           after={"score": win["score"], "zones": win["zones"]})
    decide("stretch_boost", float(s_extra.get("stretch_boost", 0.0)), "zone structure", win["score"], None,
           "Statistical Stretch curves boost of the chosen stretch" if method == "statstretch" else "not used by the chosen stretch tool")
    if method == "ghs2":
        decide("ghs_d2", float(s_extra["ghs_d2"]), "zone structure", win["score"], None, "GHS pass 2 D of the chosen stretch")
    small = cov < pro.STAT_FILLING_COVERAGE
    decide("stretch", pro.SKY_TARGET, "object_frac", round(cov, 3), pro.SKY_TARGET,
           f"the background after the stretch is {pro.SKY_TARGET} (Brecher: 0.10 / 0.11 / 0.09 / 0.11 / 0.10 on five finished images); the target covers "
           f"{cov * 100:.0f} % of the frame" + (" (Statistical Stretch: small-target median)" if small else " (Statistical Stretch: its default median 0.25)"))
    decide("auto_stretch", True, "object_frac", round(cov, 3), None, "a frame-filling object takes the top of Brecher's background band (GHS)")

    # ---- 2. highlights ---------------------------------------------------------------------------------------------------------------
    tick("highlights")
    hc = []
    for h in HDR_LEVELS:
        if h == 0.0:
            hc.append({**win, "value": 0.0})
            continue
        try:
            def mk(h_=h):
                fh_ = F({"stretch_method": method, **s_extra, "hdr": h_})
                return fh_.highlights(fh_.stretch_prepared(prepared))
            img = mk()
            hc.append({"value": h, **judge(img, colour=True), "img": img, "make": mk})
            keep_best(hc)
        except Exception as e:                                         # noqa: BLE001
            from .util import Cancelled
            if isinstance(e, Cancelled):
                raise
            hc.append({"value": h, "feasible": False, "score": 0.0, "error": f"{type(e).__name__}: {str(e)[:160]}"})
    wh = best([c for c in hc if "error" not in c])
    hdr_value = float(wh["value"])
    decide("hdr", hdr_value, "zone structure", [brief(c) for c in hc], None,
           "highlight protection (the stretch tool's own: GHS HP < 1 / Statistical Stretch -hdr; Wavescale HDR for the Siril commands) at 0 / 0.5 / 1: "
           f"the level whose delivered picture keeps the most structure, bright zone {wh['zones']['bright'] if 'zones' in wh else '-'}",
           after={"score": wh.get("score"), "clipped": wh.get("clipped"), "white": wh.get("white")})
    s0 = image_of(wh)
    for c in cands + hc:                                               # free the candidates' full-size images
        c.pop("img", None)

    # ---- 3. black point and the sky's level ------------------------------------------------------------------------------------------
    bp, sky_med, sky_sig = black_point(s0)
    lv = levels_for(s0, bp)
    decide("black_point", round(bp, 5), "sky_L", {"median": round(sky_med, 5), "madn": float(f"{sky_sig:.3g}")}, None,
           f"sky median {sky_med:.4f} - {STF_SHADOWS} x MADN {sky_sig:.4g} (PixInsight STF / Siril autostretch shadows clipping), measured on the stretched starless, "
           f"but no deeper than leaves the sky at {pro.SKY_TARGET}")
    sky_to = round(sky_goal(max((sky_med - bp) / max(1.0 - bp, 1e-9), 0.02)), 4)
    decide("sky_levelling", True, "sky_L", round(sky_med, 4), pro.SKY_TARGET, f"after the black point the last step's midtones hold the sky at {sky_to}")
    decide("sky_level", sky_to, "sky_L", round(sky_med, 4), pro.SKY_TARGET, "Brecher's background level at most; a sky the stretch left darker stays (raising it whitens the subject), unless it misses the sky gate by a hair: then it goes just inside")
    decide("brightness", 0.0, "sky_L", None, None, "the midtones come from sky_levelling, not from the slider")
    decide("sky_median_guard", True, "sky_L", None, None, "keeps the sky inside its gate")

    # ---- 4. colour -------------------------------------------------------------------------------------------------------------------
    tick("colour")
    lum0 = finish.luminance(s0)
    mask, _ = pro.nebula_mask(lum0, pro._hist_stats(lum0)["mode"])
    mask_small = reduce(mask.astype(np.float32)) >= 0.5

    def sky_chroma(img_d: np.ndarray) -> dict:
        g = gates.compute(img_d)
        return {k: (g[k]["value"], g[k]["pass"]) for k in ("sky_chroma", "sky_chroma_quadrants") if k in g}

    def worst(v) -> float:
        return float(max(v.values())) if isinstance(v, dict) else float(v or 0.0)

    def sky_neutral(img_d: np.ndarray, ref: dict | None) -> tuple[bool, dict]:
        """The sky_chroma gates pass - or, where the picture failed one already before this step (a cast of the colour calibration, not of the
        step), the step leaves it no worse (+5 %)."""
        cur = sky_chroma(img_d)
        ok = all(pas or (ref is not None and k in ref and worst(v) <= 1.05 * worst(ref[k][0]) + 1e-6) for k, (v, pas) in cur.items())
        return ok, {k: v for k, (v, _) in cur.items()}

    sky_ref0 = sky_chroma(reduce(apply_levels(s0, lv)))

    def worst_sky(sky: dict) -> float:
        """The sky's largest cast relative to its gate (sky_chroma and sky_chroma_quadrants, each as value / limit)."""
        return max((worst(v) / float(gates.LIMITS[k]) for k, v in sky.items()), default=0.0)

    if dual:
        user_pal = str(p0.get("palette", "auto"))
        if user_pal in ("", "auto"):
            pc = []
            unleaked: dict = {}                                # {"linear", "s0"}: the starless without the Ha leak, for the palettes that take it out
            for pal in AUTO_PALETTES:
                for boost in (NBN_BOOSTS if pal == "nbn" else (1.0,)):
                    prm = {"palette": pal, "oiii_boost": boost, "scnr": 0.0, "synthetic_luminance": 0.0, "oiii_unmix": False}
                    try:
                        fp = F(prm)
                        if fp.leak_known() and not unleaked:
                            unleaked["linear"] = fp.remove_ha_leak(prepared)
                            unleaked["s0"] = render_stretch({**prm, "stretch_method": method, **s_extra, "hdr": hdr_value}, unleaked["linear"])
                        fp.leak_removed = fp.leak_known()
                        col_c = fp.colour(unleaked["s0"] if fp.leak_removed else s0)
                    except Exception as e:                             # noqa: BLE001
                        from .util import Cancelled
                        if isinstance(e, Cancelled):
                            raise
                        pc.append({"value": f"{pal}" + (f" boost {boost:g}" if pal == "nbn" else ""), "feasible": False, "score": 0.0, "error": str(e)[:160]})
                        continue
                    d = apply_levels(col_c, lv)
                    neutral, sky = sky_neutral(reduce(d), sky_ref0)
                    st = pro.level_stats(d)
                    pc.append({"value": f"{pal}" + (f" boost {boost:g}" if pal == "nbn" else ""), "palette": pal, "boost": boost,
                               "score": round(colourfulness(reduce(d), mask_small), 3), "sky": sky, "clipped": st["clipped"], "white": st["white"],
                               "feasible": neutral and not hdr_rule(st["clipped"], st["white"])})
            okp = [c for c in pc if "error" not in c]
            # the palette's colour must not tint the sky: where no palette leaves the sky inside its gates, only those within 5 % of the
            # least tinted one compete (the cast that remains is the data's, not the palette's choice)
            if okp and not any(c["feasible"] and all(_gate_pass(c["sky"], k) for k in c["sky"]) for c in okp):
                least = min(worst_sky(c["sky"]) for c in okp)
                for c in okp:
                    c["feasible"] = c["feasible"] and worst_sky(c["sky"]) <= 1.05 * least + 1e-6
            wp = max([c for c in okp if c["feasible"]] or okp, key=lambda c: c["score"])
            decide("palette", wp["palette"], "colourfulness", [{k: c.get(k) for k in ("value", "score", "sky", "feasible", "error")} for c in pc], None,
                   f"dual-band, palette auto: of the palettes that map the two recorded lines (Ha, OIII; no synthetic SII), the most colourful subject "
                   f"(Hasler & Suesstrunk 2003, M = {wp['score']:.1f}) with the sky inside the sky_chroma gates")
            decide("oiii_boost", float(wp["boost"]), "colourfulness", wp["score"], None, "NBN's OIII boost (with NBN only)" if wp["palette"] == "nbn" else "used by the normalised palettes only")
            decide("hubble_formula", "auto", None, None, None, "the palette script's preset for the chosen palette")
            if F({}).leak_known():                             # the steps from here on work on what the delivery will
                prepared, s0, leak_removed = unleaked["linear"], unleaked["s0"], True
            unleaked = {}
            decide("oiii_unmix", False, None, None, None, "the Ha-leak removal is the hoo_improved palette, chosen above when it won")
        else:
            decide("palette", user_pal, "settings", None, None, f"the palette {user_pal} was picked by the user and is kept")
            decide("oiii_boost", float(p0.get("oiii_boost", 1.0)), "settings", None, None, "the user's setting")
        # Ha as the lightness: the zone score of the lightness it makes
        lc_c = []
        for sl in SYNTH_LUM:
            col_c = F({"synthetic_luminance": sl, "scnr": 0.0}).colour(s0)
            c = judge(col_c, lv)
            lc_c.append({"value": sl, **{k: c[k] for k in ("score", "zones", "clipped", "white", "feasible")}})
        ws = best(lc_c)
        decide("synthetic_luminance", float(ws["value"]), "zone structure", lc_c, None,
               "share of the lightness taken from the Ha plane (Siril rgbcomp -lum): the one whose picture shows the most of the data's structure")
        pal_now = tuned["palette"]
        col = F({"scnr": 0.0}).colour(s0)
        if pal_now in pro.HA_GREEN_PALETTES:
            cast = green_cast(col, mask)
            scnr = SCNR_AMOUNT if cast > SCNR_CAST else 0.0
            decide("scnr", scnr, "green cast", round(cast, 4), SCNR_CAST,
                   f"{pal_now.upper()} puts Ha in green; median G - (R + B) / 2 over the subject {cast:+.3f}: " + (f"SCNR {SCNR_AMOUNT} (SW Skies 0.60-0.75)" if scnr else "no SCNR"))
            if scnr:
                col = F({}).colour(s0)
        else:
            decide("scnr", 0.0, "dual-band filter", None, None, "no SCNR on HOO-type palettes: the green is the OIII")
    else:
        cast = green_cast(s0, mask)
        scnr = SCNR_AMOUNT if cast > SCNR_CAST else 0.0
        decide("scnr", scnr, "green cast", round(cast, 4), SCNR_CAST,
               f"median G - (R + B) / 2 over the subject {cast:+.3f}: " + (f"a green cast, SCNR {SCNR_AMOUNT} (SW Skies 0.60-0.75)" if scnr else "no green cast, no SCNR (the colour calibration is kept)"))
        decide("palette", "natural", "broadband filter", None, None, "broadband: natural colour (the colour calibration)")
        decide("synthetic_luminance", float(p0.get("synthetic_luminance", 0.0)), None, None, None, "dual-band only")
        col = F({}).colour(s0)

    # ---- 5. local contrast -----------------------------------------------------------------------------------------------------------
    tick("local contrast")
    lcc = []
    for v in LC_LEVELS:
        mk = (lambda v_=v, col_=col: col_ if v_ == 0 else F({"local_contrast": v_}).local_contrast(col_))
        img = mk()
        c = judge(img, lv)
        lcc.append({"value": v, **{k: c[k] for k in ("score", "zones", "clipped", "white", "feasible")}, "img": img, "make": mk})
        keep_best(lcc)
    wl = best(lcc)
    decide("local_contrast", float(wl["value"]), "zone structure", [brief(c) for c in lcc], None,
           f"Siril clahe under the background mask (Brecher LHE; blend {pro.LC_STRENGTH * wl['value']:.2f}) at 0 .. {LC_LEVELS[-1]:g}: the most structure shown "
           f"over the zones without clipping (score {wl['score']:.4f})")
    col = image_of(wl)
    for c in lcc:
        c.pop("img", None)

    # ---- 6. noise reduction on a 1:1 crop (the export's denoiser) --------------------------------------------------------------------
    tick("noise reduction")
    y0, y1, x0, x1 = subject_crop(lum0, mask)
    crop_s = np.ascontiguousarray(s0[:, y0:y1, x0:x1])
    crop_lin = lum_lin[y0:y1, x0:x1]
    crop_zones = {k: v[y0:y1, x0:x1] for k, v in zones_full.items()}
    limit = float(gates.LIMITS["sky_pixel_noise"])

    def crop_noise(img: np.ndarray) -> float:
        lum = finish.luminance(apply_levels(img, lv))
        smk = gates.sky_mask(lum.astype(np.float32))
        return float(gates.pixel_noise(lum, smk)) if smk.sum() > 500 else float("nan")

    dnc, tool = [], None
    dn_crops: dict = {}
    for v in DN_LEVELS:
        f = F({"luminance_denoise": v, "chroma_denoise": NXT_DC}, external=True)
        try:
            out = f.denoise(crop_s)
        except Exception as e:                                         # noqa: BLE001
            from .util import Cancelled
            if isinstance(e, Cancelled):
                raise
            dnc.append({"value": v, "error": str(e)[:160]})
            break
        if f.denoiser is None:
            dnc.append({"value": v, "error": "no stretched-image denoiser could run (NXT / Cosmic Clarity / GraXpert)"})
            break
        tool = f.denoiser[0]
        n = crop_noise(out)
        dn_crops[v] = out
        dnc.append({"value": v, "sky_pixel_noise": round(n, 5), "pass": bool(n <= limit)})
    passing = [c for c in dnc if c.get("pass")]
    if passing:
        dn = passing[0]["value"]
        why = (f"{tool} on a {x1 - x0} x {y1 - y0} px 1:1 crop of the stretched starless (subject and sky): the gentlest strength whose delivered sky "
               f"noise is inside the sky_pixel_noise gate {limit} - a stronger pass would only remove structure")
    elif dn_crops:
        dn = max(dn_crops)
        why = (f"{tool}: no strength in {DN_LEVELS[0]:g} .. {DN_LEVELS[-1]:g} brought the crop's delivered sky inside the {limit} gate; the strongest stands and "
               "the export re-runs the tool harder while the delivered sky fails the gate")
    else:
        dn = float(p0.get("luminance_denoise", 0.8))
        why = "no stretched-image denoiser ran on the crop (" + (dnc[-1].get("error") if dnc else "not tried") + "); the setting is kept"
    decide("luminance_denoise", dn, "sky_pixel_noise", dnc, limit, why)
    decide("chroma_denoise", NXT_DC, None, None, None, "NoiseXTerminator colour denoise 0.95 (--dc; NXT manual: colour 90-100 %)")
    crop_dn = dn_crops.get(dn, crop_s)

    # ---- 7. sharpening on the denoised crop ------------------------------------------------------------------------------------------
    tick("sharpening")
    crop_col = F({}).colour(crop_dn)
    if tuned.get("local_contrast", 0) > 0:                            # the full frame's local-contrast change, cut to the crop
        full_noLC = F({}).colour(s0)[:, y0:y1, x0:x1]
        crop_col = np.clip(crop_col + (col[:, y0:y1, x0:x1] - full_noLC), 0, 1).astype(np.float32)
    shc = []
    n_unsharpened = crop_noise(crop_col)
    for v in SHARPEN_LEVELS:
        mk = (lambda v_=v: crop_col if v_ == 0 else F({"sharpen": v_}).sharpen(crop_col))
        img = mk()
        d = apply_levels(img, lv)
        z = zone_fidelity(crop_lin, finish.luminance(d), crop_zones)
        n = crop_noise(img)
        st = pro.level_stats(d)
        shc.append({"value": v, "score": z["score"], "zones": {k: z[k] for k in ("faint", "mid", "bright")}, "sky_pixel_noise": round(n, 5),
                    "clipped": st["clipped"], "white": st["white"],
                    "feasible": (not np.isfinite(n) or n <= max(limit, n_unsharpened)) and not hdr_rule(st["clipped"], st["white"]), "img": img, "make": mk})
        keep_best(shc)
    wsh = best(shc)
    decide("sharpen", float(wsh["value"]), "zone structure", [brief(c) | {"sky_pixel_noise": c["sky_pixel_noise"]} for c in shc], None,
           "Siril unsharp under the subject mask, after the noise reduction, on the 1:1 crop: the most structure shown over the zones with the sky noise "
           f"not raised past the sky_pixel_noise gate {limit} (score {wsh['score']:.4f})")
    crop_sh = image_of(wsh)
    for c in shc:
        c.pop("img", None)

    # ---- 8. saturation ---------------------------------------------------------------------------------------------------------------
    tick("saturation")
    g0 = gamut_fraction(col, mask)
    lab_crop_mask = mask[y0:y1, x0:x1]

    def chroma_noise(img: np.ndarray) -> float:
        """The subject's colour noise on the denoised crop: Immerkaer sigma of CIELAB a* and b*, combined (Delta E units)."""
        from .lab.objectives import immerkaer_sigma
        lab = cv2.cvtColor(np.ascontiguousarray(np.moveaxis(np.clip(apply_levels(img, lv), 0, 1), 0, -1), np.float32), cv2.COLOR_RGB2Lab)
        sel = lab_crop_mask
        if sel.sum() < 2000:
            return float(np.hypot(immerkaer_sigma(lab[..., 1]), immerkaer_sigma(lab[..., 2])))
        ys, xs = np.where(sel)
        a = lab[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        return float(np.hypot(immerkaer_sigma(a[..., 1]), immerkaer_sigma(a[..., 2])))

    cn0 = chroma_noise(crop_sh)
    sky_ref1 = sky_chroma(reduce(apply_levels(col, lv)))
    score_sat0 = judge(col, lv)["score"]
    sat_runs: dict = {}

    def sat_ok(k: float) -> bool:
        out = F({"saturation": k}).saturation(col)
        d = apply_levels(out, lv)
        st = pro.level_stats(d)
        g = gamut_fraction(out, mask) - g0
        neutral, sky = sky_neutral(reduce(d), sky_ref1)
        cn = chroma_noise(F({"saturation": k}).saturation(crop_sh))
        z = zone_fidelity(lin_small, finish.luminance(reduce(d)), zones_small)["score"]
        sat_runs[round(k, 4)] = {"gamut": round(g, 6), "clipped": st["clipped"], "white": st["white"], "sky": sky, "chroma_noise": round(cn, 3), "score": z}
        return g <= CLIP_LIMIT and not hdr_rule(st["clipped"], st["white"]) and neutral and cn <= max(JND_DE, cn0) and z >= score_sat0 * (1.0 - SAT_LOSS)

    # the finisher reads the setting relative to the data after HyperMetric Stretch, and for the remapped palettes after any stretch
    own_relative = method == "hms" or (dual and F({}).palette_name() in pro.REMAPPED_PALETTES)
    own = gates.own_colour(prepared) if own_relative else None
    if own_relative:
        # HyperMetric Stretch keeps the channel ratios and the finisher reads the setting relative to the data: 1 is the subject's own linear colour, a
        # measured target, so nothing is searched ("the largest that passes" is the loudest picture, not the truest)
        k_sat = 1.0
        decide("saturation", k_sat, "own colour", None if own is None else {"own_saturation": round(own["sat"], 4), "significance": own["snr"]}, None,
               "the subject as colourful as its own linear light over the sky, and with a remapped palette as the palette's own light over the sky")
        fs = F({"saturation": k_sat})
        fs.info["own_colour_scale"] = own["scale"] if own else None
        fs.info["own_saturation"] = own["sat"] if own and own["significant"] else None
        col = fs.saturation(col)
    else:
        k_sat, _ok = largest_passing(1.0, pro.SAT_FACTOR_MAX, sat_ok)
        k_sat = round(k_sat, 3)
        decide("saturation", k_sat, "subject gamut / colour noise", {"gamut_before": round(g0, 6), "chroma_noise_before": round(cn0, 3), **dict(sorted(sat_runs.items()))},
               JND_DE, f"the largest factor in 1 .. {pro.SAT_FACTOR_MAX:g} for the GHS saturation stretch (Siril ght -sat) that pushes no more than {CLIP_LIMIT * 100:.2f} % of the "
               f"subject to the gamut boundary, keeps the sky neutral (sky_chroma gates) and keeps the subject's colour noise on the denoised 1:1 crop below the "
               f"CIELAB just-noticeable difference {JND_DE} (Sharma 2003) and costs no more than {SAT_LOSS * 100:g} % of the structure shown (zone score); bisection, {len(sat_runs)} trials")
        col = F({"saturation": k_sat}).saturation(col)

    # ---- 9. stars --------------------------------------------------------------------------------------------------------------------
    tick("stars")
    p1 = {**p0, **tuned}
    star_info = _star_density(layers, session)
    cls_stars = "none"
    if star_info is not None:
        cls_stars = f"{star_info['per_megapixel']:.0f} per MP"
        _stars(layers, work, dual, p1, tuned, steps, decide, col, bp, star_info, checkpoint)
        # halos: the blue-purple excess of the rings round the bright stars in the delivered picture
        hcands = []
        fh = pro.Finisher(work, layers.header, {**p0, **tuned, "halo_suppress": 0.0}, dual, external=False, checkpoint=checkpoint, keep_pictures=False)
        st_layer = fh.stars(layers.stars)
        comp0 = fh.recombine(col, st_layer)
        ring = _star_rings(layers.stars)
        ex0 = _ring_blue_excess(apply_levels(comp0, lv), ring)
        hcands.append({"value": 0.0, "blue_excess": ex0})
        hv = 0.0
        if ex0 is not None and ex0 > JND_DE:
            for h in HALO_LEVELS:
                fx = pro.Finisher(work, layers.header, {**p0, **tuned, "halo_suppress": h}, dual, external=False, checkpoint=checkpoint, keep_pictures=False)
                ex = _ring_blue_excess(apply_levels(fx.halos(comp0), lv), ring)
                hcands.append({"value": h, "blue_excess": ex})
                hv = h
                if ex is None or ex <= JND_DE:
                    break
        decide("halo_suppress", hv, "star-ring blue excess", hcands, JND_DE,
               "Siril unpurple with a star mask: the gentlest amount that takes the rings' blue-purple excess over the sky (CIELAB -b*, +a* toward purple) "
               f"below one just-noticeable difference ({JND_DE}); none when the rings are already neutral")
    else:
        decide("star_reduction", p0["star_reduction"], "star_frac", None, None, "no separate star layer: the stars stay in the image")

    # ---- 10. grade -------------------------------------------------------------------------------------------------------------------
    tick("grade")
    gcands = []
    for g in GRADE_CONTRASTS:
        img = col if g == 0 else finish.color_grade(col, {**p0, **tuned, **finish.GRADE_NEUTRAL, "grade_amount": 1.0, "grade_contrast": g})
        c = judge(img, lv)
        gcands.append({"value": g, **{k: c[k] for k in ("score", "zones", "clipped", "white", "feasible")}})
    wg = best(gcands)
    decide("grade_contrast", float(wg["value"]), "zone structure", gcands, None, "the object's S-curve (pivot at its median): the most structure shown over the zones")
    for k, v in finish.GRADE_NEUTRAL.items():
        if k != "grade_contrast":
            decide(k, v, None, None, None, "neutral: the white balance is the colour calibration's and the palette's; a hue or temperature shift is a style choice, not a measurement")
    decide("grade_amount", 1.0, None, None, None, "the grade at full strength (only the S-curve above is set)")

    # ---- report ----------------------------------------------------------------------------------------------------------------------
    tick("final measurements")
    tuned_full = {**p0, **tuned}
    cls = ("dual-band " if dual else "broadband ") + ("nebula" if 0.0 < cov < 0.8 else "field")
    report = {
        "reference": "every control rendered through the export's chain and chosen on this image: the most structure shown in the faint / mid / bright zones "
                     "(TMQI structural fidelity) within the finishing gates; no reference images",
        "class": cls, "nearest": None, "seconds": round(time.time() - t0, 1), "steps": steps,
        "zone_edges_linear": [float(f"{e:.6g}") for e in zone_edges], "crop": [int(x0), int(y0), int(x1), int(y1)],
        "coverage": round(cov, 4), "snr": round(snr, 2), "star_field": cls_stars, "created": datetime.now().isoformat(timespec="seconds"),
        "summary": f"{cls}: {tuned_full['stretch_method']}" + (f" boost {tuned_full['stretch_boost']:g}" if tuned_full["stretch_method"] == "statstretch" else "")
                   + f", hdr {tuned_full['hdr']:g}, local contrast {tuned_full['local_contrast']:g}, NXT {tuned_full['luminance_denoise']:g}, sharpen {tuned_full['sharpen']:g}, "
                   f"saturation {tuned_full['saturation']:g}" + (f", palette {tuned_full['palette']}" if dual else ""),
    }
    result = {"params": tuned_full, "report": report}
    _save_json(os.path.join(session, "autofinish.json"), result)
    return result


def _gate_pass(sky: dict, k: str) -> bool:
    v = sky[k]
    return (float(max(v.values())) if isinstance(v, dict) else float(v or 0.0)) <= float(gates.LIMITS[k])


def _star_rings(stars_lin: np.ndarray) -> np.ndarray | None:
    """The rings (2 - 6 px outside the core) round the stars of the linear star layer above 20 sigma."""
    lum = finish.luminance(stars_lin)
    noise = finish.lower_half_sigma(finish.sample(lum)) or 1e-6
    core = (lum > 20.0 * noise).astype(np.uint8)
    if core.sum() < 20:
        return None
    k = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    inner, outer = cv2.dilate(core, k(2)), cv2.dilate(core, k(6))
    ring = (outer > 0) & (inner == 0)
    return ring if ring.sum() > 200 else None


def _ring_blue_excess(img_d: np.ndarray, ring: np.ndarray | None) -> float | None:
    """How far the star rings lean blue-purple against the sky, in CIELAB units: median(-b*) + max(median(a*), 0) of the rings minus the sky's."""
    if ring is None:
        return None
    lab = cv2.cvtColor(np.ascontiguousarray(np.moveaxis(np.clip(img_d, 0, 1), 0, -1), np.float32), cv2.COLOR_RGB2Lab)
    sm = gates.sky_mask(finish.luminance(img_d)) & ~ring
    if sm.sum() < 500:
        return None
    a, b = lab[..., 1], lab[..., 2]
    da = float(np.median(a[ring]) - np.median(a[sm]))
    db = float(np.median(b[ring]) - np.median(b[sm]))
    return round(max(-db, 0.0) + max(da, 0.0) if db < 0 else 0.0, 3)


def _stars(layers, work, dual, p1, tuned, steps, decide, col, bp, star_info, checkpoint) -> None:
    """Star stretch, colour boost, colour preservation and reduction by the three star gates on the recombined picture (stars_coloured,
    stars_physical, stars_count) and the clipping gates - the smallest intervention that passes."""
    red = STAR_REDUCTIONS[0]
    decide("star_reduction", red, "star_frac", star_info["per_megapixel"], None,
           f"the strongest published reduction {red} (DSA star reduction value {0.5 * (1 - red):.2f}), lowered through {' / '.join(f'{c:g}' for c in STAR_REDUCTIONS[1:])} "
           "until the picture's star count falls no more than 18 % below the linear layer's (FINISH-SPEC gate: within 20 %)")
    amount_st, clip_st = pro.STAR_STRETCH, 0.0
    for amount_st in STAR_STRETCHES:
        sf = pro.Finisher(work, layers.header, {**p1, "star_saturation": 1.0, "star_intensity": 1.0, "star_stretch": amount_st}, dual, external=False, checkpoint=checkpoint,
                          keep_pictures=False)
        st = sf.stars(layers.stars)
        clip_st = float((delivered(sf.recombine(col, st), bp).max(0) >= 0.995).mean())
        if clip_st <= CLIP_LIMIT:
            break
    p1["star_stretch"] = amount_st
    sm = layers.starnet.get("stars") or {}
    sky_n = float(sm.get("sky_noise") or 2e-5)

    def star_colour(prm):
        fb = pro.Finisher(work, layers.header, prm, dual, external=False, checkpoint=checkpoint, keep_pictures=False)
        st_x = fb.stars(layers.stars)
        full = delivered(fb.halos(fb.recombine(col, st_x)), bp)
        lvl = float(pro.mtf_balance(pro.star_stretch_m(float(prm.get("star_stretch", amount_st))), 5.0 * sky_n))
        g_ = gates.compute(full, starless=delivered(col, bp), linear_stars=layers.stars, linear_noise=sky_n, star_level=lvl, linear_base=layers.base, remapped=dual and fb.palette_name() in pro.REMAPPED_PALETTES)
        unclipped = g_["clipped"]["pass"] and g_["white"]["pass"]
        return st_x, {"saturation": g_["stars_coloured"]["value"], "off_locus": g_["stars_physical"]["value"], "clipped": g_["clipped"]["value"],
                      "ok": unclipped and all(g_[k]["pass"] for k in ("stars_coloured", "stars_physical", "stars_count")),
                      "physical": unclipped and g_["stars_physical"]["pass"] and g_["stars_count"]["pass"]}

    amounts = [a_ for a_ in STAR_STRETCHES if a_ <= amount_st]
    cands = [(am, bo, 0.0) for am in amounts for bo in STAR_BOOSTS] + [(am, bo, cp) for cp in (0.25, 0.5, 0.75, 1.0) for am in amounts for bo in STAR_BOOSTS]
    chosen, best_phys = None, None
    for am, bo, cp in cands:
        st_x, ms_x = star_colour({**p1, "star_stretch": am, "star_saturation": bo, "star_intensity": 1.0, "star_color_preservation": cp})
        if ms_x["physical"] and (best_phys is None or (ms_x["saturation"] or 0.0) > (best_phys[4]["saturation"] or 0.0)):
            best_phys = (am, bo, cp, st_x, ms_x)
        if ms_x["ok"]:
            chosen = (am, bo, cp, st_x, ms_x)
            break
    am, boost, cp, st, ms = chosen or best_phys or (amount_st, STAR_BOOSTS[0], 0.0, *star_colour({**p1, "star_saturation": STAR_BOOSTS[0], "star_intensity": 1.0}))
    decide("star_stretch", am, "star_C", ms["saturation"], STAR_COLOUR_MIN,
           f"Seti Astro Star Stretch amount {am:g} (documented range 0 - 8, from its default 5 down): the largest amount whose stars screened over the picture "
           f"leave no more than {CLIP_LIMIT * 100:.2f} % clipped pixels (clipping-safe {amount_st:g}) and pass the star gates")
    p1["star_stretch"] = am
    level = float(pro.mtf_balance(pro.star_stretch_m(p1["star_stretch"]), 5.0 * sky_n))
    decide("star_saturation", boost, "star_C", ms["saturation"], STAR_COLOUR_MIN,
           f"Seti colour boost {boost} with colour preservation {cp}: the smallest intervention whose stars, in the recombined picture, pass the star gates "
           f"(colour {ms['saturation']} >= {STAR_COLOUR_MIN}, off the blackbody locus {ms.get('off_locus')}, the linear stars kept)"
           + ("" if chosen else " - none passed all three: the most coloured of the physically coloured"))
    decide("star_color_preservation", cp, "star_C", ms["saturation"], STAR_COLOUR_MIN, "with the colour boost above")
    p1.update(star_saturation=boost, star_color_preservation=cp)
    lin_n = (layers.starnet.get("stars") or {}).get("count")
    if lin_n:
        for cand in STAR_REDUCTIONS:
            rc = pro.Finisher(work, layers.header, {**p1, "star_reduction": cand}, dual, external=False, checkpoint=checkpoint, keep_pictures=False)
            full = delivered(rc.halos(rc.recombine(col, st)), bp)
            sc = gates.compute(full, starless=delivered(col, bp), linear_stars=layers.stars, linear_noise=sky_n, star_level=level)["stars_count"]["value"]
            dev = float(sc.get("deviation") or 0.0) if isinstance(sc, dict) else 0.0
            tuned["star_reduction"] = cand
            steps[[x["step"] for x in steps].index("star_reduction")].update({"to": cand, "after": {"stars_count": sc, "deviation": round(dev, 3)}})
            if dev <= 0.18:
                break
    decide("star_intensity", 1.0, "star_frac", star_info["per_megapixel"], None, "stars as stretched (the screen blend and the reduction value set their weight)")


def _snr(session: str, lum_lin: np.ndarray) -> float:
    """The object's per-pixel signal-to-noise as the restore stage measured it on the stack (before any denoiser); measured on the given luminance when it did not record it."""
    from .post import _load_json
    v = _load_json(os.path.join(session, "restore_meta.json")).get("snr")
    if v:
        return float(v)
    e = finish.EDGE_CROP
    return finish.object_snr(lum_lin[e:-e, e:-e] if min(lum_lin.shape) > 8 * e else lum_lin)


def _star_density(layers, session: str) -> dict | None:
    """Stars per megapixel of the full frame: from the removal's own measurement, else from the star layer."""
    from .post import _load_json
    if layers.stars is None:
        return None
    sm = _load_json(os.path.join(session, "starnet_meta.json")).get("stars")
    if sm and sm.get("per_megapixel") is not None:
        return {"count": sm["count"], "per_megapixel": float(sm["per_megapixel"])}
    noise = finish.lower_half_sigma(finish.sample(finish.luminance(layers.base)))
    n, per = finish.count_stars(layers.stars, noise)
    return {"count": n, "per_megapixel": per}
