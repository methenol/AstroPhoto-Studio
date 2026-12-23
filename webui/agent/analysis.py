"""Numerical analysis for the agent: histograms, what a step changed, stars across the field, the background, and the
finished picture's quality gates.  Each returns numbers (for the model to reason with) and, where a picture says more
than numbers, a diagnostic image (plots drawn with OpenCV: no plotting library in the image).

All inputs are display-oriented (C, H, W) float32 arrays in [0, 1] units from ``imaging.load``.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from .imaging import _round, _sky_mask

COLORS = {"R": (235, 80, 80), "G": (80, 210, 90), "B": (90, 140, 255), "L": (220, 220, 220)}


def _lum(a: np.ndarray) -> np.ndarray:
    return a.mean(axis=0) if a.shape[0] == 3 else a[0]


def _sample(a: np.ndarray, max_px: int = 6_000_000) -> np.ndarray:
    step = max(1, int(math.sqrt(a.shape[1] * a.shape[2] / max_px)))
    return a[:, ::step, ::step]


def _canvas(w: int, h: int) -> np.ndarray:
    c = np.zeros((h, w, 3), np.uint8)
    c[:] = (18, 22, 30)
    return c


def _text(img, s, xy, scale=0.5, color=(220, 220, 220)):
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def _jpeg(rgb: np.ndarray, q: int = 90) -> bytes:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
    return buf.tobytes()


# ----------------------------------------------------------------------------------------------- histogram

def histogram(a: np.ndarray, log_y: bool = True, bins: int = 512) -> tuple[dict, bytes]:
    s = _sample(a)
    names = ("R", "G", "B") if s.shape[0] == 3 else ("L",)
    lo = min(0.0, float(s.min()))
    hi = max(1.0, float(np.percentile(s, 99.999)))
    out: dict = {"range_plotted": [round(lo, 4), round(hi, 4)], "channels": {}}
    W, H, pad = 1100, 420, 40
    img = _canvas(W, H)
    for c, n in enumerate(names):
        v = s[c].ravel()
        h, edges = np.histogram(v, bins=bins, range=(lo, hi))
        peak = int(np.argmax(h[1:-1])) + 1 if bins > 2 else 0
        mode = float((edges[peak] + edges[peak + 1]) / 2)
        pct = np.percentile(v, [0.1, 1, 5, 25, 50, 75, 95, 99, 99.9])
        # the main peak's width: where the histogram falls to half of the peak on either side
        half = h[peak] / 2
        left = peak
        while left > 0 and h[left] > half:
            left -= 1
        right = peak
        while right < bins - 1 and h[right] > half:
            right += 1
        out["channels"][n] = {
            "percentiles": {k: _round(x) for k, x in zip(("p0.1", "p1", "p5", "p25", "p50", "p75", "p95", "p99", "p99.9"), pct)},
            "peak (histogram mode)": _round(mode), "peak_width_fwhm": _round(float(edges[right] - edges[left])),
            "at_or_below_0_pct": _round(100.0 * float((v <= 0).mean()), 3), "at_or_above_0.999_pct": _round(100.0 * float((v >= 0.999).mean()), 3),
            "shadows_lt_0.1_pct": _round(100.0 * float((v < 0.1).mean()), 1), "highlights_gt_0.9_pct": _round(100.0 * float((v > 0.9).mean()), 2),
        }
        y = np.log1p(h.astype(np.float64)) if log_y else h.astype(np.float64)
        y = y / max(y.max(), 1e-9)
        pts = np.stack([pad + np.arange(bins) * (W - 2 * pad) / (bins - 1), H - pad - y * (H - 2 * pad)], -1).astype(np.int32)
        cv2.polylines(img, [pts], False, COLORS[n], 1, cv2.LINE_AA)
    for k in range(11):
        x = int(pad + k * (W - 2 * pad) / 10)
        cv2.line(img, (x, H - pad), (x, H - pad + 5), (120, 120, 120), 1)
        _text(img, f"{lo + k * (hi - lo) / 10:.2f}", (x - 14, H - pad + 20), 0.4, (150, 150, 150))
    cv2.rectangle(img, (pad, pad), (W - pad, H - pad), (70, 75, 90), 1)
    _text(img, f"histogram ({'log' if log_y else 'linear'} counts); peak = sky background, right tail = stars / object", (pad, 25))
    ch = out["channels"]
    if len(names) == 3:
        peaks = [ch[n]["peak (histogram mode)"] or 0 for n in names]
        out["peak_spread_between_channels"] = _round(max(peaks) - min(peaks))
        out["note"] = ("channel peaks aligned (neutral sky)" if out["peak_spread_between_channels"] <= 0.01 * max(max(peaks), 0.05)
                       else "the channel peaks differ: the sky has a colour cast")
    return out, _jpeg(img)


# ----------------------------------------------------------------------------------------------- stars

def _detect(lum: np.ndarray, thresh: float = 5.0, max_objs: int = 6000):
    import sep
    data = np.ascontiguousarray(lum, dtype=np.float64)
    bkg = sep.Background(data, bw=64, bh=64)
    d = data - bkg.back()
    sep.set_extract_pixstack(5_000_000)
    objs = sep.extract(d, thresh, err=bkg.globalrms, minarea=5, deblend_cont=0.005)
    ok = (objs["b"] > 0.3) & (objs["a"] < 30) & (objs["flag"] < 4)
    objs = objs[ok]
    objs = objs[np.argsort(-objs["flux"])][:max_objs]
    return objs, bkg, d


def _aperture(a: np.ndarray, x: np.ndarray, y: np.ndarray, r: float, r_in: float, r_out: float) -> np.ndarray:
    """Aperture flux above the local annulus median, per channel: (C, N)."""
    import sep
    out = []
    for c in range(a.shape[0]):
        p = np.ascontiguousarray(a[c], dtype=np.float64)
        flux, _, _ = sep.sum_circle(p, x, y, r, bkgann=(r_in, r_out), subpix=1)
        out.append(flux)
    return np.array(out)


def star_analysis(a: np.ndarray) -> tuple[dict, bytes | None]:
    lum = _lum(a)
    try:
        objs, bkg, d = _detect(lum)
    except Exception as e:                                       # noqa: BLE001
        return {"error": f"star detection failed: {e}"}, None
    H, W = lum.shape
    if len(objs) < 5:
        return {"count": int(len(objs)), "note": "too few stars to analyse"}, None
    fwhm = 2.0 * np.sqrt(np.log(2) * (objs["a"] ** 2 + objs["b"] ** 2))
    elong = objs["a"] / np.maximum(objs["b"], 1e-6)
    sat = (lum[objs["y"].astype(int).clip(0, H - 1), objs["x"].astype(int).clip(0, W - 1)] >= 0.98)
    # the field in 3 x 3 cells
    grid = []
    for i in range(3):
        row = []
        for j in range(3):
            sel = (objs["x"] >= j * W / 3) & (objs["x"] < (j + 1) * W / 3) & (objs["y"] >= i * H / 3) & (objs["y"] < (i + 1) * H / 3) & ~sat
            row.append({"n": int(sel.sum()), "fwhm": _round(float(np.median(fwhm[sel])), 2) if sel.sum() >= 3 else None,
                        "elong": _round(float(np.median(elong[sel])), 3) if sel.sum() >= 3 else None,
                        "angle_deg": _round(float(np.degrees(np.median(objs["theta"][sel]))), 1) if sel.sum() >= 3 else None})
        grid.append(row)
    out: dict = {"count": int(len(objs)), "saturated": int(sat.sum()),
                 "fwhm_px_median": _round(float(np.median(fwhm[~sat])), 2), "elongation_median": _round(float(np.median(elong[~sat])), 3),
                 "grid_3x3 (rows top to bottom)": grid}
    cells = [c for r in grid for c in r if c["fwhm"]]
    if len(cells) >= 5:
        f = [c["fwhm"] for c in cells]
        e = [c["elong"] for c in cells]
        centre = grid[1][1]
        corners = [grid[0][0], grid[0][2], grid[2][0], grid[2][2]]
        cf = [c["fwhm"] for c in corners if c["fwhm"]]
        out["field_uniformity"] = {"fwhm_range": [min(f), max(f)], "elongation_range": [min(e), max(e)],
                                   "corners_vs_centre_fwhm": _round(float(np.mean(cf)) / centre["fwhm"], 2) if cf and centre["fwhm"] else None,
                                   "note": "corners >> centre: field curvature / tilt; one side worse: tilt; elongation everywhere at one angle: tracking / wind"}
    # colour of the stars (aperture photometry above the local sky), unsaturated, bright enough
    if a.shape[0] == 3:
        good = ~sat & (objs["flux"] > 0)
        gi = np.nonzero(good)[0][:600]
        if len(gi) >= 10:
            r = np.clip(np.median(fwhm[gi]) * 1.5, 2, 12)
            f = _aperture(a, objs["x"][gi], objs["y"][gi], r, r * 2, r * 3)
            okf = (f > 0).all(axis=0)
            f = f[:, okf]
            if f.shape[1] >= 10:
                rb = f[0] / f[2]
                g_mid = (f[1] >= np.minimum(f[0], f[2]) * 0.95) & (f[1] <= np.maximum(f[0], f[2]) * 1.05)
                spread = (f.max(0) - f.min(0)) / f.max(0)
                out["star_colour"] = {"measured": int(f.shape[1]), "R_over_B_median": _round(float(np.median(rb)), 3),
                                      "R_over_B_p10_p90": [_round(float(np.percentile(rb, 10)), 3), _round(float(np.percentile(rb, 90)), 3)],
                                      "colourfulness_median": _round(float(np.median(spread)), 3),
                                      "off_blackbody_locus_pct": _round(100.0 * float(1 - g_mid.mean()), 1),
                                      "note": "R/B spread p10-p90 wide = varied natural star colours; colourfulness < 0.1 = washed-out white stars; "
                                              "off-locus (green above or below both R and B) > ~10 % = chroma noise or a hue shift"}
    # mean radial profile of bright unsaturated stars: rings (over-deconvolution, gradient moats) and halos
    sel = np.nonzero(~sat)[0][:200]
    if len(sel) >= 8:
        R = 24
        prof = np.zeros(R)
        cnt = 0
        for k in sel:
            x0, y0 = int(round(objs["x"][k])), int(round(objs["y"][k]))
            if x0 < R or y0 < R or x0 >= W - R or y0 >= H - R:
                continue
            win = d[y0 - R:y0 + R + 1, x0 - R:x0 + R + 1]
            yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
            rr = np.hypot(xx, yy).astype(int)
            pk = win[R, R]
            if pk <= 0:
                continue
            p = np.array([np.median(win[rr == r]) for r in range(R)]) / pk
            prof += p
            cnt += 1
        if cnt:
            prof /= cnt
            mf = float(np.median(fwhm[sel]))
            ring = prof[int(max(2, 1.2 * mf)):int(min(R, 5 * mf)) or R]
            out["radial_profile"] = {"stars": cnt, "profile_normalised_r0_to_23": [_round(x, 4) for x in prof],
                                     "deepest_dip_below_sky": _round(float(ring.min()) if len(ring) else None, 4),
                                     "note": "values are (median at radius r - local sky) / peak; a clearly negative dip right outside the star "
                                             "(below ~ -0.01) is a dark ring (over-deconvolution or an over-subtracted background); a slow tail "
                                             "above 0.02 at r 10-20 is a halo"}
    # diagnostic image: FWHM map over the field
    img = _canvas(900, int(900 * H / W) + 40)
    sc = 900 / W
    for k in range(min(len(objs), 1500)):
        if sat[k]:
            continue
        x, y = int(objs["x"][k] * sc), int(objs["y"][k] * sc) + 40
        e = float(elong[k])
        col = (int(min(255, 80 + 175 * min(1, (fwhm[k] / max(out["fwhm_px_median"] or 1, 1e-3) - 0.5)))), 200, 120) if e < 1.25 else (255, 90, 90)
        cv2.ellipse(img, (x, y), (max(1, int(objs["a"][k] * 1.5)), max(1, int(objs["b"][k] * 1.5))), float(np.degrees(objs["theta"][k])), 0, 360, col, 1)
    _text(img, "stars: ellipse = shape (x1.5), red = elongation > 1.25, brighter green = larger FWHM", (8, 25))
    return out, _jpeg(img)


# ----------------------------------------------------------------------------------------------- what a step changed

def _star_fluxes(a: np.ndarray, la: np.ndarray, objs, r: float) -> np.ndarray:
    """(C, N) aperture fluxes above the local annulus, per channel (the luminance when mono)."""
    return _aperture(a, objs["x"], objs["y"], r, r * 1.8, r * 2.8) if a.shape[0] == 3 else _aperture(la[None], objs["x"], objs["y"], r, r * 1.8, r * 2.8)


def diff(a: np.ndarray, b: np.ndarray, match_colour: str = "auto") -> tuple[dict, bytes]:
    """b relative to a (same grid): levels, noise, large-scale signal removed or added, star photometry and size.

    A colour calibration between a and b (SPCC / white balance: one gain per channel) changes every channel's flux by design
    and would read as signal lost or added; ``match_colour`` auto takes out the RELATIVE per-channel gains measured on the
    stars (each channel divided by its gain over the mean gain, the sky offset kept), so the overall flux change and the
    structure change stay measurable.  off: compare as they are."""
    resized = False
    if a.shape[1:] != b.shape[1:]:
        b = np.stack([cv2.resize(b[c], (a.shape[2], a.shape[1]), interpolation=cv2.INTER_AREA) for c in range(b.shape[0])])
        resized = True
    if a.shape[0] != b.shape[0]:
        a = np.repeat(a[:1], 3, 0) if a.shape[0] == 1 else a
        b = np.repeat(b[:1], 3, 0) if b.shape[0] == 1 else b
    out: dict = {"resized_b_to_a": resized}
    la = _lum(a)
    H, W = la.shape
    objs, r, fw = None, None, None
    try:
        objs, _, _ = _detect(la, 8.0, 800)
        sat = la[objs["y"].astype(int).clip(0, H - 1), objs["x"].astype(int).clip(0, W - 1)] >= 0.98
        objs = objs[~sat][:400]
        if len(objs) >= 10:
            fw = float(np.median(2.0 * np.sqrt(np.log(2) * (objs["a"] ** 2 + objs["b"] ** 2))))
            r = float(np.clip(fw * 2.0, 3, 14))
        else:
            objs = None
    except Exception as e:                                       # noqa: BLE001
        out["stars"] = {"error": str(e)}
    # colour calibration between the two: relative per-channel gains from the stars
    if objs is not None and a.shape[0] == 3 and match_colour != "off":
        ca, cb = _star_fluxes(a, la, objs, r), _star_fluxes(b, _lum(b), objs, r)
        g = np.array([float(np.median(cb[c][ca[c] > 0] / ca[c][ca[c] > 0])) for c in range(3)])
        rel = g / g.mean()
        out["per_channel_star_gain"] = {n: _round(float(x), 3) for n, x in zip("RGB", g)}
        if np.all(np.isfinite(rel)) and np.max(np.abs(rel - 1)) > 0.05:
            sky_b = [float(np.median(b[c][::4, ::4])) for c in range(3)]
            b = np.stack([(b[c] - sky_b[c]) / np.float32(rel[c]) + sky_b[c] for c in range(3)]).astype(np.float32)
            out["colour_calibration_change"] = {"relative_gains_removed": {n: _round(float(x), 3) for n, x in zip("RGB", rel)},
                                                "mean_gain": _round(float(g.mean()), 3),
                                                "note": "b's channels were rebalanced to a's colour before comparing (a white balance / SPCC between "
                                                        "the two). Such a calibration also scales all stars by its mean gain, so the star flux ratio "
                                                        "below includes it: judge star photometry between steps without a colour calibration in between"}
    lb = _lum(b)
    step = max(1, int(math.sqrt(la.size / 6_000_000)))
    _, meda, siga = _sky_mask(la[::step, ::step])
    _, medb, sigb = _sky_mask(lb[::step, ::step])
    out["sky_level"] = {"a": _round(meda), "b": _round(medb)}
    out["sky_noise"] = {"a": _round(siga), "b": _round(sigb), "ratio_b_over_a": _round(sigb / siga if siga else None, 3)}
    dl = (lb - la).astype(np.float32)
    size = (max(32, dl.shape[1] // 16), max(32, dl.shape[0] // 16))

    def smooth(x):
        # 16x binning, then medians (stars are points at this scale: the medians drop them), then a light blur
        y = cv2.resize(np.ascontiguousarray(x, dtype=np.float32), size, interpolation=cv2.INTER_AREA)
        y = cv2.medianBlur(cv2.medianBlur(y, 5), 5)
        return cv2.GaussianBlur(y, (0, 0), 2)
    large = smooth(lb) - smooth(la)
    struct = smooth(la)
    s_hp = struct - cv2.GaussianBlur(struct, (0, 0), 12)
    l_hp = large - cv2.GaussianBlur(large, (0, 0), 12)
    corr = float(np.corrcoef(s_hp.ravel(), l_hp.ravel())[0, 1]) if s_hp.std() > 0 and l_hp.std() > 0 else 0.0
    out["large_scale_change"] = {"span": _round(float(large.max() - large.min())),
                                 "in_sky_noise_sigmas": _round(float(large.max() - large.min()) / siga if siga else None, 1),
                                 "structured_part_in_sky_noise_sigmas": _round(float(l_hp.std()) / siga if siga else None, 2),
                                 "correlation_with_image_structure": _round(corr, 3),
                                 "note": "a step that only removes a gradient changes the image smoothly (low correlation with the object's structure, "
                                         "small structured part); a strongly negative correlation with a structured part above ~1 sigma means b lost "
                                         "the object's own extended light (nebula / galaxy halo eaten); strongly positive: light added on the object"}
    if objs is not None:
        fa = _aperture(la[None], objs["x"], objs["y"], r, r * 1.8, r * 2.8)[0]
        fb = _aperture(lb[None], objs["x"], objs["y"], r, r * 1.8, r * 2.8)[0]
        ok = fa > 0
        ratio = fb[ok] / fa[ok]
        objs_b, _, _ = _detect(lb, 8.0, 800)
        fwb = float(np.median(2.0 * np.sqrt(np.log(2) * (objs_b["a"] ** 2 + objs_b["b"] ** 2)))) if len(objs_b) else None
        out["stars"] = {"measured": int(ok.sum()), "flux_ratio_b_over_a_median": _round(float(np.median(ratio)), 3),
                        "flux_ratio_p10_p90": [_round(float(np.percentile(ratio, 10)), 3), _round(float(np.percentile(ratio, 90)), 3)],
                        "fwhm_px_brightest": {"a": _round(fw, 2), "b": _round(fwb, 2)},
                        "note": "linear to linear, a restoration step (gradient, deconvolution, denoise) should keep star flux ~1.0 "
                                "(deconvolution moves light inward, it must not delete it); an overall gain (normalisation) scales every star "
                                "and the sky alike. Stretched images change flux by design."}
    # residual image: b - a, +-5 sky sigmas, diverging (red = brighter in b, blue = darker)
    k = 5 * max(siga, 1e-6)
    v = np.clip(dl / k, -1, 1)
    sc = min(1.0, 1400 / max(v.shape))
    v = cv2.resize(v, (int(v.shape[1] * sc), int(v.shape[0] * sc)), interpolation=cv2.INTER_AREA)
    rgb = np.zeros((*v.shape, 3), np.float32)
    rgb[..., 0] = np.clip(v, 0, 1)
    rgb[..., 2] = np.clip(-v, 0, 1)
    rgb[..., 1] = 0.15 * (1 - np.abs(v))
    rgb = (rgb * 255).astype(np.uint8)
    _text(rgb, "b - a: red brighter in b, blue darker in b (+-5 sky sigma)", (8, 22), 0.6)
    return out, _jpeg(rgb)


# ----------------------------------------------------------------------------------------------- background

def background_map(a: np.ndarray, cells: int = 24) -> tuple[dict, bytes]:
    lum = _lum(_sample(a, 4_000_000))
    mask, med, sig = _sky_mask(lum)
    H, W = lum.shape
    ny = max(4, int(round(cells * H / max(H, W))))
    nx = max(4, int(round(cells * W / max(H, W))))
    grid = np.full((ny, nx), np.nan)
    for i in range(ny):
        for j in range(nx):
            t = lum[i * H // ny:(i + 1) * H // ny, j * W // nx:(j + 1) * W // nx]
            m = mask[i * H // ny:(i + 1) * H // ny, j * W // nx:(j + 1) * W // nx]
            if m.sum() > 20:
                grid[i, j] = float(np.median(t[m]))
    ok = np.isfinite(grid)
    out: dict = {"sky_median": _round(med), "sky_noise": _round(sig), "cells": [ny, nx], "cells_with_sky": int(ok.sum()),
                 "caution": "'sky' = pixels within a few sigma of the background: FAINT DIFFUSE NEBULOSITY counts as sky here too. "
                            "A blob or band that follows a nebula's shape is signal, not gradient - check it against a survey cut "
                            "(reference_image source=survey path=..., or survey=nsns_ha for emission) before removing it"}
    if ok.sum() >= 6:
        yy, xx = np.mgrid[0:ny, 0:nx]
        X = np.stack([np.ones(ok.sum()), (xx[ok] + 0.5) / nx - 0.5, (yy[ok] + 0.5) / ny - 0.5], -1)
        coef, *_ = np.linalg.lstsq(X, grid[ok], rcond=None)
        plane = coef[0] + coef[1] * ((xx + 0.5) / nx - 0.5) + coef[2] * ((yy + 0.5) / ny - 0.5)
        resid = grid - plane
        out["linear_gradient"] = {"left_to_right_pct_of_sky": _round(100 * coef[1] / med if med else None, 2),
                                  "top_to_bottom_pct_of_sky": _round(100 * coef[2] / med if med else None, 2),
                                  "across_frame_in_noise_sigmas": _round(math.hypot(coef[1], coef[2]) / sig if sig else None, 1)}
        out["non_planar"] = {"rms_in_noise_sigmas": _round(float(np.nanstd(resid)) / sig if sig else None, 2),
                             "span_in_noise_sigmas": _round(float(np.nanmax(resid) - np.nanmin(resid)) / sig if sig else None, 1),
                             "note": "vignetting / amp glow / local light leaks show here (curved structure); a polynomial or flat cannot hide them"}
        out["span_in_noise_sigmas"] = _round(float(np.nanmax(grid) - np.nanmin(grid)) / sig if sig else None, 1)
    # image: the grid, stretched to its own range, grey = no sky
    g = grid.copy()
    lo, hi = np.nanmin(g) if ok.any() else 0, np.nanmax(g) if ok.any() else 1
    v = np.where(ok, (g - lo) / max(hi - lo, 1e-9), np.nan)
    sc = 900 / max(nx, ny)
    img = np.zeros((int(ny * sc), int(nx * sc), 3), np.uint8)
    cmap = cv2.applyColorMap((np.nan_to_num(v, nan=0) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)[..., ::-1]
    big = cv2.resize(cmap, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    nanm = cv2.resize((~ok).astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
    big[nanm] = (60, 60, 60)
    canvas = np.zeros((big.shape[0] + 40, big.shape[1], 3), np.uint8)
    canvas[40:] = big
    _text(canvas, f"sky background map (sky pixels only): blue {lo:.4g} .. red {hi:.4g}; grey = no sky", (8, 26), 0.55)
    return out, _jpeg(canvas)


# ----------------------------------------------------------------------------------------------- the finished picture

GATE_HINTS = {
    "sky_median": "background level: raise / lower the stretch or midtones (0.08-0.12)",
    "clipped": "pixels at white: lower the stretch / hdr on cores, lower star intensity",
    "white": "large white areas outside stars: blown core - hdr, gentler stretch",
    "sky_chroma": "the sky has a tint: colour calibration / background neutralisation",
    "sky_chroma_quadrants": "the tint varies across the frame: a colour gradient remains (gradient removal per channel)",
    "sky_band_structure": "blotchy large-scale structure in the sky: gradient residue or over-stretched low-frequency noise",
    "sky_pixel_noise": "fine noise in the sky too visible: more noise reduction or less stretch",
    "stars_count": "stars lost (over-aggressive star reduction or noise reduction)",
    "stars_round": "elongated stars (tracking / tilt) or star reduction artefacts",
    "stars_coloured": "washed-out white stars: less stretch on stars, more star saturation",
    "subject_colour": "the bright part of the subject is bleached: a per-channel stretch or too bright a curve (use a stretch that keeps the channel ratios)",
    "stars_physical": "green or magenta stars: chroma noise or a hue shift (palette / SCNR / colour grade)",
}


def quality_report(img: np.ndarray, starless: np.ndarray | None = None, linear: np.ndarray | None = None) -> dict:
    from sirilpipe import gates
    g = gates.compute(np.clip(img, 0, 1).astype(np.float32), starless=None if starless is None else np.clip(starless, 0, 1).astype(np.float32),
                      linear_base=None if linear is None else np.nan_to_num(linear).astype(np.float32))
    rows = {}
    for k, v in g.items():
        if isinstance(v, dict):
            rows[k] = {**v, "hint": GATE_HINTS.get(k, "")}
    return {"passed": g.get("passed"), "failed": g.get("failed"), "gates": rows,
            "note": "the studio's finishing specification for a stretched picture; a linear image fails it by design"}
