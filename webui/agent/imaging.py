"""Images for the agent's eyes: read any image the pipeline, Siril or a tool wrote, show it, measure it.

Every function works on display-oriented arrays ``(C, H, W)`` float32: FITS files written by Siril store the bottom row
first (``ROWORDER`` BOTTOM-UP, also assumed when the keyword is missing), so they are flipped for viewing, exactly as
the exports are (``sirilpipe.export.display_image``); TIFF / PNG / JPEG are top-down already.

Values are normalised to [0, 1] by the file's own range (16-bit integers / 65535, 8-bit / 255; a float FITS that holds
ADUs is divided by the integer range its maximum fits into), and the factor is reported, so a measurement is always
in the units the file's reader would use.
"""
from __future__ import annotations

import math
import os

import cv2
import numpy as np

FITS_EXT = (".fit", ".fits", ".fts", ".fz")
TIFF_EXT = (".tif", ".tiff")
RASTER_EXT = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
IMAGE_EXT = FITS_EXT + TIFF_EXT + RASTER_EXT
MAX_PIXELS = 400_000_000          # refuse anything larger (a mosaic beyond this is viewed through Siril's binning)


class ImageError(ValueError):
    pass


def _bottom_up(header) -> bool:
    try:
        return str(header.get("ROWORDER", "BOTTOM-UP")).strip().upper() != "TOP-DOWN"
    except Exception:
        return True


def _superpixel(raw: np.ndarray, pattern: str) -> np.ndarray:
    """A CFA mosaic as (3, H/2, W/2) by 2x2 super-pixels (no interpolation: what the sensor recorded)."""
    pattern = (pattern or "RGGB").upper()[:4]
    h, w = raw.shape
    h2, w2 = h // 2 * 2, w // 2 * 2
    out = np.zeros((3, h2 // 2, w2 // 2), np.float32)
    cnt = [0, 0, 0]
    idx = {"R": 0, "G": 1, "B": 2}
    for k, (dy, dx) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
        c = idx.get(pattern[k] if k < len(pattern) else "G", 1)
        out[c] += raw[dy:h2:2, dx:w2:2]
        cnt[c] += 1
    for c in range(3):
        out[c] /= max(cnt[c], 1)
    return out


def _normalise(a: np.ndarray, dtype) -> tuple[np.ndarray, float]:
    """Values to [0, 1] by the storage's range; returns (array, the divisor used)."""
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        if info.min < 0 and float(a.min()) >= 0:            # FITS int16 with BZERO read as unsigned by astropy -> float
            div = float(np.iinfo(np.uint16).max)
        else:
            div = float(info.max)
        return a / np.float32(div), div
    mx = float(np.nanmax(a)) if a.size else 1.0
    if mx <= 1.5:
        return a, 1.0
    for bits in (8, 12, 14, 16, 32):
        if mx <= 2 ** bits - 1 + 1e-3:
            div = float(2 ** bits - 1)
            return a / np.float32(div), div
    return a / np.float32(mx), mx


def load(path: str, debayer: bool = True) -> tuple[np.ndarray, dict]:
    """Read an image -> ((C, H, W) float32 display-oriented in [0, 1] units, info)."""
    if not os.path.isfile(path):
        raise ImageError(f"no such file: {path}")
    ext = os.path.splitext(path)[1].lower()
    info: dict = {"path": path, "format": ext.lstrip(".")}
    if ext in FITS_EXT:
        from astropy.io import fits
        # no memmap: integer subs with BZERO / BSCALE (every camera's raw FITS) cannot be memory-mapped by astropy
        with fits.open(path, memmap=False) as hdul:
            hdu = next((h for h in hdul if getattr(h, "data", None) is not None and getattr(h.data, "ndim", 0) >= 2), None)
            if hdu is None:
                raise ImageError(f"{path}: no image data in the FITS file")
            if math.prod(hdu.data.shape) > MAX_PIXELS:
                raise ImageError(f"{path}: {hdu.data.shape} is too large to view; bin it with Siril first (resample)")
            raw_dtype = hdu.data.dtype
            a = np.array(hdu.data, dtype=np.float32)
            hdr = hdu.header
        info["header_keys"] = {k: hdr.get(k) for k in ("OBJECT", "FILTER", "EXPTIME", "BAYERPAT", "ROWORDER", "INSTRUME", "TELESCOP", "CTYPE1", "ROTCW") if k in hdr}
        a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
        if a.ndim == 3 and a.shape[0] not in (1, 3) and a.shape[-1] in (1, 3):
            a = np.moveaxis(a, -1, 0)
        if a.ndim == 3 and a.shape[0] == 1:
            a = a[0]
        a, div = _normalise(a, raw_dtype)
        info["divisor"] = div
        bayer = str(hdr.get("BAYERPAT") or "").strip()
        if a.ndim == 2 and bayer and debayer:
            a = _superpixel(a, bayer)
            info["cfa"] = f"{bayer} mosaic shown as 2x2 super-pixels (half size)"
        elif a.ndim == 2:
            a = a[None]
        if a.ndim != 3 or a.shape[0] not in (1, 3):
            raise ImageError(f"{path}: unsupported FITS shape {hdu.data.shape}")
        if _bottom_up(hdr):
            a = a[:, ::-1, :]
        info["bottom_up_flipped"] = _bottom_up(hdr)
    elif ext in TIFF_EXT:
        import tifffile
        a = tifffile.imread(path)
        dt = a.dtype
        a = a.astype(np.float32)
        if a.ndim == 3 and a.shape[-1] in (3, 4) and a.shape[0] not in (3,):
            a = np.moveaxis(a[..., :3], -1, 0)
        elif a.ndim == 2:
            a = a[None]
        a, div = _normalise(a, dt)
        info["divisor"] = div
    elif ext in RASTER_EXT:
        b = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if b is None:
            raise ImageError(f"{path}: cannot decode the image")
        dt = b.dtype
        if b.ndim == 3:
            b = cv2.cvtColor(b[..., :3], cv2.COLOR_BGR2RGB)
            a = np.moveaxis(b.astype(np.float32), -1, 0)
        else:
            a = b.astype(np.float32)[None]
        a, div = _normalise(a, dt)
        info["divisor"] = div
    elif ext == ".xisf":
        raise ImageError("XISF is not read here: convert it with Siril first (load <file>.xisf; save <name>)")
    else:
        raise ImageError(f"{path}: unsupported image type {ext or '(none)'} (FITS, TIFF, PNG, JPEG)")
    a = np.ascontiguousarray(a, dtype=np.float32)
    info["channels"], info["height"], info["width"] = int(a.shape[0]), int(a.shape[1]), int(a.shape[2])
    return a, info


# ----------------------------------------------------------------------------------------------- display

def looks_linear(a: np.ndarray) -> bool:
    """A linear (unstretched) image: the sky median sits in the bottom few percent of the range."""
    sub = a[:, ::4, ::4] if a.shape[1] * a.shape[2] > 4_000_000 else a
    return float(np.median(sub)) < 0.08


def stretch(a: np.ndarray, mode: str = "auto", linked: bool = True) -> tuple[np.ndarray, str]:
    """Display transform -> ((C, H, W) in [0, 1], what was done).

    auto: an STF (percentile black point, midtones taking the median to 0.25) when the image looks linear, else as is.
    stf: always the STF.  asinh: asinh stretch from the black point.  none: values clipped to [0, 1]."""
    mode = (mode or "auto").lower()
    if mode == "auto":
        mode = "stf" if looks_linear(a) else "none"
        if mode == "none":
            return np.clip(a, 0, 1), "shown as stored (non-linear)"
    if mode == "none":
        return np.clip(a, 0, 1), "shown as stored (no stretch)"
    sub = a[:, ::4, ::4] if a.shape[1] * a.shape[2] > 4_000_000 else a
    if linked:
        lo = float(np.percentile(sub, 0.1))
        hi = float(np.percentile(sub, 99.98))
        los, his = [lo] * a.shape[0], [hi] * a.shape[0]
    else:
        los = [float(np.percentile(sub[c], 0.1)) for c in range(a.shape[0])]
        his = [float(np.percentile(sub[c], 99.98)) for c in range(a.shape[0])]
    out = np.empty_like(a)
    for c in range(a.shape[0]):
        out[c] = np.clip((a[c] - los[c]) / max(his[c] - los[c], 1e-9), 0, 1)
    if mode == "asinh":
        k = 500.0
        out = np.arcsinh(out * k) / math.asinh(k)
        return out.astype(np.float32), f"asinh-stretched for display ({'linked' if linked else 'per channel'})"
    sub2 = out[:, ::4, ::4] if out.shape[1] * out.shape[2] > 4_000_000 else out
    meds = [float(np.median(sub2))] * out.shape[0] if linked else [float(np.median(sub2[c])) for c in range(out.shape[0])]
    t = 0.25
    for c in range(out.shape[0]):
        m0 = meds[c]
        if 0 < m0 < 1:
            m = m0 * (1 - t) / (m0 * (1 - 2 * t) + t)
            x = out[c]
            out[c] = ((m - 1) * x) / ((2 * m - 1) * x - m)
    return np.clip(out, 0, 1).astype(np.float32), f"linear data, auto-stretched for display only (STF, {'linked' if linked else 'per channel'})"


REGIONS = {
    "full": (0.0, 0.0, 1.0, 1.0), "center": (0.375, 0.375, 0.625, 0.625),
    "top-left": (0.0, 0.0, 0.25, 0.25), "top-right": (0.75, 0.0, 1.0, 0.25), "bottom-left": (0.0, 0.75, 0.25, 1.0),
    "bottom-right": (0.75, 0.75, 1.0, 1.0), "top": (0.375, 0.0, 0.625, 0.25), "bottom": (0.375, 0.75, 0.625, 1.0),
    "left": (0.0, 0.375, 0.25, 0.625), "right": (0.75, 0.375, 1.0, 0.625),
}


def crop_box(shape_hw: tuple[int, int], region=None, one_to_one: bool = False, max_side: int = 1280) -> tuple[int, int, int, int]:
    """(x0, y0, x1, y1) in pixels for ``region``: a name of REGIONS, or [x0, y0, x1, y1] as fractions of the frame
    (values <= 1) or pixels.  one_to_one: a max_side window at native scale centred on the region."""
    h, w = shape_hw
    if region is None or region == "full":
        fx = (0.0, 0.0, 1.0, 1.0)
    elif isinstance(region, str):
        if region not in REGIONS:
            raise ImageError(f"unknown region {region!r} ({', '.join(REGIONS)}, or [x0, y0, x1, y1])")
        fx = REGIONS[region]
    else:
        if len(region) != 4:
            raise ImageError("region must be [x0, y0, x1, y1]")
        r = [float(v) for v in region]
        fx = tuple(r) if max(r) <= 1.0 else (r[0] / w, r[1] / h, r[2] / w, r[3] / h)
    x0, y0, x1, y1 = (int(round(fx[0] * w)), int(round(fx[1] * h)), int(round(fx[2] * w)), int(round(fx[3] * h)))
    x0, x1 = sorted((max(0, min(w, x0)), max(0, min(w, x1))))
    y0, y1 = sorted((max(0, min(h, y0)), max(0, min(h, y1))))
    if one_to_one:
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        half = max_side // 2
        x0, x1 = max(0, cx - half), min(w, cx + half)
        y0, y1 = max(0, cy - half), min(h, cy + half)
    if x1 - x0 < 8 or y1 - y0 < 8:
        raise ImageError("the region is empty")
    return x0, y0, x1, y1


def to_jpeg(disp: np.ndarray, max_side: int = 1280, quality: int = 88) -> tuple[bytes, float]:
    """(C, H, W) display image in [0, 1] -> (JPEG bytes, the scale applied)."""
    img = np.moveaxis(disp, 0, -1)
    if img.shape[2] == 1:
        img = np.repeat(img, 3, axis=2)
    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1.0:
        img = cv2.resize(img, (max(1, int(round(w * s))), max(1, int(round(h * s)))), interpolation=cv2.INTER_AREA)
    u8 = (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(u8, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise ImageError("JPEG encoding failed")
    return buf.tobytes(), s


def _label(img: np.ndarray, text: str) -> np.ndarray:
    """Write a caption in the top-left corner of an (H, W, 3) uint8 image."""
    scale = max(0.5, img.shape[1] / 900)
    th = max(1, int(round(scale * 2)))
    (tw, tht), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, th)
    cv2.rectangle(img, (0, 0), (tw + 12, tht + 14), (0, 0, 0), -1)
    cv2.putText(img, text, (6, tht + 6), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), th, cv2.LINE_AA)
    return img


def montage(panels: list[tuple[np.ndarray, str]], max_side: int = 1600, quality: int = 88) -> bytes:
    """Display images side by side (2-3) or in a 2 x 2 grid, each scaled to the same height, labelled."""
    n = len(panels)
    cols = n if n <= 3 else 2
    rows = math.ceil(n / cols)
    cell_w = max_side // cols
    cells = []
    for disp, label in panels:
        img = np.moveaxis(disp, 0, -1)
        if img.shape[2] == 1:
            img = np.repeat(img, 3, axis=2)
        h, w = img.shape[:2]
        s = cell_w / w
        img = cv2.resize(img, (cell_w, max(1, int(round(h * s)))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LANCZOS4)
        cells.append(_label(np.ascontiguousarray((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)), label))
    cell_h = max(c.shape[0] for c in cells)
    canvas = np.zeros((rows * cell_h + (rows - 1) * 4, cols * cell_w + (cols - 1) * 4, 3), np.uint8)
    for i, c in enumerate(cells):
        r, k = divmod(i, cols)
        canvas[r * (cell_h + 4):r * (cell_h + 4) + c.shape[0], k * (cell_w + 4):k * (cell_w + 4) + cell_w] = c
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    return buf.tobytes()


# ----------------------------------------------------------------------------------------------- measurements

def _sky_mask(lum: np.ndarray, iters: int = 4) -> tuple[np.ndarray, float, float]:
    """Pixels of the sky (sigma-clipped from above: stars and nebula removed) -> (mask, median, robust sigma)."""
    m = np.isfinite(lum)
    med, sig = float(np.median(lum[m])), 0.0
    for _ in range(iters):
        v = lum[m]
        med = float(np.median(v))
        sig = float(1.4826 * np.median(np.abs(v - med))) or 1e-9
        m = m & (lum < med + 2.5 * sig) & (lum > med - 4 * sig)
    return m, med, sig


def _round(x, n=5):
    """``n`` significant figures (data may be in any units: a stack in ADU, in [0, 1], or a radiance blend near 1e-5)."""
    if x is None or not np.isfinite(x):
        return None
    return float(f"{float(x):.{n}g}")


def stats(a: np.ndarray, stars: bool = True) -> dict:
    """Objective numbers for judging a picture: levels, clipping, noise, gradient, sky colour, stars."""
    C, H, W = a.shape
    step = max(1, int(math.sqrt(H * W / 6_000_000)))         # statistics on <= ~6 MP samples
    s = a[:, ::step, ::step]
    lum = s.mean(axis=0) if C == 3 else s[0]
    mask, sky_med, sky_sig = _sky_mask(lum)
    out: dict = {"size": f"{W} x {H}", "channels": C, "looks_linear": looks_linear(a)}
    names = ("R", "G", "B") if C == 3 else ("L",)
    ch = {}
    for c in range(C):
        v = s[c]
        sv = v[mask] if mask.any() else v.ravel()
        smed = float(np.median(sv))
        ch[names[c]] = {
            "min": _round(v.min()), "max": _round(v.max()), "mean": _round(v.mean()), "median": _round(np.median(v)),
            "p01": _round(np.percentile(v, 0.1)), "p99": _round(np.percentile(v, 99)), "p99_9": _round(np.percentile(v, 99.9)),
            "black_clipped_pct": _round(100.0 * float((v <= 0.0).mean()), 3),
            "white_clipped_pct": _round(100.0 * float((v >= 0.999).mean()), 3),
            "sky_median": _round(smed), "sky_noise": _round(1.4826 * float(np.median(np.abs(sv - smed)))),
        }
    out["channels_stats"] = ch
    out["sky"] = {"median": _round(sky_med), "noise_sigma": _round(sky_sig), "sky_fraction_pct": _round(100.0 * float(mask.mean()), 1),
                  "snr_of_sky_level": _round(sky_med / sky_sig if sky_sig > 0 else None, 2)}
    if C == 3:
        g = ch["G"]["sky_median"] or 1e-9
        out["sky"]["colour_ratio_R_over_G"] = _round((ch["R"]["sky_median"] or 0) / g, 3)
        out["sky"]["colour_ratio_B_over_G"] = _round((ch["B"]["sky_median"] or 0) / g, 3)
        out["sky"]["colour_note"] = ("neutral" if all(abs((ch[k]["sky_median"] or 0) / g - 1) < 0.05 for k in ("R", "B"))
                                     else "the sky has a colour cast (ratios differ from 1 by > 5 %)")
    # gradient: the sky median in a 5 x 5 grid of tiles (sky pixels only), relative to the frame's sky
    gh, gw = lum.shape
    grid = np.full((5, 5), np.nan)
    for i in range(5):
        for j in range(5):
            t = lum[i * gh // 5:(i + 1) * gh // 5, j * gw // 5:(j + 1) * gw // 5]
            tm = mask[i * gh // 5:(i + 1) * gh // 5, j * gw // 5:(j + 1) * gw // 5]
            if tm.sum() > 50:
                grid[i, j] = float(np.median(t[tm]))
    if np.isfinite(grid).sum() >= 4:
        lo, hi = float(np.nanmin(grid)), float(np.nanmax(grid))
        span = hi - lo
        bi, bj = np.unravel_index(int(np.nanargmax(grid)), grid.shape)
        di, dj = np.unravel_index(int(np.nanargmin(grid)), grid.shape)
        where = lambda i, j: ("top" if i < 2 else "bottom" if i > 2 else "middle") + "-" + ("left" if j < 2 else "right" if j > 2 else "centre")
        out["gradient"] = {
            "tile_sky_medians_5x5": [[_round(x, 4) for x in row] for row in grid],
            "span": _round(span), "span_in_noise_sigmas": _round(span / sky_sig if sky_sig > 0 else None, 1),
            "span_pct_of_sky": _round(100.0 * span / sky_med if sky_med > 1e-6 else None, 1),
            "brightest": where(bi, bj), "darkest": where(di, dj),
            "note": "tiles with too little sky (nebula / galaxy) are null; a span of more than ~2 noise sigmas is a visible gradient once stretched",
        }
    # the numbers a stretch is set from (skill stretching-finishing): where the data starts, the sky, how far the subject rises above it
    bp = float(min(np.percentile(s[c], 0.05) for c in range(C)))
    lp = np.percentile(lum, [90, 99, 99.9, 99.99])
    sig = sky_sig if sky_sig > 0 else None
    out["levels"] = {
        "black_point_without_clipping": _round(bp, 6),
        "sky_above_that_black_point": _round(sky_med - bp, 6), "sky_noise_sigma": _round(sky_sig, 6),
        "luminance_percentiles": {k: _round(float(x), 5) for k, x in zip(("p90", "p99", "p99.9", "p99.99"), lp)},
        "above_sky_in_noise_sigmas": ({k: round(float((x - sky_med) / sig), 1) for k, x in zip(("p90", "p99", "p99.9", "p99.99"), lp)} if sig else None),
        "note": ("black_point_without_clipping = the darkest channel's 0.05th percentile (linstretch -BP= at this value clips ~0.05 % of one channel); "
                 "the percentiles are of the whole frame's luminance - on a starless image they are the object, on an image with stars the top ones are stars"),
    }
    if stars:
        out["stars"] = star_stats(a)
    return out


def star_stats(a: np.ndarray, max_stars: int = 3000) -> dict:
    """Star count, FWHM and roundness from SEP (Source Extractor) on the luminance."""
    try:
        import sep
    except ImportError:
        return {"error": "sep is not installed"}
    lum = (a.mean(axis=0) if a.shape[0] == 3 else a[0]).astype(np.float64)
    step = 1
    while lum.size / (step * step) > 16_000_000:
        step += 1
    if step > 1:
        lum = lum[::step, ::step]
    lum = np.ascontiguousarray(lum)
    try:
        bkg = sep.Background(lum, bw=64, bh=64)
        data = lum - bkg.back()
        sep.set_extract_pixstack(5_000_000)
        objs = sep.extract(data, 5.0, err=bkg.globalrms, minarea=5, deblend_cont=0.005)
    except Exception as e:                                   # noqa: BLE001
        return {"error": f"star detection failed: {e}"}
    if len(objs) == 0:
        return {"count": 0}
    a_, b_ = objs["a"], objs["b"]
    ok = (b_ > 0.3) & (a_ < 30) & (objs["flag"] < 4)
    o = objs[ok]
    if len(o) == 0:
        return {"count": int(len(objs)), "note": "no clean stars"}
    o = o[np.argsort(-o["flux"])][:max_stars]
    fwhm = 2.0 * np.sqrt(np.log(2) * (o["a"] ** 2 + o["b"] ** 2)) * step
    elong = o["a"] / np.maximum(o["b"], 1e-6)
    peak_sat = float(((o["peak"] + bkg.back()[o["y"].astype(int).clip(0, lum.shape[0] - 1), o["x"].astype(int).clip(0, lum.shape[1] - 1)]) >= 0.98).mean())
    # roundness by region: elongated corners mean tilt / field curvature, everywhere means tracking
    h, w = lum.shape
    reg = {}
    for name, sel in (("centre", (abs(o["x"] - w / 2) < w / 4) & (abs(o["y"] - h / 2) < h / 4)),
                      ("corners", ((o["x"] < w / 5) | (o["x"] > 4 * w / 5)) & ((o["y"] < h / 5) | (o["y"] > 4 * h / 5)))):
        if sel.sum() >= 5:
            reg[name] = {"n": int(sel.sum()), "fwhm_px": _round(float(np.median(fwhm[sel])), 2), "elongation": _round(float(np.median(elong[sel])), 3)}
    return {"count": int(len(objs)), "measured": int(len(o)), "fwhm_px_median": _round(float(np.median(fwhm)), 2),
            "elongation_median": _round(float(np.median(elong)), 3), "saturated_fraction": _round(peak_sat, 3),
            "by_region": reg, "binned_by": step,
            "note": "FWHM from SEP's second moments (Gaussian-equivalent); elongation 1.0 = round, > 1.2 visibly oval"}
