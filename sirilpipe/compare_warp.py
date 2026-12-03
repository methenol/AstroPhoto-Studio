"""Artifact rejection that keeps the coadd linear: the HSC "compare-warp" algorithm (Aihara et al. 2019, PASJ 71, 114,
"Second data release of the Hyper Suprime-Cam SSP", section 4.3, arXiv:1905.12221; AlSayyad 2018), which replaced HSC's own
per-pixel clipping, run on the registered frames before Siril integrates them with no rejection (``rej n``).

Why: any estimator that rejects individual pixels "will tend to reject pixels in the cores of stars on the best-seeing
exposures, and brighter stars will experience more rejection, giving them a different profile than fainter stars ... even
in the absence of noise, and even with extremely weak outlier rejection" (Bosch et al. 2018, PASJ 70, S5, section 3.3.2,
arXiv:1705.06766), because frames convolved with different PSFs are not draws from one distribution.  Measured on IC 1805
(DWARF 3, 144 x 30 s, 2026-11-30) against the same stack without rejection: Siril's winsorized 4/3 sigma took the brightest
quartile of stars down by R 5.4 % / G 0.7 % / B 7.0 % in aperture flux (the third quartile 2.5 / 0.4 / 3.6 %) - star colours
skewed to green, and a PSF that depends on brightness, which a deconvolution (BlurXTerminator, ImageMM, RL) then models as
one PSF.

The algorithm (section 4.3, quoted where it fixes a number):
  1. every frame is PSF-matched to one Gaussian target PSF no frame is sharper than (HSC: the seeing cut);
  2. "The PSF-matched warps are stacked into a 2-sigma-clipped mean coadd which serves as a naive, artifact-free model
     of the static sky";
  3. each PSF-matched frame minus that model is a "difference warp"; sources are detected on it "both positive and
     negative", pixels that "deviate more than 5 sigma" (LSST SourceDetectionTask: thresholdType pixel_stdev on the image
     smoothed by the PSF, footprints grown by nSigmaToGrow = 2.4 PSF sigmas);
  4. a footprint is transient when "more than 50 % of the footprint appears in fewer visits than" the threshold
     "2 + 0.03 N", N the visits at that position, and at most 0.4 N (LSST CompareWarpAssembleCoadd: maxNumEpochs 2,
     maxFractionEpochsHigh 0.03, maxFractionEpochsLow 0.4, spatialThreshold 0.5; the paper's N = 3-4 -> 1, N = 5 -> 2);
  5. the coadd is the direct (not PSF-matched) frames' mean ignoring the transient footprints.
The frames here are written back with the transient pixels set to 0, which Siril's stack treats as no data (verified:
a block zeroed in one of four frames came out at full level).

Departures, each forced by the data and recorded:
  * frames are not background-subtracted one by one here (HSC's are), so each difference warp loses a 128 px mesh
    median first (LSST's default background bin) - a gradient that changes from frame to frame is not an artifact;
  * LSST's doPreserveContainedBySource (an artifact lying wholly inside a source of the static template is kept) is
    applied to the template's *compact* sources - the 5-sigma detections of a white top-hat of the static model (the
    model less its morphological opening by a disc of ``TOPHAT_FWHM`` star widths), grown like any footprint.  On a nebula
    field the template's plain 5-sigma footprint is the nebula, and every satellite and cosmic ray inside it would be
    kept (the paper's failure mode 3); without the rule at all, a star's PSF residual - directional, so each pixel round
    the star lights up only in the few frames whose PSF leans that way - passed the epoch test and the star was cut from
    those frames (IC 1805, 2026-11-30: flux-neutral in the stack, but ImageMM's frames kept a median of 5 PSF stars instead
    of 10 and 52 of 144 frames were dropped for too few)."""
from __future__ import annotations

import logging
import os

import numpy as np

log = logging.getLogger(__name__)

STATIC_CLIP = 2.0            # sigma: the static sky model is a 2-sigma-clipped mean (PDR2 4.3)
STATIC_ITER = 2              # clipping passes after the median start
DETECT_SIGMA = 5.0           # difference-warp detection threshold, both polarities (PDR2 4.3)
GROW_SIGMAS = 2.4            # footprint growth in PSF sigmas (LSST SourceDetectionConfig.nSigmaToGrow)
MAX_NUM_EPOCHS = 2           # LSST CompareWarpAssembleCoaddConfig.maxNumEpochs
MAX_FRAC_EPOCHS_HIGH = 0.03  # ... maxFractionEpochsHigh  (PDR2: "2 + 0.03 N")
MAX_FRAC_EPOCHS_LOW = 0.4    # ... maxFractionEpochsLow   (PDR2: N = 3-4 -> 1, N = 5 -> 2)
SPATIAL_THRESHOLD = 0.5      # ... spatialThreshold       (PDR2: "more than 50 % of the footprint")
BKG_BIN = 128                # px: the difference warp's background mesh (LSST default background binSize)
MIN_VALID_WEIGHT = 0.99      # a PSF-matched pixel is detectable only where its kernel saw data on (almost) every tap
STRIP = 96                   # canvas rows per strip of the static model
STRIP_WORKERS = 4            # strips built at once (each holds every frame's rows: ~0.7 GB for 144 frames x 4080 px)
FRAME_WORKERS = 8            # difference warps measured at once
MEM_SHARE = 0.4              # of the memory the system can still give: compare-warp's budget
STRIP_PEAK = 3.5             # a strip's peak while clipped, x its frames' rows (cube + sort copy or one scratch + masks)
FRAME_PEAK = 18.0            # frame-sized float32 arrays alive in one difference warp (frame, PSF-matched, weights, FFTs ...)
TOPHAT_FWHM = 3.0            # star widths: the disc whose opening the compact template sources stand out of


def max_epochs(n_total: float) -> int:
    """The largest number of visits a footprint may appear in and still be transient (LSST filterArtifacts)."""
    return int(min(MAX_FRAC_EPOCHS_LOW * n_total, MAX_NUM_EPOCHS + MAX_FRAC_EPOCHS_HIGH * n_total))


from scipy.ndimage import gaussian_filter  # noqa: E402


def _read_rows(path: str, r0: int, r1: int) -> np.ndarray:
    from .photonorm import _read
    return _read(path, slice(r0, r1))


def _gauss_fft(x: np.ndarray, sigma: float) -> np.ndarray:
    """``x`` convolved with a Gaussian of ``sigma`` px, exactly (its transfer function exp(-sigma^2 w^2 / 2) applied in Fourier
    space), zeros beyond the edges.  A sampled kernel is wrong at the sub-pixel widths the frames closest to the target need
    (sigma_k ~ 0.4 px): their stars came out at another width than the others' and, appearing in one or two frames only, a bright
    star's residual passed the epoch test as a transient (synthetic test, 12 frames)."""
    from scipy import fft as sfft
    from scipy.ndimage import fourier_gaussian
    p = int(np.ceil(4.0 * sigma)) + 2
    xp = np.pad(np.asarray(x, np.float32), p)
    h, w = xp.shape
    f = fourier_gaussian(sfft.rfft2(xp, workers=2), sigma, n=w)
    return sfft.irfft2(f, s=(h, w), workers=2)[p:-p, p:-p].astype(np.float32)


def _psf_match(a: np.ndarray, sigma_k: float) -> tuple[np.ndarray, np.ndarray]:
    """Normalised convolution of (C, h, w) data whose missing pixels are 0 with a Gaussian of ``sigma_k``: the frame at the
    target PSF, and the per-channel share of the kernel that landed on data (1 = every tap)."""
    valid = (a != 0).astype(np.float32)
    if sigma_k < 0.05:
        return np.where(valid > 0, a, np.nan).astype(np.float32), valid
    out = np.empty_like(a, dtype=np.float32)
    wsum = np.empty_like(a, dtype=np.float32)
    for c in range(a.shape[0]):
        num = _gauss_fft(a[c], sigma_k)
        den = _gauss_fft(valid[c], sigma_k)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[c] = np.where(den > 1e-3, num / den, np.nan)
        wsum[c] = den
    return out, wsum


def _clipped_mean(cube: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """2-sigma-clipped mean over axis 0 of (F, ...) with NaN = no data: median / IQR start, then STATIC_ITER mean/std passes.
    Returns (mean, number of frames with data).  float32 throughout with one scratch array the cube's size (a float64
    promotion here held ~6 x the cube per strip and, four strips at once, the job was killed for memory: IC 1848, 368 subs)."""
    fin = np.isfinite(cube)
    n = fin.sum(axis=0, dtype=np.int32)
    s = np.sort(cube, axis=0)                                    # NaN sort last
    idx = np.clip(n - 1, 0, None)

    def q(p):
        k = np.clip(np.round(p * idx).astype(np.int64), 0, cube.shape[0] - 1)
        return np.take_along_axis(s, k[None], axis=0)[0]
    centre = q(0.5).astype(np.float32)
    sig = ((q(0.75) - q(0.25)) / np.float32(1.349)).astype(np.float32)
    del s
    tmp = np.empty_like(cube, dtype=np.float32)
    for _ in range(STATIC_ITER + 1):
        sig = np.where(np.isfinite(sig) & (sig > 0), sig, np.float32(np.inf)).astype(np.float32)
        np.subtract(cube, centre[None], out=tmp)
        np.abs(tmp, out=tmp)
        keep = fin & (tmp <= np.float32(STATIC_CLIP) * sig[None])
        drop = ~keep
        m = keep.sum(axis=0, dtype=np.int32)
        del keep
        np.copyto(tmp, cube)
        tmp[drop] = 0.0
        mean = (tmp.sum(axis=0, dtype=np.float32) / np.maximum(m, 1).astype(np.float32)).astype(np.float32)
        np.subtract(cube, mean[None], out=tmp)
        np.multiply(tmp, tmp, out=tmp)
        tmp[drop] = 0.0
        del drop
        var = tmp.sum(axis=0, dtype=np.float32) / np.maximum(m - 1, 1).astype(np.float32)
        centre, sig = mean, np.sqrt(var).astype(np.float32)
    del tmp
    centre = np.where(n > 0, centre, np.float32(np.nan)).astype(np.float32)
    return centre, n


def _mem_available() -> float:
    """Bytes of memory the system can still give (/proc/meminfo MemAvailable; a cgroup limit when lower)."""
    avail = 8e9
    try:
        with open("/proc/meminfo") as f:
            for ln in f:
                if ln.startswith("MemAvailable:"):
                    avail = float(ln.split()[1]) * 1024.0
                    break
    except OSError:
        pass
    for lim in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            with open(lim) as f:
                v = f.read().strip()
            if v.isdigit():
                avail = min(avail, float(v))
        except OSError:
            pass
    return avail


def _mesh_background(d: np.ndarray, valid: np.ndarray, b: int = BKG_BIN) -> np.ndarray:
    """A smooth background of one difference plane: medians of b x b cells of the valid pixels, bilinearly resized."""
    import cv2
    h, w = d.shape
    ny, nx = max(1, int(np.ceil(h / b))), max(1, int(np.ceil(w / b)))
    grid = np.zeros((ny, nx), np.float32)
    ok = np.zeros((ny, nx), bool)
    for i in range(ny):
        for j in range(nx):
            cell = d[i * b:(i + 1) * b, j * b:(j + 1) * b]
            vm = valid[i * b:(i + 1) * b, j * b:(j + 1) * b]
            if vm.sum() > 0.25 * vm.size:
                grid[i, j] = np.median(cell[vm])
                ok[i, j] = True
    if not ok.any():
        return np.zeros_like(d)
    if not ok.all():                                              # empty cells: nearest filled cell
        from scipy.ndimage import distance_transform_edt
        _, (iy, ix) = distance_transform_edt(~ok, return_indices=True)
        grid = grid[iy, ix]
    return cv2.resize(grid, (w, h), interpolation=cv2.INTER_LINEAR)


def _compact_sources(static: np.ndarray, sig_t: float, grow: int) -> np.ndarray:
    """Labels of the static model's compact sources (stars, small knots): 5-sigma detections of the white top-hat of its
    channel sum, smoothed by the PSF like any detection, grown by ``grow`` px.  0 = none."""
    import cv2
    lum = np.nansum(static, axis=0).astype(np.float32)
    lum = np.where(np.isfinite(lum), lum, 0.0).astype(np.float32)
    r = max(2, int(round(TOPHAT_FWHM * sig_t * 2.3548 / 2.0)))
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    th = cv2.morphologyEx(lum, cv2.MORPH_TOPHAT, disc)
    sm = gaussian_filter(th, sig_t)
    v = sm[lum != 0]
    s = 1.4826 * float(np.median(np.abs(v - np.median(v)))) if v.size else 0.0
    if s <= 0:
        return np.zeros(lum.shape, np.int32)
    m = (sm > DETECT_SIGMA * s).astype(np.uint8)
    if grow > 0:
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1)))
    _, lab = cv2.connectedComponents(m, connectivity=8)
    return lab.astype(np.int32)


def _footprints(det: np.ndarray, grow: int) -> list[tuple[int, int, np.ndarray]]:
    """Connected detections grown by ``grow`` px: [(y0, x0, bool mask)] in the plane's coordinates."""
    import cv2
    if not det.any():
        return []
    m = det.astype(np.uint8)
    if grow > 0:
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = []
    for k in range(1, n):
        x, y, w, h = st[k, 0], st[k, 1], st[k, 2], st[k, 3]
        out.append((int(y), int(x), lab[y:y + h, x:x + w] == k))
    return out


def photometric_scales(seq_file: str, frames: dict[int, str], fwhm: dict[int, float]) -> dict[int, np.ndarray] | None:
    """Per-frame, per-channel flux factors onto one frame's scale (``photonorm.measure``: aperture photometry of the common
    stars), for frames that were not normalised before (ImageMM's own registered frames).  None when they cannot be measured."""
    from . import photonorm
    from .imagemm_stage import frame_fill
    ref = next((k for k in sorted(frames, key=lambda k: float(fwhm.get(k) or 1e9)) if frame_fill(frames[k]) >= 0.9), None)
    if ref is None:
        return None
    med = float(np.median([f for f in fwhm.values() if f])) if any(fwhm.values()) else 3.0
    try:
        rep = photonorm.measure(seq_file, frames, ref, float(np.clip(2.0 * med, 3.0, 12.0)))
    except Exception as e:                                        # noqa: BLE001
        log.warning("compare-warp: photometric scales not measured (%s)", e)
        return None
    out = {k: np.asarray(v, np.float32) for k, v in rep["factors"].items() if v}
    return out if len(out) == len(frames) else None


def run(seq_file: str, frames: dict[int, str], fwhm: dict[int, float], progress=None, write: bool = True,
        normalise: bool = False) -> dict:
    """Compare-warp artifact rejection on a registered sequence.  ``frames``: file number -> registered frame path (C, h, w),
    already normalised photometrically (the stack's own scale); ``fwhm``: file number -> star FWHM on the canvas (px).
    With ``write`` the transient footprints are set to 0 in the frames (no data for Siril's stack).  Returns the report,
    including ``rejection_map`` (canvas, share of the frames clipped per pixel)."""
    from .photonorm import _placements
    places, (W, H) = _placements(seq_file)
    nums = sorted(k for k in frames if k in places)
    if len(nums) < 3:
        return {"applied": False, "why": "fewer than 3 frames: nothing to compare against"}
    fw = np.array([float(fwhm.get(k) or 0) for k in nums])
    if not np.all(fw > 0):
        fw = np.where(fw > 0, fw, np.nanmedian(fw[fw > 0]) if np.any(fw > 0) else 3.0)
    sig = fw / 2.3548
    sig_t = float(sig.max()) * 1.0001                       # the target: no frame sharper (HSC: the seeing cut)
    sig_k = np.sqrt(np.maximum(sig_t ** 2 - sig ** 2, 0.0))
    halo = int(np.ceil(4.0 * sig_k.max())) + 1
    C = _read_rows(frames[nums[0]], 0, 1).shape[0]
    # frames not yet on one photometric scale (``normalise``): each frame's channels scaled in memory only - a cloudy frame's
    # stars would otherwise all differ from the static model in that frame alone and be clipped as "transients"
    ks = photometric_scales(seq_file, {k: frames[k] for k in nums}, fwhm) if normalise else None
    if normalise and ks is None:
        return {"applied": False, "why": "the frames could not be put on one photometric scale (too few common stars)"}
    gain = {k: (ks[k] if ks else np.ones(C, np.float32)).reshape(-1, 1, 1)[:C] for k in nums}

    # additive levels: each frame's per-channel median, matched to the first frame's (Siril -norm=add does the same before
    # its own mean); the difference warps lose their mesh background below anyway
    lvl = {}
    for k in nums:
        a = _read_rows(frames[k], 0, places[k][3]) * gain[k]
        v = a[:, ::4, ::4]
        lvl[k] = np.array([np.median(v[c][v[c] != 0]) if np.any(v[c] != 0) else 0.0 for c in range(C)], np.float32)
    ref_lvl = lvl[nums[0]]

    # pass 1: the static sky model, strip by strip
    static = np.full((C, H, W), np.nan, np.float32)
    nimg = np.zeros((H, W), np.int16)
    # memory: a strip holds every frame's rows (+ the kernel's halo) ~ STRIP_PEAK x over while it is clipped; a difference warp
    # ~ FRAME_PEAK frame-sized float32 arrays.  Strips and workers are sized to MEM_SHARE of what the system can still give
    budget = MEM_SHARE * _mem_available()
    row_bytes = float(len(nums)) * C * W * 4.0 * STRIP_PEAK
    s_workers = int(max(1, min(STRIP_WORKERS, os.cpu_count() or 1, budget // (row_bytes * (16 + 2 * halo)))))
    strip_rows = int(np.clip(budget / (s_workers * row_bytes) - 2 * halo, 8, STRIP))
    fmax = max(places[k][2] * places[k][3] for k in nums)
    f_workers = int(max(1, min(FRAME_WORKERS, os.cpu_count() or 1, budget // (fmax * C * 4.0 * FRAME_PEAK))))
    STRIP_ = strip_rows
    n_strips = int(np.ceil(H / STRIP_))
    done = {"n": 0}

    def strip(si):
        y0, y1 = si * STRIP_, min(H, (si + 1) * STRIP_)
        over = []
        for j, k in enumerate(nums):
            ox, oy, w, h = places[k]
            r0, r1 = max(0, y0 - halo - oy), min(h, y1 + halo - oy)
            if r1 > r0 and oy + r1 > y0 and oy + r0 < y1:
                over.append((j, k, r0, r1))
        if over:
            cube = np.full((len(over), C, y1 - y0, W), np.nan, np.float32)   # (filled in place: a list + stack held it twice)
            for t, (j, k, r0, r1) in enumerate(over):
                ox, oy, w, h = places[k]
                a = _read_rows(frames[k], r0, r1) * gain[k]
                a = np.where(a != 0, a - (lvl[k] - ref_lvl)[:, None, None], 0.0).astype(np.float32)
                pm, wsum = _psf_match(a, float(sig_k[j]))
                a0, a1 = max(y0, oy + r0), min(y1, oy + r1)
                sl = slice(a0 - oy - r0, a1 - oy - r0)
                cube[t, :, a0 - y0:a1 - y0, ox:ox + w] = np.where(wsum[:, sl] >= MIN_VALID_WEIGHT, pm[:, sl], np.float32(np.nan))
                del a, pm, wsum
            m, n = _clipped_mean(cube)
            del cube
            static[:, y0:y1] = m
            nimg[y0:y1] = n.max(0)
        done["n"] += 1
        if progress:
            progress(done["n"], n_strips * 2, "Compare-warp: static sky model")

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=s_workers) as ex:
        list(ex.map(strip, range(n_strips)))

    # pass 2: difference warps, detection, footprints (canvas coordinates)
    grow = int(round(GROW_SIGMAS * sig_t))
    feet: dict[int, list[tuple[int, int, np.ndarray]]] = {}
    epochs = np.zeros((H, W), np.int16)
    noise = {}
    done["n"] = 0

    def diff(j):
        k = nums[j]
        ox, oy, w, h = places[k]
        a = _read_rows(frames[k], 0, h) * gain[k]
        a = np.where(a != 0, a - (lvl[k] - ref_lvl)[:, None, None], 0.0).astype(np.float32)
        pm, wsum = _psf_match(a, float(sig_k[j]))
        st = static[:, oy:oy + h, ox:ox + w]
        ok = (wsum >= MIN_VALID_WEIGHT) & np.isfinite(pm) & np.isfinite(st) & (nimg[None, oy:oy + h, ox:ox + w] >= 3)
        det = np.zeros((h, w), bool)
        sk = []
        for c in range(C):
            d = np.where(ok[c], pm[c] - st[c], 0.0).astype(np.float32)
            d -= np.where(ok[c], _mesh_background(d, ok[c]), 0.0)
            # LSST detection: the image smoothed by its PSF (matched filter), thresholded in units of its own pixel stdev
            num = gaussian_filter(d, sig_t, mode="constant")
            den = gaussian_filter(ok[c].astype(np.float32), sig_t, mode="constant")
            with np.errstate(invalid="ignore", divide="ignore"):
                sm = np.where(den > 0.5, num / den, 0.0)
            v = sm[ok[c]]
            s = 1.4826 * float(np.median(np.abs(v - np.median(v)))) if v.size else 0.0
            sk.append(s)
            if s > 0:
                det |= ok[c] & (np.abs(sm) > DETECT_SIGMA * s)
        noise[k] = sk
        fp = _footprints(det, grow)
        feet[k] = [(fy + oy, fx + ox, m) for fy, fx, m in fp]
        done["n"] += 1
        if progress:
            progress(n_strips + int(done["n"] * n_strips / len(nums)), n_strips * 2, "Compare-warp: difference warps")

    with ThreadPoolExecutor(max_workers=f_workers) as ex:
        list(ex.map(diff, range(len(nums))))
    for k in nums:
        for fy, fx, m in feet[k]:
            epochs[fy:fy + m.shape[0], fx:fx + m.shape[1]] += m

    # pass 3: transient footprints (LSST filterArtifacts), those wholly inside a compact template source kept
    tlab = _compact_sources(static, sig_t, grow)
    rej = np.zeros((H, W), np.float32)
    clipped, n_fp, px, kept = {}, 0, 0, 0
    for k in nums:
        out = []
        for fy, fx, m in feet[k]:
            n_fp += 1
            lab = tlab[fy:fy + m.shape[0], fx:fx + m.shape[1]][m]
            if lab.size and lab[0] > 0 and np.all(lab == lab[0]):
                kept += 1                                          # contained by one compact static source: a PSF residual
                continue
            e = epochs[fy:fy + m.shape[0], fx:fx + m.shape[1]][m]
            t = nimg[fy:fy + m.shape[0], fx:fx + m.shape[1]][m]
            lim = max_epochs(float(np.mean(t)) if t.size else 0.0)
            below = np.count_nonzero((e > 0) & (e <= lim)) / max(1, e.size)
            if below > SPATIAL_THRESHOLD:
                out.append((fy, fx, m))
                rej[fy:fy + m.shape[0], fx:fx + m.shape[1]] += m
                px += int(m.sum())
        clipped[k] = out
    if write:
        from astropy.io import fits
        for k in nums:
            if not clipped[k]:
                continue
            ox, oy, w, h = places[k]
            with fits.open(frames[k], mode="update", memmap=True, do_not_scale_image_data=True) as hdul:
                d = hdul[0].data
                for fy, fx, m in clipped[k]:
                    ys, xs = fy - oy, fx - ox
                    y_a, x_a = max(0, ys), max(0, xs)
                    y_b, x_b = min(h, ys + m.shape[0]), min(w, xs + m.shape[1])
                    if y_b <= y_a or x_b <= x_a:
                        continue
                    mm = m[y_a - ys:y_b - ys, x_a - xs:x_b - xs]
                    if d.ndim == 2:
                        d[y_a:y_b, x_a:x_b][mm] = 0
                    else:
                        for c in range(d.shape[0]):
                            d[c, y_a:y_b, x_a:x_b][mm] = 0
                hdul.flush()
    with np.errstate(invalid="ignore", divide="ignore"):
        share = np.where(nimg > 0, rej / np.maximum(nimg, 1), 0.0).astype(np.float32)
    per = sorted(((sum(int(m.sum()) for _, _, m in clipped[k]), k) for k in nums), reverse=True)
    return {"applied": True, "method": "HSC PDR2 compare-warp artifact rejection (Aihara et al. 2019, 4.3), linear coadd",
            "frames": len(nums), "target_fwhm_px": round(sig_t * 2.3548, 3), "footprints": n_fp,
            "memory": {"budget_gb": round(budget / 1e9, 1), "strip_rows": STRIP_, "strip_workers": s_workers, "frame_workers": f_workers},
            "transient_footprints": int(sum(len(v) for v in clipped.values())), "pixels_clipped": px,
            "kept_inside_compact_sources": kept, "compact_template_sources": int(tlab.max()),
            "fraction_clipped": round(px / float(max(1, int(nimg.astype(np.int64).sum()))), 7),
            "most_clipped_frames": [{"frame": int(k), "pixels": int(p)} for p, k in per[:5] if p],
            "max_epochs_at_median_depth": max_epochs(float(np.median(nimg[nimg > 0])) if np.any(nimg > 0) else 0.0),
            "rejection_map": share}
