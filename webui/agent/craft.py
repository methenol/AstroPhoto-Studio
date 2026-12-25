"""The pipeline's own measured steps as single tools for the processing agent, which otherwise works in Siril: each takes FITS files Siril wrote and
writes one Siril reads.  Nothing here is a second implementation - every function calls the code the pipeline runs (``pro.Finisher``,
``post.Restorer.background``, ``photonorm``, ``stackpost``).

    survey_bge   the gradient the sky survey cannot explain (linear, plate-solved)
    hms          VeraLux HyperMetric Stretch, black and white point measured (linear -> stretched)
    palette      dual-band palettes with the OIII brought to the level of Ha (stretched starless)
    own_colour   saturation up to the colour the linear data hold (stretched starless)
    normalise    a registered sequence's frames put on one photometric scale, in place
    blend        stacks of different exposures of one registration, blended by inverse variance

A step that cannot do its job raises ``ValueError`` with the reason; none of them falls back to another method."""
from __future__ import annotations

import os
import shutil
import tempfile

import numpy as np

PALETTES = ("hoo", "hoo_improved", "hoo_warm", "foraxx", "sho", "hso", "osh", "ohs", "hos", "nbn")
FORMULAS = ("auto", "classic", "improved", "advanced", "nonlinear_s2")


def _amount(opts: dict, key: str, default: float, lo: float, hi: float) -> float:
    v = float(opts.get(key, default))
    if not lo <= v <= hi:
        raise ValueError(f"{key} = {v:g} is outside {lo:g} - {hi:g}")
    return v


def _known(opts: dict, *names: str) -> None:
    extra = sorted(set(opts) - set(names))
    if extra:
        raise ValueError(f"unknown option(s) {', '.join(extra)} (takes: {', '.join(names) or 'none'})")


def _finisher(work: str, header, params: dict, dual: bool, progress, checkpoint):
    from sirilpipe import post, pro
    p = {**post.DEFAULTS, **post.EXTRA_DEFAULTS, **params}
    return pro.Finisher(work, header, p, dual, external=False, checkpoint=checkpoint, keep_pictures=False,
                        progress=lambda m: progress(50, 100, str(m)))


def _records(fin) -> dict:
    """What ran, from the chain records; a failed step is an error, not a note."""
    bad = [r for r in fin.records if r["status"] == "failed"]
    if bad:
        raise ValueError(f"{bad[0]['step']}: {bad[0].get('note') or 'failed'}")
    return {"steps": [{k: r[k] for k in ("step", "tool", "status", "note", "commands", "params") if r.get(k)} for r in fin.records]}


def _stretched(a: np.ndarray, what: str) -> dict:
    """The check both stretched-image steps make; a sky darker than a stretched one's is told, not refused (a dark finish has one too)."""
    from . import imaging
    if float(np.nanmax(a)) > 1.0 + 1e-6:
        raise ValueError(f"the input's maximum is {float(np.nanmax(a)):.4g}: bring it into [0, 1] first")
    return {"input_warning": f"the sky is very dark: if this image is still linear, stretch it first - {what} belongs after the stretch"} if imaging.looks_linear(a) else {}


def hms(src: str, dst: str, opts: dict, work: str, progress, checkpoint) -> dict:
    from sirilpipe import fitsio
    from . import imaging
    _known(opts, "sky", "protect")
    sky, protect = _amount(opts, "sky", 0.10, 0.03, 0.35), _amount(opts, "protect", 0.5, 0.0, 1.5)
    a, h = fitsio.read_rgb(src)
    peak = float(np.nanmax(a))
    if peak > 1.0 + 1e-6:
        raise ValueError(f"the input's maximum is {peak:.4g}: bring it into [0, 1] without clipping first (pm \"$name$ / {peak:.6g}\")")
    fin = _finisher(work, h, {"stretch_method": "hms", "stretch": sky, "hdr": protect}, False, progress, checkpoint)
    # equal sky levels first (offsets, no gains): the stretch keeps the channel ratios and would show a small linear difference as a coloured sky
    out = fin._stretch_alt(fin.neutralise(np.clip(np.nan_to_num(a), 0.0, 1.0).astype(np.float32)), "hms")
    fitsio.write_rgb(dst, out, h)
    warn = {} if imaging.looks_linear(a) else {"input_warning": "the sky is bright for a linear image: HyperMetric Stretch takes the unstretched one"}
    return {**_records(fin), **warn, "clipped_at_white_pct": round(100.0 * float((out.max(0) >= 0.999).mean()), 4)}


def palette(src: str, dst: str, opts: dict, work: str, progress, checkpoint) -> dict:
    from sirilpipe import fitsio
    from sirilpipe.dataset import is_dualband
    _known(opts, "palette", "formula", "oiii_boost", "ha_luminance", "ha_leak_removed")
    pal, formula = str(opts.get("palette", "")).lower(), str(opts.get("formula", "auto")).lower()
    if pal not in PALETTES:
        raise ValueError(f"palette must be one of {', '.join(PALETTES)}")
    if formula not in FORMULAS:
        raise ValueError(f"formula must be one of {', '.join(FORMULAS)}")
    a, h = fitsio.read_rgb(src)
    warn = _stretched(a, "a palette")
    fin = _finisher(work, h, {"palette": pal, "hubble_formula": formula, "oiii_boost": _amount(opts, "oiii_boost", 1.0, 0.2, 5.0),
                              "synthetic_luminance": _amount(opts, "ha_luminance", 0.0, 0.0, 1.0)}, True, progress, checkpoint)
    fin.leak_removed = bool(opts.get("ha_leak_removed", False))
    fin.ha_leak = {"why": "not removed on the linear data (run_tool ha_leak before the stretch, then ha_leak_removed = true here)"}
    out = fin.colour(np.clip(np.nan_to_num(a), 0.0, 1.0).astype(np.float32))
    meta = {**_records(fin), **warn}
    fitsio.write_rgb(dst, out, h)
    name = str(h.get("FILTER") or "").strip()
    if name and not is_dualband(name):
        meta["warning"] = f"the header's filter is {name!r}, which is not a known dual-band filter: on broadband data this palette is false colour"
    if pal in ("sho", "hso", "osh", "ohs", "hos"):
        meta["synthetic_sii"] = "the data hold no SII: it is derived from Ha - say so in the summary"
    return meta


def ha_leak(src: str, dst: str, opts: dict, work: str, progress, checkpoint) -> dict:
    from sirilpipe import fitsio, haleak, post
    from . import imaging
    _known(opts, "spcc_sensor", "spcc_filter", "spcc_white_ref")
    a, h = fitsio.read_rgb(src)
    if not imaging.looks_linear(a):
        raise ValueError("the image is stretched: the leak is a fixed fraction of the red on linear data only (after SPCC, before the stretch)")
    args, _ = post.spcc_arguments(h, {}, opts)                 # as the SPCC step chooses them; raises when the camera is unknown
    fin = _finisher(work, h, {}, True, progress, checkpoint)
    fin.ha_leak = haleak.predict(args)
    out = fin.remove_ha_leak(np.nan_to_num(a).astype(np.float32))
    fitsio.write_rgb(dst, out, h)
    return {**_records(fin), "leak": fin.ha_leak, "note": "for the palettes that recolour Ha and OIII; give palette ha_leak_removed = true afterwards"}


def own_colour(src: str, dst: str, opts: dict, work: str, progress, checkpoint) -> dict:
    from sirilpipe import export, fitsio, gates
    _known(opts, "linear", "amount")
    if not opts.get("linear"):
        raise ValueError("options.linear is needed: the linear starless image (same crop and size) whose colour is the measure")
    a, h = fitsio.read_rgb(src)
    warn = _stretched(a, "own_colour")
    lin, hl = fitsio.read_rgb(str(opts["linear"]))
    if lin.shape != a.shape:
        raise ValueError(f"the linear image is {lin.shape}, the stretched one {a.shape}: they must be the same crop and size")
    if export.bottom_up(h) != export.bottom_up(hl):
        lin = lin[:, ::-1]
    lin = np.nan_to_num(np.ascontiguousarray(lin, np.float32))
    a = np.clip(np.nan_to_num(a), 0.0, 1.0).astype(np.float32)
    own = gates.own_colour(lin)
    if own is None or not own["significant"]:
        raise ValueError("the linear data hold no colour above their noise on the subject: raising saturation would raise noise")
    fin = _finisher(work, h, {"saturation": _amount(opts, "amount", 1.0, 1.0, 4.0)}, False, progress, checkpoint)
    fin.info.update(own_saturation=own["sat"], own_colour_scale=own["scale"])
    out = fin.saturation(a)
    fitsio.write_rgb(dst, out, h)
    return {**_records(fin), **warn, "colour_kept_before": gates.colour_kept(a, lin), "colour_kept_after": gates.colour_kept(out, lin),
            "colour_kept_note": "shown / linear saturation of the subject's brightest part; 1 = as colourful as the data"}


def survey_bge(src: str, dst: str, opts: dict, work: str, progress, checkpoint) -> dict:
    from sirilpipe import fitsio, post
    _known(opts, "smoothing")
    session = os.path.join(work, "session")
    os.makedirs(session, exist_ok=True)
    link = os.path.join(session, "stack.fits")
    if os.path.lexists(link):
        os.remove(link)
    os.symlink(os.path.abspath(src), link)
    p = {**post.DEFAULTS, **post.EXTRA_DEFAULTS, "background": True, "bg_method": "reference", "bg_smoothing": _amount(opts, "smoothing", 0.5, 0.0, 1.0)}
    r = post.Restorer(session, {}, {}, p, progress, checkpoint)
    if not post._has_wcs(r.header):
        raise ValueError("the image has no plate solution: plate_solve it first (the survey is placed by it)")
    r.background()
    rec = next((s for s in r.steps.records if s.get("step") == "gradient"), None)
    if rec is None or rec.get("status") not in (None, "done"):
        raise ValueError(f"the survey cannot be used on this field: {(rec or {}).get('note') or 'no result'}")
    k = float(r._phot_scale)                                          # the restore works on data scaled to a peak near 1: the input's units come back
    back = 1.0 / k if k > 0 and float(r.arr.max()) / k <= 1.0 else 1.0
    fitsio.write_rgb(dst, r.arr * np.float32(back), r.header)
    return {"steps": [rec], "scaled_by": round(k * back, 6)}


TOOLS = {"survey_bge": survey_bge, "hms": hms, "ha_leak": ha_leak, "palette": palette, "own_colour": own_colour}


def run(name: str, src: str, dst: str, opts: dict, progress, checkpoint) -> dict:
    work = tempfile.mkdtemp(prefix=f".{name}_", dir=os.path.dirname(os.path.abspath(dst)))
    try:
        return TOOLS[name](src, dst, opts, work, progress, checkpoint)
    finally:
        shutil.rmtree(work, ignore_errors=True)


# ----------------------------------------------------------------------------------------------- integration

def normalise(seq_file: str, scale: str, progress, checkpoint) -> dict:
    """Photometric factors of a registered sequence's selected frames, applied in place (``photonorm``).  ``scale``: ``one`` = every frame to one
    scale (one stack of all), ``per_exposure`` = each exposure time to its own typical sub (a stack each, then ``blend``)."""
    from astropy.io import fits
    from sirilpipe import photonorm
    from sirilpipe.imagemm_stage import frame_fill, read_seq, registration_of
    s = read_seq(seq_file)
    folder, base = os.path.dirname(seq_file), os.path.basename(seq_file)[:-4]
    selected = {int(ln.split()[1]) for ln in s["lines"] if ln.startswith("I ") and ln.split()[2] != "0"}
    frames = {}
    for k in sorted(selected):
        path = next((p for e in (".fit", ".fits", ".fts") if os.path.exists(p := os.path.join(folder, f"{base}{k:05d}{e}"))), None)
        if path is None:
            raise ValueError(f"frame {base}{k:05d} is missing: give a sequence of FITS files (as seqapplyreg writes)")
        if os.path.islink(path):
            raise ValueError(f"{os.path.basename(path)} is a link: this works in place on the frames seqapplyreg wrote, never on the library")
        frames[k] = path
    if len(frames) < 2:
        raise ValueError("fewer than two selected frames")
    exps = {}
    for k, path in frames.items():
        h = fits.getheader(path)
        if int(h.get("BITPIX", -32)) > 0:
            raise ValueError("integer frames cannot be scaled in place: `set32bits` before calibrate / seqapplyreg")
        exps[k] = float(h.get("EXPTIME") or h.get("EXPOSURE") or 0.0)
    regs = registration_of(s)[0]
    reg = {k: [float(v) for v in ln.split()[1:7]] for k, ln in next(iter(regs.values())).items() if k in frames}
    fw = [r[0] for r in reg.values() if r[0] > 0]
    if not fw:
        raise ValueError("the sequence holds no star measurements: run `register` / `seqapplyreg` with star registration first")
    kinds = sorted(set(exps.values())) if scale == "per_exposure" else [None]
    groups = {k: kinds.index(exps[k]) if scale == "per_exposure" else 0 for k in frames}
    refs = {}
    for g in range(len(kinds)):
        order = sorted((k for k in frames if groups[k] == g), key=lambda k: (reg.get(k) or [0, 0])[1] or 1e9)
        r = next((k for k in order[:12] if frame_fill(frames[k]) >= 0.9), None)
        if r is None:
            raise ValueError("no frame with data in every pixel to measure against (1x Bayer drizzle frames near the reference have holes)")
        refs[g] = r

    def tick(i, n, m):
        checkpoint()
        progress(i, n, m)
    rep = photonorm.measure(seq_file, frames, refs[0], float(np.clip(2.0 * np.median(fw), 3.0, 12.0)), groups, refs, tick)
    missing = [k for k, v in rep["factors"].items() if not v]
    if missing or rep["stars"] < photonorm.MIN_STARS:
        raise ValueError(f"{rep['stars']} confirmed stars; frames with too few of them: {missing[:20] or 'none'}. Nothing was changed: "
                         "look at those frames, unselect them if clouded and run it again, or stack with -norm=addscale")
    k = photonorm.typical_scale(rep["factors"], groups, exps, refs)
    photonorm.apply(frames, k, tick)
    # Siril keeps every frame's statistics in the .seq (M lines): measured before the scaling, -norm=add would read the old sky levels
    keep = [ln for ln in s["lines"] if not (ln.startswith("M") and ln[1:2].isdigit())]
    if len(keep) != len(s["lines"]):
        with open(seq_file, "w", encoding="utf-8") as f:
            f.write("\n".join(keep) + "\n")
    v = np.array([k[n] for n in sorted(k)])
    typical = {t: np.median([k[n] for n in k if exps[n] == t], axis=0) for t in set(exps.values())}     # a short sub is not a hazy one
    rel = {n: [round(float(x), 2) for x in np.array(k[n]) / typical[exps[n]]] for n in sorted(k)}
    return {"applied": True, "frames": len(k), "stars": rep["stars"], "factor_range": [[round(float(c.min()), 3), round(float(c.max()), 3)] for c in v.T],
            "scale": scale, "exposures_s": sorted(set(exps.values())),
            "faint_frames (factor above 1.5 x its exposure's median: haze or cloud - look at them, noise weighting already counts them less)":
                {str(n): r for n, r in rel.items() if max(r) > 1.5},
            "few_stars": rep["few_stars"], "next": "stack with -norm=add (not addscale: it would undo this) and -weight=noise"}


def blend(stacks: list[dict], dst: str, progress, checkpoint) -> dict:
    """Stacks of different exposures on one pixel grid -> one linear image: clipped cores from the short ones, everything else by inverse variance."""
    from astropy.io import fits
    from sirilpipe import export, fitsio, stackpost
    from . import imaging
    arrs, heads, exps = [], [], []
    for s in stacks:
        with_h = float(fits.getheader(s["path"]).get("EXPTIME") or 0.0)
        t = float(s.get("exptime") or with_h)
        if with_h and abs(t - with_h) > 0.02 * with_h:
            raise ValueError(f"{os.path.basename(s['path'])}: exptime {t:g} s given, its header says {with_h:g} s per sub")
        exps.append(t)
    if len(stacks) < 2 or min(exps) <= 0 or len(set(exps)) < 2:
        raise ValueError("give at least two stacks with different exptime (seconds per sub, not the total)")
    for s in stacks:
        a, h = fitsio.read_rgb(s["path"])
        arrs.append(np.ascontiguousarray(np.nan_to_num(a), np.float32))
        heads.append(h)
    if len({a.shape for a in arrs}) > 1:
        raise ValueError(f"the stacks differ in size ({', '.join(str(a.shape[1:]) for a in arrs)}): register all subs as ONE merged sequence, "
                         "seqapplyreg once, then stack each exposure from it without -maximize")
    ref = int(np.argmax(exps))
    for i, h in enumerate(heads):
        if export.bottom_up(h) != export.bottom_up(heads[ref]):
            arrs[i] = np.ascontiguousarray(arrs[i][:, ::-1])
    progress(10, 100, "Exposure blend: aligning")
    valids = [stackpost.valid_mask(a) for a in arrs]
    sats = [[stackpost.saturation_level(a[c], v) for c in range(3)] for a, v in zip(arrs, valids)]
    align = {}
    for i in range(len(arrs)):
        checkpoint()
        if i == ref:
            continue
        *shift, placed = stackpost.place(arrs[ref], arrs[i])
        if any(shift):
            arrs[i] = stackpost.paste(arrs[i], arrs[i].shape[1:], *shift)
            valids[i] = stackpost.valid_mask(arrs[i])
        arrs[i], valids[i], sub = stackpost.align_to_reference(arrs[ref], arrs[i], valids[ref], valids[i], sats[ref], sats[i])
        arrs[i], valids[i], psf = stackpost.match_psf(arrs[ref], arrs[i], valids[ref], valids[i], sats[ref], sats[i])
        align[str(exps[i])] = {"whole_pixels": shift, "placement": placed, "subpixel": sub, "psf_sigma": psf}
    progress(60, 100, "Exposure blend")
    fw = (imaging.star_stats(arrs[ref]) or {}).get("fwhm_px_median")
    out, rep = stackpost.hdr_blend(arrs, exps, valids, radius=float(np.clip(3.0 * float(fw or 3.0), 6.0, 16.0)), saturation=sats)
    stackpost.equalize_backgrounds(out, np.any(np.stack(valids), axis=0) & stackpost.valid_mask(out))
    fitsio.write_rgb(dst, out, heads[ref])
    return {"output": dst, "alignment": align, "blend": rep,
            "read": "gain_offset [gain, offset, pixels] gain near 1 = the exposures agree in brightness; far from 1 = a hazy or differently scaled group (it was matched, look at why)"}
