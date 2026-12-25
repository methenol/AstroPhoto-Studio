"""The studio's MCP tools: what the processing agent can see and do.

Every tool takes the task context first (``ctx``: the task, its folders, the server module) and returns text or a
``mcp.Result`` with images.  Heavy work (Siril scripts, external tools, plate solving, pipeline stages) goes through
the server's job queue: one heavy job at a time, visible and cancellable in the Jobs tab; those tools wait up to
``wait_s`` seconds and otherwise hand back the job id for ``wait_job``.  Every image the agent looks at is saved in the
task's captures folder and shown in the chat, so the user sees what the agent saw.
"""
from __future__ import annotations

import glob
import json
import math
import os
import re
import time

import numpy as np

from . import analysis, imaging, reference
from .mcp import Result, ToolError, tool

WAIT_MAX = 1800
ACTIVE = ("running", "paused", "queued")
PRODUCTS = ("stack.fits", "linear.fits", "starless.fits", "stars.fits", "stack_meta.json", "restore_meta.json", "frames.json",
            "analysis.json", "starnet_meta.json", "mosaic_report.json", "calibration.json")
OTHER_FORMATS = (".cr2", ".cr3", ".nef", ".arw", ".raf", ".orf", ".rw2", ".dng", ".pef", ".ser", ".avi", ".xisf", ".tif", ".tiff",
                 ".jpg", ".jpeg", ".png", ".fz")


# ----------------------------------------------------------------------------------------------- helpers

def _srv(ctx):
    return ctx.srv


def resolve(ctx, path: str, must_exist: bool = True) -> str:
    """A path the agent gave: absolute, ``~``, or relative to the task's work folder."""
    if not path or not str(path).strip():
        raise ToolError("no path given")
    p = os.path.expanduser(str(path).strip())
    if not os.path.isabs(p):
        p = os.path.join(ctx.work_dir, p)
    p = os.path.abspath(p)
    if must_exist and not os.path.exists(p):
        raise ToolError(f"no such file or folder: {p}")
    return p


def writable(ctx, path: str) -> str:
    """An output path: must be inside the output volume (the library is read-only)."""
    p = resolve(ctx, path, must_exist=False)
    root = os.path.abspath(_srv(ctx).CONFIG["workdir"])
    if not (p == root or p.startswith(root + os.sep)):
        raise ToolError(f"outputs go under the output folder {root} (the task work folder is {ctx.work_dir}); not {p}")
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    return p


def _session(ctx, folder: str):
    from fastapi import HTTPException
    try:
        return _srv(ctx).get_session(folder)
    except HTTPException as e:
        raise ToolError(str(e.detail)) from None


def _scanned(ctx, folder: str):
    s = _session(ctx, folder)
    if s.fs is None:
        try:
            s.scan()
        except RuntimeError as e:
            raise ToolError(str(e)) from None
    return s


def _queue(ctx, body: dict) -> dict:
    """Queue a job on the server (start_job), remembered as this task's so its end wakes the agent."""
    from fastapi import HTTPException
    body = {**body, "origin": "agent", "agent_task": ctx.task_id}
    try:
        resp = _srv(ctx).start_job(body)
    except HTTPException as e:
        raise ToolError(str(e.detail)) from None
    j = json.loads(resp.body)
    ctx.track_job(j["id"])
    return j


def _job_brief(ctx, job_id: str, full: bool = False) -> dict:
    srv = _srv(ctx)
    j = srv.JOBS.get(job_id)
    if j is None:
        raise ToolError(f"no job {job_id}")
    v = srv._job_view(j)
    out = {k: v.get(k) for k in ("id", "kind", "label", "dataset", "state", "progress", "message", "elapsed", "active", "stage_eta",
                                 "total_eta", "position", "warnings") if v.get(k) not in (None, [], "")}
    if j.get("log"):
        out["stages_seen"] = [m for _, m in j["log"][-12:]]
    if j["state"] == "error":
        tb = (j.get("traceback") or "").strip().splitlines()
        out["error_tail"] = tb[-12:]
    if j["state"] not in ACTIVE and j.get("result") is not None:
        res = j["result"]
        out["result"] = res if full else _trim(res)
    if j["state"] == "queued" and v.get("waiting_on"):
        out["waiting_on"] = v["waiting_on"]
    return out


def _trim(o, depth: int = 0):
    """A job result small enough for the model: long lists and strings shortened."""
    if isinstance(o, dict):
        return {k: _trim(v, depth + 1) for k, v in list(o.items())[:60]}
    if isinstance(o, list):
        if len(o) > 80:
            return [_trim(v, depth + 1) for v in o[:20]] + [f"... {len(o) - 40} more ..."] + [_trim(v, depth + 1) for v in o[-20:]]
        return [_trim(v, depth + 1) for v in o]
    if isinstance(o, str) and len(o) > 4000:
        return o[:1500] + " ... " + o[-2000:]
    return o


def _wait(ctx, job_id: str, wait_s: float) -> dict:
    srv = _srv(ctx)
    t_end = time.time() + max(0.0, min(float(wait_s), WAIT_MAX))
    while time.time() < t_end:
        j = srv.JOBS.get(job_id)
        if j is None or j["state"] not in ACTIVE:
            break
        if ctx.interrupted():
            break
        time.sleep(0.5)
    out = _job_brief(ctx, job_id)
    if out["state"] in ACTIVE:
        out["note"] = f"still {out['state']}: call wait_job(job_id='{job_id}') to keep waiting (the task is also woken when it ends)"
    else:
        ctx.job_seen(job_id)
    return out


def _show(ctx, jpeg: bytes, label: str, lines: list[str]) -> Result:
    """An image for the model (when it has vision) and the chat, with its description."""
    name = ctx.capture(jpeg, label)
    text = "\n".join([*lines, f"[capture:{name}]"])
    if not ctx.vision:
        text += "\n(vision is off for this model: judge with image_stats instead)"
        return Result(texts=[text])
    return Result(texts=[text], images=[(jpeg, "image/jpeg")])


def _note_view(ctx, path: str, one_to_one: bool, region) -> None:
    """Remember that the agent looked at ``path`` (full frame or 1:1): delivery checks that every step was inspected."""
    full = not one_to_one and region in (None, "full")
    key = os.path.realpath(path)

    def f(t):
        v = t.setdefault("viewed", {}).setdefault(key, {"full": False, "one_to_one": False})
        v["full"] = v["full"] or full
        v["one_to_one"] = v["one_to_one"] or bool(one_to_one)
    try:
        ctx.mgr.update(ctx.task_id, f)
    except AttributeError:                                         # a bare context (tests) has no task manager
        pass


RC_PRODUCTS = {"bxt": "BlurXTerminator (deconvolution)", "nxt": "NoiseXTerminator (noise reduction)", "sxt": "StarXTerminator (star separation)"}


def _rc_licensed() -> list[str]:
    """The RC-Astro products installed and licensed on this studio (a local, licence-free query)."""
    try:
        from sirilpipe import tools as st
        if not st.rcastro.available():
            return []
        return [k for k in RC_PRODUCTS if st.rcastro.licensed(k)]
    except Exception:                                              # noqa: BLE001  (no CLI / unreadable status = nothing licensed)
        return []


def _load_display(path: str, stretch: str, linked: bool, region, one_to_one: bool, max_side: int):
    a, info = imaging.load(path)
    x0, y0, x1, y1 = imaging.crop_box(a.shape[1:], region, one_to_one, max_side)
    crop = a[:, y0:y1, x0:x1]
    disp, how = imaging.stretch(crop, stretch, linked)
    return disp, info, (x0, y0, x1, y1), how


def _header_wcs(path: str) -> tuple[dict | None, int, int, bool]:
    """(the WCS cards of a FITS file or None, width, height, stored bottom-up) - from the header alone, no pixels read."""
    from astropy.io import fits
    with fits.open(path, memmap=False, lazy_load_hdus=True) as hdul:
        h = None
        for hdu in hdul:
            if int(hdu.header.get("NAXIS", 0)) >= 2:
                h = hdu.header
                break
        h = h if h is not None else hdul[0].header
    if "CTYPE1" not in h or "CRVAL1" not in h:
        return None, 0, 0, True
    W, H = int(h.get("NAXIS1", 0)), int(h.get("NAXIS2", 0))
    keys = ("CTYPE1", "CTYPE2", "CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2", "CD1_1", "CD1_2", "CD2_1", "CD2_2", "CDELT1", "CDELT2",
            "PC1_1", "PC1_2", "PC2_1", "PC2_2", "CUNIT1", "CUNIT2", "EQUINOX", "RADESYS", "LONPOLE", "LATPOLE")
    d = {k: h[k] for k in keys if k in h}
    return d, W, H, str(h.get("ROWORDER", "BOTTOM-UP")).strip().upper() != "TOP-DOWN"


# ----------------------------------------------------------------------------------------------- overview

def _imagemm_status(ctx) -> dict:
    """The pipeline's ImageMM for the agent: the shipped Siril script and whether the stage can run (torch)."""
    try:
        from sirilpipe import imagemm_stage
        av = imagemm_stage.available()
    except Exception as e:                                                   # noqa: BLE001
        av = {"ok": False, "reason": f"{type(e).__name__}: {e}"}
    script = os.path.join(ctx.workspace, "scripts", "VeraLux_ImageMM.py")
    return {"ok": bool(av.get("ok")) and os.path.exists(script), "torch": av.get("version"), "cuda": av.get("cuda"),
            "reason": av.get("reason") or ("" if os.path.exists(script) else "the script is missing from your scripts folder"),
            "script": script, "run": f"siril_run: pyscript {script} <sequence> -stack=<stack> [-raw=<raw sequence>] (skill community-scripts)"}


@tool("status", """
The studio at a glance: this task (dataset, folders, your work folder, the user's goal), which external tools are
installed and licensed (Siril, GraXpert, StarNet2, RC-Astro BXT/NXT/SXT, Cosmic Clarity models, the local Gaia
catalogue, the pipeline's ImageMM script), the GPU, and the job queue (what is running or waiting, yours included). Call it first.""")
def status(ctx):
    srv = _srv(ctx)
    tools = srv.tools_status()
    jobs = srv.list_jobs(limit=5)
    jobs = json.loads(jobs.body)
    t = ctx.task
    return {
        "task": {"id": t["id"], "dataset_folder": t.get("folder"), "object": t.get("object"), "goal": t.get("goal"),
                 "work_dir": ctx.work_dir, "outputs": t.get("outputs", []), "state": t.get("state")},
        "folders": {"images_root (read-only library)": srv.CONFIG["images"], "output_root (writable)": srv.CONFIG["workdir"],
                    "skills": os.path.join(ctx.workspace, ".omp", "skills"), "notes": os.path.join(ctx.workspace, "NOTES.md"),
                    "your_scripts": os.path.join(ctx.workspace, "scripts"),
                    "siril_scripts_repo": os.path.join(os.environ.get("HOME", ""), ".local", "share", "siril-scripts")},
        "tools": {**{k: {kk: vv for kk, vv in (v or {}).items() if kk in ("ok", "version", "models", "products", "gpu", "licence_accepted", "reason", "installed", "error")}
                     for k, v in tools.items()}, "imagemm": _imagemm_status(ctx)},
        "gpu": srv.device_info(),
        "jobs_active": [{k: j.get(k) for k in ("id", "label", "dataset", "state", "progress", "message", "origin")} for j in jobs["active"]],
        "jobs_recent": [{k: j.get(k) for k in ("id", "label", "dataset", "state", "message")} for j in jobs["history"][:5]],
    }


@tool("list_datasets", """
The FITS datasets (session folders) of the image library, with object, filter, sub count, exposure and which pipeline
stages are cached. refresh=true rescans the library. For non-FITS data (camera RAW, SER, TIFF) browse folders with
inspect_folder.""", {"refresh": {"type": "boolean"}, "query": {"type": "string", "description": "only datasets whose path/object contains this"}})
def list_datasets(ctx, refresh: bool = False, query: str | None = None):
    r = _srv(ctx).datasets(refresh=refresh)
    ds = r["datasets"]
    if query:
        q = query.lower()
        ds = [d for d in ds if q in (d.get("path", "") + " " + str(d.get("object", ""))).lower()]
    return {"root": r["root"], "folder_separator_for_multi_night": r.get("sep"), "count": len(ds), "datasets": ds[:300]}


@tool("inspect_folder", """
What is in a folder (any format): files counted by extension, sub-folders, and the first FITS header facts. Use it to
find lights / darks / flats / biases folders, camera RAW (CR2/NEF/ARW...: convert them with Siril), SER videos,
mosaic panel folders, or telescope-made stacks.""", {"path": {"type": "string"}, "depth": {"type": "integer", "minimum": 0, "maximum": 3}},
      required=("path",))
def inspect_folder(ctx, path: str, depth: int = 1):
    root = resolve(ctx, path)
    if not os.path.isdir(root):
        raise ToolError(f"{root} is not a folder")
    out = {"path": root, "folders": []}

    def walk(d, level):
        try:
            entries = list(os.scandir(d))
        except OSError as e:
            return {"error": str(e)}
        exts: dict[str, int] = {}
        size = 0
        subs = []
        first_fits = None
        for e in entries:
            if e.is_dir(follow_symlinks=False):
                subs.append(e.path)
            elif e.is_file():
                ext = os.path.splitext(e.name)[1].lower() or "(none)"
                exts[ext] = exts.get(ext, 0) + 1
                try:
                    size += e.stat().st_size
                except OSError:
                    pass
                if first_fits is None and ext in (".fit", ".fits", ".fts"):
                    first_fits = e.path
        rec = {"path": d, "files_by_extension": dict(sorted(exts.items(), key=lambda kv: -kv[1])), "size_gb": round(size / 2**30, 2),
               "subfolders": len(subs)}
        if first_fits:
            try:
                from astropy.io import fits
                h = fits.getheader(first_fits)
                rec["first_fits"] = {"file": os.path.basename(first_fits), **{k: h.get(k) for k in (
                    "OBJECT", "IMAGETYP", "FRAMETYP", "FILTER", "EXPTIME", "EXPOSURE", "GAIN", "CCD-TEMP", "BAYERPAT", "NAXIS1", "NAXIS2", "NAXIS3",
                    "XBINNING", "XPIXSZ", "FOCALLEN", "RA", "DEC", "OBJCTRA", "OBJCTDEC", "INSTRUME", "TELESCOP", "DATE-OBS") if k in h}}
            except Exception as e:                             # noqa: BLE001
                rec["first_fits"] = {"error": str(e)}
        out["folders"].append(rec)
        if level < depth:
            for sd in sorted(subs)[:60]:
                walk(sd, level + 1)
    walk(root, 0)
    return out


@tool("inspect_dataset", """
Scan a dataset (one session folder, or several nights joined with ':') like the pipeline does: the light frames it
uses (object, filter, exposure, gain, size, Bayer pattern, binning, pixel scale), nights, every exposure group the
stack uses (exposure / gain, subs, blend tier: see stack_params exposure_combine), frames left out and why, calibration frames found, the pointing spread (a large spread = a mosaic or
drifting framing), and the pipeline's cached products for it (stack.fits, linear.fits, starless.fits, exports...)
with their absolute paths.""", {"folder": {"type": "string"}}, required=("folder",))
def inspect_dataset(ctx, folder: str):
    s = _scanned(ctx, folder)
    fs = s.fs
    f0 = fs.first
    out: dict = {
        "folder": s.folder, "session_dir (pipeline products)": s.dir, "kind": fs.kind, "object": fs.object, "filter": fs.filter,
        "dual_band_filter": fs.is_dualband, "subs": len(fs.frames), "exptime_s": fs.exptime, "gain": fs.gain,
        "total_integration_min": round(fs.total_exposure / 60, 1), "size": list(fs.size), "bayer": fs.bayer or "mono / debayered",
        "binning": sorted({f.binning for f in fs.frames}), "pixel_scale_arcsec": round(fs.pixel_scale, 3) if fs.pixel_scale else None,
        "focal_mm": f0.focallen, "pixel_um": f0.pixsize, "instrument": f0.instrument, "telescope": f0.telescope, "sensor_for_spcc": fs.sensor,
        "first_date": f0.date_obs, "last_date": fs.frames[-1].date_obs,
        "nights": [{"folder": d, "subs": len(fr), "exptime_s": sorted({f.exptime for f in fr}), "first": fr[0].date_obs[:19]}
                   for d in fs.folders if (fr := [f for f in fs.all_frames if f.folder == d])],
        "other_exposure_groups (all stacked)": [g.summary() for g in fs.exposure_groups],
        **({"exposure_groups_stacked": [{**g.summary(), "blend_tier": t} for g, t in zip(fs.hdr_groups(), fs.blend_tiers())],
            "all_subs": len(fs.all_frames), "all_integration_min": round(sum(f.exptime for f in fs.all_frames) / 60, 1),
            "exposure_note": ("exposure_combine=blend (default): one stack per blend tier (exposures within 2x), the tiers "
                              "HDR-blended; exposure_combine=joint: every exposure in one stack")} if fs.exposure_groups else {}),
        "left_out": fs.skipped, "other_groups": fs.other_groups[:20],
        "device_rejected_subs": sum(1 for f in fs.frames if f.device_rejected),
        "calibration_frames_among_lights": len(fs.calibration_files),
    }
    ras = np.array([f.ra for f in fs.frames if f.ra is not None], float)
    decs = np.array([f.dec for f in fs.frames if f.dec is not None], float)
    if len(ras) >= 2:
        dra = (ras - np.median(ras) + 180) % 360 - 180
        cosd = math.cos(math.radians(float(np.median(decs))))
        spread = float(np.hypot(np.ptp(dra) * cosd, np.ptp(decs)) * 60)
        fov = None
        if fs.pixel_scale:
            fov = round(max(fs.size) * fs.pixel_scale / 60, 1)
        out["pointing"] = {"ra_deg": round(float(np.median(ras)), 4), "dec_deg": round(float(np.median(decs)), 4),
                           "spread_arcmin": round(spread, 1), "field_long_side_arcmin": fov,
                           "note": ("the pointing moves by more than half the field: a mosaic (or lost framing) - see the mosaics skill"
                                    if fov and spread > fov / 2 else "one field")}
    if s.calib_report:
        out["calibration"] = {k: s.calib_report.get(k) for k in ("summary", "dark", "flat", "bias", "notes") if s.calib_report.get(k)}
    out["products"] = {n: os.path.join(s.dir, n) for n in PRODUCTS if os.path.exists(os.path.join(s.dir, n))}
    out["exports"] = sorted(glob.glob(os.path.join(s.dir, "exports", "*.jpg")) + glob.glob(os.path.join(s.dir, "exports", "*.tif")))[-12:]
    st = s.status()
    out["stages_done"] = {k: st.get(k) for k in ("analysed", "stacked", "denoised", "has_starless")}
    meta = st.get("stack_meta") or {}
    if meta:
        out["stack_meta"] = {k: meta.get(k) for k in ("n_stacked", "n_frames", "scale", "fwhm_px", "plate_solve", "resampling_reason", "crop", "hdr", "normalisation") if k in meta}
    return out


@tool("fits_header", "The full header of a FITS file (every card), or of the HDU given.", {"path": {"type": "string"}, "hdu": {"type": "integer", "minimum": 0}},
      required=("path",))
def fits_header(ctx, path: str, hdu: int = 0):
    from astropy.io import fits
    p = resolve(ctx, path)
    if os.path.isdir(p):
        raise ToolError(f"{p} is a folder: give one FITS file in it (inspect_folder lists them)")
    with fits.open(p, memmap=False, lazy_load_hdus=True) as hdul:
        hdul.readall()
        if hdu >= len(hdul):
            raise ToolError(f"{p} has {len(hdul)} HDU(s)")
        h = hdul[hdu].header
        nax = int(h.get("NAXIS", 0))
        shape = [int(h.get(f"NAXIS{i}", 0)) for i in range(nax, 0, -1)] if nax else None
    return {"path": p, "hdus": len(hdul), "shape": list(shape) if shape else None, "header": h.tostring(sep="\n", padding=False)[:20000]}


@tool("stage_lights", """
Make Siril sequences of a dataset's light subs in a writable folder, ready for `calibrate` - no copying. Siril cannot
`cd` into the read-only library and `link` needs to, so this tool symlinks every light sub of the scan (the subs
inspect_dataset counts: device-rejected `failed_*` subs included, telescope-made stacks and calibration frames left
out) as `<name>_00001.fit ...` into `out` (default <work>/process). One sequence per night folder and exposure / gain
group (each needs its own master dark), named <prefix>1, <prefix>2 ... in time order. Returns every sequence with its
subs, exposure, gain, sensor temperature, and the calibration masters the scan matched. `masters` also links master
files beside them as `<key>.fit` (Siril opens them by that name: `-dark=<key>`). After this: `siril cwd=<out>` then
`calibrate <name> ...` directly (the sequence is found without `link` / `convert`).""",
      {"folder": {"type": "string"}, "out": {"type": "string"}, "prefix": {"type": "string", "maxLength": 12},
       "masters": {"type": "object"}}, required=("folder",))
def stage_lights(ctx, folder: str, out: str | None = None, prefix: str = "n", masters: dict | None = None):
    from sirilpipe.dataset import is_dualband
    s = _scanned(ctx, folder)
    fs = s.fs
    dst = writable(ctx, out or os.path.join(ctx.work_dir, "process"))
    os.makedirs(dst, exist_ok=True)
    prefix = re.sub(r"[^A-Za-z0-9]+", "", prefix or "n") or "n"
    groups: dict[tuple, list] = {}
    for f in sorted(fs.all_frames, key=lambda f: f.timestamp):
        groups.setdefault((f.folder, round(float(f.exptime), 3), round(float(f.gain), 2), f.width, f.height), []).append(f)
    seqs = []
    for i, (key, frames) in enumerate(sorted(groups.items(), key=lambda kv: kv[1][0].timestamp), 1):
        name = f"{prefix}{i}"
        for old in glob.glob(os.path.join(dst, f"{name}_[0-9][0-9][0-9][0-9][0-9].fit")) + glob.glob(os.path.join(dst, f"{name}_.seq")):
            if os.path.islink(old) or old.endswith(".seq"):
                os.remove(old)
            else:
                raise ToolError(f"{old} exists and is not a link made by this tool: choose another prefix or out folder")
        for k, f in enumerate(frames, 1):
            os.symlink(f.path, os.path.join(dst, f"{name}_{k:05d}.fit"))
        temps = [f.temp for f in frames if f.temp is not None]
        seqs.append({"sequence": name, "subs": len(frames), "night_folder": key[0], "exptime_s": key[1], "gain": key[2], "size": [key[3], key[4]],
                     "bayer": frames[0].bayer or "mono / debayered", "filter": frames[0].filter, "dual_band_filter": is_dualband(frames[0].filter),
                     "sensor_temp_c_median": round(float(np.median(temps)), 1) if temps else None,
                     "integration_min": round(sum(f.exptime for f in frames) / 60, 1),
                     "device_rejected_subs": sum(1 for f in frames if f.device_rejected),
                     "first": frames[0].date_obs[:19], "last": frames[-1].date_obs[:19]})
    linked = {}
    for key, path in (masters or {}).items():
        src = resolve(ctx, str(path))
        k = re.sub(r"[^A-Za-z0-9_-]+", "_", str(key))
        m = os.path.join(dst, k + ".fit")
        if os.path.islink(m):
            os.remove(m)
        elif os.path.exists(m):
            raise ToolError(f"{m} exists: choose another master name")
        os.symlink(src, m)
        linked[k] = src
    out_d = {"cwd": dst, "sequences": seqs, "total_subs": sum(q["subs"] for q in seqs), "masters_linked": linked,
             "next": ("siril cwd=<cwd>: calibrate each sequence with ITS OWN matching dark (same exposure and gain, nearest temperature) and the "
                      "flat of its filter; then merge the pp_ sequences and register (skill siril-commands)")}
    if s.calib_report:
        out_d["calibration_matched_by_scan"] = {k: s.calib_report.get(k) for k in ("summary", "dark", "flat", "bias", "notes") if s.calib_report.get(k)}
    return out_d


_SEQ_METRICS = ("fwhm_px", "wfwhm_px", "roundness", "background", "stars")


@tool("sequence_report", """
Read a registered Siril sequence's .seq file (after `register`): per sub FWHM, weighted FWHM, roundness, background
level, star count, shift and rotation against the reference, and whether it is registered / selected - with the
distribution of each metric (overall and per group), the subs that stand out (soft, trailed, bright sky, few stars,
not registered) and the field rotation over the session. Use it to choose the subs before `seqapplyreg`:
`unselect <seq> <from> <to>` takes the 1-based index given here. groups: {"n1": [1, 166], "n2": [167, 245]} (index
ranges of the merged nights) reports each night separately.""",
      {"seq": {"type": "string"}, "groups": {"type": "object"}, "list": {"type": "string", "enum": ["outliers", "all", "none"]}},
      required=("seq",))
def sequence_report(ctx, seq: str, groups: dict | None = None, list: str = "outliers"):
    p = resolve(ctx, seq, must_exist=False)
    cands = [p, p + ".seq", p + "_.seq", p.rstrip("_") + "_.seq"]
    path = next((c for c in cands if os.path.isfile(c) and c.endswith(".seq")), None)
    if not path:
        raise ToolError(f"no .seq file for {seq!r} (tried {', '.join(os.path.basename(c) for c in cands[1:])} in {os.path.dirname(p)})")
    incl, reg, head = [], [], None
    with open(path, encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            t = ln.split()
            if not t:
                continue
            if t[0] == "S" and head is None:
                head = t
            elif t[0] == "I" and len(t) >= 3:
                incl.append((int(t[1]), t[2] == "1"))
            elif re.fullmatch(r"R\d+", t[0]) and len(t) >= 7:
                reg.append(t[1:])
    if not incl:
        raise ToolError(f"{path} lists no images")
    if not reg:
        raise ToolError(f"{path} holds no registration data: run `register <seq> -2pass` first")
    n = len(incl)
    reg = reg[:n]                                                    # the first registered layer
    rows = []
    for k, ((num, inc), r) in enumerate(zip(incl, reg), 1):
        v = [float(x) for x in r[:6]]
        h = [float(x) for x in r[7:16]] if len(r) >= 16 and r[6] == "H" else None
        ok = v[0] > 0 and (h is None or abs(h[0]) + abs(h[4]) > 0)
        row = {"index": k, "file_number": num, "selected": inc, "registered": ok}
        if ok:
            row.update(fwhm_px=round(v[0], 2), wfwhm_px=round(v[1], 2), roundness=round(v[2], 3), background=float(f"{v[4]:.4g}"), stars=int(v[5]))
            if h:
                row.update(shift_px=[round(h[2], 1), round(h[5], 1)], rotation_deg=round(math.degrees(math.atan2(h[3], h[0])), 3))
        rows.append(row)
    good = [r for r in rows if r["registered"]]

    def dist(rs):
        o = {}
        for m in _SEQ_METRICS:
            a = np.array([r[m] for r in rs if m in r], float)
            if a.size:
                med = float(np.median(a))
                o[m] = {"median": float(f"{med:.4g}"), "p10": float(f"{np.percentile(a, 10):.4g}"), "p90": float(f"{np.percentile(a, 90):.4g}"),
                        "madn": float(f"{1.4826 * np.median(np.abs(a - med)):.3g}")}
        return o
    overall = dist(good)
    flags = []
    for r in rows:
        why = []
        if not r["registered"]:
            why.append("not registered")
        else:
            for m, sign, word in (("fwhm_px", 1, "soft"), ("wfwhm_px", 1, "soft / few stars"), ("roundness", -1, "elongated"),
                                  ("background", 1, "bright sky"), ("stars", -1, "few stars")):
                d = overall.get(m)
                if d and d["madn"] > 0 and sign * (r[m] - d["median"]) > 3 * d["madn"]:
                    why.append(f"{word} ({m} {r[m]} vs median {d['median']})")
        if why:
            flags.append({"index": r["index"], "selected": r["selected"], "why": why})
    rots = [r["rotation_deg"] for r in good if "rotation_deg" in r]
    out = {"seq": path, "sequence": head[1].strip("'") if head else None, "subs": n, "registered": len(good),
           "selected": sum(1 for r in rows if r["selected"]), "reference_index": (int(head[6]) + 1) if head and len(head) > 6 and head[6].lstrip("-").isdigit() else None,
           "overall": overall,
           "field_rotation_deg": {"min": round(min(rots), 3), "max": round(max(rots), 3), "span": round(max(rots) - min(rots), 3)} if rots else None,
           "stand_out (more than 3 robust sigmas from the median - look at them before dropping them)": flags[:150],
           "note": ("the numbers describe, they do not decide: a night whose every sub has a brighter sky is still signal (weighting handles it); drop subs "
                    "that are trailed, clouded or far softer than their night. unselect <seq> <index> <index>, then seqapplyreg ... -filter-included")}
    if groups:
        g_out = {}
        for name, rng in groups.items():
            try:
                a, b = int(rng[0]), int(rng[1])
            except (TypeError, ValueError, IndexError):
                raise ToolError(f"group {name!r}: give [first_index, last_index]") from None
            rs = [r for r in good if a <= r["index"] <= b]
            g_out[name] = {"subs": b - a + 1, "registered": len(rs), "selected": sum(1 for r in rows if a <= r["index"] <= b and r["selected"]), **dist(rs)}
        out["groups"] = g_out
    if list == "all":
        out["frames"] = rows[:1500]
    return out


# ----------------------------------------------------------------------------------------------- the pipeline

@tool("pipeline_options", """
The studio pipeline's settings: the integration / restoration options (stack_params, with their current defaults) and
the finishing parameters (params: key, label, type, range or choices, default), the named profiles and presets. Read
it before run_pipeline or render. The pipeline-studio skill explains each in depth.""")
def pipeline_options(ctx):
    srv = _srv(ctx)
    return {"stack_params_defaults": srv.stack_defaults(), "finishing_params_defaults": srv.current_defaults()["params"],
            "finishing_param_spec": srv.PARAM_SPEC, "profiles": {k: v["stack_params"] for k, v in srv.PROFILES.items()},
            "presets": srv.PRESETS, "job_kinds": {k: v for k, v in srv.JOB_KINDS.items() if k not in ("autofinish", "tools", "agent")},
            "not_for_the_agent": "autofinish and hypertune are off for agent jobs (auto-finish is broken: you do the finishing yourself)"}


@tool("run_pipeline", """
The studio's own automatic pipeline - not your processing route (you process with siril_run); use it only when the user
asks for it. Queues a stage on a dataset and waits up to wait_s seconds:
  calibrate   masters from darks / flats / biases (DWARF CALI_FRAME, darks/ flats/ folders)
  analyse     register every sub, measure FWHM / roundness / background / stars, reject weak frames
  stack       integrate (2-pass registration, drizzle or demosaic, rejection, auto-crop) + plate solve -> stack.fits
  denoise     the linear restoration: gradient, SPCC colour calibration, deconvolution, noise reduction -> linear.fits
  starnet     star separation -> starless.fits + stars.fits
  export      the finishing chain with `params` -> JPEG + 16-bit TIFF in the dataset's exports/
  all         analyse -> stack -> plate solve -> restore -> stars -> export
  mosaic      panels -> one canvas (needs stack_params.mosaic; use plan_mosaic)
stack_params go to integration / restoration, params to finishing (pipeline_options lists both). The stage's products
replace the dataset's cached ones. Returns the job (state, progress, warnings, result); a job still running after
wait_s is reported with its id for wait_job.""",
      {"folder": {"type": "string"}, "kind": {"type": "string", "enum": ["calibrate", "analyse", "stack", "denoise", "starnet", "export", "all", "mosaic"]},
       "stack_params": {"type": "object"}, "params": {"type": "object"},
       "export": {"type": "object", "description": "export options: quality (JPEG), upscale, tiff"},
       "wait_s": {"type": "number", "minimum": 0, "maximum": WAIT_MAX}}, required=("folder", "kind"), long=True)
def run_pipeline(ctx, folder: str, kind: str, stack_params: dict | None = None, params: dict | None = None, export: dict | None = None,
                 wait_s: float = 900):
    _session(ctx, folder)
    # the pipeline's auto-finish and hyper-tune are not used by the agent (auto-finish is broken; the agent finishes itself)
    stack_params = {**(stack_params or {}), "autofinish": False, "hypertune": False}
    if kind == "mosaic" and not (stack_params or {}).get("mosaic"):
        raise ToolError("a mosaic job needs stack_params.mosaic (the manifest plan_mosaic builds)")
    j = _queue(ctx, {"kind": kind, "folder": folder, "stack_params": stack_params or {}, "params": params or {}, "export": export or {},
                     "label": f"agent: {kind}"})
    return _wait(ctx, j["id"], wait_s)


@tool("frame_selection", """
The per-sub measurements of an analysed dataset (run_pipeline kind=analyse) and which subs the stack uses - the web UI's
Frames tab. action=summary: per night / folder the subs, how many are included, median FWHM / weighted FWHM /
roundness / elongation / stars / background, and the exclusion reasons counted. action=list: the rows (filter with
folder_contains, included, max_rows; sort by a metric). action=set: force subs in (accept) or out (reject) by name,
clear overrides (clear: names, or clear_all), and/or re-run the selection rules at another sensitivity (1.0 keeps the
best 90 % by weighted FWHM, 0.5 keeps 97 %, 2.0 keeps 75 %). The next stack job uses the selection (the registration
is reused).""",
      {"folder": {"type": "string"}, "action": {"type": "string", "enum": ["summary", "list", "set"]},
       "folder_contains": {"type": "string"}, "included": {"type": "boolean"},
       "sort": {"type": "string", "enum": ["fwhm", "wfwhm", "roundness", "elongation", "nbstars", "bkg", "time"]},
       "max_rows": {"type": "integer", "minimum": 1, "maximum": 2000},
       "accept": {"type": "array", "items": {"type": "string"}}, "reject": {"type": "array", "items": {"type": "string"}},
       "clear": {"type": "array", "items": {"type": "string"}}, "clear_all": {"type": "boolean"},
       "sensitivity": {"type": "number", "minimum": 0.1, "maximum": 5}}, required=("folder", "action"))
def frame_selection(ctx, folder: str, action: str, folder_contains: str | None = None, included: bool | None = None, sort: str | None = None,
                    max_rows: int = 200, accept: list | None = None, reject: list | None = None, clear: list | None = None,
                    clear_all: bool = False, sensitivity: float | None = None):
    from sirilpipe.util import write_json
    s = _session(ctx, folder)
    rows = s.frames_table()
    if not rows:
        raise ToolError("no frame measurements yet: run_pipeline kind=analyse first")
    if action == "set":
        names = {r["name"] for r in rows}
        unknown = [n for n in (accept or []) + (reject or []) + (clear or []) if n not in names]
        if unknown:
            raise ToolError(f"{len(unknown)} name(s) are not subs of this dataset, e.g. {unknown[:3]} (frame_selection action=list shows the names)")
        with s.lock:
            if clear_all:
                s.overrides.clear()
            for n in clear or []:
                s.overrides.pop(n, None)
            for n in accept or []:
                s.overrides[n] = True
            for n in reject or []:
                s.overrides[n] = False
            write_json(s._p("overrides.json"), s.overrides)
        rows = s.reselect(float(sensitivity if sensitivity is not None else (s.analysis or {}).get("sensitivity", 1.0)))
        action = "summary"
    if action == "summary":
        by: dict[str, list] = {}
        for r in rows:
            by.setdefault(os.path.basename(str(r.get("folder") or "")), []).append(r)
        med = lambda v: round(float(np.median(v)), 4) if v else None

        def stats(rs):
            inc = [r for r in rs if r.get("included")]
            reasons: dict[str, int] = {}
            for r in rs:
                if not r.get("included"):
                    key = re.sub(r"[\d.]+", "#", str(r.get("reason") or "excluded"))[:90]
                    reasons[key] = reasons.get(key, 0) + 1
            return {"subs": len(rs), "included": len(inc), "exptime": sorted({r.get("exptime") for r in rs}),
                    "overridden": sum(1 for r in rs if r.get("overridden")),
                    "median_all": {k: med([r[k] for r in rs if isinstance(r.get(k), (int, float))]) for k in ("fwhm", "wfwhm", "roundness", "elongation", "nbstars", "bkg")},
                    "median_included": {k: med([r[k] for r in inc if isinstance(r.get(k), (int, float))]) for k in ("fwhm", "roundness", "elongation", "nbstars")},
                    "excluded_reasons": dict(sorted(reasons.items(), key=lambda kv: -kv[1])[:8])}
        return {"folder": s.folder, "sensitivity": (s.analysis or {}).get("sensitivity", 1.0), "overrides": len(s.overrides),
                "total": stats(rows), "by_folder": {k: stats(v) for k, v in sorted(by.items())}}
    sel = [r for r in rows if (folder_contains is None or folder_contains in str(r.get("folder")))
           and (included is None or bool(r.get("included")) == included)]
    if sort:
        key = "time" if sort == "time" else sort
        sel.sort(key=lambda r: (r.get(key) is None, r.get(key) if r.get(key) is not None else 0))
    cols = ("name", "exptime", "fwhm", "wfwhm", "roundness", "elongation", "nbstars", "bkg", "included", "overridden", "reason")
    out = [{k: (round(r[k], 4) if isinstance(r.get(k), float) else r.get(k)) for k in cols} for r in sel[:max_rows]]
    return {"matched": len(sel), "shown": len(out), "rows": out}


@tool("wait_job", "Wait for a job (pipeline stage, Siril script, tool, plate solve) up to wait_s seconds and report it.",
      {"job_id": {"type": "string"}, "wait_s": {"type": "number", "minimum": 0, "maximum": WAIT_MAX}, "full_result": {"type": "boolean"}},
      required=("job_id",), long=True)
def wait_job(ctx, job_id: str, wait_s: float = 600, full_result: bool = False):
    out = _wait(ctx, job_id, wait_s)
    if out.get("state") == "done" and (out.get("result") or {}).get("tool"):
        _note_tool_run(ctx, out)                                   # a run_tool job that outlived run_tool's wait
    if full_result and out["state"] not in ACTIVE:
        out = _job_brief(ctx, job_id, full=True)
    return out


@tool("cancel_job", "Cancel a running or queued job (yours; ask the user before cancelling theirs).", {"job_id": {"type": "string"}}, required=("job_id",))
def cancel_job(ctx, job_id: str):
    srv = _srv(ctx)
    j = srv.JOBS.get(job_id)
    if j is None:
        raise ToolError(f"no job {job_id}")
    if j.get("agent_task") != ctx.task_id and j.get("origin") != "agent":
        raise ToolError(f"job {job_id} is not this task's (it is {j.get('origin') or 'the user'}'s): ask the user")
    srv.cancel_job(job_id)
    return _job_brief(ctx, job_id)


@tool("render", """
Render the dataset's finished picture with finishing params (the same chain as export, at preview size) and look at
it. Needs the restoration (run_pipeline kind=denoise, or all). Use it to iterate on params quickly, then export.
params.rotation (0 / 90 / 180 / 270 degrees clockwise, 0 = as shot) turns the rendered and exported picture.""",
      {"folder": {"type": "string"}, "params": {"type": "object"}, "max_side": {"type": "integer", "minimum": 400, "maximum": 2400}},
      required=("folder",), long=True)
def render(ctx, folder: str, params: dict | None = None, max_side: int = 1400):
    s = _session(ctx, folder)
    t0 = time.time()
    try:
        jpeg = s.preview_jpeg({**_srv(ctx).user_defaults()["params"], **(params or {})}, max_side=max_side)
    except Exception as e:                                         # noqa: BLE001
        raise ToolError(f"render failed: {type(e).__name__}: {str(e)[:600]}") from None
    return _show(ctx, jpeg, f"render {os.path.basename(s.dir)}", [f"Rendered {s.folder} with {json.dumps(params or {})} in {time.time() - t0:.0f} s"])


def _mosaic_manifest(ctx, panels: list[dict], target: str, execution: str) -> dict:
    from sirilpipe import dataset
    out = []
    ras, decs, scale, size = [], [], None, None
    for i, p in enumerate(panels):
        folders = [resolve(ctx, f) for f in (p.get("folders") or [])]
        if not folders:
            raise ToolError(f"panel {i}: no folders")
        fs = dataset.scan(folders)
        if not fs:
            raise ToolError(f"panel {i}: no light frames in {folders}")
        ra = p.get("ra_deg", fs.first.ra)
        dec = p.get("dec_deg", fs.first.dec)
        if ra is None or dec is None:
            raise ToolError(f"panel {i}: the headers have no RA / DEC; give ra_deg / dec_deg")
        ras.append(float(ra))
        decs.append(float(dec))
        scale = scale or fs.pixel_scale
        size = size or fs.size
        out.append({"id": str(p.get("id") or f"p{i + 1}"), "ra_deg": float(ra), "dec_deg": float(dec), "folders": folders})
    if not scale:
        raise ToolError("the pixel scale is unknown (FOCALLEN / XPIXSZ missing): cannot size the footprint")
    fw, fh = size[0] * scale / 60, size[1] * scale / 60
    ra0 = float(np.degrees(np.arctan2(np.mean(np.sin(np.radians(ras))), np.mean(np.cos(np.radians(ras)))))) % 360
    dec0 = float(np.mean(decs))
    cosd = math.cos(math.radians(dec0))
    dx = [((r - ra0 + 180) % 360 - 180) * cosd * 60 for r in ras]
    dy = [(d - dec0) * 60 for d in decs]
    w = (max(dx) - min(dx)) + max(fw, fh)
    h = (max(dy) - min(dy)) + max(fw, fh)
    return {"project_id": re.sub(r"[^A-Za-z0-9_-]+", "_", target)[:40] or "mosaic", "target": target, "execution": execution,
            "footprint": {"ra_deg": ra0, "dec_deg": dec0, "width_arcmin": round(w, 2), "height_arcmin": round(h, 2), "angle_deg": 0.0},
            "panels": out}


@tool("plan_mosaic", """
Build the manifest for a mosaic from its panels' session folders (panel centres from the subs' RA / DEC headers,
the footprint from their extent and the field size) and, with run=true, queue the pipeline's mosaic job (each panel
calibrated, stacked and plate-solved on its own, then projected on one canvas with Siril: seqplatesolve,
seqapplyreg -framing=max, stack -maximize, feathered; the finishing chain then runs on the linear mosaic).
execution=native: one set of subs whose pointing changes (a smart telescope's own mosaic mode): give one panel.""",
      {"panels": {"type": "array", "items": {"type": "object", "properties": {"id": {"type": "string"}, "folders": {"type": "array", "items": {"type": "string"}},
                                                                              "ra_deg": {"type": "number"}, "dec_deg": {"type": "number"}}}, "minItems": 1},
       "target": {"type": "string"}, "execution": {"type": "string", "enum": ["panels", "native"]}, "run": {"type": "boolean"},
       "stack_params": {"type": "object"}, "params": {"type": "object"}, "wait_s": {"type": "number", "minimum": 0, "maximum": WAIT_MAX}},
      required=("panels", "target"), long=True)
def plan_mosaic(ctx, panels: list, target: str, execution: str = "panels", run: bool = False, stack_params: dict | None = None,
                params: dict | None = None, wait_s: float = 600):
    from sirilpipe import mosaic as mosaic_mod
    m = _mosaic_manifest(ctx, panels, target, execution)
    try:
        m = mosaic_mod.normalise_manifest(m)
    except ValueError as e:
        raise ToolError(f"bad manifest: {e}") from None
    if not run:
        return {"manifest": m, "note": "run_pipeline(kind='mosaic', folder=<all panel folders joined with ':'>, stack_params={'mosaic': manifest}) or plan_mosaic(run=true)"}
    folder = os.pathsep.join(sorted({f for p in m["panels"] for f in p["folders"]}))
    j = _queue(ctx, {"kind": "mosaic", "folder": folder, "stack_params": {**(stack_params or {}), "mosaic": m, "autofinish": False, "hypertune": False},
                     "params": params or {},
                     "label": f"agent: mosaic {target}"})
    out = _wait(ctx, j["id"], wait_s)
    out["manifest"] = m
    out["folder"] = folder
    return out


# ----------------------------------------------------------------------------------------------- Siril and tools

@tool("siril", """
Operate Siril CLI directly: a live siril-cli session for this task (Siril's pipe mode) that keeps its state between
calls - the loaded image, the current folder, the open sequence, its settings - like typing at the Siril prompt.
Give one or more commands (run in order; it stops at the first error); each comes back with its status and log.
view=true then shows the image now in memory (saved to a scratch FITS and stretched for display only), so you can
run a command, look, adjust, and run the next. Every successful command is appended to work/scripts/siril-session.ssf
(the session as a reproducible script). Use it for everything: preprocessing (cd, link, calibrate, register,
seqapplyreg, stack), image work (load, crop, subsky, platesolve, spcc, makepsf / rl, denoise, starnet, ght, asinh,
satu, clahe, pm, rgbcomp, savetif ...), `help <command>` for usage. A long command can take a long timeout_s (it holds
the job lock while it runs); a command still running at the timeout keeps running - call again with commands=[] to
keep reading. siril_run is the same as a one-shot script through the job queue (visible in the Jobs tab).
cwd: the folder to work in (a new session starts there; a running one changes to it with cd before the commands - the
library is readable, write into the output volume). restart=true starts a fresh session; stop=true ends it.""",
      {"commands": {"type": "array", "items": {"type": "string", "maxLength": 20000}, "maxItems": 100},
       "view": {"type": "boolean"}, "region": {"type": ["string", "array"]}, "one_to_one": {"type": "boolean"},
       "stretch": {"type": "string", "enum": ["auto", "stf", "asinh", "none"]},
       "timeout_s": {"type": "number", "minimum": 5, "maximum": 14400}, "restart": {"type": "boolean"}, "cwd": {"type": "string"},
       "stop": {"type": "boolean"}}, long=True)
def siril(ctx, commands: list | None = None, view: bool = False, region=None, one_to_one: bool = False, stretch: str = "auto",
          timeout_s: float = 900, restart: bool = False, cwd: str | None = None, stop: bool = False):
    if stop:
        ctx.mgr.close_siril(ctx.task_id)
        return "Siril session closed (the next siril call starts a new one)."
    folder = resolve(ctx, cwd) if cwd else None
    if folder and not os.path.isdir(folder):
        raise ToolError(f"cwd {folder} is not a folder")
    fresh = restart or not ctx.mgr.sirils.get(ctx.task_id) or not ctx.mgr.sirils[ctx.task_id].alive()
    try:
        sess = ctx.siril(restart=restart, cwd=folder)
    except Exception as e:                                         # noqa: BLE001
        raise ToolError(f"cannot start siril-cli: {e}") from None
    srv = _srv(ctx)
    if fresh:
        # Siril's own `starnet` command needs the StarNet executable in its preferences (as a user sets it once in the GUI)
        exe = os.path.join(os.environ.get("STARNET_DIR", "/opt/starnet2"), "starnet2")
        if os.path.isfile(exe):
            try:
                with sess.lock:
                    sess.run(f"set core.starnet_exe={exe}", 20)
            except (RuntimeError, ValueError):
                pass
    results, t_end = [], time.time() + float(timeout_s)
    cmds = [c for c in (commands or []) if c and c.strip()]
    if folder and not fresh:
        # a running session keeps its folder: cwd moves it there first (Siril's own cd, recorded like any command)
        cmds = [f'cd "{folder}"'] + cmds
    if not cmds and not view:
        extra = sess.drain(min(60.0, float(timeout_s)))
        return {"session": "running", "output_since_last_call": extra or "(nothing new)"}
    for c in cmds:
        for one in [ln for ln in c.splitlines() if ln.strip() and not ln.strip().startswith("#")]:
            # one heavy thing at a time on this machine: the command waits for a running job and keeps queued jobs waiting
            left = t_end - time.time()
            if left <= 0:
                results.append({"command": one, "status": "not run", "log": ["the call's timeout was used up"]})
                break
            if not srv.JOB_LOCK.acquire(timeout=max(1.0, left)):
                running = [j.get("label") for j in srv.JOBS.values() if j.get("state") in ("running", "paused")]
                raise ToolError(f"a job is running ({', '.join(map(str, running)) or 'unknown'}): wait for it (wait_job) and try again")
            try:
                with sess.lock:
                    r = sess.run(one, max(5.0, t_end - time.time()), ctx.interrupted)
            except (RuntimeError, ValueError) as e:
                raise ToolError(str(e)) from None
            finally:
                srv.JOB_LOCK.release()
            results.append(r)
            if r["status"] != "success" and r["status"] != "skipped":
                break
        if results and results[-1]["status"] not in ("success", "skipped"):
            break
    out = {"results": results, "script": os.path.relpath(os.path.join(ctx.work_dir, "scripts", "siril-session.ssf"), ctx.work_dir)}
    if results and results[-1]["status"] == "timeout":
        out["note"] = "the last command is still running in the session: call siril with commands=[] to keep reading its output"
    ok = not results or results[-1]["status"] in ("success", "skipped")
    if view and ok:
        scratch = os.path.join(ctx.work_dir, ".siril_view")
        os.makedirs(scratch, exist_ok=True)
        target = os.path.join(scratch, "current")
        for f in glob.glob(target + ".*"):
            os.remove(f)
        if not srv.JOB_LOCK.acquire(timeout=120):
            raise ToolError("a job is running: the view waits for it; try again")
        try:
            with sess.lock:
                r = sess.run(f'save "{target}"', 120)
        finally:
            srv.JOB_LOCK.release()
        saved = sorted(glob.glob(target + ".*"))
        if r["status"] == "success" and saved:
            # Siril reports the save before a large file is fully on disk: wait until its size stops changing
            last, t_w = -1, time.time() + 60
            while time.time() < t_w:
                size = os.path.getsize(saved[0])
                if size == last and size > 0:
                    break
                last = size
                time.sleep(0.5)
        if r["status"] != "success" or not saved:
            out["view"] = f"no image to show ({' '.join(r['log'][-3:]) or r['status']}): load one first"
        else:
            try:
                disp, info, box, how = _load_display(saved[0], stretch, True, region, one_to_one, 1280)
            except (imaging.ImageError, ValueError, OSError) as e:
                out["view"] = (f"the commands ran, but the view could not be read ({e}): `save <name>` in the session and look at "
                               "that file with view_image")
                return out
            jpeg, sc = imaging.to_jpeg(disp, 1280)
            res = _show(ctx, jpeg, "siril current image", [f"the image in Siril's memory: {info['width']} x {info['height']}, {info['channels']} channel(s); {how}"])
            res.texts.insert(0, json.dumps(out, indent=1))
            return res
    if not ok:
        return Result(texts=[json.dumps(out, indent=1)], error=True)
    return out


@tool("siril_run", """
Run a Siril script (siril-cli, headless, Siril 1.4) in a working folder (default: your task work folder) through the
job queue. The script is Siril commands, one per line, exactly as in a .ssf file: cd, convert, calibrate, register,
seqapplyreg, stack, load, save, savetif, subsky, spcc, pcc, platesolve, autostretch, ght, asinh, satu, rmgreen,
starnet, denoise, makepsf, rl, crop, resample, pm (pixel math), pyscript <community script> ... `requires 1.4.0`,
`setext fit` and `set32bits` are added unless your script sets them. Paths in the script are relative to the
folder. Returns the log tail and the files the script wrote, or the error lines. The siril-commands skill has the
syntax; `help <command>` in a script prints Siril's own usage.""",
      {"script": {"type": "string", "maxLength": 200000}, "cwd": {"type": "string"}, "label": {"type": "string", "maxLength": 80},
       "wait_s": {"type": "number", "minimum": 0, "maximum": WAIT_MAX}, "timeout_s": {"type": "number", "minimum": 0},
       "mem_ratio": {"type": "number", "minimum": 0.1, "maximum": 0.9}}, required=("script",), long=True)
def siril_run(ctx, script: str, cwd: str | None = None, label: str | None = None, wait_s: float = 900, timeout_s: float = 0,
              mem_ratio: float = 0.6):
    folder = writable(ctx, cwd or ctx.work_dir)
    os.makedirs(folder, exist_ok=True)
    stage = re.sub(r"[^A-Za-z0-9_.-]+", "_", label or "agent")[:40] or "agent"
    j = _queue(ctx, {"kind": "agent", "params": {"op": "siril", "script": script, "cwd": folder, "stage": f"agent-{stage}",
                                                 "label": f"Siril: {label or 'agent script'}", "timeout_s": timeout_s, "mem_ratio": mem_ratio},
                     "label": f"agent: Siril {label or ''}".strip()})
    return _wait(ctx, j["id"], wait_s)


@tool("run_tool", """
Run one external tool on a FITS image through the job queue (output: a new FITS with the input's header):
  graxpert_bge (linear; options smoothing 0-1, correction subtraction|division), graxpert_denoise (strength 0-1),
  graxpert_deconv_obj / graxpert_deconv_stellar (linear; strength 0-1, psfsize = star FWHM px),
  starnet (options linear true|false, stride, stars_output: also write stars = input - starless),
  bxt (BlurXTerminator, linear; ss sharpen stars 0-1, sn sharpen nonstellar 0-1, ash halos -1..1, nsd PSF 0=auto,
       correct_only true), nxt (NoiseXTerminator; either dn 0-1 = one strength for all, or di 0-1 intensity + dc 0-1 colour
       separately - never dn with di/dc; it iterations),
  sxt (StarXTerminator; stars true writes the stars image too, unscreen true|false),
  cc_sharpen (mode Both|Stellar Only|Non-Stellar Only, stellar_amount, nonstellar_amount), cc_denoise (mode full|luminance,
  strength, color_strength), cc_superres (scale 2|3|4), cc_darkstar (mode additive|unscreen), cc_satellite (cli list),
  survey_bge (linear, plate-solved: removes what the narrowband sky survey cannot explain, so nebula that fills the frame stays; smoothing 0-1),
  hms (VeraLux HyperMetric Stretch, linear starless in, stretched out: keeps the channel ratios; sky 0.10 = the target sky level,
       protect 0-1.5 = highlight protection; levels the channels' sky first; black and white point are measured),
  ha_leak (linear dual-band image after SPCC, before the stretch: the Ha that the sensor's green and blue filters let through, from SPCC's sensor
       curves, out of G and B; then give palette ha_leak_removed = true; options spcc_sensor, spcc_filter, spcc_white_ref as SPCC ran),
  palette (stretched starless, dual-band only: palette foraxx|sho|hso|osh|ohs|hos|hoo|hoo_improved|hoo_warm|nbn; oiii_boost 1 = OIII at the level
       of Ha; formula auto|classic|improved|advanced|nonlinear_s2 = the community script's own formula; ha_luminance 0-1;
       ha_leak_removed true after ha_leak, else 0.3 of the stretched red is taken out of the OIII),
  own_colour (stretched starless; linear = path of the linear starless image, amount 1 = as colourful as the data; sky masked, no channel clips).
Cosmic Clarity and StarNet in non-linear mode expect a stretched image in [0, 1]. A tool that is not installed or not
licensed is reported as such (status shows what is available). RC-Astro: an option equal to the tool's default (e.g. NXT
dn / di / dc 0.9) is not written on the command line - the tool applies the same default; the result's
effective_parameters list every value used.""",
      {"tool": {"type": "string", "enum": ["graxpert_bge", "graxpert_denoise", "graxpert_deconv_obj", "graxpert_deconv_stellar", "starnet", "bxt", "nxt", "sxt",
                                           "cc_sharpen", "cc_denoise", "cc_superres", "cc_darkstar", "cc_satellite",
                                           "survey_bge", "hms", "ha_leak", "palette", "own_colour"]},
       "input": {"type": "string"}, "output": {"type": "string"}, "options": {"type": "object"},
       "device": {"type": "string", "enum": ["auto", "gpu", "cpu"]}, "wait_s": {"type": "number", "minimum": 0, "maximum": WAIT_MAX}},
      required=("tool", "input", "output"), long=True)
def run_tool(ctx, tool: str, input: str, output: str, options: dict | None = None, device: str = "auto", wait_s: float = 900):
    src = resolve(ctx, input)
    if not src.lower().endswith((".fit", ".fits", ".fts")):
        raise ToolError("the tools take FITS input: save the image as FITS with Siril first")
    dst = writable(ctx, output)
    if tool == "own_colour" and (options or {}).get("linear"):
        options = {**options, "linear": resolve(ctx, str(options["linear"]))}
    j = _queue(ctx, {"kind": "agent", "params": {"op": "tool", "tool": tool, "input": src, "output": dst, "options": options or {}, "device": device},
                     "label": f"agent: {tool}"})
    out = _wait(ctx, j["id"], wait_s)
    _note_tool_run(ctx, out)
    return out


def _note_tool_run(ctx, out: dict) -> None:
    """Record a finished, successful run_tool job (tool, output files) on the task: delivery checks that RC-Astro was run
    where licensed and that every tool result was looked at."""
    res = out.get("result") or {}
    if out.get("state") != "done" or not res.get("ok"):
        return
    meta = res.get("meta") or {}
    files = [os.path.realpath(f) for f in (res.get("output"), meta.get("stars_path"), meta.get("stars_output")) if isinstance(f, str) and f]
    rec = {"tool": res.get("tool"), "outputs": files, "at": time.time()}
    try:
        ctx.mgr.update(ctx.task_id, lambda t: t.setdefault("tool_runs", []).append(rec))
    except AttributeError:
        pass


@tool("normalise_subs", """
Put the frames of a registered sequence (what seqapplyreg wrote: r_...) on one photometric scale, in place: each frame's channels
are multiplied by the flux ratio of stars confirmed in several frames. Run it between seqapplyreg and stack whenever
transparency, nights, exposures or gains differ, then stack with -norm=add. scale=one (default): everything into one
stack; scale=per_exposure: each exposure time at its own scale, to stack separately and join with blend_exposures.
Reports the factors and the hazy frames; when it cannot measure, it says why and changes nothing.""",
      {"seq": {"type": "string"}, "scale": {"type": "string", "enum": ["one", "per_exposure"]},
       "wait_s": {"type": "number", "minimum": 0, "maximum": WAIT_MAX}}, required=("seq",), long=True)
def normalise_subs(ctx, seq: str, scale: str = "one", wait_s: float = 900):
    p = resolve(ctx, seq, must_exist=False)
    path = next((c for c in (p, p + ".seq", p + "_.seq", p.rstrip("_") + "_.seq") if c.endswith(".seq") and os.path.isfile(c)), None)
    if not path:
        raise ToolError(f"no .seq file for {seq!r}")
    path = writable(ctx, path)
    j = _queue(ctx, {"kind": "agent", "params": {"op": "normalise", "seq": path, "scale": scale}, "label": "agent: photometric normalisation"})
    return _wait(ctx, j["id"], wait_s)


@tool("blend_exposures", """
Join linear stacks of different sub exposures (e.g. 15 s and 60 s) into one linear image: brightness matched by star
photometry, sub-pixel aligned, star sizes matched, weighted by inverse variance; where the long exposure is clipped the short one takes over (bright cores).
All stacks must come from ONE registration (register the merged sequence once, seqapplyreg once, stack each exposure
without -maximize). stacks: [{"path": "s60.fit", "exptime": 60}, {"path": "s15.fit", "exptime": 15}] - exptime is one
sub's seconds (default: the stack header's).""",
      {"stacks": {"type": "array", "minItems": 2, "maxItems": 6, "items": {"type": "object", "properties": {"path": {"type": "string"}, "exptime": {"type": "number"}},
                                                                       "required": ["path"]}},
       "output": {"type": "string"}, "wait_s": {"type": "number", "minimum": 0, "maximum": WAIT_MAX}}, required=("stacks", "output"), long=True)
def blend_exposures(ctx, stacks: list, output: str, wait_s: float = 900):
    items = [{"path": resolve(ctx, str(s["path"])), "exptime": s.get("exptime")} for s in stacks]
    j = _queue(ctx, {"kind": "agent", "params": {"op": "blend", "stacks": items, "output": writable(ctx, output)}, "label": "agent: exposure blend"})
    return _wait(ctx, j["id"], wait_s)


@tool("plate_solve", """
Plate-solve an image with Siril (the local Gaia catalogue when installed, else Siril's online catalogues). Writes a
solved FITS copy (output, default <name>_solved.fit beside your work) and returns centre, pixel scale, rotation and
field of view. The centre comes from the header's RA / DEC; give focal_mm and pixel_um when the header lacks them.""",
      {"path": {"type": "string"}, "output": {"type": "string"}, "focal_mm": {"type": "number", "minimum": 1},
       "pixel_um": {"type": "number", "minimum": 0.1}, "wait_s": {"type": "number", "minimum": 0, "maximum": WAIT_MAX}},
      required=("path",), long=True)
def plate_solve(ctx, path: str, output: str | None = None, focal_mm: float | None = None, pixel_um: float | None = None, wait_s: float = 600):
    src = resolve(ctx, path)
    dst = writable(ctx, output or os.path.join(ctx.work_dir, os.path.splitext(os.path.basename(src))[0] + "_solved.fit"))
    j = _queue(ctx, {"kind": "agent", "params": {"op": "platesolve", "input": src, "output": dst, "focal_mm": focal_mm, "pixel_um": pixel_um},
                     "label": "agent: plate solve"})
    out = _wait(ctx, j["id"], wait_s)
    res = out.get("result") or {}
    if res.get("ok") and res.get("pixel_scale"):
        wcs, W, H, _ = _header_wcs(dst)
        if W:
            res["field_deg"] = [round(W * res["pixel_scale"] / 3600, 3), round(H * res["pixel_scale"] / 3600, 3)]
    return out


@tool("siril_scripts", """
The Siril community scripts (siril-scripts repository, plus your scripts folder: the studio's VeraLux_ImageMM.py - the
pipeline's ImageMM - and the ones you installed): list them by folder, search by
name, show a script's header (its usage, arguments and whether it needs a GUI), or install a new script from a URL
(raw .py / .ssf file, or a git repository) into your scripts folder. Run them with siril_run: `pyscript <path> args`
for Python scripts; an .ssf script is plain Siril commands - read it and run its lines (with your own paths) through
siril_run.""",
      {"action": {"type": "string", "enum": ["list", "search", "show", "install"]}, "query": {"type": "string"},
       "path": {"type": "string"}, "url": {"type": "string"}, "name": {"type": "string"}}, required=("action",))
def siril_scripts(ctx, action: str, query: str | None = None, path: str | None = None, url: str | None = None, name: str | None = None):
    repo = os.path.join(os.environ.get("HOME", ""), ".local", "share", "siril-scripts")
    mine = os.path.join(ctx.workspace, "scripts")
    os.makedirs(mine, exist_ok=True)
    roots = [r for r in (repo, mine) if os.path.isdir(r)]

    def all_scripts():
        for r in roots:
            for p in glob.glob(os.path.join(r, "**", "*"), recursive=True):
                if p.endswith((".py", ".ssf")) and "/.git/" not in p:
                    yield p
    if action == "list":
        by: dict[str, list[str]] = {}
        for p in all_scripts():
            by.setdefault(os.path.relpath(os.path.dirname(p), os.path.dirname(repo) if p.startswith(repo) else ctx.workspace), []).append(os.path.basename(p))
        return {"roots": roots, "scripts": {k: sorted(v) for k, v in sorted(by.items())}}
    if action == "search":
        q = (query or "").lower()
        if not q:
            raise ToolError("search needs a query")
        hits = []
        for p in all_scripts():
            try:
                head = open(p, encoding="utf-8", errors="replace").read(6000).lower()
            except OSError:
                continue
            if q in os.path.basename(p).lower() or q in head:
                hits.append(p)
        return {"query": query, "hits": hits[:60]}
    if action == "show":
        p = resolve(ctx, path or "", must_exist=False)
        if not os.path.exists(p):
            cand = [s for s in all_scripts() if os.path.basename(s) == os.path.basename(path or "")]
            if not cand:
                raise ToolError(f"no script {path}")
            p = cand[0]
        txt = open(p, encoding="utf-8", errors="replace").read()
        args = sorted(set(re.findall(r"add_argument\(\s*['\"](-{1,2}[\w-]+)", txt)))
        gui = bool(re.search(r"PyQt6|QApplication|tkinter|ttkbootstrap", txt))
        return {"path": p, "lines": txt.count("\n"), "command_line_arguments": args, "has_gui_code": gui,
                "headless_note": ("Python scripts with a GUI only run headless when they parse command-line arguments "
                                  "(argparse / sys.argv) and skip the window then; read their main() before relying on them" if gui else ""),
                "head": txt[:6000]}
    if action == "install":
        if not url:
            raise ToolError("install needs a url")
        import subprocess
        import urllib.request
        if url.endswith(".git") or re.match(r"^https://(github\.com|gitlab\.com|codeberg\.org)/[^/]+/[^/]+/?$", url):
            dest = os.path.join(mine, re.sub(r"[^A-Za-z0-9_.-]+", "_", name or url.rstrip("/").split("/")[-1].removesuffix(".git")))
            if os.path.exists(dest):
                r = subprocess.run(["git", "-C", dest, "pull", "--ff-only"], capture_output=True, text=True, timeout=180)
            else:
                r = subprocess.run(["git", "clone", "--depth", "1", url, dest], capture_output=True, text=True, timeout=300)
            if r.returncode != 0:
                raise ToolError(f"git failed: {(r.stderr or r.stdout)[-800:]}")
            files = [os.path.relpath(p, dest) for p in glob.glob(os.path.join(dest, "**", "*"), recursive=True) if p.endswith((".py", ".ssf"))]
            return {"installed": dest, "scripts": files[:100]}
        fname = re.sub(r"[^A-Za-z0-9_.-]+", "_", name or url.split("?")[0].rstrip("/").split("/")[-1])
        if not fname.endswith((".py", ".ssf")):
            raise ToolError("a single-file install must be a .py or .ssf script (give name=... if the URL has no file name)")
        req = urllib.request.Request(url, headers={"User-Agent": "AstroPhoto-Studio"})
        data = urllib.request.urlopen(req, timeout=60).read(5 * 2**20)
        dest = os.path.join(mine, fname)
        with open(dest, "wb") as f:
            f.write(data)
        return {"installed": dest, "bytes": len(data), "note": "read it (siril_scripts action=show) before running it"}
    raise ToolError(f"unknown action {action}")


# ----------------------------------------------------------------------------------------------- eyes

@tool("view_image", """
Look at an image (FITS, TIFF, PNG, JPEG; a raw CFA sub shows as 2x2 super-pixels). Linear data is auto-stretched for
display only (the file is untouched) and the label says so; stretch=none shows it as stored. region: full | center |
top-left | top-right | bottom-left | bottom-right | top | bottom | left | right, or [x0, y0, x1, y1] (fractions of the
frame, or pixels). one_to_one=true: native pixels (a max_side window round the region) - always check stars, noise and
artefacts at 1:1 before calling a picture finished. The user sees the image in the chat too.""",
      {"path": {"type": "string"}, "region": {"type": ["string", "array"]}, "one_to_one": {"type": "boolean"},
       "stretch": {"type": "string", "enum": ["auto", "stf", "asinh", "none"]}, "linked": {"type": "boolean"},
       "max_side": {"type": "integer", "minimum": 256, "maximum": 2048}, "label": {"type": "string", "maxLength": 120}},
      required=("path",))
def view_image(ctx, path: str, region=None, one_to_one: bool = False, stretch: str = "auto", linked: bool = True, max_side: int = 1280,
               label: str | None = None):
    p = resolve(ctx, path)
    try:
        disp, info, box, how = _load_display(p, stretch, linked, region, one_to_one, max_side)
    except imaging.ImageError as e:
        raise ToolError(str(e)) from None
    _note_view(ctx, p, one_to_one, region)
    jpeg, s = imaging.to_jpeg(disp, max_side)
    W, H = info["width"], info["height"]
    lines = [f"{label or os.path.basename(p)}: {W} x {H}, {info['channels']} channel(s); {how}",
             f"shown: x {box[0]}-{box[2]}, y {box[1]}-{box[3]} (top-down display rows) at {s:.3f}x" + (" (1:1)" if s >= 0.999 else "")]
    if info.get("cfa"):
        lines.append(info["cfa"])
    return _show(ctx, jpeg, label or os.path.basename(p), lines)


@tool("compare_images", """
Two to four images side by side (or 2 x 2), the same region of each, each stretched the same way: before / after a
step, two parameter choices, your result against a reference. Images of different sizes are compared by the same
fractional region.""",
      {"paths": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 4}, "labels": {"type": "array", "items": {"type": "string"}},
       "region": {"type": ["string", "array"]}, "one_to_one": {"type": "boolean"}, "stretch": {"type": "string", "enum": ["auto", "stf", "asinh", "none"]},
       "linked": {"type": "boolean"}, "max_side": {"type": "integer", "minimum": 512, "maximum": 2400}}, required=("paths",))
def compare_images(ctx, paths: list, labels: list | None = None, region=None, one_to_one: bool = False, stretch: str = "auto", linked: bool = True,
                   max_side: int = 1800):
    panels, lines = [], []
    per = max(256, max_side // min(len(paths), 2))
    for i, path in enumerate(paths):
        p = resolve(ctx, path)
        try:
            disp, info, box, how = _load_display(p, stretch, linked, region, one_to_one, per)
        except imaging.ImageError as e:
            raise ToolError(str(e)) from None
        _note_view(ctx, p, one_to_one, region)
        lab = (labels[i] if labels and i < len(labels) else os.path.basename(p))
        panels.append((disp, lab))
        lines.append(f"{chr(65 + i)} = {lab}: {info['width']} x {info['height']}, region x {box[0]}-{box[2]} y {box[1]}-{box[3]}; {how}")
    jpeg = imaging.montage(panels, max_side)
    return _show(ctx, jpeg, "compare " + " vs ".join(lab for _, lab in panels)[:100], lines)


@tool("image_stats", """
Measure an image (or a region of it): per-channel levels and percentiles, black / white clipping, sky level and noise,
sky colour balance (R/G, B/G), the gradient across a 5 x 5 grid of sky tiles (span in noise sigmas), star count,
FWHM and roundness (centre vs corners) and the saturated fraction. Objective numbers to back what you see.""",
      {"path": {"type": "string"}, "region": {"type": ["string", "array"]}, "stars": {"type": "boolean"}}, required=("path",))
def image_stats(ctx, path: str, region=None, stars: bool = True):
    p = resolve(ctx, path)
    try:
        a, info = imaging.load(p, debayer=True)
    except imaging.ImageError as e:
        raise ToolError(str(e)) from None
    if region is not None:
        x0, y0, x1, y1 = imaging.crop_box(a.shape[1:], region)
        a = a[:, y0:y1, x0:x1]
    out = {"path": p, "divisor_to_unit_range": info.get("divisor"), **imaging.stats(a, stars=stars)}
    if info.get("cfa"):
        out["note"] = info["cfa"]
    return out


@tool("histogram", """
The histogram of an image (or a region): per-channel percentiles, the sky peak and its width, how much sits at 0 and at
white, shadows / highlights share, the spread between the channels' peaks (colour cast), and a plot. Use it to place
black point, symmetry point (GHS SP) and stretch targets, and to spot clipping.""",
      {"path": {"type": "string"}, "region": {"type": ["string", "array"]}, "log_y": {"type": "boolean"}}, required=("path",))
def histogram(ctx, path: str, region=None, log_y: bool = True):
    a = _load_region(ctx, path, region)
    out, jpeg = analysis.histogram(a, log_y)
    return _show(ctx, jpeg, f"histogram {os.path.basename(path)}", [json.dumps({"path": resolve(ctx, path), **out}, indent=1)])


@tool("star_analysis", """
Stars across the field: FWHM and elongation in a 3 x 3 grid (curvature, tilt, tracking), saturated stars, star colours
from aperture photometry (natural spread, washed-out white, green / magenta off the blackbody locus), and the mean
radial profile of bright stars (dark rings from over-deconvolution or over-subtracted backgrounds, halos), with a map.""",
      {"path": {"type": "string"}, "region": {"type": ["string", "array"]}}, required=("path",))
def star_analysis(ctx, path: str, region=None):
    a = _load_region(ctx, path, region)
    out, jpeg = analysis.star_analysis(a)
    text = json.dumps({"path": resolve(ctx, path), **out}, indent=1)
    if jpeg is None:
        return text
    return _show(ctx, jpeg, f"stars {os.path.basename(path)}", [text])


@tool("diff_images", """
What a step changed, numerically and as a residual map: b (after) against a (before), same grid. Sky level and noise
before / after, the large-scale signal added or removed and whether it follows the object's own structure (a gradient
tool that ate nebulosity), star flux kept (photometry) and star size. Use it after every linear step (gradient removal,
deconvolution, denoise, star removal) - a step that deletes signal is undone.""",
      {"a": {"type": "string", "description": "before"}, "b": {"type": "string", "description": "after"}, "region": {"type": ["string", "array"]},
       "match_colour": {"type": "string", "enum": ["auto", "off"], "description": "auto: take out a colour calibration between a and b (per-channel gains measured on the stars) before comparing"}},
      required=("a", "b"))
def diff_images(ctx, a: str, b: str, region=None, match_colour: str = "auto"):
    A = _load_region(ctx, a, region)
    B = _load_region(ctx, b, region)
    out, jpeg = analysis.diff(A, B, match_colour)
    return _show(ctx, jpeg, f"diff {os.path.basename(b)} - {os.path.basename(a)}", [json.dumps({"a": resolve(ctx, a), "b": resolve(ctx, b), **out}, indent=1)])


@tool("background_map", """
The sky background across the frame (sky pixels only, objects and stars excluded): a coloured map, the linear gradient
(left-right, top-bottom, in % of the sky and in noise sigmas) and what is left after removing a plane (vignetting, amp
glow, light leaks). Use on linear data before and after gradient removal.""",
      {"path": {"type": "string"}, "cells": {"type": "integer", "minimum": 6, "maximum": 64}}, required=("path",))
def background_map(ctx, path: str, cells: int = 24):
    a = _load_region(ctx, path, None)
    out, jpeg = analysis.background_map(a, cells)
    return _show(ctx, jpeg, f"background {os.path.basename(path)}", [json.dumps({"path": resolve(ctx, path), **out}, indent=1)])


@tool("quality_report", """
The studio's finishing specification measured on a stretched (finished or nearly finished) picture: sky level, clipping,
white areas, sky tint and its uniformity, large-scale sky structure, sky pixel noise, stars kept / round / coloured /
physical colours - each pass / fail with its limit and what to change. Give `starless` (the stretched starless image the
stars were added to) for the star gates when you have it, and `linear` (the linear image before the stretch, same crop
and size) for how much of the subject's own colour the picture kept. Run it on every candidate final image.""",
      {"path": {"type": "string"}, "starless": {"type": "string"}, "linear": {"type": "string"}}, required=("path",))
def quality_report(ctx, path: str, starless: str | None = None, linear: str | None = None):
    a = _load_region(ctx, path, None)
    if a.shape[0] == 1:
        a = np.repeat(a, 3, 0)
    sl = None
    if starless:
        sl = _load_region(ctx, starless, None)
        if sl.shape[0] == 1:
            sl = np.repeat(sl, 3, 0)
        if sl.shape != a.shape:
            raise ToolError(f"starless {sl.shape} and picture {a.shape} differ in size")
    if imaging.looks_linear(a):
        raise ToolError("this image is linear (unstretched): the quality gates judge a stretched picture - use image_stats / background_map on linear data")
    lin = None
    if linear:
        lin = _load_region(ctx, linear, None)
        if lin.shape != a.shape:
            raise ToolError(f"linear {lin.shape} and picture {a.shape} differ in size: give the linear image of the same crop")
    return {"path": resolve(ctx, path), **analysis.quality_report(a, sl, lin)}


def _load_region(ctx, path: str, region):
    p = resolve(ctx, path)
    try:
        a, _ = imaging.load(p)
    except imaging.ImageError as e:
        raise ToolError(str(e)) from None
    if region is not None:
        x0, y0, x1, y1 = imaging.crop_box(a.shape[1:], region)
        a = a[:, y0:y1, x0:x1]
    return a


# ----------------------------------------------------------------------------------------------- reference

@tool("object_info", """
Research a target: SIMBAD (type, coordinates, size, magnitude, morphology, distance), the Wikipedia summary, and a
list of NASA image-library photos (Hubble, JWST, Spitzer...) for reference_image source=nasa. Use web_search for
observing reports, processing write-ups and published amateur images.""", {"name": {"type": "string", "maxLength": 120}}, required=("name",))
def object_info(ctx, name: str):
    return reference.lookup(name)


@tool("objects_in_field", """
The catalogued objects inside a plate-solved image (Messier, NGC, IC, Sharpless, LDN and named stars from Siril's own
catalogues, offline), with their pixel position in the displayed (top-down) image and size: to identify what is in the
frame, check framing and decide a crop.""", {"path": {"type": "string"}, "max_objects": {"type": "integer", "minimum": 1, "maximum": 300}},
      required=("path",))
def objects_in_field(ctx, path: str, max_objects: int = 80):
    from astropy.wcs import WCS
    import csv
    p = resolve(ctx, path)
    wcs_cards, W, H, bottom_up = _header_wcs(p)
    if not wcs_cards:
        raise ToolError("the image has no plate solution: plate_solve it first")
    w = WCS(wcs_cards)
    cat_dir = os.path.join(os.environ.get("APPDIR") or "/opt/siril", "usr", "share", "siril", "catalogue")
    files = {"messier": "messier.csv", "ngc": "ngc.csv", "ic": "ic.csv", "sh2": "sh2.csv", "ldn": "ldn.csv", "stars": "stars.csv"}
    found = []
    seen_alias: set[str] = set()
    for cat, fn in files.items():
        fp = os.path.join(cat_dir, fn)
        if not os.path.exists(fp):
            continue
        with open(fp, newline="", encoding="utf-8", errors="replace") as f:
            rows = list(csv.DictReader(f))
        ra = np.array([float(r["ra"]) for r in rows])
        dec = np.array([float(r["dec"]) for r in rows])
        x, y = w.all_world2pix(ra, dec, 0)
        ok = np.isfinite(x) & np.isfinite(y) & (x >= -0.02 * W) & (x < 1.02 * W) & (y >= -0.02 * H) & (y < 1.02 * H)
        for i in np.nonzero(ok)[0]:
            r = rows[i]
            if cat == "stars" and float(r.get("mag") or 99) > 6.5:
                continue
            nm = r["name"]
            if nm in seen_alias:
                continue
            for a_ in (r.get("alias") or "").split("/"):
                seen_alias.add(a_.strip().replace(" ", ""))
            yy = (H - 1 - y[i]) if bottom_up else y[i]
            found.append({"name": nm, "catalogue": cat, "alias": r.get("alias") or None, "x": round(float(x[i])), "y_display": round(float(yy)),
                          "diameter_arcmin": float(r["diameter"]) if r.get("diameter") else None, "mag": float(r["mag"]) if r.get("mag") else None})
    found.sort(key=lambda o: (-(o["diameter_arcmin"] or 0), o["mag"] or 99))
    c = w.all_pix2world([[W / 2, H / 2]], 0)[0]
    return {"image": p, "size": [W, H], "centre_ra_dec": [round(float(c[0]), 5), round(float(c[1]), 5)], "objects": found[:max_objects],
            "note": "x / y_display are pixels of the image as view_image shows it (top-down)"}


@tool("reference_image", """
What the target should look like, for comparison (never paste reference data into your image):
  source=survey: a sky-survey image. With `path` (a plate-solved FITS of yours) it is cut on that image's own plate
      solution - same centre, scale, rotation and framing - so stars and structures line up with yours; otherwise
      centred on `name` (SIMBAD) or ra/dec, fov_deg across, north up. survey: dss2_color (default), panstarrs, decals,
      sdss, 2mass, mellinger, dss2_red, dss2_blue, nsns_ha, nsns_oiii (narrowband emission), finkbeiner_ha.
  source=wikipedia: the lead photo of the object's Wikipedia article (often Hubble, ESO or a fine amateur image).
  source=nasa: a NASA image-library photo (index among object_info's nasa_images, or query).
  source=url: any image URL you found (a published processing of the target, APOD, ESA/Hubble, an AstroBin image).
Survey colours are calibrated differently from yours (DSS plates are photographic): judge structure, extent and
relative colour, not exact hue.""",
      {"source": {"type": "string", "enum": ["survey", "wikipedia", "nasa", "url"]}, "name": {"type": "string"}, "path": {"type": "string"},
       "ra_deg": {"type": "number"}, "dec_deg": {"type": "number"}, "fov_deg": {"type": "number", "minimum": 0.01, "maximum": 60},
       "rotation_deg": {"type": "number"}, "survey": {"type": "string", "enum": list(reference.SURVEYS)}, "index": {"type": "integer", "minimum": 0},
       "query": {"type": "string"}, "url": {"type": "string"}}, required=("source",))
def reference_image(ctx, source: str, name: str | None = None, path: str | None = None, ra_deg: float | None = None, dec_deg: float | None = None,
                    fov_deg: float | None = None, rotation_deg: float = 0.0, survey: str = "dss2_color", index: int = 0, query: str | None = None,
                    url: str | None = None):
    lines = []
    if source == "survey":
        desc = reference.SURVEYS[survey][1]
        if path:
            p = resolve(ctx, path)
            if not p.lower().endswith((".fit", ".fits", ".fts")):
                raise ToolError("path must be a plate-solved FITS file (plate_solve writes one)")
            wcs, W, H, _ = _header_wcs(p)
            if not wcs:
                raise ToolError(f"{p} has no plate solution: plate_solve it first")
            data = reference.survey_on_wcs(wcs, W, H, survey)
            lines.append(f"{survey}: {desc}; cut on the plate solution of {os.path.basename(p)} ({W} x {H}), displayed like view_image shows that file")
        else:
            if ra_deg is None or dec_deg is None:
                if not name:
                    raise ToolError("give path (a plate-solved image), or name, or ra_deg + dec_deg")
                ra_deg, dec_deg, rec = reference.resolve(name)
                if not fov_deg and rec and rec.get("galdim_majaxis"):
                    fov_deg = max(0.1, min(10.0, float(rec["galdim_majaxis"]) / 60 * 2.5))
            fov = fov_deg or 1.0
            try:
                data = reference.survey_at(ra_deg, dec_deg, fov, survey, rotation_deg)
            except Exception as e:                                 # noqa: BLE001
                if survey not in ("dss2_color", "dss2_red"):
                    raise ToolError(f"hips2fits: {e}") from None
                data = reference.skyview(ra_deg, dec_deg, fov)
                desc = "DSS2 red from NASA SkyView (hips2fits did not answer)"
            lines.append(f"{survey}: {desc}; centred on RA {ra_deg:.4f} Dec {dec_deg:.4f}, {fov:.3f} deg across, north up, east left")
        label = f"reference {survey}"
    elif source == "wikipedia":
        if not name:
            raise ToolError("give the object name")
        data, cap = reference.wikipedia_image(name)
        lines.append(cap)
        label = f"reference wikipedia {name}"
    elif source == "nasa":
        if not (query or name):
            raise ToolError("give name or query")
        data, cap = reference.nasa_image(query or name, index)
        lines.append(cap)
        label = f"reference nasa {query or name}"
    else:
        if not url or not url.startswith(("http://", "https://")):
            raise ToolError("give an http(s) url of an image")
        data = reference._get(url, 60)
        lines.append(f"image from {url}")
        label = "reference url"
    try:
        disp = reference.decode(data)
    except Exception as e:                                         # noqa: BLE001
        raise ToolError(f"the reference could not be read: {e}") from None
    jpeg, _ = imaging.to_jpeg(disp, 1600)
    saved = os.path.join(ctx.work_dir, "reference", re.sub(r"[^A-Za-z0-9_.-]+", "_", label)[:60] + f"_{int(time.time())}.jpg")
    os.makedirs(os.path.dirname(saved), exist_ok=True)
    with open(saved, "wb") as f:
        f.write(jpeg)
    lines.append(f"saved as {saved} (use it with compare_images)")
    return _show(ctx, jpeg, label, lines)


# ----------------------------------------------------------------------------------------------- orientation

ROTATIONS = (0, 90, 180, 270)


def _rotation_arg(rotation) -> int:
    try:
        r = int(rotation)
    except (TypeError, ValueError):
        raise ToolError(f"rotation is 0, 90, 180 or 270 (degrees clockwise from the picture as shot), not {rotation!r}") from None
    if r not in ROTATIONS:
        raise ToolError(f"rotation is 0, 90, 180 or 270 (degrees clockwise from the picture as shot), not {rotation!r}")
    return r


@tool("rotate_image", """
Turn a FITS image to an orientation in quarter turns: `rotation` is where it ends, in degrees clockwise (as view_image
shows it) from the picture as shot - 0 / 90 / 180 / 270. The pixels are transposed exactly (nothing resampled, no
borders, no crop) and the plate solution is carried over exactly (CRPIX, the PC / CD matrix and the SIP distortion
turned with the axes), so plate_solve, reference_image and objects_in_field keep working on the copy. The file records
its orientation (header ROTCW), so rotation=0 on a turned copy cancels the rotation (back to as shot) and 90 on a file
already at 90 changes nothing. Writes a copy (default <name>_rot<deg>.fit beside the input; the input is never
changed unless output names it) and shows it. A CFA (Bayer mosaic) file is refused: turning it changes the pattern -
turn it after debayering. To deliver the finished picture turned, save_output takes the same rotation; the studio
pipeline's render / run_pipeline export take params.rotation.""",
      {"path": {"type": "string"}, "rotation": {"type": "integer", "enum": list(ROTATIONS)}, "output": {"type": "string"}},
      required=("path", "rotation"))
def rotate_image(ctx, path: str, rotation: int, output: str | None = None):
    from astropy.io import fits
    from sirilpipe import fitsio
    src = resolve(ctx, path)
    want = _rotation_arg(rotation)
    if os.path.splitext(src)[1].lower() not in imaging.FITS_EXT or src.lower().endswith(".fz"):
        raise ToolError("rotate_image turns FITS files (Siril's working format); a finished TIFF / PNG / JPEG is delivered turned with "
                        "save_output(rotation=...)")
    with fits.open(src, memmap=False) as hdul:
        hdu = next((h for h in hdul if getattr(h, "data", None) is not None and getattr(h.data, "ndim", 0) >= 2), None)
        if hdu is None:
            raise ToolError(f"{src}: no image data in the FITS file")
        data, hdr = np.array(hdu.data), hdu.header.copy()
    if data.ndim == 2 and str(hdr.get("BAYERPAT") or "").strip():
        raise ToolError(f"{src} is a CFA mosaic (BAYERPAT {hdr.get('BAYERPAT')}): a quarter turn changes its Bayer pattern - debayer first, then turn")
    if data.ndim == 3 and data.shape[0] not in (1, 3) and data.shape[-1] in (1, 3):
        raise ToolError(f"{src}: channels-last FITS {data.shape} - save it from Siril (channels first) and turn that")
    have = int(hdr.get("ROTCW", 0) or 0) % 360
    if have not in ROTATIONS:
        have = 0
    turn = (want - have) % 360
    out, hdr2 = fitsio.rotate_quarter(data, hdr, turn)
    hdr2["ROTCW"] = (want, "deg clockwise from the picture as shot")
    for k in ("BZERO", "BSCALE"):                                # the array is already scaled
        if k in hdr2:
            del hdr2[k]
    if output:
        dst = writable(ctx, output)
    else:
        stem, ext = os.path.splitext(os.path.basename(src))
        stem = re.sub(r"_rot(0|90|180|270)$", "", stem)
        dst = writable(ctx, os.path.join(os.path.dirname(src) if os.path.dirname(src).startswith(os.path.abspath(_srv(ctx).CONFIG["workdir"]))
                                         else ctx.work_dir, f"{stem}_rot{want}{ext}"))
    fits.PrimaryHDU(out, header=hdr2).writeto(dst, overwrite=True)
    h, w = out.shape[-2:]
    lines = [f"{os.path.basename(src)} was at {have} deg; turned {turn} deg clockwise -> {dst} ({w} x {h}, now {want} deg clockwise from as shot"
             + ("; the plate solution turned with it" if "CRPIX1" in hdr2 else "") + ")"]
    if turn == 0:
        lines.append("already in that orientation: the copy is unchanged")
    try:
        disp, _, _, how = _load_display(dst, "auto", True, None, False, 1280)
        jpeg, _ = imaging.to_jpeg(disp, 1280)
    except imaging.ImageError as e:
        return {"ok": True, "output": dst, "rotation": want, "turned_by": turn, "note": str(e)}
    return _show(ctx, jpeg, f"rotated {os.path.basename(dst)}", lines)


# ----------------------------------------------------------------------------------------------- results

@tool("save_output", """
Deliver an image to the user: a finished (stretched) picture is written as JPEG (quality 95, sRGB) and 16-bit TIFF
into the dataset's exports folder (the web UI's Export tab) with this task's name, and listed on the task. final=true
marks it as the task's result (the chat shows it as the final image). Keep intermediate files in your work folder;
only deliver what you have checked at full size and at 1:1. rotation (0 / 90 / 180 / 270 degrees clockwise from the
picture as shot; a file turned by rotate_image knows its own): the delivered picture's orientation, an exact quarter
turn; 0 delivers it as shot (cancels a turn), omitted keeps the file as it is.""",
      {"path": {"type": "string"}, "name": {"type": "string", "maxLength": 60}, "final": {"type": "boolean"}, "notes": {"type": "string", "maxLength": 4000},
       "tiff": {"type": "boolean"}, "rotation": {"type": "integer", "enum": list(ROTATIONS)}}, required=("path", "name"))
def save_output(ctx, path: str, name: str, final: bool = False, notes: str | None = None, tiff: bool = True, rotation: int | None = None):
    from PIL import Image
    from sirilpipe import export as export_mod
    p = resolve(ctx, path)
    if final:
        seen = (ctx.task.get("viewed") or {}).get(os.path.realpath(p)) or {}
        missing = [w for w, k in (("the full frame (view_image region=full)", "full"), ("1:1 (view_image one_to_one=true)", "one_to_one")) if not seen.get(k)]
        if missing:
            raise ToolError(f"not delivered: you have not inspected {p} at " + " or at ".join(missing) + ". Visual QC of the exact file "
                            "you deliver is required: look at the whole picture, then at 1:1 on the object's brightest part, its faint edge, "
                            "empty sky, a bright star and a corner. Fix every defect you see, then save_output(final=true) again.")
    try:
        a, info = imaging.load(p)
    except imaging.ImageError as e:
        raise ToolError(str(e)) from None
    warn = []
    if imaging.looks_linear(a):
        warn.append("this image looks linear (unstretched): the delivered picture will look almost black. Stretch it first unless that is intended.")
    have = int((info.get("header_keys") or {}).get("ROTCW") or 0) % 360
    have = have if have in ROTATIONS else 0
    want = have if rotation is None else _rotation_arg(rotation)
    if want != have:                                              # display-oriented (C, H, W): an exact quarter turn clockwise as seen
        a = np.ascontiguousarray(np.rot90(a, k=-(((want - have) % 360) // 90), axes=(1, 2)))
    folder = ctx.task.get("folder")
    if folder:
        out_dir = os.path.join(_session(ctx, folder).dir, "exports")
    else:
        out_dir = os.path.join(ctx.task_dir, "outputs")
    os.makedirs(out_dir, exist_ok=True)
    stem = f"agent_{ctx.task_id}_" + re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_")[:50]
    img = np.moveaxis(np.clip(a, 0, 1), 0, -1)
    if img.shape[2] == 1:
        img = np.repeat(img, 3, axis=2)
    u8 = (img * 255 + 0.5).astype(np.uint8)
    jpg = os.path.join(out_dir, stem + ".jpg")
    icc = export_mod.srgb_profile()
    Image.fromarray(u8).save(jpg, quality=95, subsampling=0, **({"icc_profile": icc} if icc else {}))
    out = {"jpg": jpg, "size": [int(img.shape[1]), int(img.shape[0])]}
    if tiff:
        import tifffile
        tif = os.path.join(out_dir, stem + ".tif")
        tifffile.imwrite(tif, (img * 65535 + 0.5).astype(np.uint16), photometric="rgb", compression="zlib")
        out["tif"] = tif
    side = os.path.join(out_dir, stem + ".json")
    with open(side, "w") as f:
        json.dump({"source": p, "task": ctx.task_id, "final": final, "notes": notes, "saved": time.time(), "goal": ctx.task.get("goal"),
                   "rotation_cw_deg": want}, f, indent=1)
    ctx.add_output({"name": name, "jpg": jpg, "tif": out.get("tif"), "source": p, "final": bool(final), "notes": notes, "at": time.time(),
                    "rotation": want})
    thumb, _ = imaging.to_jpeg(np.clip(a, 0, 1), 1280)
    turned = [f"orientation: {want} deg clockwise from as shot" + (f" (turned {(want - have) % 360} deg here)" if want != have else "")] if want or have else []
    r = _show(ctx, thumb, f"output {name}", [f"Saved {name}: {jpg}" + (f" and {out.get('tif')}" if out.get("tif") else ""), *turned, *warn])
    return r


@tool("finish_task", """
Report the task done: a short summary for the user (what you did, the tools and settings, what the data limited, and
anything you would do with more data). Call it after the final picture is saved with save_output(final=true). The
user can still give feedback and you continue in the same chat. It is refused while a licensed RC-Astro tool (BXT, NXT,
SXT) was never run in this task, or while a run_tool result was never looked at. owner_excluded (e.g. ["bxt"]) with
owner_words (the owner's words, quoted exactly) is only for tools the owner told you not to use.""",
      {"summary": {"type": "string", "maxLength": 12000}, "owner_excluded": {"type": "array", "items": {"type": "string", "enum": ["bxt", "nxt", "sxt"]}},
       "owner_words": {"type": "string", "maxLength": 2000}}, required=("summary",))
def finish_task(ctx, summary: str, owner_excluded: list | None = None, owner_words: str | None = None):
    t = ctx.task
    finals = [o for o in t.get("outputs", []) if o.get("final")]
    if not finals:
        raise ToolError("no final output yet: save the finished picture with save_output(final=true) first")
    excluded = {str(x).lower() for x in (owner_excluded or [])}
    if excluded and not (owner_words or "").strip():
        raise ToolError("owner_excluded needs owner_words: the owner's own words that exclude those tools, quoted exactly")
    runs = t.get("tool_runs") or []
    ran = {r.get("tool") for r in runs}
    skipped = [k for k in _rc_licensed() if k not in ran and k not in excluded]
    if skipped:
        raise ToolError("not finished: RC-Astro " + ", ".join(f"{k.upper()} ({RC_PRODUCTS[k]})" for k in skipped) + " is licensed here and "
                        "was never run in this task. These are the studio's professional restoration tools and are required at their "
                        "place in the chain: run them (run_tool), compare each result with its input and with any alternative you used "
                        "(compare_images at full frame and at 1:1, star_analysis, diff_images, image_stats), keep the better result, "
                        "rebuild the later steps from it, inspect again and deliver again. Only the owner can exclude a tool "
                        "(owner_excluded + owner_words).")
    viewed = t.get("viewed") or {}
    unseen = sorted({f for r in runs for f in r.get("outputs") or [] if os.path.exists(f) and not viewed.get(f)})
    if unseen:
        raise ToolError("not finished: these tool results were never looked at (view_image / compare_images): " + ", ".join(unseen[:12])
                        + ". Every step's result is visually inspected before the next step builds on it: look at each now; if one "
                        "shows a defect, go back to that step, fix it, and rebuild from there.")
    ctx.finish(summary)
    return {"ok": True, "final_outputs": [o["jpg"] for o in finals]}
