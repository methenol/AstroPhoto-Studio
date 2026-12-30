"""Programmatic API for other programs (automation, scripts, remote clients), mounted at /api/v1
by webui.server.

Jobs submitted here go into the same queue as the web UI's (one heavy job at a time) and show
up in its Jobs panel.  No authentication: it is meant for a private network (Tailscale).

    GET    /api/v1/health                   cheap reachability check (no heavy imports)
    GET    /api/v1                          version, devices, profiles, presets, job kinds, roots
    GET    /api/v1/profiles                 named restoration recipes (PROFILES)
    POST   /api/v1/datasets/resolve         does the server see these session folders? (subs, target, filter)
    GET    /api/v1/uploads?prefix=          uploaded files and sizes (to resume an upload)
    PUT    /api/v1/uploads/{path}           upload one file (raw body), for clients whose data the
                                            server cannot see (a field session on a laptop or phone)
    POST   /api/v1/jobs                     queue a job (idempotent per client_ref)
    GET    /api/v1/jobs?state=&client_ref=  jobs, newest first
    GET    /api/v1/jobs/{id}                one job: state, stage, progress, ETAs, outputs
    POST   /api/v1/mosaics                  queue a mosaic project: panels' sessions -> one image (idempotent per client_ref)
    GET    /api/v1/mosaics/{project_id}     the project's latest job: status, per-panel accepted integration, sky coverage, output
    POST   /api/v1/jobs/{id}/cancel         cancel (queued: removed; running: at the next checkpoint)
    GET    /api/v1/jobs/{id}/files/{name}   download an output (jpg / tif / json)
    GET    /api/v1/queue                    running + queued jobs in order, with positions and ETAs
    POST   /api/v1/queue/move               move a queued job to another position
    POST   /api/v1/agent/tasks              queue a processing-agent task on a session (idempotent per client_ref)
    GET    /api/v1/agent/tasks?state=&client_ref=   agent tasks, newest first
    GET    /api/v1/agent/tasks/{id}         one task: state, queue position, summary, final outputs
    POST   /api/v1/agent/tasks/{id}/message guidance for the agent (it reads it at its next step)
    POST   /api/v1/agent/tasks/{id}/cancel  stop the task and the jobs it queued
    GET    /api/v1/agent/tasks/{id}/files/{name}   download an output of the task

Paths are relative to the server's images folder (``--images``) or, with ``"source": "uploads"``,
to its uploads folder (``<workdir>/uploads``, or ``ASTROPHOTO_UPLOADS``).  Absolute paths are
taken as they are.
"""
from __future__ import annotations

import glob
import math
import os
import time

from fastapi import APIRouter, Body, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse

API_VERSION = 1
# what this server can do beyond the first v1, for clients that must not send a request an older server would half understand
FEATURES = ["sii_paths"]
SII_PALETTES = ("sho", "hso", "osh", "ohs", "hos")
FITS_EXT = ("*.fit", "*.fits", "*.fts", "*.FIT", "*.FITS", "*.FTS")

router = APIRouter(prefix="/api/v1", tags=["api"])
srv = None        # the webui.server module (set by mount)


def mount(app, server_module):
    global srv
    srv = server_module
    app.include_router(router)


# ------------------------------------------------------------------ helpers

def _uploads_root() -> str:
    return os.path.abspath(os.environ.get("ASTROPHOTO_UPLOADS") or os.path.join(srv.CONFIG["workdir"], "uploads"))


def _root(source: str | None) -> str:
    if source in (None, "", "images"):
        return srv.CONFIG["images"]
    if source == "uploads":
        return _uploads_root()
    raise HTTPException(400, f"unknown source {source!r} (images | uploads)")


def _resolve(path: str, source: str | None) -> str:
    if not path or not str(path).strip():
        raise HTTPException(400, "empty path")
    p = os.path.expanduser(str(path).strip())
    if os.path.isabs(p):
        return os.path.abspath(p)
    root = _root(source)
    full = os.path.abspath(os.path.join(root, p))
    if os.path.commonpath([full, root]) != root:
        raise HTTPException(400, f"path escapes the {source or 'images'} folder: {path}")
    return full


def _fits_in(d: str) -> list[str]:
    return sorted({f for ext in FITS_EXT for f in glob.glob(os.path.join(d, ext))})


def _child(d: str, name: str) -> str | None:
    """The sub-folder of ``d`` called ``name`` in any letter case."""
    try:
        for n in sorted(os.listdir(d)):
            if n.lower() == name and os.path.isdir(os.path.join(d, n)):
                return os.path.join(d, n)
    except OSError:
        pass
    return None


def _light_folders(d: str) -> list[str]:
    """The folders holding a session's subs: the folder itself (a DWARF ``DWARF_RAW_…`` folder, a
    Seestar ``*_sub`` folder), or its ``lights/`` folder and any ``lights/rejected/`` beside them."""
    if _fits_in(d):
        return [d]
    lights = _child(d, "lights")
    if lights and _fits_in(lights):
        out = [lights]
        rej = os.path.join(lights, "rejected")
        if os.path.isdir(rej) and _fits_in(rej):
            out.append(rej)
        return out
    return [d]


def _describe(folders: list[str]) -> dict:
    """What the server sees in a dataset's folders (the light frames are counted, not read)."""
    out = {"folders": folders, "exists": all(os.path.isdir(f) for f in folders), "n_fits": 0}
    files = [f for d in folders if os.path.isdir(d) for f in _fits_in(d)]
    subs = [f for f in files if not os.path.basename(f).lower().startswith(("stacked", "master"))]
    out["n_fits"] = len(subs)
    out["bytes"] = sum(os.path.getsize(f) for f in subs)
    if subs:
        try:
            fi = srv.read_info(subs[len(subs) // 2])
            out.update({"object": fi["object"], "filter": fi["filter"], "exptime": fi["exptime"],
                        "instrument": fi["instrument"], "date": fi["date"],
                        "total_min": round(fi["exptime"] * len(subs) / 60, 1)})
        except Exception as e:
            out["read_error"] = f"{type(e).__name__}: {e}"
    return out


def _dataset(body: dict) -> list[str]:
    """The light folders of a request: ``path`` (one session) or ``paths`` (several nights of one target)."""
    paths = body.get("paths") or ([body["path"]] if body.get("path") else [])
    if not paths:
        raise HTTPException(400, "give path (one session folder) or paths (several)")
    folders = []
    for p in paths:
        folders += _light_folders(_resolve(p, body.get("source")))
    return sorted(set(folders))


def _roi_percent(body: dict) -> float | None:
    """A request's ``roi_crop_percent``: a percentage of the frame in (0, 100); absent or 0: no crop."""
    v = body.get("roi_crop_percent")
    if v in (None, 0, 0.0):
        return None
    try:
        pct = float(v)
    except (TypeError, ValueError):
        raise HTTPException(400, f"roi_crop_percent must be a number, not {v!r}")
    if not 0 < pct < 100:
        raise HTTPException(400, f"roi_crop_percent must be between 0 and 100 (the percentage of the frame kept), not {pct:g}")
    return pct


def _roi_arcmin(body: dict) -> float | None:
    """A request's ``roi_crop_arcmin``: the arcminutes the crop's short side spans; absent or 0: not used."""
    v = body.get("roi_crop_arcmin")
    if v in (None, 0, 0.0):
        return None
    try:
        size = float(v)
    except (TypeError, ValueError):
        raise HTTPException(400, f"roi_crop_arcmin must be a number, not {v!r}")
    if not (math.isfinite(size) and size > 0):
        raise HTTPException(400, f"roi_crop_arcmin must be a positive number of arcminutes, not {size:g}")
    return size


def _roi_centring(body: dict) -> dict:
    """A request's ``roi_center`` (target | frame) and ``roi_target`` (a catalogue name or "ra,dec"), when given."""
    out = {}
    c = body.get("roi_center")
    if c not in (None, ""):
        if str(c).lower() not in ("target", "frame"):
            raise HTTPException(400, f"roi_center must be 'target' or 'frame', not {c!r}")
        out["roi_center"] = str(c).lower()
    t = body.get("roi_target")
    if t not in (None, ""):
        if not isinstance(t, str):
            raise HTTPException(400, f"roi_target must be a catalogue name or 'ra,dec' in degrees, not {t!r}")
        out["roi_target"] = t.strip()
    return out


def _sii_source(body: dict, kind: str, main: list[str], seen: dict) -> list[str]:
    """The light folders of a request's ``sii_paths``: the broadband sessions its SII is measured from; [] without the field."""
    from sirilpipe.dataset import is_dualband
    paths = body.get("sii_paths")
    if not paths:
        return []
    if not isinstance(paths, list):
        raise HTTPException(400, "sii_paths must be a list of session folders")
    if kind != "all":
        raise HTTPException(400, f"sii_paths goes with kind 'all', not {kind!r}")
    folders = _dataset({"paths": paths, "source": body.get("source")})
    if set(folders) & set(main):
        raise HTTPException(400, "a session is in both paths and sii_paths")
    broad = _describe(folders)
    if not broad["exists"]:
        raise HTTPException(404, f"folder not found on the server: {', '.join(f for f in folders if not os.path.isdir(f))}")
    if not broad["n_fits"]:
        raise HTTPException(422, f"no FITS subs in {', '.join(folders)}")
    if seen.get("filter") and not is_dualband(seen["filter"]):
        raise HTTPException(422, f"SII is measured for a dual-band picture; paths were taken through {seen['filter']}")
    if is_dualband(broad.get("filter") or ""):
        raise HTTPException(422, f"sii_paths must be broadband (UV/IR cut) sessions, not {broad['filter']}: a dual-band filter blocks SII")
    return folders


def _outputs(j: dict) -> list[dict]:
    res = j.get("result") if isinstance(j.get("result"), dict) else {}
    out = []
    for kind in ("jpg", "tif", "json"):
        f = res.get(kind)
        if isinstance(f, str) and os.path.isfile(f):
            out.append({"kind": kind, "name": os.path.basename(f), "bytes": os.path.getsize(f),
                        "url": f"/api/v1/jobs/{j['id']}/files/{os.path.basename(f)}"})
    return out


def _view(j: dict, full: bool = False) -> dict:
    v = srv._job_view(j)
    v["kind_label"] = v["label"]                 # _job_view's label is the kind's name
    v["label"] = j.get("label") or v.get("dataset")
    v["folders"] = srv.split_folders(j["folder"])
    v["outputs"] = _outputs(j)
    if not full:
        for k in ("log", "stages", "traceback", "device_state"):
            v.pop(k, None)
    return srv.clean_json(v)


def _job(job_id: str) -> dict:
    srv._load_jobs()
    j = srv.JOBS.get(job_id)
    if not j:
        raise HTTPException(404, f"no job {job_id}")
    return j


def _all_profiles() -> dict:
    """The pipeline's own profiles and the ones saved in the web UI ("user": True).  ``default`` = the defaults in force: what the
    user set in them wins over the profile's own stack_params (its autofinish off); start_job puts them under every job."""
    user, base = srv.user_defaults()["stack_params"], srv.PROFILES["default"]
    out = {**srv.PROFILES, "default": {**base, "stack_params": {k: v for k, v in base["stack_params"].items() if k not in user}}}
    for name, p in srv.userconf.load(srv.CONFIG["workdir"])["profiles"].items():
        if name not in out:
            out[name] = {"label": f"{name} (saved in the web UI)", "user": True, **{g: p.get(g) or {} for g in srv.userconf.GROUPS}}
    return out


def _profiles() -> dict:
    PROFILES, STACK_DEFAULTS = _all_profiles(), srv.stack_defaults()
    return {name: {"label": p.get("label", name), "stack_params": p.get("stack_params", {}),
                   "params": p.get("params", {}), **({"user": True, "export": p["export"]} if p.get("user") else {}),
                   "effective": {k: {**STACK_DEFAULTS, **p.get("stack_params", {})}[k]
                                 for k in ("deconv_method", "ai_deconvolution", "imagemm_n2n", "star_remover", "scale")}}
            for name, p in PROFILES.items()}


# ------------------------------------------------------------------ info

@router.get("/health")
def health():
    running = [j for j in list(srv.JOBS.values()) if j["state"] in ("running", "paused")]
    return {"ok": True, "api": API_VERSION, "version": srv.__version__, "features": FEATURES, "busy": bool(running),
            "queued": len(srv.QUEUE), "time": time.time()}


@router.get("")
def info():
    STACK_DEFAULTS = srv.stack_defaults()
    dev = srv.device_info()
    srv._load_jobs()
    return srv.clean_json({
        "name": "AstroPhoto Studio", "api": API_VERSION, "version": srv.__version__, "features": FEATURES, "devices": dev,
        "images_root": srv.CONFIG["images"], "uploads_root": _uploads_root(), "workdir": srv.CONFIG["workdir"],
        "job_kinds": srv.JOB_KINDS, "default_kind": "all", "default_profile": "default",
        "profiles": _profiles(), "presets": srv.PRESETS, "stack_defaults": STACK_DEFAULTS,
        "backend": "siril", "tools": srv.tools_summary(),
        "queue": {"running": sum(j["state"] in ("running", "paused") for j in srv.JOBS.values()),
                  "queued": len(srv.QUEUE)},
        "agent": _agent_info()})


def _agent_info() -> dict:
    """Can agent tasks be submitted here (POST /api/v1/agent/tasks)?"""
    try:
        m = _agent()
        s = m.settings()
        return {"enabled": bool(s.get("enabled")), "configured": bool(s.get("base_url") and s.get("model")), "model": s.get("model") or None,
                "working": m.working_count(), "queued": len(m.queued()), "max_working": s.get("max_working")}
    except Exception as e:                                         # noqa: BLE001
        return {"enabled": False, "error": str(e)}


@router.get("/profiles")
def profiles():
    return {"default": "default", "profiles": _profiles()}


# ------------------------------------------------------------------ datasets & uploads

@router.post("/datasets/resolve")
def resolve(body: dict = Body(...)):
    return srv.clean_json({"images_root": srv.CONFIG["images"], "uploads_root": _uploads_root(),
                           **_describe(_dataset(body))})


@router.get("/uploads")
def uploads(prefix: str = ""):
    root = _uploads_root()
    base = _resolve(prefix, "uploads") if prefix else root
    files = []
    if os.path.isdir(base):
        for d, _, names in os.walk(base):
            for n in names:
                if n.endswith(".part"):
                    continue
                f = os.path.join(d, n)
                files.append({"path": os.path.relpath(f, root).replace(os.sep, "/"), "bytes": os.path.getsize(f)})
    return {"root": root, "files": sorted(files, key=lambda x: x["path"])}


@router.put("/uploads/{path:path}")
async def upload(path: str, request: Request):
    """One file, streamed to ``<uploads>/<path>`` (written to .part, renamed when complete, so an
    interrupted upload never leaves a truncated sub behind)."""
    dest = _resolve(path, "uploads")
    if dest == _uploads_root():
        raise HTTPException(400, "give a file path")
    expected = request.headers.get("content-length")
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    n = 0
    try:
        with open(tmp, "wb") as f:
            async for chunk in request.stream():
                f.write(chunk)
                n += len(chunk)
        if expected is not None and int(expected) != n:
            raise HTTPException(400, f"incomplete upload: {n} of {expected} bytes")
        os.replace(tmp, dest)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return {"path": os.path.relpath(dest, _uploads_root()).replace(os.sep, "/"), "bytes": n}


# ------------------------------------------------------------------ jobs

@router.post("/jobs")
def submit(body: dict = Body(...)):
    """Queue a job on a session (or several sessions of one target).

    body: path | paths, source (images | uploads), kind (default all = analyse, stack, restore,
    star remover, auto-finish, export; stack_params.autofinish = false exports the given settings
    as they are; stack_params.hypertune = true runs an experiment of every stage first, hypertune_trials
    trials each, and each stage with its best trial: hours), profile (a name from /profiles), stack_params / params (override the
    profile and the defaults), preset (a processing preset of the web UI), export (quality,
    upscale, tiff), roi_crop_percent (keep this percentage of the frame's width and height, cut after the
    restoration; omitted or 0: the whole frame), roi_crop_arcmin (the same crop as a size on the sky, the arcminutes across its
    short side; wins over the percentage, which is then the fallback for an image without a pixel scale), roi_center (target, the default: centred on the plate-solved position of the
    dataset's object | frame: the frame's centre), roi_target (the target when not the dataset's object: a catalogue name or
    "ra,dec" in degrees), client_ref (the client's id for this job: submitting it again returns the job
    already queued or done instead of a second one), label (shown in the Jobs panel), sii_paths (sessions of the same field and telescope
    through a broadband filter, for dual-band paths: they are stacked first, unless their stack is there and up to date, and the palette's
    SII is measured from that stack; the palette is sho unless params names another one with SII.  With no SII to measure the job fails, saying why)."""
    PROFILES = _all_profiles()
    srv._load_jobs()
    ref = body.get("client_ref")
    if ref:
        prior = [j for j in srv.JOBS.values() if j.get("client_ref") == ref
                 and j["state"] not in ("cancelled", "error", "interrupted")]
        if prior:
            return JSONResponse(_view(max(prior, key=lambda j: j.get("created") or 0)) | {"duplicate": True})
    kind = body.get("kind") or "all"
    if kind == "tools":
        raise HTTPException(400, "kind 'tools' is queued through /api/tools/models/download")
    if kind not in srv.JOB_KINDS:
        raise HTTPException(400, f"unknown kind {kind!r}; one of {list(srv.JOB_KINDS)}")
    profile = body.get("profile") or "default"
    if profile not in PROFILES:
        raise HTTPException(400, f"unknown profile {profile!r}; one of {list(PROFILES)}")
    preset = body.get("preset")
    if preset and preset not in srv.PRESETS:
        raise HTTPException(400, f"unknown preset {preset!r}; one of {list(srv.PRESETS)}")
    folders = _dataset(body)
    seen = _describe(folders)
    if not seen["exists"]:
        raise HTTPException(404, f"folder not found on the server: {', '.join(f for f in folders if not os.path.isdir(f))}")
    if not seen["n_fits"]:
        raise HTTPException(422, f"no FITS subs in {', '.join(folders)}")
    prof = PROFILES[profile]
    roi, roi_size = _roi_percent(body), _roi_arcmin(body)
    params = {**srv.PRESETS.get(preset or "", {}), **prof.get("params", {}), **(body.get("params") or {})}
    sii = _sii_source(body, kind, folders, seen)
    if sii:
        asked = (body.get("params") or {}).get("palette")
        if asked and asked not in SII_PALETTES:
            raise HTTPException(400, f"the palette {asked!r} has no SII; with sii_paths it is one of {', '.join(SII_PALETTES)}")
        if params.get("palette") not in SII_PALETTES:
            params["palette"] = "sho"
    job = srv.start_job({
        "kind": kind, "folder": os.pathsep.join(folders),
        "stack_params": {**prof.get("stack_params", {}), **(body.get("stack_params") or {}), **({"roi_crop_percent": roi} if roi else {}),
                         **({"roi_crop_arcmin": roi_size} if roi_size else {}), **_roi_centring(body), **({"sii_folders": sii} if sii else {})},
        "params": params,
        "export": {**prof.get("export", {}), **(body.get("export") or {})},
        "origin": body.get("origin") or "api", "profile": profile, "client_ref": ref,
        "label": body.get("label")})
    import json as _json
    j = srv.JOBS[_json.loads(job.body)["id"]]
    # the session is not scanned before the job runs, so name it from its subs as the UI does
    if seen.get("object"):
        j["dataset"] = seen["object"] + (f" ({len(folders)} sessions)" if len(folders) > 1 else "")
        srv._save_jobs(force=True)
    return JSONResponse(_view(j) | {"duplicate": False, "dataset_info": srv.clean_json(seen)})


@router.post("/mosaics")
def submit_mosaic(body: dict = Body(...)):
    """Queue the processing of a mosaic project.

    body: project_id, target, execution (panels | native), overlap (0-1), footprint {ra_deg, dec_deg, width_arcmin, height_arcmin, angle_deg},
    panels [{id, ra_deg, dec_deg, path | paths}], source (images | uploads), and as for /jobs: profile, stack_params, params, preset, export,
    client_ref, label.  Panels without data yet are left out and show as holes in the coverage."""
    from sirilpipe import mosaic as mosaic_mod
    srv._load_jobs()
    ref = body.get("client_ref")
    if ref:
        prior = [j for j in srv.JOBS.values() if j.get("client_ref") == ref and j["state"] not in ("cancelled", "error", "interrupted")]
        if prior:
            return JSONResponse(_view(max(prior, key=lambda j: j.get("created") or 0)) | {"duplicate": True})
    panels, all_folders = [], []
    for p in body.get("panels") or []:
        folders: list[str] = []
        for q in (p.get("paths") or ([p["path"]] if p.get("path") else [])):
            folders += _light_folders(_resolve(q, body.get("source")))
        folders = sorted(set(folders))
        missing = [f for f in folders if not os.path.isdir(f)]
        if missing:
            raise HTTPException(404, f"panel {p.get('id')}: folder not found on the server: {', '.join(missing)}")
        panels.append({**p, "folders": folders})
        all_folders += folders
    try:
        manifest = mosaic_mod.normalise_manifest({**body, "panels": panels})
    except (KeyError, TypeError, ValueError) as e:
        raise HTTPException(400, f"bad mosaic manifest: {e}")
    with_data = [p for p in manifest["panels"] if p["folders"]]
    if len(with_data) < (1 if manifest["execution"] == "native" else 2):
        raise HTTPException(422, "a mosaic needs subs for at least two panels (one set of subs for a native mosaic)")
    seen = _describe(sorted(set(all_folders)))
    if not seen["n_fits"]:
        raise HTTPException(422, "no FITS subs in the mosaic's folders")
    profile = body.get("profile") or "default"
    profs = _all_profiles()
    if profile not in profs:
        raise HTTPException(400, f"unknown profile {profile!r}; one of {list(profs)}")
    preset = body.get("preset")
    if preset and preset not in srv.PRESETS:
        raise HTTPException(400, f"unknown preset {preset!r}; one of {list(srv.PRESETS)}")
    prof = profs[profile]
    job = srv.start_job({
        "kind": "mosaic", "folder": os.pathsep.join(sorted(set(all_folders))),
        "stack_params": {**prof.get("stack_params", {}), **(body.get("stack_params") or {}), "mosaic": manifest},
        "params": {**srv.PRESETS.get(preset or "", {}), **prof.get("params", {}), **(body.get("params") or {})},
        "export": {**prof.get("export", {}), **(body.get("export") or {})},
        "origin": body.get("origin") or "api", "profile": profile, "client_ref": ref, "label": body.get("label") or manifest["target"]})
    import json as _json
    j = srv.JOBS[_json.loads(job.body)["id"]]
    j["dataset"] = f"{manifest['target']} (mosaic, {len(with_data)} panels)"
    j["mosaic_project"] = manifest["project_id"]
    srv._save_jobs(force=True)
    return JSONResponse(_view(j) | {"duplicate": False, "dataset_info": srv.clean_json(seen)})


@router.get("/mosaics/{project_id}")
def mosaic_status(project_id: str):
    """The latest job of a mosaic project and what it measured."""
    srv._load_jobs()
    runs = [j for j in srv.JOBS.values() if j.get("mosaic_project") == project_id]
    if not runs:
        raise HTTPException(404, f"no mosaic project {project_id}")
    j = max(runs, key=lambda x: x.get("created") or 0)
    res = j.get("result") if isinstance(j.get("result"), dict) else {}
    report = res.get("mosaic") or {}
    return srv.clean_json({"project_id": project_id, "job": j["id"], "state": j["state"], "message": j.get("message"), "panels": report.get("panels"),
                           "coverage": report.get("coverage"), "canvas": report.get("canvas"), "outputs": _outputs(j)})


@router.get("/jobs")
def jobs(state: str | None = None, client_ref: str | None = None, origin: str | None = None, limit: int = 50):
    srv._load_jobs()
    snap = sorted(srv.JOBS.values(), key=lambda j: j.get("created") or 0, reverse=True)
    states = set(state.split(",")) if state else None
    refs = set(client_ref.split(",")) if client_ref else None
    out = [j for j in snap if (not states or j["state"] in states) and (not refs or j.get("client_ref") in refs)
           and (not origin or j.get("origin") == origin)]
    return {"jobs": [_view(j) for j in out[:limit]]}


@router.get("/jobs/{job_id}")
def job(job_id: str):
    return _view(_job(job_id), full=True)


@router.post("/jobs/{job_id}/cancel")
def cancel(job_id: str):
    _job(job_id)
    srv.cancel_job(job_id)
    return _view(srv.JOBS[job_id])


@router.get("/jobs/{job_id}/files/{name}")
def job_file(job_id: str, name: str, inline: bool = False):
    j = _job(job_id)
    for o in _outputs(j):
        if o["name"] == name:
            f = j["result"][o["kind"]]
            return FileResponse(f, filename=None if inline else name)
    raise HTTPException(404, f"job {job_id} has no output {name}")


@router.get("/queue")
def queue():
    srv._load_jobs()
    with srv.QUEUE_LOCK:
        order = list(srv.QUEUE)
    running = [j for j in srv.JOBS.values() if j["state"] in ("running", "paused")]
    queued = [srv.JOBS[i] for i in order if i in srv.JOBS and srv.JOBS[i]["state"] == "queued"]
    views = [_view(j) for j in running + queued]
    # the wait before each queued job starts, from the running job's and the earlier ones' estimates
    wait, known = 0.0, True
    for v in views:
        if v["state"] == "queued":
            v["starts_in"] = round(wait) if known else None
        est = v.get("total_eta") if v["state"] in ("running", "paused") else v.get("typical_total")
        if est is None:
            known = False
        else:
            wait += est
    return srv.clean_json({"running": views[:len(running)], "queued": views[len(running):],
                           "external": srv._external_activity(),
                           "drains_in": round(wait) if known and views else (0 if not views else None)})


@router.post("/queue/move")
def move(body: dict = Body(...)):
    """Move a queued job: position 1 = next to run."""
    job_id = body.get("id")
    pos = int(body.get("position", 1))
    with srv.QUEUE_LOCK:
        if job_id not in srv.QUEUE:
            raise HTTPException(409, f"job {job_id} is not waiting in the queue")
        srv.QUEUE.remove(job_id)
        srv.QUEUE.insert(max(0, min(pos - 1, len(srv.QUEUE))), job_id)
        order = list(srv.QUEUE)
    srv._save_jobs(force=True)
    return {"queue": order}


# ------------------------------------------------------------------ the processing agent

AGENT_TERMINAL = ("done", "cancelled", "error")


def _agent():
    from webui.agent.routes import manager
    return manager()


def _agent_view(t: dict) -> dict:
    """An agent task for API clients: state (queued | starting | working | waiting | done | cancelled | stopped | error), queue position,
    the outputs with download URLs (the final one flagged), and the agent's summary when done."""
    outs = []
    for o in t.get("outputs") or []:
        for kind in ("jpg", "tif"):
            f = o.get(kind)
            if isinstance(f, str) and os.path.isfile(f):
                outs.append({"kind": kind, "name": os.path.basename(f), "final": bool(o.get("final")), "label": o.get("name"),
                             "bytes": os.path.getsize(f), "url": f"/api/v1/agent/tasks/{t['id']}/files/{os.path.basename(f)}"})
    v = {k: t.get(k) for k in ("id", "title", "folder", "object", "goal", "state", "state_detail", "position", "created", "started", "finished",
                               "summary", "origin", "client_ref", "unattended", "jobs_active")}
    v["folders"] = srv.split_folders(t.get("folder") or "")
    v["outputs"] = outs
    v["terminal"] = t.get("state") in AGENT_TERMINAL
    v["chat_url"] = f"/?agent={t['id']}"
    return srv.clean_json(v)


@router.post("/agent/tasks")
def submit_agent_task(body: dict = Body(...)):
    """Queue a processing-agent task: the agent processes the session end to end (inspect, calibrate, stack, restore, finish,
    compare with references, iterate) and delivers a final picture.  Tasks wait in the agent queue (the Agent settings' tasks
    at once) and the agent's heavy steps go through the job queue.

    body: path | paths, source (images | uploads), goal (guidance for the agent, optional), title / label, client_ref (submitting
    it again returns the task already queued or done instead of a second one), unattended (default true: the agent never stops
    to ask), origin."""
    m = _agent()
    ref = body.get("client_ref")
    if ref:
        prior = [t for t in m.list() if t.get("client_ref") == ref and t.get("state") not in ("cancelled", "error")]
        if prior:
            return JSONResponse(_agent_view(prior[0]) | {"duplicate": True})
    s = m.settings()
    if not s.get("enabled"):
        raise HTTPException(409, "the processing agent is switched off on this server (Agent settings)")
    if not s.get("base_url") or not s.get("model"):
        raise HTTPException(409, "the processing agent has no LLM endpoint configured (Agent settings)")
    folders = _dataset(body)
    seen = _describe(folders)
    if not seen["exists"]:
        raise HTTPException(404, f"folder not found on the server: {', '.join(f for f in folders if not os.path.isdir(f))}")
    if not seen["n_fits"]:
        raise HTTPException(422, f"no FITS subs in {', '.join(folders)}")
    try:
        t = m.create(os.pathsep.join(folders), str(body.get("goal") or ""), body.get("title") or body.get("label"),
                     origin=str(body.get("origin") or "api"), client_ref=ref, unattended=bool(body.get("unattended", True)))
    except RuntimeError as e:
        raise HTTPException(409, str(e)) from None
    return JSONResponse(_agent_view(t) | {"duplicate": False, "dataset_info": srv.clean_json(seen)})


@router.get("/agent/tasks")
def agent_tasks(state: str | None = None, client_ref: str | None = None, limit: int = 50):
    states = set(state.split(",")) if state else None
    refs = set(client_ref.split(",")) if client_ref else None
    out = [t for t in _agent().list() if (not states or t.get("state") in states) and (not refs or t.get("client_ref") in refs)]
    return {"tasks": [_agent_view(t) for t in out[:limit]]}


def _agent_task(tid: str) -> dict:
    try:
        return _agent().public(tid)
    except KeyError:
        raise HTTPException(404, f"no agent task {tid}") from None


@router.get("/agent/tasks/{tid}")
def agent_task(tid: str):
    return _agent_view(_agent_task(tid))


@router.post("/agent/tasks/{tid}/message")
def agent_message(tid: str, body: dict = Body(...)):
    _agent_task(tid)
    text = str(body.get("text") or "").strip()
    if not text:
        raise HTTPException(400, "empty message")
    try:
        _agent().send(tid, text, mode=body.get("mode") or "auto")
    except RuntimeError as e:
        raise HTTPException(409, str(e)) from None
    return _agent_view(_agent_task(tid))


@router.post("/agent/tasks/{tid}/cancel")
def agent_cancel(tid: str):
    _agent_task(tid)
    _agent().cancel(tid)
    return _agent_view(_agent_task(tid))


@router.get("/agent/tasks/{tid}/files/{name}")
def agent_file(tid: str, name: str, inline: bool = False):
    t = _agent_task(tid)
    for o in t.get("outputs") or []:
        for kind in ("jpg", "tif"):
            f = o.get(kind)
            if isinstance(f, str) and os.path.basename(f) == name and os.path.isfile(f):
                return FileResponse(f, filename=None if inline else name)
    raise HTTPException(404, f"agent task {tid} has no output {name}")
