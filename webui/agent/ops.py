"""The agent's heavy operations, run by the server's job queue (job kind ``agent``) so they take their turn with the
pipeline's jobs (one heavy job at a time: memory, the GPU, RC-Astro's licence), show in the Jobs tab, and can be
cancelled there.

``run(params, progress, cancelled)``: ``params["op"]`` is one of

    siril       a Siril script (siril-cli -s) in a working folder, logged like the pipeline's own stages
    tool        one external tool on a FITS file: GraXpert, StarNet2, RC-Astro (BXT / NXT / SXT), Cosmic Clarity
    normalise   the photometric scale of a registered sequence's frames (craft.normalise)
    blend       stacks of different exposures into one (craft.blend)
    platesolve  Siril platesolve of an image (the local Gaia catalogue when installed, else the online ones)

Each returns a dict; ``ok: False`` makes the job end in error with the dict kept as its result (the log tail the
agent needs to fix the script).
"""
from __future__ import annotations

import glob
import os
import shutil
import time

import numpy as np

from sirilpipe.util import Cancelled

LOG_TAIL_LINES = 80


def _files(folder: str) -> dict[str, float]:
    """Files directly in ``folder`` and one level down (Siril writes sequences beside the script) -> mtime."""
    out = {}
    for pat in ("*", "*/*"):
        for p in glob.glob(os.path.join(folder, pat)):
            if os.path.isfile(p) and "/logs/" not in p and "/scripts/" not in p:
                try:
                    out[p] = os.path.getmtime(p)
                except OSError:
                    pass
    return out


def _changed(before: dict[str, float], folder: str, limit: int = 80) -> list[str]:
    after = _files(folder)
    new = sorted((p for p, t in after.items() if before.get(p) != t), key=lambda p: after[p])
    rel = [os.path.relpath(p, folder) for p in new]
    if len(rel) > limit:
        seqs = len([r for r in rel if r.endswith((".fit", ".fits"))])
        rel = rel[-limit:] + [f"... and {len(new) - limit} more ({seqs} FITS in all)"]
    return rel


def _log_tail(path: str | None, n: int = LOG_TAIL_LINES) -> list[str]:
    if not path or not os.path.exists(path):
        return []
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines()
    # the error lines anywhere in the log, then the end of it
    errs = [ln for ln in lines[:-n] if any(w in ln for w in ("Error", "error:", "Failed", "failed", "Unknown command", "not found"))][-20:]
    return (["--- error lines earlier in the log ---", *errs, "--- end of the log ---"] if errs else []) + lines[-n:]


def run(params: dict, progress, cancelled) -> dict:
    op = params.get("op")

    def checkpoint():
        if cancelled():
            raise Cancelled()
    if op == "siril":
        return _siril(params, progress, checkpoint)
    if op == "tool":
        return _tool(params, progress, checkpoint)
    if op == "platesolve":
        return _platesolve(params, progress, checkpoint)
    if op in ("normalise", "blend"):
        from . import craft
        t0 = time.time()
        try:
            r = (craft.normalise(params["seq"], params.get("scale") or "one", progress, checkpoint) if op == "normalise"
                 else craft.blend(params["stacks"], params["output"], progress, checkpoint))
        except (ValueError, RuntimeError, OSError) as e:
            return {"ok": False, "error": f"{op}: {e}", "seconds": round(time.time() - t0, 1)}
        return {"ok": True, **r, "seconds": round(time.time() - t0, 1)}
    raise ValueError(f"unknown agent operation {op!r}")


# ----------------------------------------------------------------------------------------------- Siril

def _siril(params: dict, progress, checkpoint) -> dict:
    from sirilpipe.siril import SirilError, SirilRunner
    cwd = params["cwd"]
    os.makedirs(cwd, exist_ok=True)
    stage = params.get("stage") or "agent"
    before = _files(cwd)
    runner = SirilRunner(cwd, progress=progress, checkpoint=checkpoint, mem_ratio=float(params.get("mem_ratio") or 0.6),
                         timeout=float(params.get("timeout_s") or 0))
    t0 = time.time()
    try:
        res = runner.run(params["script"], stage, label=params.get("label") or f"Siril: {stage}")
    except SirilError as e:
        return {"ok": False, "error": str(e).split("\n--- last log lines")[0], "log": e.log_path,
                "log_tail": _log_tail(e.log_path), "files": _changed(before, cwd), "seconds": round(time.time() - t0, 1)}
    return {"ok": True, "seconds": round(res.seconds, 1), "log": res.log_path, "script": res.script_path,
            "log_tail": _log_tail(res.log_path, 150 if "help" in params["script"] else 60), "files": _changed(before, cwd)}


# ----------------------------------------------------------------------------------------------- external tools

TOOLS = {
    "graxpert_bge": "GraXpert AI background extraction (linear image)",
    "graxpert_denoise": "GraXpert AI denoise",
    "graxpert_deconv_obj": "GraXpert AI deconvolution of the objects (linear)",
    "graxpert_deconv_stellar": "GraXpert AI deconvolution of the stars (linear)",
    "starnet": "StarNet2 star removal (writes the starless image; stars = input - starless)",
    "bxt": "RC-Astro BlurXTerminator (linear; licence needed)",
    "nxt": "RC-Astro NoiseXTerminator (licence needed)",
    "sxt": "RC-Astro StarXTerminator (licence needed; stars=true also writes the stars image)",
    "cc_sharpen": "Cosmic Clarity Sharpen (stretched image)",
    "cc_denoise": "Cosmic Clarity Denoise (stretched image)",
    "cc_superres": "Cosmic Clarity Super-Resolution 2x / 3x / 4x (stretched image)",
    "cc_darkstar": "Cosmic Clarity DarkStar star removal",
    "cc_satellite": "Cosmic Clarity satellite-trail removal",
    "survey_bge": "Gradient against the sky survey (linear, plate-solved)",
    "hms": "VeraLux HyperMetric Stretch (linear starless image)",
    "ha_leak": "Ha leak out of green and blue (linear dual-band image after SPCC)",
    "palette": "Dual-band palette (stretched starless image)",
    "own_colour": "Saturation up to the data's own colour (stretched starless image)",
}


def rc_effective(product: str, opts: dict) -> dict:
    """The parameter values an RC-Astro tool runs with: the options given, every other parameter at the tool's default."""
    from sirilpipe import tools
    try:
        schema = tools.load_schema(product)
    except Exception:                                   # noqa: BLE001
        return dict(opts)
    out = {p["name"]: p.get("default") for p in schema.get("parameters", []) if not p.get("guiOnly") and p.get("flag")}
    out.update({k: v for k, v in opts.items()})
    return out


def _tool(params: dict, progress, checkpoint) -> dict:
    from sirilpipe import fitsio, tools
    from sirilpipe.siril import SirilError
    name, src, dst = params["tool"], params["input"], params["output"]
    opts = dict(params.get("options") or {})
    device = params.get("device") or "auto"
    os.makedirs(os.path.dirname(os.path.abspath(dst)) or ".", exist_ok=True)
    t0 = time.time()
    progress(0, 100, f"{TOOLS.get(name, name)}")
    try:
        if name == "graxpert_bge":
            meta = tools.graxpert.background_extraction(src, dst, smoothing=float(opts.get("smoothing", 0.5)), correction=str(opts.get("correction", "subtraction")),
                                                        gpu=device != "cpu", progress=progress, checkpoint=checkpoint)
        elif name == "graxpert_denoise":
            meta = tools.graxpert.denoise(src, dst, strength=float(opts.get("strength", 0.5)), gpu=device != "cpu", progress=progress, checkpoint=checkpoint)
        elif name in ("graxpert_deconv_obj", "graxpert_deconv_stellar"):
            meta = tools.graxpert.deconvolve(src, dst, kind="stellar" if name.endswith("stellar") else "obj", strength=float(opts.get("strength", 0.5)),
                                             psfsize=float(opts.get("psfsize", 3.0)), gpu=device != "cpu", progress=progress, checkpoint=checkpoint)
        elif name == "starnet":
            meta = tools.starnet.run(src, dst, linear=bool(opts.get("linear", True)), stride=int(opts.get("stride", 256)), upsample=bool(opts.get("upsample", False)),
                                     progress=progress, checkpoint=checkpoint)
            if opts.get("stars_output"):
                a, h = fitsio.read_rgb(src)
                b, _ = fitsio.read_rgb(dst)
                fitsio.write_rgb(opts["stars_output"], (a - b).clip(0, None), h)
                meta["stars_output"] = opts["stars_output"]
        elif name in ("bxt", "nxt", "sxt"):
            a, _ = fitsio.read_rgb(src)
            peak = float(np.nanmax(a)) if a.size else 0.0
            if peak > 1.0 + 1e-6:
                raise ValueError(f"the input's maximum is {peak:.4g} (> 1): RC-Astro rescales the whole image into [0, 1], which dims "
                                 f"everything and clips star cores. Bring it into [0, 1] in Siril first without clipping (e.g. "
                                 f"`pm \"$T$ / {peak:.6g}\"` with T the loaded image's name, or redo the step that pushed it over 1)")
            del a
            # the CLI picks its writer from the extension and has none for ".fit" / ".fts": it writes .fits, renamed after
            cli_dst = dst if dst.lower().endswith(".fits") else os.path.splitext(dst)[0] + ".rcastro.fits"
            meta = tools.rcastro.run(name, src, cli_dst, device=device, progress=progress, checkpoint=checkpoint, **opts)
            if cli_dst != dst:
                os.replace(cli_dst, dst)
                sp = meta.get("stars_path")
                if sp and os.path.basename(sp).startswith(os.path.basename(os.path.splitext(cli_dst)[0])):
                    want = os.path.splitext(dst)[0] + os.path.basename(sp)[len(os.path.basename(os.path.splitext(cli_dst)[0])):]
                    want = os.path.splitext(want)[0] + os.path.splitext(dst)[1]
                    os.replace(sp, want)
                    meta["stars_path"] = want
            meta["effective_parameters"] = rc_effective(name, opts)
            meta["flags_note"] = ("a value equal to the tool's own default is not written on the command line (RC-Astro: at-default "
                                  "parameters can be omitted) - the tool applies that same default, so `flags` lists only the "
                                  "non-default values; effective_parameters are the values the tool used")
        elif name in ("survey_bge", "hms", "ha_leak", "palette", "own_colour"):
            from . import craft
            meta = craft.run(name, src, dst, opts, progress, checkpoint)
        elif name.startswith("cc_"):
            mode = name[3:]
            arr, hdr = fitsio.read_rgb(src)
            work = os.path.join(os.path.dirname(os.path.abspath(dst)), ".cc_work")
            cli = [str(x) for x in (opts.get("cli") or [])]
            if mode == "superres" and not cli:
                cli = ["--scale", str(int(opts.get("scale", 2)))]
            if mode == "sharpen" and not cli:
                cli = ["--sharpening-mode", str(opts.get("mode", "Both")), "--stellar-amount", str(opts.get("stellar_amount", 0.5)),
                       "--nonstellar-amount", str(opts.get("nonstellar_amount", 0.5))]
            if mode == "denoise" and not cli:
                cli = ["--denoise-mode", str(opts.get("mode", "full")), "--denoise-strength", str(opts.get("strength", 0.5)),
                       "--denoise-color", str(opts.get("color_strength", 0.5))]
            if mode == "darkstar" and not cli:
                cli = ["--darkstar-mode", str(opts.get("mode", "additive"))]
            out, meta = tools.cosmic_clarity.run(mode, arr, cli, work=work, device=device, progress=progress, checkpoint=checkpoint)
            if mode == "superres":
                hdr = fitsio.strip_wcs(hdr)            # the plate solution no longer matches the enlarged grid
            fitsio.write_rgb(dst, out, hdr)
            shutil.rmtree(work, ignore_errors=True)
        else:
            raise ValueError(f"unknown tool {name!r} ({', '.join(TOOLS)})")
    except (tools.ToolUnavailable, tools.ToolError, SirilError, ValueError) as e:      # ValueError: an option the tool does not take
        return {"ok": False, "error": f"{name}: {e}", "seconds": round(time.time() - t0, 1)}
    progress(100, 100, f"{TOOLS.get(name, name)}: done")
    return {"ok": True, "tool": name, "output": dst, "meta": meta, "seconds": round(time.time() - t0, 1)}


# ----------------------------------------------------------------------------------------------- plate solving

def _platesolve(params: dict, progress, checkpoint) -> dict:
    """Siril platesolve on a copy of the image in a scratch folder; the solved copy goes to ``output``."""
    from sirilpipe import fitsio, tools
    from sirilpipe.siril import SirilError, SirilRunner, quote
    from sirilpipe.session import _wcs_summary
    src, dst = params["input"], params["output"]
    work = os.path.join(os.path.dirname(os.path.abspath(dst)), ".platesolve")
    os.makedirs(work, exist_ok=True)
    ext = os.path.splitext(src)[1].lower()
    tmp_in = os.path.join(work, "ps_in" + (ext if ext in (".fit", ".fits", ".fts") else ".fits"))
    if ext in (".fit", ".fits", ".fts"):
        shutil.copyfile(src, tmp_in)
    else:
        from webui.agent import imaging
        a, _ = imaging.load(src)
        fitsio.write_rgb(tmp_in, a[:, ::-1, :], {"ROWORDER": "BOTTOM-UP"})
    lines = [f"load {quote(os.path.basename(tmp_in))}"]
    local = False
    try:
        local = tools.gaia_astro.ensure(progress, checkpoint)
    except Exception:                                   # noqa: BLE001  (optional; the online catalogues remain)
        local = False
    # no explicit centre: Siril 1.4.4 rejected every coordinate format as an invalid argument (workflow.platesolve_script);
    # the centre comes from the header (RA / DEC, OBJCTRA / OBJCTDEC), the scale from -focal / -pixelsize or the header
    cmd = "platesolve -force"
    if params.get("focal_mm"):
        cmd += f" -focal={float(params['focal_mm']):g}"
    if params.get("pixel_um"):
        cmd += f" -pixelsize={float(params['pixel_um']):g}"
    attempts = ([tools.gaia_astro.siril_lines()] if local else []) + [[]]
    last = None
    for cat in attempts:
        script = "\n".join(lines + cat + [cmd + (" -catalog=localgaia" if cat else ""), "save ps_out", "close"]) + "\n"
        try:
            SirilRunner(work, progress=progress, checkpoint=checkpoint).run(script, "agent-platesolve", expect=["ps_out.fit"],
                                                                            label="Plate solving" + (" (local Gaia)" if cat else ""))
            _, h = fitsio.read_fits(os.path.join(work, "ps_out.fit"))
            res = _wcs_summary(h)
            if res.get("ok"):
                shutil.move(os.path.join(work, "ps_out.fit"), dst)
                shutil.rmtree(work, ignore_errors=True)
                res["output"] = dst
                return res
            last = res.get("error")
        except SirilError as e:
            last = str(e).split("\n--- last log lines")[0] + "\n" + "\n".join(_log_tail(e.log_path, 25))
    shutil.rmtree(work, ignore_errors=True)
    return {"ok": False, "error": f"plate solving failed: {last}"}
