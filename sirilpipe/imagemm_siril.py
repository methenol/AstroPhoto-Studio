"""The pipeline's ImageMM stage on a Siril sequence of one's own: what ``agent/scripts/VeraLux_ImageMM.py`` runs.

``imagemm_stage.run`` restores the frames of a *pipeline session* (frames.json, process/state.json, the calibrated
sequence with the stack's registration, stack.fits + stack_meta.json).  This module describes a sequence that Siril
calibrated and registered in a folder of its own - the processing agent's work folder - in those terms and runs the
same stage on it, with the pipeline's defaults (``webui.server.STACK_DEFAULTS``): nothing of the restoration is
re-implemented here.  Usage (Siril's ``pyscript`` through the launcher, or ``python -m sirilpipe.imagemm_siril``)::

    VeraLux_ImageMM.py <sequence> -stack=<file> [-raw=<sequence>] [-out=<file>] [-drizzle [-pixfrac=1] [-kernel=square]]
                       [-scale=1] [-objects_only] [-device=auto|cuda|cpu] [-region=x,y,w,h] [-<setting>=<value> ...] [-wd=<dir>]

``<sequence>``  the calibrated sequence (FITS frames) whose ``.seq`` holds the registration (``register <seq>``,
                with or without ``-2pass``, writes it there); its selection flags are the frames used.  RGB frames
                (``calibrate -debayer``) are used as they are; CFA frames are debayered (``calibrate -debayer``) or,
                with ``-drizzle``, Bayer-drizzled with the same transforms, as the pipeline does.
``-stack``      the linear stack of those frames on that registration, uncropped: ``-framing=max`` or the reference
                frame's framing (Siril's default), RGB.  The restoration lands on its pixel grid and is matched to its
                photometric scale; its header (WCS) is carried over.
``-raw``        the sequence of the raw frames (``convert``), same file numbers: the saturated pixels are measured on
                them (the stage's ``raw_saturation``).  Without it saturation is not measured, and saturated star cores
                enter the restoration as data unless ``-saturation=<level>`` is given - said in the log and the meta.
``-out``        output FITS (default ``imagemm_<sequence>.fit``; ``.fit`` added when the name has no FITS extension);
                ``<out without extension>.json`` gets the stage's meta, ``.log`` the progress (read it while it runs:
                siril-cli shows a pyscript's output only when it has ended).
``-<setting>``  any ``imagemm_<setting>`` of the pipeline (iterations, r, huber, kappa, mu, epsilon, lower_bound, ...).
``-objects_only`` the stars will come from another tool: the pipeline's lower-bound rule for that case.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
import time

import numpy as np

FRAME_EXTS = (".fit", ".fits", ".fts")
SCRIPT_FLAGS = {"drizzle", "objects_only"}
SCRIPT_KEYS = {"stack", "raw", "out", "pixfrac", "kernel", "scale", "device", "region", "wd"}


class UsageError(ValueError):
    pass


def _value(text: str):
    t = text.strip()
    low = t.lower()
    if low in ("true", "yes", "on"):
        return True
    if low in ("false", "no", "off"):
        return False
    if low in ("none", "auto"):
        return None if low == "none" else "auto"
    try:
        return int(t)
    except ValueError:
        pass
    try:
        return float(t)
    except ValueError:
        return t


def parse_args(argv: list[str]) -> tuple[str, dict, dict]:
    """(sequence name, script options, stack_params overrides) from Siril-style arguments ``<seq> -key=value -flag``.
    Unknown options are an error (nothing is ignored silently)."""
    from webui.server import STACK_DEFAULTS
    settings = ({k[len("imagemm_"):] for k in STACK_DEFAULTS if k.startswith("imagemm_")} | {"max_frames"}) - {"n2n"}
    seq, opts, sp = None, {}, {}
    for a in argv:
        if not a.startswith("-"):
            if seq is not None:
                raise UsageError(f"one sequence only (got {seq!r} and {a!r})")
            seq = a
            continue
        key, eq, val = a.lstrip("-").partition("=")
        key = key.replace("-", "_")
        if key in SCRIPT_FLAGS and not eq:
            opts[key] = True
        elif key in SCRIPT_KEYS:
            if not eq or not val:
                raise UsageError(f"-{key} needs a value (-{key}=...)")
            opts[key] = val
        elif key in settings:
            if not eq:
                raise UsageError(f"-{key} needs a value (-{key}=...)")
            sp[f"imagemm_{key}"] = _value(val)
        else:
            raise UsageError(f"unknown option -{key}; settings: {', '.join(sorted(settings))}")
    if not seq:
        raise UsageError("give the calibrated, registered sequence: <sequence> -stack=<file>")
    seq = re.sub(r"\.seq$", "", os.path.basename(seq))
    if not opts.get("stack"):
        raise UsageError("-stack=<file> is required: the linear stack of the sequence (uncropped)")
    if opts.get("region"):
        try:
            r = [int(float(v)) for v in str(opts["region"]).split(",")]
        except ValueError:
            r = []
        if len(r) != 4 or r[2] <= 0 or r[3] <= 0:
            raise UsageError("-region=x,y,w,h (pixels of the stack)")
        sp["imagemm_region"] = r
    if opts.get("device"):
        sp["device"] = opts["device"]
    if opts.get("objects_only"):
        sp["deconv_method"], sp["deconv_stars_method"] = "imagemm", "other"
    else:
        sp["deconv_method"] = "imagemm"
    return seq, opts, sp


def _frame_file(wd: str, seq: str, num: int) -> str | None:
    for ext in FRAME_EXTS:
        p = os.path.join(wd, f"{seq}_{num:05d}{ext}")
        if os.path.exists(p):
            return p
    return None


def sequence_info(wd: str, seq: str) -> dict:
    """The sequence's frames: {"nums", "included" (I-line flags), "files", "lines", "S"} - FITS frames only."""
    from .imagemm_stage import read_seq
    path = os.path.join(wd, f"{seq}_.seq")
    if not os.path.exists(path) and seq.endswith("_") and os.path.exists(os.path.join(wd, f"{seq}.seq")):
        raise UsageError(f"name the sequence without its trailing underscore: {seq[:-1]}")
    if not os.path.exists(path):
        raise UsageError(f"no sequence {seq}_.seq in {wd}")
    s = read_seq(path)
    included = {}
    for ln in s["lines"]:
        if ln.startswith("I "):
            t = ln.split()
            included[int(t[1])] = len(t) < 3 or t[2] != "0"
    files = {}
    for n in s["nums"]:
        f = _frame_file(wd, seq, n)
        if f is None:
            raise UsageError(f"{seq}: frame {n} ({seq}_{n:05d}.fit) is missing - a sequence of FITS files is needed (not SER / FITS cube)")
        files[n] = f
    return {**s, "path": path, "included": included, "files": files}


def union_box(seq: dict, sizes: dict[int, tuple[int, int]]) -> tuple[float, float, float, float]:
    """(min x, max x, min y, max y) of the included frames' corners under their registration H (Siril's coordinates,
    y up, the reference frame's pixels): the box of Siril's ``-framing=max`` (measured: within 1 px of the canvas that
    ``seqapplyreg -framing=max`` gives)."""
    from .imagemm_stage import registration_of
    reg, _ = registration_of(seq)
    layer = sorted(reg)[0]
    xs, ys = [], []
    for n in seq["nums"]:
        if not seq["included"].get(n, True):
            continue
        t = reg[layer][n].split()
        if "H" not in t:
            raise UsageError(f"{os.path.basename(seq['path'])}: frame {n} has no homography (register the sequence first)")
        i = t.index("H")
        h = np.array([float(v) for v in t[i + 1:i + 10]]).reshape(3, 3)
        w, hh = sizes[n]
        c = np.array([[0, 0, 1], [w, 0, 1], [0, hh, 1], [w, hh, 1]], float).T
        p = h @ c
        p = p[:2] / p[2]
        xs += list(p[0])
        ys += list(p[1])
    return min(xs), max(xs), min(ys), max(ys)


def stack_geometry(seq: dict, sizes: dict[int, tuple[int, int]], ref: int | None, stack_wh: tuple[int, int],
                   scale: float) -> tuple[list[int], list[int], str]:
    """(stack_meta crop [x, y, w, h], stack_canvas [W, H], framing) of a stack on the sequence's registration: the
    stage places the frames on Siril's ``-framing=max`` canvas and the stack is that canvas (``max``) or the
    reference frame inside it (``ref``, Siril's default framing); its origin search then corrects Siril's rounding
    (+-1 px).  Any other size (a cropped stack, another sequence's) is an error: crop after ImageMM."""
    x0, x1, y0, y1 = union_box(seq, sizes)
    uw, uh = (x1 - x0) * scale, (y1 - y0) * scale
    sw, sh = stack_wh
    if abs(sw - uw) <= 2.5 and abs(sh - uh) <= 2.5:
        return [0, 0, sw, sh], [sw, sh], "max"
    if ref is not None and ref in sizes:
        rw, rh = (int(round(v * scale)) for v in sizes[ref])
        if (sw, sh) == (rw, rh):
            W, H = int(round(uw)), int(round(uh))
            ox = int(round(-x0 * scale))
            oy = int(round(H - rh + y0 * scale))      # rows from the top of the canvas; Siril's y is up
            return [ox, oy, sw, sh], [W, H], "ref"
    raise UsageError(f"the stack is {sw} x {sh}: neither the -framing=max box of the sequence ({uw:.0f} x {uh:.0f}) nor its "
                     f"reference frame" + (f" ({int(round(sizes[ref][0] * scale))} x {int(round(sizes[ref][1] * scale))})" if ref in sizes else "")
                     + " - give the uncropped stack of this registration (with -scale / -drizzle as stacked), crop after ImageMM")


def build_session(wd: str, seq_name: str, opts: dict, session_dir: str) -> tuple[dict, dict]:
    """The pipeline-session view of the sequence in ``session_dir`` (links to the frames, copies of the small files):
    frames.json, stack.fits, stack_meta.json, process/state.json, process/<seq>_.seq.  Returns (stack_meta, info)."""
    from astropy.io import fits
    from .imagemm_stage import registration_of
    from .util import write_json
    seq = sequence_info(wd, seq_name)
    try:
        _, ref = registration_of(seq)
    except RuntimeError:
        raise UsageError(f"{seq_name}_.seq has no registration data: register the sequence first (register {seq_name})") from None
    nums = seq["nums"]
    if not any(seq["included"].get(n, True) for n in nums):
        raise UsageError(f"{seq_name}: no frame is selected")
    sizes, exptimes, layers, bayer = {}, {}, set(), set()
    for n in nums:
        h = fits.getheader(seq["files"][n])
        sizes[n] = (int(h["NAXIS1"]), int(h["NAXIS2"]))
        exptimes[n] = float(h.get("EXPTIME") or h.get("EXPOSURE") or 1.0)
        layers.add(int(h.get("NAXIS3") or 1) if int(h.get("NAXIS") or 2) == 3 else 1)
        bayer.add(str(h.get("BAYERPAT") or "").strip())
    if len(layers) != 1:
        raise UsageError(f"{seq_name}: frames mix mono / RGB")
    rgb = layers == {3}
    cfa = not rgb and any(b and b.upper() != "NONE" for b in bayer)
    drizzle = bool(opts.get("drizzle"))
    if drizzle and not cfa:
        raise UsageError("-drizzle is the Bayer drizzle of CFA frames; these frames are " + ("RGB" if rgb else "mono"))
    scale = float(opts.get("scale") or 1.0)
    stack_path = os.path.abspath(os.path.join(wd, opts["stack"]))
    if not os.path.exists(stack_path):
        raise UsageError(f"no stack {opts['stack']}")
    sh = fits.getheader(stack_path)
    if int(sh.get("NAXIS") or 2) != 3 or int(sh.get("NAXIS3") or 1) != 3:
        if rgb or cfa:
            raise UsageError(f"{opts['stack']} is not an RGB stack (NAXIS3 = {sh.get('NAXIS3')}): stack the debayered / drizzled frames")
    crop, canvas, framing = stack_geometry(seq, sizes, ref, (int(sh["NAXIS1"]), int(sh["NAXIS2"])), scale)

    raw = {}
    if opts.get("raw"):
        rname = re.sub(r"_?\.seq$", "", os.path.basename(opts["raw"]))
        for n in nums:
            if not seq["included"].get(n, True):
                continue
            f = _frame_file(wd, rname, n)
            if f is None:
                raise UsageError(f"-raw={rname}: no raw frame {rname}_{n:05d}.fit for frame {n} of {seq_name}")
            raw[n] = os.path.realpath(f)

    shutil.rmtree(session_dir, ignore_errors=True)
    process = os.path.join(session_dir, "process")
    os.makedirs(os.path.join(process, "cache"))
    for n in nums:
        os.symlink(os.path.abspath(seq["files"][n]), os.path.join(process, f"{seq_name}_{n:05d}.fit"))
    shutil.copyfile(seq["path"], os.path.join(process, f"{seq_name}_.seq"))
    os.symlink(stack_path, os.path.join(session_dir, "stack.fits"))
    write_json(os.path.join(process, "state.json"), {"seq": seq_name, "n": len(nums), "debayer": not cfa,
                                                     "source": "imagemm_siril", "folder": os.path.abspath(wd)})
    rows = []
    for i, n in enumerate(nums):
        t = None
        for layer_lines in seq["R"].values():
            if len(layer_lines) == len(nums):
                t = layer_lines[i].split()
                break
        wf = float(t[2]) if t and len(t) > 2 and _is_num(t[2]) else 0.0
        rows.append({"idx": i, "name": os.path.basename(seq["files"][n]), "included": bool(seq["included"].get(n, True)),
                     "exptime": exptimes[n], "weight": (1.0 / wf) if wf > 0 else 1.0, "path": raw.get(n)})
    write_json(os.path.join(session_dir, "frames.json"), rows)
    meta = {"crop": crop, "stack_canvas": canvas, "scale": scale, "framing": framing}
    if drizzle:
        meta["mode"] = "drizzle"
        meta["drizzle"] = {"pixfrac": float(opts.get("pixfrac") or 1.0), "kernel": str(opts.get("kernel") or "square")}
    write_json(os.path.join(session_dir, "stack_meta.json"), meta)
    info = {"sequence": seq_name, "frames": len(nums), "selected": sum(r["included"] for r in rows),
            "frames_are": "RGB" if rgb else ("CFA" if cfa else "mono"), "stack": stack_path, "framing": framing,
            "crop_on_canvas": crop, "canvas": canvas, "saturation_from": "raw frames" if raw else None}
    return meta, info


def _is_num(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        seq_name, opts, sp = parse_args(argv)
    except UsageError as e:
        print(f"ImageMM: {e}\n{__doc__.split('Usage', 1)[1].split('``<sequence>``')[0].strip()}", flush=True)
        return 2
    wd = os.path.abspath(opts.get("wd") or os.getcwd())
    from . import imagemm_stage
    from webui.server import STACK_DEFAULTS
    av = imagemm_stage.available()
    if not av["ok"]:
        print(f"ImageMM: unavailable - {av['reason']}", flush=True)
        return 3
    session = os.path.join(wd, f"imagemm_{seq_name}.work")
    out = os.path.abspath(os.path.join(wd, opts.get("out") or f"imagemm_{seq_name}.fit"))
    if not out.lower().endswith(FRAME_EXTS):
        out += ".fit"                                              # (Siril's `load <name>` looks for <name>.fit)
    base = os.path.splitext(out)[0]
    log_path = base + ".log"
    params = {**{k: v for k, v in STACK_DEFAULTS.items() if k.startswith("imagemm_")}, **sp}
    os.makedirs(os.path.dirname(out), exist_ok=True)
    # Progress goes to <out>.log, never to stdout: siril-cli holds a pyscript's output in its pipe until the script ends
    # (measured 2026-11-16: 300 KB of output hung it), so a run that printed its progress blocked once ~64 KB had piled up.
    # stdout carries a handful of lines: where the log is, the input, and the result.
    logf = open(log_path, "w", encoding="utf-8", buffering=1)
    import logging
    handler = logging.StreamHandler(logf)
    handler.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S"))
    logging.getLogger("sirilpipe").addHandler(handler)
    logging.getLogger("sirilpipe").setLevel(logging.INFO)
    stderr = sys.stderr
    sys.stderr = logf                                              # (warnings and library messages too)
    last = {"t": 0.0, "kind": None}

    def note(text: str, stdout: bool = False) -> None:
        logf.write(time.strftime("%H:%M:%S ") + text + "\n")
        if stdout:
            print(text, flush=True)

    def say(i, n, m):
        # (a line per step kind - "Iter #/# - Img #/#" - then one every 15 s: the engine reports every frame of every iteration)
        now, kind = time.time(), re.sub(r"\d+", "#", str(m))
        if kind != last["kind"] or now - last["t"] >= 15:
            pct = f" {100.0 * i / n:5.1f}%" if n else ""
            note(f"ImageMM{pct}: {m}")
            last.update(t=now, kind=kind)
    print(f"ImageMM: progress in {log_path}", flush=True)
    try:
        meta, info = build_session(wd, seq_name, opts, session)
        note("ImageMM: " + json.dumps(info), stdout=True)
        if not info["saturation_from"] and not params.get("imagemm_saturation"):
            note("ImageMM: saturation NOT measured (no -raw=<raw sequence>, no -saturation=<level>): saturated star cores enter the "
                 "restoration as data", stdout=True)
        res = imagemm_stage.run(session, meta, params, progress=say)
        shutil.move(os.path.join(session, imagemm_stage.OUT_FITS), out)
        res = {**res, "input": info, "settings": {k: v for k, v in params.items() if k in sp or k == "device"}, "output": out,
               "log": log_path}
        from .util import clean_json, write_json
        meta_path = base + ".json"
        write_json(meta_path, clean_json(res))
        skipped = len(res.get("frames_skipped") or [])
        note(f"ImageMM: wrote {out} ({res['shape'][0]} x {res['shape'][1]}, {res['frames_used']} frames"
             + (f", {skipped} skipped" if skipped else "") + f", {res['iterations']['done']} iterations, converged "
             f"{res['iterations']['converged']}, {res['seconds']:.0f} s); meta {meta_path}", stdout=True)
        return 0
    except UsageError as e:
        note(f"ImageMM failed: {e}", stdout=True)
        return 2
    except Exception as e:                                         # noqa: BLE001  (reported to Siril's log, non-zero exit)
        import traceback
        logf.write(traceback.format_exc())
        note(f"ImageMM failed: {type(e).__name__}: {e} (traceback in {log_path})", stdout=True)
        return 1
    finally:
        shutil.rmtree(session, ignore_errors=True)               # (links, small copies and the stage's frame store)
        sys.stderr = stderr
        logging.getLogger("sirilpipe").removeHandler(handler)
        logf.close()

if __name__ == "__main__":
    sys.exit(main())
