"""VeraLux ImageMM - the AstroPhoto Studio pipeline edition, headless, for Siril's ``pyscript``.

ImageMM (Sukurdeep, Budavari, Connolly & Navarro 2025, AJ 170:233) restores the *individual* registered exposures
jointly (one PSF, variance and mask per frame) instead of deconvolving the stack.  This runs the pipeline's ImageMM
stage - VeraLux ImageMM v1.0.0 by Riccardo Paterniti with the pipeline's measured fixes (``sirilpipe/veralux_imagemm.py``,
``sirilpipe/imagemm_stage.py``), the pipeline's defaults - on a sequence you calibrated and registered in Siril.
It runs in the studio's own Python (PyTorch, GPU); Siril runs the preparation steps (cosmetic correction, debayer or
Bayer drizzle, seqapplyreg, seqfindstar) as the pipeline does.  Heavy (minutes to hours): run it through siril_run.

Usage (cwd = the folder of the sequence):
    pyscript <path>/VeraLux_ImageMM.py <sequence> -stack=<file> [-raw=<raw sequence>] [-out=<file>]
             [-drizzle [-pixfrac=1] [-kernel=square]] [-scale=1] [-objects_only] [-device=auto|cuda|cpu]
             [-region=x,y,w,h] [-<setting>=<value> ...]

  <sequence>     calibrated FITS sequence whose .seq holds the registration (`register <seq>` writes it there); its
                 selected frames are restored.  RGB (calibrate -debayer) as is; CFA: debayered, or -drizzle.
  -stack=        the linear, uncropped stack of that registration (-framing=max, or the reference frame's framing).
  -raw=          the raw frames' sequence (`convert`; same file numbers): saturation measured on them.  Without it
                 saturation is not measured (said in the log) unless -saturation=<level>.
  -out=          output FITS, default imagemm_<sequence>.fit (.fit added to a name without one); <out>.json = the
                 stage's meta (PSFs, iterations, ...), <out>.log = the progress while it runs (read it: Siril shows a
                 pyscript's output only when the script has ended).
  -objects_only  the stars will come from another tool (the pipeline's lower-bound rule for that case).
  -region=       restore only this window of the stack (x,y,w,h pixels): for trials on a crop.
  -<setting>=    any pipeline imagemm_<setting>: iterations, r (super-resolution 1-3), huber, kappa, mu, epsilon,
                 lower_bound (local|global|false), latent_sigma, bound_sigma, cosmetic, subsky, psf_channels, ...
Output: the restoration on the stack's pixel grid (x r), matched to the stack's photometric scale, its WCS kept.
The log ends with "ImageMM: wrote ..." or "ImageMM failed: <reason>" (a failing pyscript does not fail the Siril script).
"""
import os
import subprocess
import sys

APP_ROOT = os.environ.get("ASTRO_APP_ROOT", "/app")
APP_PYTHON = os.environ.get("ASTRO_APP_PYTHON", "/usr/local/bin/python3")


def _siril_wd() -> str:
    """Siril's working directory (``cd`` in the script), through sirilpy when run by pyscript."""
    try:
        import sirilpy as s
        siril = s.SirilInterface()
        siril.connect()
        try:
            wd = siril.get_siril_wd()
        finally:
            try:
                siril.disconnect()
            except Exception:
                pass
        if wd and os.path.isdir(wd):
            return wd
    except Exception:
        pass
    return os.getcwd()


def _clean_env() -> dict:
    """The studio Python's environment: without the Siril AppImage's libraries and the pyscript virtualenv."""
    env = dict(os.environ)
    for k in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV", "PYTHONEXECUTABLE", "PYTHONNOUSERSITE"):
        env.pop(k, None)
    appdir = env.get("APPDIR") or "/opt/siril"
    for k in ("LD_LIBRARY_PATH", "LD_PRELOAD"):
        keep = [p for p in env.get(k, "").split(":") if p and not p.startswith(appdir)]
        if keep:
            env[k] = ":".join(keep)
        else:
            env.pop(k, None)
    path = [p for p in env.get("PATH", "").split(":") if p and not p.startswith(appdir) and "/venv/" not in p]
    env["PATH"] = ":".join(path or ["/usr/local/bin", "/usr/bin", "/bin"])
    env["PYTHONPATH"] = APP_ROOT
    env["PYTHONUNBUFFERED"] = "1"
    return env


def main() -> int:
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help", "-help"):
        print(__doc__)
        return 0 if args else 2
    wd = _siril_wd()
    cmd = [APP_PYTHON, "-m", "sirilpipe.imagemm_siril", *args, f"-wd={wd}"]
    print(f"ImageMM: {' '.join(cmd[2:])}", flush=True)
    p = subprocess.Popen(cmd, cwd=APP_ROOT, env=_clean_env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    # (the module writes its progress to <out>.log and only a few lines here: siril-cli holds a pyscript's output in a
    # pipe until the script ends, so streaming progress through it would block the run once ~64 KB had piled up)
    for line in p.stdout:
        print(line.rstrip(), flush=True)
    rc = p.wait()
    if rc:
        print(f"ImageMM failed: exit status {rc}", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
