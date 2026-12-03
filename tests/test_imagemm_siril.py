"""The pipeline's ImageMM stage on a Siril sequence of one's own (sirilpipe.imagemm_siril, agent/scripts/VeraLux_ImageMM.py):
argument parsing, the stack's framing on the registration, the pipeline-session view, the launcher's environment, and
the script shipped into the agent's workspace.  No torch, no Siril (the stage itself is tested in test_imagemm_stage)."""
from __future__ import annotations

import importlib.util
import json
import os
import sys

import numpy as np
import pytest
from astropy.io import fits

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from sirilpipe import imagemm_siril as M  # noqa: E402


def _seq(path, name, frames, shifts, included=None, w=200, h=100):
    """A registered Siril .seq: frames numbered ``frames``, a translation (tx, ty) per frame (Siril's y up)."""
    inc = included or [True] * len(frames)
    lines = ["#Siril sequence file", f"S '{name}_' {frames[0]} {len(frames)} {sum(inc)} 5 0 6 0 0 0", "L 3"]
    lines += [f"I {n} {1 if i else 0}" for n, i in zip(frames, inc)]
    for tx, ty in shifts:
        lines.append(f"R0 3.1 4.2 0.9 0 0.007 120 H 1 0 {tx} 0 1 {ty} 0 0 1")
    (path / f"{name}_.seq").write_text("\n".join(lines) + "\n")


def _frames(path, name, frames, w=200, h=100, layers=3, bayer=None, exptime=60.0):
    for n in frames:
        shape = (layers, h, w) if layers == 3 else (h, w)
        hdu = fits.PrimaryHDU(np.zeros(shape, np.float32))
        hdu.header["EXPTIME"] = exptime
        if bayer:
            hdu.header["BAYERPAT"] = bayer
        hdu.writeto(path / f"{name}_{n:05d}.fit")


def _stack(path, fname, w, h, layers=3):
    fits.PrimaryHDU(np.zeros((layers, h, w) if layers == 3 else (h, w), np.float32)).writeto(path / fname)


# ----------------------------------------------------------------------------------------------- arguments
def test_parse_args_settings_flags_and_errors():
    seq, opts, sp = M.parse_args(["pp_light", "-stack=st.fit", "-raw=light", "-iterations=30", "-lower_bound=global",
                                  "-psf_channels=false", "-region=1,2,30,40", "-device=cpu", "-drizzle"])
    assert seq == "pp_light" and opts["stack"] == "st.fit" and opts["raw"] == "light" and opts["drizzle"] is True
    assert sp["imagemm_iterations"] == 30 and sp["imagemm_lower_bound"] == "global" and sp["imagemm_psf_channels"] is False
    assert sp["imagemm_region"] == [1, 2, 30, 40] and sp["device"] == "cpu"
    assert sp["deconv_method"] == "imagemm" and "deconv_stars_method" not in sp          # ImageMM restores the stars too
    _, _, sp2 = M.parse_args(["pp_light.seq", "-stack=st.fit", "-objects_only"])
    assert sp2["deconv_stars_method"] != "imagemm"                                         # the pipeline's objects-only bound rule
    from sirilpipe.imagemm_stage import map_params, OBJECTS_BOUND_SIGMA
    assert map_params(sp2)["bound_sigma"] == OBJECTS_BOUND_SIGMA
    for bad in (["-stack=st.fit"], ["seq"], ["seq", "-stack=st.fit", "-nonsense=1"], ["seq", "-stack=st.fit", "-region=1,2"],
                ["a", "b", "-stack=x"], ["seq", "-stack"]):
        with pytest.raises(M.UsageError):
            M.parse_args(bad)


# ----------------------------------------------------------------------------------------------- framing
def test_stack_geometry_matches_siril_framing_max_measured():
    """C 65 (2026-11-16): Siril's seqapplyreg -framing=max gave a 3882 x 2237 canvas, the reference frame at (30, 77)."""
    seq = {"nums": [1, 2], "included": {1: True, 2: True}, "path": "x_.seq", "S": "S 'x_' 1 2 2 5 0 6 0 0 0".split(),
           "R": {0: ["R0 1 1 1 0 0 1 H 1 0 -29.74 0 1 -0.37 0 0 1", "R0 1 1 1 0 0 1 H 1 0 11 0 1 76.5 0 0 1"]}}
    sizes = {1: (3840, 2160), 2: (3840, 2160)}
    crop, canvas, framing = M.stack_geometry(seq, sizes, 1, (3881, 2237), 1.0)
    assert framing == "max" and crop == [0, 0, 3881, 2237] and canvas == [3881, 2237]
    # the reference frame's framing (Siril's default): the stack is frame 1's footprint inside that canvas
    crop, canvas, framing = M.stack_geometry(seq, sizes, 1, (3840, 2160), 1.0)
    assert framing == "ref" and canvas == [3881, 2237] and crop == [30, 77, 3840, 2160]           # Siril: (30, 77)
    with pytest.raises(M.UsageError):                                                     # a cropped stack
        M.stack_geometry(seq, sizes, 1, (3000, 2000), 1.0)
    crop, canvas, _ = M.stack_geometry(seq, sizes, 1, (7680, 4320), 2.0)                  # a 2x drizzle of the reference
    assert canvas == [7761, 4474] and crop == [59, 153, 7680, 4320]


def test_ref_framing_origin_of_a_shifted_reference(tmp_path):
    # frame 2 sits 10 px right / 5 px up of the reference: the union is 210 x 105, the reference at its left, its rows
    # from the canvas top 5 down (Siril's y is up)
    seq = {"nums": [1, 2], "included": {1: True, 2: True}, "path": "x_.seq", "S": None,
           "R": {0: ["R0 1 1 1 0 0 1 H 1 0 0 0 1 0 0 0 1", "R0 1 1 1 0 0 1 H 1 0 10 0 1 5 0 0 1"]}}
    crop, canvas, framing = M.stack_geometry(seq, {1: (200, 100), 2: (200, 100)}, 1, (200, 100), 1.0)
    assert (crop, canvas, framing) == ([0, 5, 200, 100], [210, 105], "ref")
    # excluded frames do not widen the box
    seq["included"][2] = False
    crop, canvas, framing = M.stack_geometry(seq, {1: (200, 100), 2: (200, 100)}, 1, (200, 100), 1.0)
    assert canvas == [200, 100] and framing == "max"


# ----------------------------------------------------------------------------------------------- the session view
def test_build_session_links_frames_and_writes_pipeline_files(tmp_path):
    wd = tmp_path / "work"
    wd.mkdir()
    _seq(wd, "pp", [1, 2, 3], [(0, 0), (10, 5), (4, 2)], included=[True, False, True])
    _frames(wd, "pp", [1, 2, 3], exptime=90.0)
    _frames(wd, "light", [1, 3], layers=2, bayer="RGGB")                                 # raw frames of the selected ones
    _stack(wd, "stack.fit", 204, 102)                                                     # -framing=max of frames 1 and 3
    sess = tmp_path / "work" / "s.work"
    meta, info = M.build_session(str(wd), "pp", {"stack": "stack.fit", "raw": "light"}, str(sess))
    assert meta == {"crop": [0, 0, 204, 102], "stack_canvas": [204, 102], "scale": 1.0, "framing": "max"}
    assert info["frames_are"] == "RGB" and info["selected"] == 2 and info["saturation_from"] == "raw frames"
    state = json.load(open(sess / "process" / "state.json"))
    assert state["seq"] == "pp" and state["n"] == 3 and state["debayer"] is True
    rows = json.load(open(sess / "frames.json"))
    assert [r["included"] for r in rows] == [True, False, True] and rows[0]["exptime"] == 90.0
    assert rows[0]["path"] == os.path.realpath(wd / "light_00001.fit") and rows[1]["path"] is None
    assert os.path.islink(sess / "process" / "pp_00002.fit") and os.path.islink(sess / "stack.fits")
    assert not os.path.islink(sess / "process" / "pp_.seq")                               # Siril's select rewrites the copy only
    from sirilpipe.imagemm_stage import read_seq, registration_of
    reg, ref = registration_of(read_seq(str(sess / "process" / "pp_.seq")))
    assert ref == 1 and len(reg[0]) == 3


def test_build_session_refuses_what_the_stage_cannot_use(tmp_path):
    wd = tmp_path
    _seq(wd, "pp", [1, 2], [(0, 0), (3, 1)])
    _frames(wd, "pp", [1, 2])
    _stack(wd, "mono.fit", 203, 101, layers=1)
    _stack(wd, "small.fit", 150, 80)
    _stack(wd, "ok.fit", 203, 101)
    for opts, msg in (({"stack": "mono.fit"}, "not an RGB stack"), ({"stack": "small.fit"}, "uncropped"),
                      ({"stack": "ok.fit", "raw": "light"}, "no raw frame"), ({"stack": "ok.fit", "drizzle": True}, "CFA"),
                      ({"stack": "none.fit"}, "no stack")):
        with pytest.raises(M.UsageError, match=msg):
            M.build_session(str(wd), "pp", opts, str(tmp_path / "s"))
    (wd / "nr_.seq").write_text((wd / "pp_.seq").read_text().replace("R0", "#R0"))
    _frames(wd, "nr", [1, 2])
    with pytest.raises(M.UsageError, match="register"):
        M.build_session(str(wd), "nr", {"stack": "ok.fit"}, str(tmp_path / "s"))
    with pytest.raises(M.UsageError, match="trailing underscore"):
        M.build_session(str(wd), "pp_", {"stack": "ok.fit"}, str(tmp_path / "s"))


def test_main_reports_usage_and_failures_without_torch(tmp_path, monkeypatch, capsys):
    assert M.main(["-stack=x.fit"]) == 2
    assert "ImageMM:" in capsys.readouterr().out
    monkeypatch.setitem(sys.modules, "torch", None)
    assert M.main(["pp", "-stack=x.fit", f"-wd={tmp_path}"]) == 3
    assert "unavailable" in capsys.readouterr().out


def test_main_keeps_progress_off_stdout_and_names_a_fit(tmp_path, monkeypatch, capsys):
    """siril-cli holds a pyscript's stdout until the script ends (300 KB hung it): progress goes to <out>.log, stdout
    gets a few lines; an -out without extension becomes <out>.fit (Siril's load looks for it)."""
    from sirilpipe import fitsio, imagemm_stage
    monkeypatch.setattr(imagemm_stage, "available", lambda: {"ok": True})
    monkeypatch.setattr(M, "build_session", lambda wd, seq, opts, sess: (os.makedirs(sess, exist_ok=True) or {},
                                                                          {"saturation_from": "raw frames"}))

    def fake_run(session, meta, params, progress=None):
        import logging
        assert params["imagemm_iterations"] == 7 and params["imagemm_cosmetic"] == "compare_warp"   # overrides on the pipeline's defaults
        for k in range(20000):                                                                 # ~1 MB of progress
            progress(k, 20000, f"Iter {k // 181}/150 - Img {k % 181}/181")
        logging.getLogger("sirilpipe.x").info("an INFO line of the stage")
        print("library noise", file=sys.stderr)
        fitsio.write_rgb(os.path.join(session, imagemm_stage.OUT_FITS), np.zeros((3, 4, 5), np.float32))
        return {"shape": [5, 4], "frames_used": 3, "frames_skipped": [{"frame": "a", "why": "b"}],
                "iterations": {"done": 7, "converged": False}, "seconds": 1.0}
    monkeypatch.setattr(imagemm_stage, "run", fake_run)
    monotonic = iter(range(0, 10 ** 7, 20))                                                    # 20 s per progress call
    monkeypatch.setattr(M.time, "time", lambda: float(next(monotonic)))
    assert M.main(["pp", "-stack=s.fit", "-out=res", "-iterations=7", f"-wd={tmp_path}"]) == 0
    out = capsys.readouterr().out
    assert len(out) < 2000 and out.count("\n") <= 4 and "wrote" in out and "1 skipped" in out
    assert os.path.exists(tmp_path / "res.fit") and json.load(open(tmp_path / "res.json"))["output"].endswith("res.fit")
    log = (tmp_path / "res.log").read_text()
    assert "Iter" in log and "an INFO line of the stage" in log and "library noise" in log and "wrote" in log
    assert not os.path.exists(tmp_path / "imagemm_pp.work")
    assert sys.stderr is not None and not getattr(sys.stderr, "closed", False)


# ----------------------------------------------------------------------------------------------- the launcher
def _launcher():
    spec = importlib.util.spec_from_file_location("veralux_launcher", os.path.join(ROOT, "agent", "scripts", "VeraLux_ImageMM.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_launcher_env_drops_the_appimage_and_venv(monkeypatch):
    L = _launcher()
    monkeypatch.setenv("APPDIR", "/opt/siril")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/opt/siril/usr/lib:/opt/rc-astro")
    monkeypatch.setenv("PYTHONHOME", "/opt/siril/usr")
    monkeypatch.setenv("VIRTUAL_ENV", "/h/.local/share/siril/venv")
    monkeypatch.setenv("PATH", "/h/.local/share/siril/venv/bin:/opt/siril/usr/bin:/usr/local/bin:/usr/bin")
    env = L._clean_env()
    assert env["LD_LIBRARY_PATH"] == "/opt/rc-astro" and "PYTHONHOME" not in env and "VIRTUAL_ENV" not in env
    assert env["PATH"] == "/usr/local/bin:/usr/bin" and env["PYTHONPATH"] == L.APP_ROOT


def test_launcher_runs_the_module_with_siril_wd(tmp_path, monkeypatch, capsys):
    L = _launcher()
    monkeypatch.setattr(L, "APP_ROOT", ROOT)
    monkeypatch.setattr(L, "APP_PYTHON", sys.executable)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["VeraLux_ImageMM.py", "-stack=x.fit"])            # no sequence: usage, exit 2
    assert L.main() == 2
    out = capsys.readouterr().out
    assert f"-wd={tmp_path}" in out and "ImageMM failed: exit status 2" in out


# ----------------------------------------------------------------------------------------------- the agent's workspace
def test_seed_workspace_ships_the_script(tmp_path, monkeypatch):
    import types
    from webui.agent import tasks
    m = tasks.TaskManager(types.SimpleNamespace(CONFIG={"workdir": str(tmp_path)}))
    m.seed_workspace()
    dst = tmp_path / "agent" / "workspace" / "scripts" / "VeraLux_ImageMM.py"
    assert dst.read_bytes() == open(os.path.join(ROOT, "agent", "scripts", "VeraLux_ImageMM.py"), "rb").read()
    dst.write_text("# the agent's own edit\n")                                           # an edited copy is kept
    m.seed_workspace()
    assert dst.read_text() == "# the agent's own edit\n"
