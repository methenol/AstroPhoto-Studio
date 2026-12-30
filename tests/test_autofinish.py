"""Unit tests of sirilpipe.autofinish: the rules as functions, and a full run on a synthetic session."""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from test_finish import synthetic_linear                      # noqa: E402

import shutil

from sirilpipe import autofinish as af, finish, fitsio, gates, post, pro, stretch   # noqa: E402


@pytest.fixture()
def session(tmp_path, monkeypatch):
    d = tmp_path / "s"
    d.mkdir()
    lin = synthetic_linear(h=500, w=700, nstars=120, blob=0.05)
    hdr = {"OBJECT": "NGC 1", "ROWORDER": "BOTTOM-UP"}
    fitsio.write_rgb(str(d / "stack.fits"), lin, hdr)
    starless = np.minimum(lin, np.float32(0.04))
    fitsio.write_rgb(str(d / "linear.fits"), lin, hdr)
    fitsio.write_rgb(str(d / "starless.fits"), starless, hdr)
    fitsio.write_rgb(str(d / "stars.fits"), np.maximum(lin - starless, 0), hdr)
    json.dump({"tool": "starnet2", "stage": "linear", "stars": {"count": 900, "per_megapixel": 450.0}},
              open(d / "starnet_meta.json", "w"))
    post._PREVIEW_CACHE.clear()
    return str(d)


@pytest.mark.docker
def test_run_writes_report_with_a_measurement_per_decision(session):
    """Autofinish on a synthetic session through the real Siril chain: published values only, a reason and a measurement per decision."""
    if not stretch.siril_available():
        pytest.skip("no siril-cli")
    out = af.run(session, {"object": "NGC 1", "filter": "IRCUT"}, {}, None, None)
    assert os.path.exists(os.path.join(session, "autofinish.json"))
    p, rep = out["params"], out["report"]
    assert set(p) >= set(post.DEFAULTS)
    assert p["stretch_method"] in ("statstretch", "ghs2", "autoghs", "modasinh", "autostretch", "hms")
    assert p["stretch"] == 0.10 and p["hdr"] in af.HDR_LEVELS and 0.0 <= p["black_point"] < 0.1
    assert p["sky_levelling"] is True and 0.0 < p["sky_level"] <= 0.10 and p["stretch_boost"] in af.STAT_BOOSTS
    assert 1.0 <= p["saturation"] <= 4.0 and p["star_reduction"] in (0.2, 0.3, 0.4, 0.5, 0.6) and p["scnr"] in (0.0, 0.6)
    assert p["local_contrast"] in af.LC_LEVELS and p["sharpen"] in af.SHARPEN_LEVELS and p["grade_contrast"] in af.GRADE_CONTRASTS
    assert p["chroma_denoise"] == 0.95 and p["grade_temperature"] == 0
    for s in rep["steps"]:
        assert s["why"] and "to" in s and "from" in s
    assert {"stretch_method", "stretch", "black_point", "hdr", "luminance_denoise", "local_contrast", "sharpen", "saturation", "star_reduction",
            "grade_contrast", "halo_suppress"} <= {s["step"] for s in rep["steps"]}
    assert rep["class"].startswith("broadband")
    again = af.run(session, {"object": "NGC 1", "filter": "IRCUT"}, {}, None, None)["params"]
    assert again == p                                                  # deterministic: the same image gives the same settings


def test_zone_score_prefers_the_unclipped_stretch():
    """The zone score falls when the bright zone is blown out and when the faint zone is crushed: a moderate tone curve beats both."""
    rng = np.random.default_rng(1)
    h, w = 256, 256
    yy, xx = np.mgrid[0:h, 0:w]
    r2 = ((yy - 128) ** 2 + (xx - 128) ** 2) / 40.0 ** 2
    lin = 0.01 + 0.002 * np.exp(-r2 / 4) * (1 + 0.5 * np.sin(xx / 3.0)) + 0.2 * np.exp(-r2) * (1 + 0.3 * np.sin(yy / 2.5))
    lin = (lin + rng.normal(0, 0.0003, lin.shape)).astype(np.float32)
    zones, _ = af.zone_masks(lin)
    sky, top = np.percentile(lin, 50), lin.max()
    x = np.clip((lin - sky) / (top - sky), 0, 1)
    moderate = 0.1 + 0.85 * np.arcsinh(40 * x) / np.arcsinh(40)
    blown = np.clip(0.1 + 6 * moderate - 0.6, 0, 1)
    dark = 0.1 + 0.85 * x ** 2
    s_mod = af.zone_fidelity(lin, moderate, zones)
    assert s_mod["score"] > af.zone_fidelity(lin, blown, zones)["score"]
    assert s_mod["score"] > af.zone_fidelity(lin, dark, zones)["score"]
    assert af.best([{"score": 0.900, "feasible": True, "v": 1}, {"score": 0.901, "feasible": True, "v": 2}, {"score": 0.95, "feasible": False}])["v"] == 1
    # tools tied on structure: the one keeping the most colour wins, not the first listed
    tied = [{"score": 0.9148, "chroma": 0.30, "feasible": True, "v": "stat"}, {"score": 0.9159, "chroma": 0.33, "feasible": True, "v": "ghs"},
            {"score": 0.9000, "chroma": 0.60, "feasible": True, "v": "far"}]
    assert af.best(tied)["v"] == "ghs"


def test_run_references_only_defined_names():
    """Every global name used in autofinish.run must exist at import time (a NameError here reached production once)."""
    import ast
    import sirilpipe.autofinish as af
    src = ast.parse(open(af.__file__).read())
    fn = next(n for n in src.body if isinstance(n, ast.FunctionDef) and n.name == "run")
    local = {a.arg for a in fn.args.args} | {n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    local |= {n.name for n in ast.walk(fn) if isinstance(n, ast.FunctionDef)}
    for n in ast.walk(fn):
        if isinstance(n, (ast.FunctionDef, ast.Lambda)):
            local |= {a.arg for a in n.args.args + n.args.kwonlyargs} | {a.arg for a in (n.args.vararg, n.args.kwarg) if a}
    for n in ast.walk(fn):
        if isinstance(n, ast.ImportFrom):
            local |= {a.asname or a.name for a in n.names}
        if isinstance(n, ast.Import):
            local |= {(a.asname or a.name).split(".")[0] for a in n.names}
        if isinstance(n, ast.comprehension):
            local |= {x.id for x in ast.walk(n.target) if isinstance(x, ast.Name)}
        if isinstance(n, ast.ExceptHandler) and n.name:
            local.add(n.name)
    import builtins
    used = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    missing = sorted(u for u in used if u not in local and not hasattr(af, u) and not hasattr(builtins, u))
    assert not missing, missing


def test_a_dark_sky_is_not_cut_and_lifted_back():
    """M 42 2026-12-23: the black point took the sky from 0.05 to 0.01 and the midtones raised it to 0.10, whitening the nebula."""
    rng = np.random.default_rng(5)
    img = np.clip(0.05 + rng.normal(0, 0.003, (3, 300, 300)), 0, 1).astype(np.float32)
    img[:, 100:160, 100:160] = np.array([0.7, 0.3, 0.25], np.float32)[:, None, None]
    bp, med, _ = af.black_point(img)
    out = af.apply_levels(img, af.levels_for(img, bp))
    assert bp == 0.0 and np.allclose(out, img, atol=1e-3)
    bright = np.clip(img + 0.15, 0, 1)
    d = af.apply_levels(bright, af.levels_for(bright, af.black_point(bright)[0]))
    assert abs(float(np.median(d)) - 0.10) < 0.01


@pytest.mark.docker
@pytest.mark.parametrize("palette", ["auto", "sho"])
def test_a_recoloured_palette_is_judged_on_the_data_it_is_delivered_from(session, monkeypatch, palette):
    """foraxx is a candidate of palette auto and takes the Ha leak out of the linear data: the trial, the steps after it and the export must all
    work on that data, not on a stretch that still holds the leak."""
    if not stretch.siril_available():
        pytest.skip("no siril-cli")
    from sirilpipe import haleak, pro
    leak = {"g": 0.24, "b": 0.15, "sensor": "Cam", "filter": "f", "white_ref": "w"}
    monkeypatch.setattr(haleak, "of_restore", lambda rm: leak)
    monkeypatch.setattr(af, "AUTO_PALETTES", ("foraxx",))
    seen, orig = [], pro.Finisher._normalise_oiii
    monkeypatch.setattr(pro.Finisher, "_normalise_oiii", lambda self, a, b: (seen.append(self.leak_removed), orig(self, a, b))[1])
    out = af.run(session, {"object": "NGC 1", "filter": "Duo-Band"}, {"palette": palette}, None, None)
    assert out["params"]["palette"] == ("foraxx" if palette == "auto" else "sho") and seen and all(seen)


def test_a_sky_a_hair_under_its_gate_goes_just_inside():
    """C 49 2026-12-29: a sky the stretch left at 0.0792 was held there and every export failed the sky gate by 0.0008."""
    lo = gates.LIMITS["sky_median"][0]
    img = np.random.default_rng(1).normal(lo - 0.0008, 0.002, (3, 200, 200)).astype(np.float32)
    lum = finish.luminance(af.apply_levels(img, af.levels_for(img, 0.0)))
    assert lo < float(np.median(lum[gates.sky_mask(lum)])) < lo + 0.004
    assert af.sky_goal(0.05) == 0.05 and af.sky_goal(0.09) == 0.09 and af.sky_goal(0.2) == pro.SKY_TARGET
