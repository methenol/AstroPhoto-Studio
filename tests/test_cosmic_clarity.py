"""Cosmic Clarity (siril-scripts CosmicClarity_Native.py) as the optional path next to the RC-Astro tools, and the Hubble palette script on dual-band data:
the stack / restore / star-removal / finishing decisions, the plate solution of a super-resolved image, the model inventory and the palette commands."""
from __future__ import annotations

import importlib.util
import os

import numpy as np
import pytest

from sirilpipe import fitsio, post, pro, tools, workflow
from sirilpipe.tools import ToolUnavailable

RNG = np.random.default_rng(11)


# ----------------------------------------------------------------------------- stacking: who makes the super-resolution

def test_cosmic_clarity_superres_stacks_at_1x():
    rs = workflow.decide_resampling({"scale": 2.0, "mode": "drizzle", "superres_method": "cosmic_clarity"}, 300, 1.5)
    assert rs["scale"] == 1.0 and rs["superres"] == "cosmic_clarity" and rs["requested_scale"] == 2.0
    assert "Cosmic Clarity" in rs["reason"]
    # drizzle (the default) keeps its behaviour
    assert workflow.decide_resampling({"scale": 2.0, "mode": "drizzle"}, 300, 1.5)["scale"] == 2.0


def test_superres_factor_is_one_of_the_models():
    f = post.cc_superres_factor
    assert f({"superres_method": "cosmic_clarity", "scale": 1.5}) == 1.5        # no rounding: the export records that 1.5x cannot run
    assert f({"superres_method": "cosmic_clarity", "scale": 2}) == 2
    assert f({"superres_method": "cosmic_clarity", "scale": 3}) == 3
    assert f({"superres_method": "cosmic_clarity", "scale": 4}) == 4
    assert f({"superres_method": "cosmic_clarity", "scale": 1}) == 0
    assert f({"superres_method": "drizzle", "scale": 2}) == 0
    assert f({}) == 0


# ----------------------------------------------------------------------------- restore: the steps that run

class FakeCC:
    """tools.cosmic_clarity stand-in: records the calls; superres enlarges by pixel repetition."""

    def __init__(self, ready=("sharpen", "denoise", "superres", "darkstar", "satellite")):
        self.ready, self.calls = set(ready), []

    def run(self, mode, arr, cli, **kw):
        if mode not in self.ready:
            raise ToolUnavailable(f"cosmic clarity {mode}", "models not installed")
        self.calls.append((mode, list(cli)))
        out = np.asarray(arr, np.float32)
        if mode == "superres":
            f = int(cli[cli.index("--scale") + 1])
            out = np.repeat(np.repeat(out, f, axis=1), f, axis=2)
        elif mode == "darkstar":
            out = out * 0.9
        meta = {"command": f"CosmicClarity_Native.py --mode {mode} " + " ".join(cli), "backend": "auto", "device": "cpu"}
        if mode == "satellite":
            meta["trails_detected"] = False
        return out, meta


class FakeRC:
    def __init__(self, licensed=("bxt", "nxt")):
        self.licensed, self.calls, self.params = licensed, [], []

    def require(self, key):
        if key not in self.licensed:
            raise ToolUnavailable(f"rc-astro {key}", "not licensed", 77)

    def run(self, product, src, dst, **params):
        self.calls.append(product)
        self.params.append(params)
        arr, hdr = fitsio.read_rgb(src)
        fitsio.write_rgb(dst, arr, hdr)
        return {"tool": f"rc-astro {product}", "flags": []}


def _stack(h=96, w=128):
    a = 0.02 + 4e-3 * RNG.standard_normal((3, h, w))
    a[:, 40:43, 60:63] += 0.6
    return np.clip(a, 0, 1).astype(np.float32)


def _restorer(tmp_path, sp, params=None):
    d = tmp_path / "s"
    d.mkdir(exist_ok=True)
    hdr = {"ROWORDER": "BOTTOM-UP", "FILTER": "Duo-Band"}
    fitsio.write_rgb(str(d / "stack.fits"), _stack(), hdr)
    return post.Restorer(str(d), {"filter": "Duo-Band"}, sp, {**post.DEFAULTS, **(params or {})}, None, None)


@pytest.fixture()
def fakes(monkeypatch):
    cc, rc = FakeCC(), FakeRC()
    monkeypatch.setattr(post.tools, "cosmic_clarity", cc)
    monkeypatch.setattr(post.tools, "rcastro", rc)
    return cc, rc


class FakeGX:
    """tools.graxpert stand-in: records the deconvolution / denoise calls, returns the image unchanged."""

    def __init__(self, installed=True, missing=()):
        self.calls, self.installed, self.missing = [], installed, set(missing)

    def available(self):
        return self.installed

    def deconvolve(self, src, dst, kind="obj", strength=0.5, psfsize=3.0, **kw):
        if kind in self.missing:
            raise ToolUnavailable("graxpert", f"no {kind} model")
        self.calls.append(("deconv", kind, strength, psfsize))
        arr, hdr = fitsio.read_rgb(src)
        fitsio.write_rgb(dst, arr, hdr)
        return {"model": "test"}

    def denoise(self, src, dst, strength=0.5, **kw):
        self.calls.append(("denoise", strength))
        arr, hdr = fitsio.read_rgb(src)
        fitsio.write_rgb(dst, arr, hdr)
        return {"model": "test"}


@pytest.fixture()
def fake_gx(monkeypatch):
    gx = FakeGX()
    monkeypatch.setattr(post.tools, "graxpert", gx)
    return gx


@pytest.mark.parametrize("method,kinds", [("graxpert_obj", ["obj"]), ("graxpert_stellar", ["stellar"]), ("graxpert_both", ["obj", "stellar"])])
def test_graxpert_deconvolution_as_chosen(tmp_path, monkeypatch, fakes, fake_gx, method, kinds):
    cc, rc = fakes
    monkeypatch.setattr(post.Restorer, "image_fwhm", lambda self: 4.5)
    r = _restorer(tmp_path, {"deconv_method": method}, {"deconvolution": 0.6})
    r.psf_correction()
    r.deconvolve()
    assert rc.calls == []                                            # no BlurXTerminator, not even correct-only
    assert [c[1] for c in fake_gx.calls] == kinds
    assert all(c[2] == pytest.approx(0.6) and c[3] == 4.5 for c in fake_gx.calls)    # -strength = the slider, -psfsize = the image FWHM


def test_graxpert_deconvolution_needs_the_image_fwhm(tmp_path, monkeypatch, fakes, fake_gx):
    monkeypatch.setattr(post.Restorer, "image_fwhm", lambda self: None)
    r = _restorer(tmp_path, {"deconv_method": "graxpert_obj"})
    r.deconvolve()
    assert fake_gx.calls == [] and [x["status"] for x in r.steps.records if x["tool"] == "graxpert"] == ["failed"]


def _rl_bodies(monkeypatch):
    bodies = []

    def fake(work, steps, name, arr, header, body, stage, **kw):
        bodies.append(body)
        return arr, header

    monkeypatch.setattr(post, "_siril_image", fake)
    return bodies


@pytest.mark.parametrize("sp,kinds", [({}, ["obj", "stellar"]), ({"deconv_stars_method": "none"}, ["obj"]), ({"deconv_method": "none", "deconv_stars_method": "auto"}, ["stellar"])])
def test_auto_deconvolution_is_graxpert_without_bxt(tmp_path, monkeypatch, fake_gx, sp, kinds):
    """Auto, BlurXTerminator not licensed: GraXpert deconvolves (its model of each region), Siril RL does not run."""
    rc = FakeRC(licensed=())
    monkeypatch.setattr(post.tools, "rcastro", rc)
    monkeypatch.setattr(post.Restorer, "image_fwhm", lambda self: 4.5)
    bodies = _rl_bodies(monkeypatch)
    r = _restorer(tmp_path, sp, {"deconvolution": 0.6})
    r.deconvolve()
    assert [c[1] for c in fake_gx.calls] == kinds and not any("rl -iters=" in b for b in bodies)
    recs = [(x["tool"], x["status"]) for x in r.steps.records if x["step"] == "deconvolution" and x["tool"] != "none"]
    assert recs[0] == ("rc-astro bxt", "unavailable") and recs[-1][1] == "done" and all("siril rl" != t for t, _ in recs)


def test_auto_deconvolution_with_bxt_licensed_runs_bxt_only(tmp_path, monkeypatch, fakes, fake_gx):
    cc, rc = fakes
    r = _restorer(tmp_path, {})
    r.deconvolve()
    assert rc.calls == ["bxt"] and fake_gx.calls == []


@pytest.mark.parametrize("gx", [FakeGX(installed=False), FakeGX(missing=("obj",))])
def test_auto_deconvolution_is_rl_only_without_graxpert(tmp_path, monkeypatch, gx):
    """Auto, neither BlurXTerminator nor GraXpert can run (not installed, or its model unavailable): Siril RL."""
    monkeypatch.setattr(post.tools, "rcastro", FakeRC(licensed=()))
    monkeypatch.setattr(post.tools, "graxpert", gx)
    monkeypatch.setattr(post.Restorer, "image_fwhm", lambda self: 4.5)
    bodies = _rl_bodies(monkeypatch)
    r = _restorer(tmp_path, {})
    r.deconvolve()
    assert gx.calls == [] and sum("rl -iters=" in b for b in bodies) == 1
    assert [x["tool"] for x in r.steps.records if x["step"] == "deconvolution"][-1] == "siril rl"


# ----------------------------------------------------------------------------- deconvolution per region (objects / stars)

@pytest.mark.parametrize("sp,want", [
    ({}, ("auto", "auto")),
    ({"deconv_method": "rl"}, ("rl", "rl")),                                   # one choice named: the stars follow it
    ({"deconv_method": "rl", "deconv_stars_method": ""}, ("rl", "rl")),
    ({"deconv_method": "imagemm", "deconv_stars_method": "bxt"}, ("imagemm", "bxt")),
    ({"deconv_method": "graxpert_obj"}, ("graxpert", "none")),                 # the former single GraXpert choices
    ({"deconv_method": "graxpert_stellar"}, ("none", "graxpert")),
    ({"deconv_method": "graxpert_both"}, ("graxpert", "graxpert")),
    ({"deconv_method": "graxpert_obj", "deconv_stars_method": "bxt"}, ("graxpert", "bxt")),
])
def test_deconv_choice(sp, want):
    assert post.deconv_choice(sp) == want


@pytest.mark.parametrize("obj,stars,kinds", [("graxpert", "graxpert", ["obj", "stellar"]), ("graxpert", "none", ["obj"]), ("none", "graxpert", ["stellar"])])
def test_graxpert_per_region(tmp_path, monkeypatch, fakes, fake_gx, obj, stars, kinds):
    monkeypatch.setattr(post.Restorer, "image_fwhm", lambda self: 4.5)
    _restorer(tmp_path, {"deconv_method": obj, "deconv_stars_method": stars}).deconvolve()
    assert [c[1] for c in fake_gx.calls] == kinds


def test_bxt_objects_graxpert_stars(tmp_path, monkeypatch, fakes, fake_gx):
    _, rc = fakes
    monkeypatch.setattr(post.Restorer, "image_fwhm", lambda self: 4.5)
    r = _restorer(tmp_path, {"deconv_method": "bxt", "deconv_stars_method": "graxpert"})
    r.psf_correction()
    r.deconvolve()
    assert rc.calls == ["bxt", "bxt"] and rc.params[0].get("correct_only")      # correct-only, then the objects' sharpening
    assert rc.params[1]["ss"] == 0.0 and rc.params[1]["sn"] > 0                  # Sharpen Stars off: the stars are GraXpert's
    assert [c[1] for c in fake_gx.calls] == ["stellar"]
    assert [x.get("params", {}).get("region") for x in r.steps.records if x["step"] == "deconvolution"] == ["objects", "stars"]


def test_bxt_same_tool_runs_once_on_both(tmp_path, fakes):
    _, rc = fakes
    _restorer(tmp_path, {"deconv_method": "bxt", "deconv_stars_method": "bxt"}).deconvolve()
    assert rc.calls == ["bxt"] and rc.params[0]["ss"] > 0 and rc.params[0]["sn"] > 0


def test_rl_objects_through_the_star_mask_then_bxt_stars(tmp_path, monkeypatch, fakes):
    _, rc = fakes
    mask = np.zeros((96, 128), np.float32)
    mask[30:50, 50:70] = 1.0
    monkeypatch.setattr(post, "star_footprint_mask", lambda work, steps, arr, header: (mask, {"stars": 1}))
    monkeypatch.setattr(post, "_siril_image", lambda work, steps, name, arr, header, *a, **k: (arr * 0.5, header))
    monkeypatch.setattr(post, "rl_dering", lambda before, out, k=3.0: (out, 0))           # (the fake RL halves the sky: routing only)
    r = _restorer(tmp_path, {"deconv_method": "rl", "deconv_stars_method": "bxt"}, {"deconvolution": 0.5})
    before = r.arr.copy()
    r.deconvolve()
    diff = r.arr - before
    want = -0.25 * before                                            # 0.5 x (the fake RL's arr / 2 - arr)
    assert np.allclose(diff[:, mask == 0], want[:, mask == 0], atol=1e-6) and np.allclose(diff[:, mask == 1], 0.0, atol=1e-6)   # RL only off the stars, at the slider's blend
    assert rc.calls == ["bxt"] and rc.params[0]["sn"] == 0.0 and rc.params[0]["ss"] > 0


def test_auto_stars_unlicensed_falls_back_to_masked_rl(tmp_path, monkeypatch, fakes):
    _, rc = fakes
    rc.licensed = ()
    mask = np.zeros((96, 128), np.float32)
    mask[30:50, 50:70] = 1.0
    monkeypatch.setattr(post, "star_footprint_mask", lambda work, steps, arr, header: (mask, {"stars": 1}))
    monkeypatch.setattr(post, "_siril_image", lambda work, steps, name, arr, header, *a, **k: (arr * 0.5, header))
    monkeypatch.setattr(post, "rl_dering", lambda before, out, k=3.0: (out, 0))           # (the fake RL halves the sky: routing only)
    r = _restorer(tmp_path, {"deconv_method": "none", "deconv_stars_method": "auto"}, {"deconvolution": 1.0})
    before = r.arr.copy()
    r.deconvolve()
    diff = r.arr - before
    assert np.allclose(diff[:, mask == 1], -0.5 * before[:, mask == 1], atol=1e-6) and np.allclose(diff[:, mask == 0], 0.0, atol=1e-6)


def test_imagemm_without_the_session_is_recorded_not_replaced(tmp_path, fakes):
    _, rc = fakes
    r = _restorer(tmp_path, {"deconv_method": "imagemm", "deconv_stars_method": "none"})
    r.deconvolve()
    assert rc.calls == [] and [(x["tool"], x["status"]) for x in r.steps.records if x["tool"] == "imagemm"] == [("imagemm", "unavailable")]


def test_imagemm_objects_takes_the_stars_from_the_stack(tmp_path, monkeypatch, fakes):
    _, rc = fakes
    d = tmp_path / "s"
    d.mkdir()
    hdr = {"ROWORDER": "BOTTOM-UP", "FILTER": "Duo-Band"}
    stack = np.full((3, 48, 64), 0.2, np.float32)
    fitsio.write_rgb(str(d / "stack.fits"), stack, hdr)
    fitsio.write_rgb(str(d / "imagemm.fits"), np.full((3, 96, 128), 0.6, np.float32), hdr)
    mask = np.zeros((96, 128), np.float32)
    mask[10:20, 10:20] = 1.0
    seen = []
    monkeypatch.setattr(post, "star_footprint_mask", lambda work, steps, arr, header: (seen.append(arr.shape), (mask, {"stars": 1}))[1])
    r = post.Restorer(str(d), {"filter": "Duo-Band", "restore_source": "imagemm.fits", "imagemm_r": 2, "imagemm_offset": [0, 0]},
                      {"deconv_method": "imagemm", "deconv_stars_method": "bxt"}, dict(post.DEFAULTS), None, None)
    assert seen == [(3, 96, 128)]                                    # the mask measured on the stack, resampled to ImageMM's grid
    k = r.scale
    assert np.allclose(r.arr[:, mask == 1], 0.2 * k, atol=1e-4) and np.allclose(r.arr[:, mask == 0], 0.6 * k, atol=1e-4)
    r.psf_correction()
    r.deconvolve()
    assert rc.calls == ["bxt"] and rc.params[0]["sn"] == 0.0           # no correct-only over ImageMM's objects; BXT sharpens the stars only


@pytest.mark.parametrize("deconv,other,through", [
    (("imagemm", "bxt"), "stars", "join star mask"),
    (("bxt", "imagemm"), "objects", "inverted join star mask"),
    (("imagemm", "graxpert"), "stars", "join star mask"),
])
def test_the_other_regions_tool_never_touches_imagemms_restoration(tmp_path, monkeypatch, fakes, fake_gx, deconv, other, through):
    """BlurXTerminator and GraXpert run on the whole image whatever their region controls say (BXT's correction pass sharpens
    nonstellar structure at Sharpen Nonstellar 0): on ImageMM's restored objects that was a second deconvolution with the stack's
    wider R / B PSFs - purple-speckled arms and dust lanes (M 81 2026-11-23).  Their result is blended in through the join's star
    mask, so ImageMM's region comes out exactly as ImageMM restored it and the tool's region exactly as the tool left it."""
    _, rc = fakes
    d = tmp_path / "s"
    d.mkdir()
    hdr = {"ROWORDER": "BOTTOM-UP", "FILTER": "Duo-Band"}
    fitsio.write_rgb(str(d / "stack.fits"), np.full((3, 64, 64), 0.2, np.float32), hdr)
    fitsio.write_rgb(str(d / "imagemm.fits"), np.full((3, 64, 64), 0.4, np.float32), hdr)
    mask = np.zeros((64, 64), np.float32)
    mask[20:40, 20:40] = 1.0
    monkeypatch.setattr(post, "star_footprint_mask", lambda work, steps, arr, header: (mask, {"stars": 1}))
    monkeypatch.setattr(post.Restorer, "image_fwhm", lambda self: 4.5)

    def halve(src, dst):
        arr, h = fitsio.read_rgb(src)
        fitsio.write_rgb(dst, arr * 0.5, h)
    monkeypatch.setattr(rc, "run", lambda product, src, dst, **p: (rc.calls.append(product), rc.params.append(p), halve(src, dst),
                                                                   {"tool": f"rc-astro {product}", "flags": []})[-1])
    monkeypatch.setattr(fake_gx, "deconvolve", lambda src, dst, kind="obj", **kw: (fake_gx.calls.append(kind), halve(src, dst),
                                                                                   {"model": "test"})[-1])
    monkeypatch.setattr(post, "conserve_star_light", lambda arr, before, fwhm: (arr, {}))
    r = post.Restorer(str(d), {"filter": "Duo-Band", "restore_source": "imagemm.fits", "imagemm_r": 1, "imagemm_offset": [0, 0]},
                      {"deconv_method": deconv[0], "deconv_stars_method": deconv[1]}, {**post.DEFAULTS, "deconvolution": 1.0}, None, None)
    before = r.arr.copy()
    r.deconvolve()
    tool_region = mask == 1 if other == "stars" else mask == 0
    assert np.allclose(r.arr[:, ~tool_region], before[:, ~tool_region], atol=1e-7)        # ImageMM's restoration untouched
    assert np.allclose(r.arr[:, tool_region], 0.5 * before[:, tool_region], atol=1e-6)    # the tool's region as the tool left it
    rec = [x for x in r.steps.records if x["step"] == "deconvolution" and x["status"] == "done" and x["tool"] != "imagemm"]
    assert rec and all(x["params"]["through"] == through for x in rec)


def test_the_stars_tool_is_joined_like_the_stack_its_halo_change_whole(tmp_path, monkeypatch, fakes):
    """With the ImageMM join's stars the stars' tool is joined in the same way (``join_stars(of_itself=True)``): its star whole in
    the footprint and its halo change - here light moved from 6-30 px into the core - out to where it ends, but none of its
    sharpening of ImageMM's objects (a non-radial fine pattern everywhere).  Blended through the star mask, a bright star's halo
    change was cut where the mask ended: a half-ring (M 81 2026-11-23)."""
    _, rc = fakes
    d = tmp_path / "s"
    d.mkdir()
    hdr = {"ROWORDER": "BOTTOM-UP", "FILTER": "Duo-Band"}
    n = 160
    yy, xx = np.mgrid[0:n, 0:n]
    cy = cx = 80.0
    r = np.hypot(yy - cy, xx - cx)
    rng = np.random.default_rng(3)
    sky = 0.05 + 2e-4 * rng.standard_normal((3, n, n))
    stack = (sky + 0.5 * np.exp(-0.5 * (r / 2.5) ** 2) + 0.004 * np.exp(-r / 12.0)).astype(np.float32)
    imm = (sky + 0.002 * (np.sin(xx * 1.3) * np.cos(yy * 1.7))).astype(np.float32)        # ImageMM's objects: fine structure
    fitsio.write_rgb(str(d / "stack.fits"), stack, hdr)
    fitsio.write_rgb(str(d / "imagemm.fits"), imm, hdr)
    fp = np.clip(6.0 - r, 0.0, 1.0).astype(np.float32)
    disc = r <= 6.0
    monkeypatch.setattr(post, "star_footprint_mask", lambda work, steps, arr, header: (
        fp, {"stars": 1, "_stars": [(cx, cy, 6.0)], "_disc": disc, "_smooth": 1.0}))
    halo = (0.003 * np.exp(-r / 12.0) * (r > 6)).astype(np.float32)
    from scipy.ndimage import gaussian_filter
    pn = gaussian_filter(np.random.default_rng(5).standard_normal((n, n)), 0.8)
    pattern = (0.0008 * pn / pn.std()).astype(np.float32)                                # the tool's sharpening: fine, non-radial

    def bxt(src, dst):
        arr, h = fitsio.read_rgb(src)
        moved = halo.sum() / float(disc.sum())
        fitsio.write_rgb(dst, arr - halo[None] + (moved * disc)[None] + pattern[None], h)
    monkeypatch.setattr(rc, "run", lambda product, src, dst, **p: (rc.calls.append(product), rc.params.append(p), bxt(src, dst),
                                                                   {"tool": f"rc-astro {product}", "flags": []})[-1])
    r_ = post.Restorer(str(d), {"filter": "Duo-Band", "restore_source": "imagemm.fits", "imagemm_r": 1, "imagemm_offset": [0, 0]},
                       {"deconv_method": "imagemm", "deconv_stars_method": "bxt"}, {**post.DEFAULTS, "deconvolution": 1.0}, None, None)
    before = r_.arr.copy()
    far = r > 60
    r_.deconvolve()
    ch = r_.arr - before
    ring = (r > 9) & (r < 27)
    assert float(np.abs(ch[:, far]).max()) < 1e-6                                       # ImageMM's objects away from the star untouched
    # in the halo the radial change is taken (the fake tool subtracts ``halo`` from the image it is handed), the sharpening is not
    assert np.allclose(ch[:, ring].mean(1), -float(halo[ring].mean()), rtol=0.15)
    assert float(np.std(ch[1][ring] + halo[ring])) < 0.35 * float(np.std(pattern[ring]))
    assert float(ch[1][r <= 3].mean()) > 0                                                # the core gained the light
    rec = [x for x in r_.steps.records if x["tool"] == "rc-astro bxt" and x["status"] == "done"]
    assert rec and rec[0]["params"]["through"].startswith("join")


def test_imagemm_region_keeps_one_scale_with_an_hdr_stack_above_1(tmp_path, monkeypatch, fakes):
    """An HDR stack peaks above 1 (the blend; Sh2-131 2.13) and ImageMM's output at 1: the two parts must be joined on their
    own values and scaled together - each sanitised on its own put the stack's stars 2.13 x darker than ImageMM's sky."""
    d = tmp_path / "s"
    d.mkdir()
    hdr = {"ROWORDER": "BOTTOM-UP", "FILTER": "Duo-Band"}
    stack = np.full((3, 64, 64), 0.02, np.float32)
    stack[:, 30, 30] = 2.0                                           # an HDR-blended core
    imm = np.full((3, 64, 64), 0.02, np.float32)
    imm[:, 30, 30] = 1.0
    fitsio.write_rgb(str(d / "stack.fits"), stack, hdr)
    fitsio.write_rgb(str(d / "imagemm.fits"), imm, hdr)
    mask = np.zeros((64, 64), np.float32)
    mask[20:40, 20:40] = 1.0
    monkeypatch.setattr(post, "star_footprint_mask", lambda work, steps, arr, header: (mask, {"stars": 1}))
    r = post.Restorer(str(d), {"filter": "Duo-Band", "restore_source": "imagemm.fits", "imagemm_r": 1, "imagemm_offset": [0, 0]},
                      {"deconv_method": "imagemm", "deconv_stars_method": "graxpert"}, dict(post.DEFAULTS), None, None)
    sky_in, sky_out = float(np.median(r.arr[1][mask == 1])), float(np.median(r.arr[1][mask == 0]))
    assert sky_in == pytest.approx(sky_out, rel=1e-5)                 # the stack's sky round the star = ImageMM's sky
    assert float(r.arr[1, 30, 30]) / sky_out == pytest.approx(100.0, rel=1e-4)   # the core keeps its ratio to the sky


def test_explicit_bxt_does_not_fall_back(tmp_path, monkeypatch, fakes):
    _, rc = fakes
    rc.licensed = ()
    ran = []
    monkeypatch.setattr(post, "_siril_image", lambda *a, **k: (ran.append(1), (a[3], a[4]))[1])
    r = _restorer(tmp_path, {"deconv_method": "bxt"})
    r.deconvolve()
    assert ran == [] and [(x["tool"], x["status"]) for x in r.steps.records if x["step"] == "deconvolution"] == [("rc-astro bxt", "unavailable")]


@pytest.mark.parametrize("method,want", [("nxt", "rc-astro nxt"), ("graxpert", "graxpert")])
def test_explicit_linear_denoise_runs_that_tool(tmp_path, fakes, fake_gx, method, want):
    _, rc = fakes
    r = _restorer(tmp_path, {"denoise_method": method})
    r.denoise()
    done = [x["tool"] for x in r.steps.records if x["step"] == "denoise" and x["status"] == "done"]
    assert done == [want]
    assert ("nxt" in rc.calls) == (method == "nxt") and bool(fake_gx.calls) == (method == "graxpert")


def test_explicit_nxt_unlicensed_runs_nothing_else(tmp_path, fakes, fake_gx):
    _, rc = fakes
    rc.licensed = ()
    r = _restorer(tmp_path, {"denoise_method": "nxt"})
    r.denoise()
    assert fake_gx.calls == [] and [x["status"] for x in r.steps.records if x["step"] == "denoise"] == ["unavailable"]


def test_superres_scale_without_a_model_is_not_rounded(tmp_path, fakes):
    cc, _ = fakes
    info: dict = {}
    assert post._superres_final(_stack(), {"superres_method": "cosmic_clarity", "scale": 1.5}, str(tmp_path), post._Steps(1, None, None), info) is None
    assert cc.calls == [] and info["superres"]["status"] == "unavailable"


def test_graxpert_psfsize_setting_overrides_the_measurement(tmp_path, monkeypatch, fakes, fake_gx):
    monkeypatch.setattr(post.Restorer, "image_fwhm", lambda self: 4.5)
    _restorer(tmp_path, {"deconv_method": "graxpert_obj", "graxpert_psfsize": 6.0}).deconvolve()
    assert fake_gx.calls[-1][3] == 6.0


def test_rl_runs_no_bxt_correct_only(tmp_path, fakes):
    _, rc = fakes
    _restorer(tmp_path, {"deconv_method": "rl"}).psf_correction()
    assert rc.calls == []


def test_darkstar_unavailable_runs_no_other_remover(tmp_path, monkeypatch, fakes):
    cc, rc = fakes
    cc.ready = set()
    d = tmp_path / "s"
    d.mkdir()
    fitsio.write_rgb(str(d / "linear.fits"), _stack(), {"ROWORDER": "BOTTOM-UP"})
    meta = post.remove_stars(str(d), {}, {**post.DEFAULTS, "star_removal": "darkstar"}, {})
    assert meta["tool"] == "none" and [a["tool"] for a in meta["attempts"]] == ["darkstar"] and rc.calls == []


def test_cc_settings_are_shown_in_the_options_panel():
    opt = {p["key"] for p in post.PARAM_SPEC if p.get("host") == "options"}
    assert opt == {"cc_sharpen", "cc_stellar_amount", "cc_nonstellar_amount", "cc_denoise", "cc_denoise_model",
                   "bxt_mode", "bxt_auto", "bxt_sharpen_stars", "bxt_sharpen_nonstellar", "bxt_halos", "bxt_psf_diameter", "bxt_overlap"}
    assert all(k in post.EXTRA_KEYS and k in post.EXTRA_DEFAULTS for k in opt)


def test_superres_on_the_finished_image(tmp_path, fakes):
    cc, _ = fakes
    steps = post._Steps(1, None, None)
    info: dict = {}
    img = _stack()
    out = post._superres_final(img, {"superres_method": "cosmic_clarity", "scale": 2}, str(tmp_path), steps, info)
    assert out.shape[1:] == (2 * img.shape[1], 2 * img.shape[2]) and info["superres"]["factor"] == 2
    assert post._superres_final(img, {"superres_method": "drizzle", "scale": 2}, str(tmp_path), steps, {}) is None
    cc.ready = set()
    info = {}
    assert post._superres_final(img, {"superres_method": "cosmic_clarity", "scale": 3}, str(tmp_path), steps, info) is None
    assert info["superres"]["status"] == "failed"


def test_satellite_removal_only_when_asked(tmp_path, fakes):
    cc, _ = fakes
    _restorer(tmp_path, {}).satellite()
    assert cc.calls == []
    _restorer(tmp_path, {"satellite_removal": True}).satellite()
    assert cc.calls[-1][0] == "satellite"


def test_darkstar_star_layer_is_linear_minus_starless(tmp_path, fakes):
    cc, _ = fakes
    d = tmp_path / "s"
    d.mkdir()
    lin = _stack()
    fitsio.write_rgb(str(d / "linear.fits"), lin, {"ROWORDER": "BOTTOM-UP"})
    meta = post.remove_stars(str(d), {}, {**post.DEFAULTS, "star_removal": "darkstar"}, {})
    assert meta["tool"] == "darkstar" and meta["stage"] == "linear"
    starless, _ = fitsio.read_rgb(str(d / "starless.fits"))
    stars, _ = fitsio.read_rgb(str(d / "stars.fits"))
    assert np.abs(starless + stars - lin).max() < 1e-5


@pytest.mark.parametrize("model,flag", [("full", None), ("lite", "--lite"), ("walking", "--walking")])
def test_finisher_cc_denoise_as_chosen(tmp_path, monkeypatch, model, flag):
    cc = FakeCC()
    monkeypatch.setattr(pro.tools, "cosmic_clarity", cc)
    fin = pro.Finisher(str(tmp_path), {"ROWORDER": "BOTTOM-UP"}, {"luminance_denoise": 0.7, "chroma_denoise": 0.95, "cc_denoise": True, "cc_denoise_model": model},
                       True, keep_pictures=False)
    fin.denoise(_stack())
    mode, cli = cc.calls[-1]
    assert mode == "denoise" and cli[cli.index("--denoise-strength") + 1] == "0.7" and cli[cli.index("--denoise-color") + 1] == "0.95"
    assert (flag in cli) if flag else not ({"--lite", "--walking"} & set(cli))
    assert fin.records[-1]["tool"] == "cosmic clarity denoise"


def test_finisher_cc_denoise_unavailable_runs_nothing_else(tmp_path, monkeypatch):
    cc = FakeCC(ready=())
    monkeypatch.setattr(pro.tools, "cosmic_clarity", cc)
    rc = FakeRC()
    monkeypatch.setattr(pro.tools, "rcastro", rc)
    fin = pro.Finisher(str(tmp_path), {}, {"cc_denoise": True}, True, keep_pictures=False)
    fin.denoise(_stack())
    assert rc.calls == [] and fin.records[-1]["status"] == "unavailable"


def test_finisher_cc_sharpen_as_chosen(tmp_path, monkeypatch):
    for choice, mode in (("both", "Both"), ("stellar", "Stellar Only"), ("nonstellar", "Non-Stellar Only"), ("off", None)):
        cc = FakeCC()
        monkeypatch.setattr(pro.tools, "cosmic_clarity", cc)
        fin = pro.Finisher(str(tmp_path), {}, {"cc_sharpen": choice, "cc_stellar_amount": 0.3, "cc_nonstellar_amount": 0.6}, True, keep_pictures=False)
        fin.cc_sharpen(_stack())
        if mode is None:
            assert cc.calls == []
        else:
            m, cli = cc.calls[-1]
            assert m == "sharpen" and cli[cli.index("--sharpening-mode") + 1] == mode
            assert cli[cli.index("--stellar-amount") + 1] == "0.3" and cli[cli.index("--nonstellar-amount") + 1] == "0.6"
    cc = FakeCC()
    monkeypatch.setattr(pro.tools, "cosmic_clarity", cc)
    pro.Finisher(str(tmp_path), {}, {"cc_sharpen": "both"}, True, external=False, keep_pictures=False).cc_sharpen(_stack())
    assert cc.calls == []                                            # the preview runs no AI step


# ----------------------------------------------------------------------------- the Hubble palette script

def test_hubble_preset_choice():
    fin = lambda p: pro.Finisher("/tmp", {}, p, True, keep_pictures=False)      # noqa: E731
    assert fin({}).hubble_preset("sho") == "Classic"
    assert fin({}).hubble_preset("hoo_improved") == "Improved"
    assert fin({"oiii_unmix": True}).hubble_preset("hoo") == "Improved"
    assert fin({"hubble_formula": "nonlinear_s2"}).hubble_preset("sho") == "NonLinear S2"
    assert fin({"hubble_formula": "advanced"}).hubble_preset("hoo_improved") == "Advanced"


def test_hubble_palette_runs_the_script(tmp_path, monkeypatch):
    lines_run = []
    monkeypatch.setattr(pro, "_community_script", lambda rel: "/scripts/" + os.path.basename(rel))
    monkeypatch.setattr(pro.Finisher, "siril", lambda self, tag, arr, lines, stage, **kw: (lines_run.append((tag, lines, kw.get("out"))), arr)[1])
    fin = pro.Finisher(str(tmp_path), {}, {"palette": "sho", "hubble_formula": "classic", "synthetic_luminance": 0.0}, True, keep_pictures=False)
    fin.colour(_stack())
    tag, lines, out = lines_run[0]
    assert lines[0].startswith("pyscript ") and lines[0].endswith("hubble_palette_worker.py --script /scripts/Hubble_Palette_from_Dual-Band_OSC.py --palette SHO --preset Classic")
    assert out == "hp_in_result_SHO_Classic"                         # the script's own result file name
    assert [r["step"] for r in fin.records][:2] == ["palette (sho)", "line normalisation"]
    assert fin.records[0]["tool"] == "siril pyscript Hubble_Palette_from_Dual-Band_OSC.py"


def test_hubble_palette_script_missing_is_recorded_not_replaced(tmp_path, monkeypatch):
    lines_run = []
    monkeypatch.setattr(pro, "_community_script", lambda rel: None)
    monkeypatch.setattr(pro.Finisher, "siril", lambda self, tag, arr, lines, stage, **kw: (lines_run.append(lines), arr)[1])
    fin = pro.Finisher(str(tmp_path), {}, {"palette": "sho", "hubble_formula": "improved", "synthetic_luminance": 0.0}, True, keep_pictures=False)
    x = _stack()
    out = fin.colour(x)
    assert lines_run == [] and fin.records[-1]["status"] == "failed" and np.array_equal(out, x)


@pytest.mark.parametrize("formula", ["classic", "improved", "advanced", "nonlinear_s2"])
def test_named_hubble_formulas_give_two_colours_not_one(tmp_path, monkeypatch, formula):
    # IC 1805 2026-12-27: unnormalised, SHO was one hue everywhere (green for improved / advanced) whatever the lines did
    yy, xx = np.mgrid[:256, :256]
    blob = lambda x: np.exp(-((xx - x) ** 2 + (yy - 128) ** 2) / 900.0)                  # noqa: E731
    h, o = 0.5 * blob(70), 0.12 * blob(185)                                               # an Ha knot and a four times fainter OIII one
    arr = (0.1 + np.stack([h, o + 0.15 * h, o + 0.15 * h]) + np.random.default_rng(1).normal(0, 0.003, (3, 256, 256))).astype(np.float32)

    def script(self, tag, a, lines, stage, **kw):                                         # what the palette script computes
        r, g, b = a
        oiii = (g + b) / 2 if formula in ("classic", "nonlinear_s2") else (g + b - 0.3 * r) / 2
        s2 = {"classic": (r + oiii) / 2, "improved": 0.3 * r, "advanced": 0.6 * (0.4 * r + 0.1 * (g + b)), "nonlinear_s2": 0.3 * r ** 1.4}[formula]
        return np.stack([s2, r, oiii]).astype(np.float32)
    monkeypatch.setattr(pro, "_community_script", lambda rel: "/s.py")
    monkeypatch.setattr(pro.Finisher, "siril", script)
    out = pro.Finisher(str(tmp_path), {}, {"palette": "sho", "hubble_formula": formula, "scnr": 0.0, "synthetic_luminance": 0.0}, True, keep_pictures=False).colour(arr)
    ha_knot, oiii_knot, sky = out[:, 120:137, 62:79].mean((1, 2)), out[:, 120:137, 177:194].mean((1, 2)), np.median(out[:, :40], axis=(1, 2))
    assert ha_knot[0] > 1.3 * ha_knot[2] and ha_knot[1] <= ha_knot[0]                     # gold, not green
    assert oiii_knot[2] > 1.3 * oiii_knot[0]                                              # blue
    assert np.ptp(sky) < 0.01


def test_scnr_after_ha_in_green_palettes_only(tmp_path, monkeypatch):
    lines_run = []
    monkeypatch.setattr(pro, "_community_script", lambda rel: "/s.py")
    monkeypatch.setattr(pro.Finisher, "siril", lambda self, tag, arr, lines, stage, **kw: (lines_run.append(lines), arr)[1])
    for pal, want in (("sho", True), ("hso", False), ("hoo", False)):
        lines_run.clear()
        pro.Finisher(str(tmp_path), {}, {"palette": pal, "hubble_formula": "classic", "scnr": 0.6, "synthetic_luminance": 0.0}, True, keep_pictures=False).colour(_stack())
        assert any("rmgreen 3 0.600" in ls for ls in lines_run) == want


# ----------------------------------------------------------------------------- the model inventory (no torch import)

FAKE_SCRIPT = '''
VERSION        = "1.2.0"
MODEL_FILES: dict[str, str] = {
    "sharpen_stellar": "s.pth", "sharpen_stellar_onnx": "s.onnx",
    "darkstar_color": "d.pt", "darkstar_color_onnx": "d.onnx",
}
MODE_MODELS: dict[str, list[str]] = {"sharpen": ["sharpen_stellar"], "darkstar": ["darkstar_color"]}
'''


def test_models_inventory_torch_onnx_missing(tmp_path, monkeypatch):
    data = tmp_path / "share"
    (data / "siril-scripts" / "processing").mkdir(parents=True)
    (data / "siril-scripts" / tools.CC_SCRIPT).write_text(FAKE_SCRIPT)
    md = data / "siril" / "cosmic_clarity"
    md.mkdir(parents=True)
    monkeypatch.setenv("XDG_DATA_HOME", str(data))
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: object() if name == "onnxruntime" else real(name, *a))
    cc = tools.CosmicClarity()
    assert cc.models()["sharpen"] is False and cc.models()["darkstar"] is False
    (md / "s.pth").write_bytes(b"x")
    (md / "d.onnx").write_bytes(b"x")
    m = cc.models()
    assert m["sharpen"] == "torch" and m["darkstar"] == "onnx" and m["denoise"] is False
    st = cc.status()
    assert st["version"] == "1.2.0" and st["models"]["darkstar"] == "onnx"



def test_imagemm_region_measures_the_psf_on_the_stack(tmp_path, monkeypatch, fakes):
    """With ImageMM for the objects, GraXpert deconvolves the stack's stars: its -psfsize is the stack's FWHM, not the joined image's
    (whose isolated faint stars are ImageMM's restored ones)."""
    d = tmp_path / "s"
    d.mkdir()
    hdr = {"ROWORDER": "BOTTOM-UP", "FILTER": "Duo-Band"}
    fitsio.write_rgb(str(d / "stack.fits"), np.full((3, 64, 64), 0.2, np.float32), hdr)
    fitsio.write_rgb(str(d / "imagemm.fits"), np.full((3, 64, 64), 0.6, np.float32), hdr)
    monkeypatch.setattr(post, "star_footprint_mask", lambda work, steps, arr, header: (np.zeros((64, 64), np.float32), {"stars": 0}))
    from sirilpipe.lab import metrics as MX
    seen = []
    monkeypatch.setattr(MX, "star_fwhm", lambda img, sat: (seen.append(float(np.median(img))), 4.3)[1])
    r = post.Restorer(str(d), {"filter": "Duo-Band", "restore_source": "imagemm.fits", "imagemm_r": 1, "imagemm_offset": [0, 0]},
                      {"deconv_method": "imagemm", "deconv_stars_method": "graxpert"}, dict(post.DEFAULTS), None, None)
    seen.clear()                                                   # the restore's star photometry measured its own FWHM at the join
    assert r.image_fwhm() == 4.3 and seen == [pytest.approx(0.2)]   # measured on the stack's values


# ----------------------------------------------------------------------------- the border of the frame the model sees

def _stub_model(monkeypatch, scale: int = 1):
    """The tool call replaced by a tiled network's boundary condition: a model that darkens the outermost 6 px of
    whatever array it is handed, which is what Cosmic Clarity's denoise does at a frame edge (IC 1848, 2026-10-30)."""
    def fake(argv, **_):
        fin, fout = argv[argv.index("--input") + 1], argv[argv.index("--output") + 1]
        a = np.load(fin).copy()                                                  # (H, W, 3), as the worker hands it over
        if scale > 1:
            a = np.repeat(np.repeat(a, scale, 0), scale, 1)
        ramp = np.linspace(0.4, 1.0, 6, dtype=np.float32)
        a[:6] *= ramp[:, None, None]
        a[-6:] *= ramp[::-1, None, None]
        a[:, :6] *= ramp[None, :, None]
        a[:, -6:] *= ramp[::-1][None, :, None]
        np.save(fout, a)
        return 0, []
    monkeypatch.setattr(tools, "run_streaming", fake)


@pytest.fixture()
def cc_stub(monkeypatch):
    """The real wrapper with everything around the tool call stubbed out: the geometry it promises the frame is
    what is under test, not the model's weights."""
    cc = tools.cosmic_clarity
    for name in ("require", "ensure_venv", "link_system_torch"):
        monkeypatch.setattr(cc, name, lambda *a, **k: None)
    for name in ("script", "models_dir", "venv_python"):
        monkeypatch.setattr(cc, name, lambda *a, **k: "/bin/true")
    return cc


def test_the_models_border_response_never_reaches_the_frame(tmp_path, cc_stub, monkeypatch):
    """The models tile the frame and there is no image beyond its edge, so a model's boundary condition lands on
    the frame's own border: the denoiser took IC 1848's left border - level with the frame's interior - 18 % of the
    display sky dark, one line deep, which the stretch turns into a hard line in the export.  The wrapper hands the
    model reflected image out to the tile instead and crops it back off, so the frame that comes back is the frame
    that went in."""
    x = (0.3 + 0.2 * RNG.random((3, 180, 240))).astype(np.float32)
    _stub_model(monkeypatch)
    out, _ = cc_stub.run("denoise", x, [], work=str(tmp_path))
    assert np.array_equal(out, x)                                     # with no padding the frame's own edge comes back dark by up to 60 %


def test_super_resolution_is_cropped_back_to_the_frame(tmp_path, cc_stub, monkeypatch):
    """The padding is cropped in the mode's own scale: an enlarged frame must come back enlarged by exactly the
    asked factor, its own border intact and none of the reflected padding left in it."""
    x = (0.3 + 0.2 * RNG.random((3, 60, 80))).astype(np.float32)
    _stub_model(monkeypatch, scale=2)
    out, _ = cc_stub.run("superres", x, ["--scale", "2"], work=str(tmp_path))
    assert out.shape == (3, 120, 160)
    assert np.array_equal(out, np.repeat(np.repeat(x, 2, 1), 2, 2))


def test_bxt_correct_only_mode_corrects_and_never_sharpens(tmp_path, fakes):
    _, rc = fakes
    r = _restorer(tmp_path, {}, {"bxt_mode": "correct_only"})
    r.psf_correction()
    r.deconvolve()
    assert rc.calls == ["bxt"] and rc.params[0].get("correct_only") is True          # the correct-only pass alone
    rec = [x for x in r.steps.records if x["step"] == "deconvolution" and x["tool"] == "rc-astro bxt"]
    assert rec and all(x["status"] == "skipped" for x in rec)


def test_bxt_correct_only_without_its_pass_still_does_not_sharpen(tmp_path, fakes):
    _, rc = fakes
    r = _restorer(tmp_path, {}, {"bxt_mode": "correct_only"})
    r.deconvolve()                                                                    # (no psf_correction: ImageMM's case)
    assert rc.calls == []


def test_bxt_sharpen_mode_takes_the_psf_diameter_and_overlap(tmp_path, fakes):
    _, rc = fakes
    r = _restorer(tmp_path, {}, {"bxt_psf_diameter": 3.5, "bxt_overlap": 0.3})
    r.psf_correction()
    r.deconvolve()
    assert rc.calls == ["bxt", "bxt"]
    assert rc.params[0].get("overlap") == 0.3 and rc.params[0].get("correct_only") is True
    assert rc.params[1].get("nsd") == 3.5 and rc.params[1].get("ansp") is False and rc.params[1].get("overlap") == 0.3


def test_bxt_flags_for_the_new_options(tmp_path):
    from sirilpipe import tools
    import json, os
    schema = json.load(open(os.path.join(os.path.dirname(tools.__file__), "data", "rc-astro-bxt.json")))
    f = tools.build_flags(schema, {"ss": 0.3, "sn": 0.55, "ash": 0.0, "ansp": False, "nsd": 3.5, "overlap": 0.3})
    assert "--no-ansp" in f and "--nsd" in f and "--overlap" in f


def test_empirical_psf_recovers_the_stars_profile():
    rng = np.random.default_rng(5)
    H = W = 700                                                       # (40 stars: a real field's density, most of them isolated)
    yy, xx = np.mgrid[:H, :W].astype(np.float64)
    img = 0.05 + rng.normal(0, 1e-4, (H, W))
    sig = 1.6
    for _ in range(40):
        x, y = rng.uniform(30, W - 30), rng.uniform(30, H - 30)
        img += rng.uniform(0.05, 0.2) * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sig * sig))
    psf, n = post.empirical_psf(img.astype(np.float32))
    assert psf is not None and n >= post.RL_PSF_MIN_STARS
    c = psf.shape[0] // 2
    prof = psf[c, c:c + 5] / psf[c, c]
    assert np.allclose(prof, np.exp(-np.arange(5) ** 2 / (2 * sig * sig)), atol=0.05)
    assert abs(psf.sum() - 1.0) < 1e-5


def test_rl_dering_lifts_rings_below_the_local_background_and_nothing_else():
    rng = np.random.default_rng(6)
    H = W = 200
    yy, xx = np.mgrid[:H, :W].astype(np.float64)
    sky = 0.05 + 0.0002 * xx
    before = np.stack([sky + rng.normal(0, 1e-3, (H, W)) + 0.3 * np.exp(-((xx - 100) ** 2 + (yy - 100) ** 2) / 8.0)] * 3).astype(np.float32)
    out = before.copy()
    rr = np.hypot(xx - 100, yy - 100)
    out[:, (rr >= 4) & (rr <= 6)] -= 0.02                            # a dark ring, 20 sigma deep
    fixed, n = post.rl_dering(before, out)
    assert n > 0
    ring = (rr >= 4) & (rr <= 6)
    assert (fixed[1][ring] >= sky[ring] - 3 * 1.2e-3 - 1e-3).all()   # held at about the local background - 3 sigma
    far = rr > 30
    assert np.array_equal(fixed[:, far], out[:, far])                 # the noise elsewhere untouched


def test_a_saturated_star_findstar_left_out_is_added_and_a_nucleus_is_not():
    """Siril's findstar leaves out some of the brightest stars (the Moffat fit fails on the clipped plateau): the field's brightest
    star by M 82 was not listed, so neither the ImageMM join nor the stars' tool took it and it kept the data's purple halo
    (M 81 2026-11-23).  Every saturated core no listed star covers is added when its light falls like a star's; a clipped galaxy
    nucleus (slow fall-off) is not, and a listed star is not added twice."""
    n = 400
    yy, xx = np.mgrid[:n, :n].astype(np.float64)
    sky, sigma = 0.03, 2e-4
    img = np.full((n, n), sky)
    star = lambda cx, cy, a, s: a * (1 + ((xx - cx) ** 2 + (yy - cy) ** 2) / (s * s)) ** -2.5
    img += star(100.0, 100.0, 4.0, 3.0)                                  # unlisted saturated star
    img += star(300.0, 100.0, 4.0, 3.0)                                  # listed saturated star
    img += 1.5 * np.exp(-np.hypot(xx - 200, yy - 300) / 18.0)              # a galaxy whose nucleus clips
    img = np.minimum(img, 0.8)
    arr = np.repeat(img[None], 3, 0).astype(np.float32)
    added = post.saturated_stars_missing(arr, [(300.0, 100.0)], sigma)
    assert len(added) == 1, added
    cx, cy, r = added[0]
    assert abs(cx - 100) < 0.5 and abs(cy - 100) < 0.5
    # the footprint ends where the profile falls to 1 sigma above the sky: the Moffat's own radius there
    s, a = 3.0, 4.0
    r_true = s * np.sqrt((a / sigma) ** (1 / 2.5) - 1)
    assert abs(r - r_true) <= 2.0, (r, r_true)
