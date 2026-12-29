"""The restore stage's noise-aware strengths (BXT sn, NXT dn, GraXpert strength follow the measured signal-to-noise) and the plate-solve retries
(Siril's online catalogue answers 503 now and then: IC 1805 / NGC 1499, 2026-10-15)."""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))

from sirilpipe import finish, fitsio, post                       # noqa: E402
from sirilpipe.siril import SirilError                           # noqa: E402
from sirilpipe.tools import ToolUnavailable                      # noqa: E402


def _stack(amp, h=360, w=480, noise=3e-4, seed=3):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    neb = amp * np.exp(-(((xx - w / 2) / 80) ** 2 + ((yy - h / 2) / 60) ** 2))
    return np.stack([0.02 + neb * k + rng.normal(0, noise, (h, w)) for k in (1.0, 0.5, 0.5)]).astype(np.float32)


class FakeRC:
    """rcastro stand-in: records the parameters, returns the image unchanged."""

    def __init__(self, licensed=("bxt", "nxt")):
        self.licensed, self.calls = licensed, []

    def require(self, key):
        if key not in self.licensed:
            raise ToolUnavailable(f"rc-astro {key}", "not licensed", 77)

    def run(self, product, src, dst, **params):
        self.calls.append((product, {k: v for k, v in params.items() if k not in ("device", "progress", "checkpoint")}))
        arr, hdr = fitsio.read_rgb(src)
        fitsio.write_rgb(dst, arr, hdr)
        return {"tool": f"rc-astro {product}", "flags": [f"--{k}" for k in params]}


def _restorer(tmp_path, arr, params=None, header=None):
    d = tmp_path / "s"
    d.mkdir()
    hdr = {"ROWORDER": "BOTTOM-UP", "FILTER": "Duo-Band", **(header or {})}
    fitsio.write_rgb(str(d / "stack.fits"), arr, hdr)
    p = {**post.DEFAULTS, **(params or {})}
    return post.Restorer(str(d), {"filter": "Duo-Band"}, {}, p, None, None)


@pytest.fixture()
def fake_rc(monkeypatch):
    rc = FakeRC()
    monkeypatch.setattr(post.tools, "rcastro", rc)
    return rc


def test_bxt_and_nxt_strengths_follow_the_signal_to_noise(tmp_path, fake_rc):
    for name, amp in (("noisy", 4e-4), ("clean", 8e-3)):
        d = tmp_path / name
        d.mkdir()
        r = _restorer(d, _stack(amp))
        fake_rc.calls.clear()
        r.deconvolve()
        r.denoise()
        bxt = next(c for c in fake_rc.calls if c[0] == "bxt")[1]
        nxt = next(c for c in fake_rc.calls if c[0] == "nxt")[1]
        if name == "noisy":
            assert bxt["sn"] == pytest.approx(0.5, abs=0.03) and nxt["dn"] >= 0.75 and 0.25 <= bxt["ss"] <= 0.35        # research/pro-workflow.md A5 / A6
            snr_noisy = r.snr()
        else:
            assert 0.55 <= bxt["sn"] <= 0.6 and nxt["dn"] <= 0.6
            assert r.snr() > snr_noisy
        assert r.info["snr"] == pytest.approx(r.snr(), abs=0.01)


def test_the_denoise_setting_scales_the_ai_strength_and_zero_skips_it(tmp_path, fake_rc):
    r = _restorer(tmp_path, _stack(4e-4), {"denoise": 0.475})
    r.denoise()
    assert fake_rc.calls[-1][1]["dn"] == pytest.approx(0.4, abs=0.01)                      # half the setting's default: half the SNR-derived strength
    (tmp_path / "b").mkdir()
    r2 = _restorer(tmp_path / "b", _stack(4e-4), {"denoise": 0.0})
    n = len(fake_rc.calls)
    r2.denoise()
    assert len(fake_rc.calls) == n and r2.steps.records[-1]["tool"] == "none"


def test_graxpert_stands_in_for_nxt_with_the_snr_strength(tmp_path, monkeypatch):
    monkeypatch.setattr(post.tools, "rcastro", FakeRC(licensed=()))
    seen = {}

    class FakeGX:
        def denoise(self, src, dst, strength=0.5, **kw):
            seen["strength"] = strength
            arr, hdr = fitsio.read_rgb(src)
            fitsio.write_rgb(dst, arr, hdr)
            return {"model": "3.0.2", "providers": "cpu"}

    monkeypatch.setattr(post.tools, "graxpert", FakeGX())
    r = _restorer(tmp_path, _stack(4e-4))
    r.denoise()
    assert seen["strength"] >= 0.75 and r.steps.records[-1]["tool"] == "graxpert" and r.steps.records[-1]["params"]["snr"] > 0


def test_plate_solve_retries_the_catalogue_then_gaia(tmp_path, monkeypatch):
    monkeypatch.setattr(post, "PLATESOLVE_PAUSE", 0.0)
    r = _restorer(tmp_path, _stack(4e-4), header={"FOCALLEN": 150.0, "XPIXSZ": 2.0})
    bodies = []

    def fake(work, steps, name, arr, header, body, stage, **kw):
        bodies.append(body)
        if len(bodies) < 3:
            raise SirilError("Siril stage 'Plate solving' failed (script execution failed)")
        hdr = header.copy()
        for k, v in (("CTYPE1", "RA---TAN"), ("CTYPE2", "DEC--TAN"), ("CRVAL1", 38.1), ("CRVAL2", 61.4), ("CRPIX1", 10.0), ("CRPIX2", 10.0), ("CD1_1", 1e-4), ("CD2_2", 1e-4)):
            hdr[k] = v
        return arr, hdr

    monkeypatch.setattr(post, "_siril_image", fake)
    assert r.plate_solve() is True and post._has_wcs(r.header)
    assert [b.split("-catalog=")[1] for b in bodies] == ["nomad", "gaia", "nomad"]            # NOMAD, Gaia DR3, NOMAD again after the pause
    assert all("-focal=150" in b and "-pixelsize=2" in b for b in bodies)
    recs = [x for x in r.steps.records if x["step"] == "platesolve"]
    assert [x["status"] for x in recs] == ["failed", "failed", "done"] and recs[-1]["params"]["attempt"] == 3


def test_plate_solve_reports_failure_only_when_every_attempt_failed(tmp_path, monkeypatch):
    monkeypatch.setattr(post, "PLATESOLVE_PAUSE", 0.0)
    r = _restorer(tmp_path, _stack(4e-4), header={"FOCALLEN": 150.0, "XPIXSZ": 2.0})
    monkeypatch.setattr(post, "_siril_image", lambda *a, **k: (_ for _ in ()).throw(SirilError("Server unreachable")))
    assert r.plate_solve() is False
    assert len([x for x in r.steps.records if x["step"] == "platesolve" and x["status"] == "failed"]) == 4


def test_deconv_method_rl_uses_siril_richardson_lucy_not_bxt(tmp_path, fake_rc, monkeypatch):
    """The n2n-rl profile / an experiment with deconvolution "rl": BXT is skipped (even when licensed) and Siril's RL
    runs.  The skip raised ToolUnavailable with one argument - a TypeError that failed every such restoration."""
    bodies = []

    def fake(work, steps, name, arr, header, body, stage, **kw):
        bodies.append(body)
        return arr, header

    monkeypatch.setattr(post, "_siril_image", fake)
    d = tmp_path / "s"
    d.mkdir()
    fitsio.write_rgb(str(d / "stack.fits"), _stack(4e-4), {"ROWORDER": "BOTTOM-UP", "FILTER": "Duo-Band"})
    r = post.Restorer(str(d), {"filter": "Duo-Band"}, {"deconv_method": "rl"}, dict(post.DEFAULTS), None, None)
    r.deconvolve()
    assert not any(c[0] == "bxt" for c in fake_rc.calls)
    assert any(body.startswith("set core.fftw_timelimit=0") and "rl -iters=" in body for body in bodies)
    tools_used = [x["tool"] for x in r.steps.records if x["step"] == "deconvolution"]
    assert tools_used == ["siril rl"] and r.steps.records[-1]["status"] == "done"


def test_survey_gradient_keeps_the_sky_pedestal_and_clips_nothing(tmp_path, monkeypatch):
    """skyref's model carries the whole sky pedestal: subtracting all of it put the sky on 0 and _sanitize zeroed the lower half of its noise
    (M 42 2026-10-24: 44 % of the values, pixel noise 1.72e-4 -> 1.01e-4), which NXT turned into blocks.  The shape goes, the pedestal stays."""
    from sirilpipe import skyref
    r = _restorer(tmp_path, _stack(0.004))
    r.header["CTYPE1"], r.header["CTYPE2"] = "RA---TAN", "DEC--TAN"
    h, w = r.arr.shape[1:]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ped = float(np.median(finish.luminance(r.arr)))                  # the sky at the Restorer's scale (normalise_scale)
    g = 0.1 * ped * (xx / w)
    grad = ped + g                                                    # pedestal + a linear gradient, the same in the 3 channels
    monkeypatch.setattr(post, "_has_wcs", lambda hdr: True)
    monkeypatch.setattr(post.Restorer, "_survey_gradient", lambda self: (np.repeat(grad[..., None], 3, -1),
                        {"method": "reference", "gradient_scale_px": 1024.0, "coverage": 1.0, "gradient_range": 1.0, "credit": "",
                         "survey_coefficients": {n: [0.0, 0.0, 0.0] for n, _ in skyref.SURVEYS},
                         "_emission": np.zeros((h // skyref.FACTOR, w // skyref.FACTOR), np.float32), "_emission_block": skyref.FACTOR},
                        np.zeros((h // skyref.FACTOR, w // skyref.FACTOR, 3), np.float32)))
    noise_in = finish.lower_half_sigma(finish.sample(finish.luminance(r.arr)))
    r.arr = (r.arr + g[None]).astype(np.float32)
    r.background()
    rec = [x for x in r.steps.records if x["step"] == "gradient"][-1]
    assert rec["status"] == "done" and rec["params"]["clipped_fraction"] == 0.0
    assert int((r.arr == 0).sum()) == 0
    sky = finish.luminance(r.arr)
    # the pedestal kept, and with it the mean of what is taken off (as GraXpert "subtract" and Siril subsky do): the level is ped + mean(g)
    assert abs(rec["params"]["sky_level"] / (ped + float(g.mean())) - 1) < 0.01
    # (this sky lies at 0.8 of the range: the nebula on it passes 1, and _sanitize then divides the whole picture by its maximum, here 1.04)
    assert abs(float(np.median(sky)) / (ped + float(g.mean())) - 1) < 0.05
    assert abs(finish.lower_half_sigma(finish.sample(sky)) / noise_in - 1) < 0.1     # the noise untouched
    assert abs(float(np.median(sky[:, : w // 8])) - float(np.median(sky[:, -w // 8:]))) < 0.1 * float(g.max())      # the gradient gone


def test_reduced_wcs_keeps_the_pixel_scale_of_a_pc_cdelt_header():
    """A PC + CDELT plate solution (Siril 1.4): get_pc() alone asked hips2fits for ~6 degrees per reduced pixel."""
    from astropy.wcs import WCS
    from sirilpipe import skyref
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [83.82, -5.38]
    w.wcs.crpix = [1850.5, 904.5]
    w.wcs.cdelt = [-0.000766, 0.000766]
    w.wcs.pc = [[0.8744, 0.4851], [-0.4850, 0.8745]]
    red = skyref.reduced_wcs(w, 8)
    assert np.allclose(red.pixel_scale_matrix, w.pixel_scale_matrix * 8, rtol=1e-9)
    # the same sky position at the same (reduced) place
    ra, dec = w.wcs_pix2world([[400.0, 300.0]], 0)[0]
    x, y = red.wcs_world2pix([[ra, dec]], 0)[0]
    assert abs(x - (400.0 + 0.5) / 8 + 0.5) < 1e-6 and abs(y - (300.0 + 0.5) / 8 + 0.5) < 1e-6


def _star_field(seed=7):
    """A sky with twelve isolated stars (Gaussian sigma 1.4 px) of a range of brightnesses, 120 px apart so every star's sky annulus is empty."""
    rng = np.random.default_rng(seed)
    H, W = 560, 460
    a = np.full((3, H, W), 0.02, np.float32) + rng.normal(0, 3e-4, (3, H, W)).astype(np.float32)
    pos = []
    for r in range(4):
        for c in range(3):
            x, y = 100 + c * 120, 100 + r * 120
            gy, gx = np.mgrid[-12:13, -12:13]
            g = np.exp(-((gx ** 2 + gy ** 2) / (2 * 1.4 ** 2)))
            f = 1.0 / (1.0 + 0.4 * len(pos))                       # brightest first, the faintest a fifth of it
            for k, amp in enumerate((0.28, 0.30, 0.29)):
                a[k, y - 12:y + 13, x - 12:x + 13] += f * amp * g
            pos.append((x, y))
    return a.astype(np.float32), pos


def _light(a, pos, r=14):
    """Each star's light above the frame's sky -- an aperture sum, so the test's statistic is not the gate's."""
    sky = np.median(a, axis=(1, 2))[:, None, None]
    return [float((a[:, y - r:y + r + 1, x - r:x + r + 1] - sky).sum()) for x, y in pos]


def test_the_gate_reports_every_star_whose_light_the_restoration_deleted():
    """A deconvolution may move a star's light inward, which is its job; it may not delete it.  The gate measures and records
    it - it never pastes the reference's pixels back."""
    ref, pos = _star_field()
    lost = ref.copy()
    for x, y in pos:                                             # every star at 70 % of the light the frames took
        lost[:, y - 16:y + 17, x - 16:x + 17] = np.median(ref, axis=(1, 2))[:, None, None] + 0.7 * (
            ref[:, y - 16:y + 17, x - 16:x + 17] - np.median(ref, axis=(1, 2))[:, None, None])
    before, want = _light(lost, pos), _light(ref, pos)
    assert all(b < 0.8 * w for b, w in zip(before, want)), (before, want)      # the defect is really there
    out, info = post.star_flux_guard(lost, ref)
    assert info["mode"] == "population" and info["refused"] == len(pos), info   # a tool doing it to every star
    assert out is lost


def test_the_gate_leaves_a_star_alone_when_the_restoration_only_moved_its_light():
    """A true deconvolution is what the step is for, and it is not this gate's business: the same light in a narrower
    profile is the whole point.  Refusing those stars would leave the pipeline delivering the unsharpened stack and
    calling it restoration."""
    ref, pos = _star_field()
    sharpened = ref.copy()
    sky = np.median(ref, axis=(1, 2))[:, None, None]
    gy, gx = np.mgrid[-20:21, -20:21]
    wide = np.exp(-((gx ** 2 + gy ** 2) / (2 * 1.4 ** 2)))
    narrow = np.exp(-((gx ** 2 + gy ** 2) / (2 * 1.0 ** 2)))
    for x, y in pos:
        for k in range(3):
            patch = ref[k, y - 20:y + 21, x - 20:x + 21] - sky[k, 0, 0]
            scale = float(patch.sum()) / float(narrow.sum())     # the star's own light, in a tighter profile
            sharpened[k, y - 20:y + 21, x - 20:x + 21] = sky[k, 0, 0] + narrow * scale
    assert sharpened[0].max() > 1.2 * ref[0].max()                              # the core really was sharpened...
    assert abs(sum(_light(sharpened, pos)) - sum(_light(ref, pos))) < 0.02 * sum(_light(ref, pos))  # ...and the light kept
    out, info = post.star_flux_guard(sharpened, ref)
    assert info["refused"] == 0, info                              # reshaped, not robbed: nothing to hand back
    assert out is sharpened


def test_the_gate_refuses_the_star_whose_one_channel_was_erased():
    """The coloured crown: the saturated-core rewrite anchors every channel on green, so where green alone collapses
    the star is written with green's collapse (C 49 star (179,726): 0.080 of the stack's green against red and blue
    intact).  Summed over the channels that is a 30 % loss the population would shrug off, so a single channel moved
    by twice the tolerance refuses the star on its own."""
    ref, pos = _star_field()
    x, y = pos[5]
    hurt = ref.copy()
    hurt[1, y - 16:y + 17, x - 16:x + 17] = np.median(ref[1]) + 0.2 * (
        ref[1, y - 16:y + 17, x - 16:x + 17] - np.median(ref[1]))
    out, info = post.star_flux_guard(hurt, ref)
    assert info["mode"] == "individual" and info["refused"] == 1, info
    assert [w[:2] for w in info["worst"]] == [[x, y]] and info["worst"][0][2] < 0.85, info
    assert out is hurt


def test_the_photometry_verdict_reaches_the_restore_record_without_joining_the_tools(tmp_path, fake_rc, monkeypatch):
    """``restore_meta.json`` is how an export is audited after the fact, so the gate's numbers have to be there; and the
    step's records are the list of tools that ran -- ``save`` writes one FITS HISTORY line per entry and the lab prints
    ``tools`` with " + " -- so a measurement must not appear in it."""
    monkeypatch.setattr(post.Restorer, "image_fwhm", lambda self: 4.5)
    r = _restorer(tmp_path, _star_field()[0])
    r.deconvolve()
    meta = r.save()
    gate = meta["star_photometry"]["deconvolution"]
    assert gate and gate["stars"] >= 8 and gate["refused"] == 0 and gate["align"] is True, gate
    assert not [x for x in meta["steps"] if x["tool"] == "photometry gate"], meta["steps"]
    assert "photometry gate" not in meta["tools"], meta["tools"]


def test_the_photometry_gate_can_be_turned_off_and_says_so(tmp_path, fake_rc, monkeypatch):
    """A paid tool's output the owner wants delivered untouched gets an opt-out, in the codebase's idiom, and the record
    says the check was declined rather than staying silent about ever having run."""
    monkeypatch.setattr(post.Restorer, "image_fwhm", lambda self: 4.5)
    r = _restorer(tmp_path, _star_field()[0])
    r.sp["star_photometry_guard"] = False
    r.deconvolve()
    assert r.save()["star_photometry"] == {"deconvolution": {"skipped": "star_photometry_guard=false"}}


def test_a_pedestal_is_never_read_as_star_light(tmp_path):
    """The scale a gate infers from two sky medians cannot tell a per-channel pedestal (background subtraction,
    ``finish.neutralize_background``) from a per-channel gain (white balance, SPCC): a star's light is an excess over
    its own local sky, so the first cancels in it and the second does not.  Measured on C 20 2026-11-01, the colour
    fallback's offsets (0.034/0/0.033 over gains 1.777/1.0/1.733) made a sky-aligned gate report every one of 752
    stars carrying 1.39 of the light the frames took and refuse the whole frame.  The restoration stage therefore
    compares arrays that already share units, and this is what that buys."""
    ref, pos = _star_field()
    pedestal = (ref - np.array([0.012, 0.0, 0.009])[:, None, None]).astype(np.float32)
    out, strict = post.star_flux_guard(pedestal, ref, align=False)
    assert strict["mode"] == "individual" and strict["refused"] == 0 and abs(strict["median"] - 1.0) < 0.02, strict
    assert out is pedestal
    _o, aligned = post.star_flux_guard(pedestal, ref, align=True)
    assert aligned["median"] > 1.2, aligned                          # the same pixels, judged the wrong way


def test_the_restoration_is_judged_when_it_is_adopted(tmp_path, monkeypatch):
    """ImageMM's output is fitted to the stack window per channel (``imagemm_stage.match_to_stack``), so that is the
    one moment the frames' light can be read off both arrays without a scale to guess.  Judged there, a restoration
    that took 30 % of every star is recorded before the white balance and the star pass can bury the evidence."""
    d = tmp_path / "s"
    d.mkdir()
    ref, pos = _star_field()
    lost = ref.copy()
    for x, y in pos:
        lost[:, y - 16:y + 17, x - 16:x + 17] = np.median(ref, axis=(1, 2))[:, None, None] + 0.7 * (
            ref[:, y - 16:y + 17, x - 16:x + 17] - np.median(ref, axis=(1, 2))[:, None, None])
    fitsio.write_rgb(d / "stack.fits", ref.astype(np.float32))
    fitsio.write_rgb(d / "imagemm.fits", lost.astype(np.float32))
    mask = np.zeros(ref.shape[1:], np.float32)
    for x, y in pos:
        mask[y - 6:y + 7, x - 6:x + 7] = 1.0                          # the stars' footprint, as the join wants it
    monkeypatch.setattr(post, "star_footprint_mask", lambda work, steps, arr, header: (mask, {"stars": len(pos)}))
    r = post.Restorer(str(d), {"filter": "Duo-Band", "restore_source": "imagemm.fits",
                               "imagemm_r": 1, "imagemm_offset": [0, 0]},
                      {"deconv_method": "none", "deconv_stars_method": "imagemm", "stack_weighting": "wfwhm"},
                      dict(post.DEFAULTS), None, None)
    gate = r.info["star_photometry"]["restore"]
    assert gate["mode"] == "population" and gate["refused"] >= 8 and gate["align"] is False, gate


def test_a_denoiser_that_eats_the_stars_is_asked_again_weaker(tmp_path, monkeypatch):
    """A denoiser has no reason to touch a star's light -- the stack already averaged that noise away -- and on the
    fleet it did: C 49's linear went from 1.03 to 0.87 of the frames' light through this step alone.  The answer is the
    finisher's ladder, run the other way: the same tool asked again, weaker, on the same input, and the first candidate
    inside tolerance ships -- not a patch of unsmoothed stack dropped into a denoised sky."""
    monkeypatch.setattr(post.tools, "rcastro", FakeRC(licensed=()))     # no NXT: GraXpert stands in, as it does unlicensed
    calls = []

    class Eater:
        def denoise(self, src, dst, strength=0.5, **kw):
            calls.append(strength)
            arr, hdr = fitsio.read_rgb(src)
            sky = np.median(arr, axis=(1, 2))[:, None, None]
            fitsio.write_rgb(dst, sky + (arr - sky) * (1.0 - 0.5 * strength ** 2), hdr)   # dimmer the harder it denoises
            return {"model": "3.0.2", "providers": "cpu"}

    monkeypatch.setattr(post.tools, "graxpert", Eater())
    ref, pos = _star_field()
    r = _restorer(tmp_path, ref)
    want = _light(r.arr, pos)
    r.denoise()
    gate = r.save()["star_photometry"]["denoise"]
    assert len(calls) >= 2 and gate["kept"] < gate["strength"] and gate["kept"] > 0.0, (calls, gate)
    assert calls[-1] == gate["kept"], (calls, gate)                     # the candidate that shipped was the last one run
    rec = [x for x in r.steps.records if x["tool"] == "graxpert"][-1]
    assert rec["params"]["strength"] == gate["kept"], rec               # the log describes the picture that shipped
    after = _light(r.arr, pos)
    assert all(abs(a - w) <= 0.05 * w for a, w in zip(after, want)), (gate, after, want)




def test_join_stars_takes_the_whole_star_and_keeps_the_base_images_sky():
    """NGC 1499 2026-11-03: ImageMM's objects joined to the stack's stars at the stars' footprints left a blurred disc in a dark
    annulus round every star (the deconvolution had moved the wing into a core that was discarded) and, taken whole to the wing's
    reach, the stack's noisier sky came with it.  The join: the other image's star whole inside the footprint, its smooth wing out
    to where the images agree, on the base image's sky (its background offset removed)."""
    rng = np.random.default_rng(7)
    C, N = 3, 241
    yy, xx = np.mgrid[:N, :N].astype(np.float64)
    r = np.hypot(xx - 120, yy - 120)
    wide = 0.5 * (1 + (r / 3.0) ** 2) ** -1.6                          # the stack's star: a Moffat with a long wing
    narrow = np.exp(-r ** 2 / (2 * 0.8 ** 2)) * float(wide.sum()) / (2 * np.pi * 0.8 ** 2)
    base = (0.10 + 0.0004 + narrow + rng.normal(0, 0.0005, (C, N, N))).astype(np.float32)   # deconvolved, quieter, sky 4e-4 higher
    other = (0.10 + wide + rng.normal(0, 0.0010, (C, N, N))).astype(np.float32)
    disc = r <= 12.0
    footprint = np.clip(cv2.GaussianBlur(disc.astype(np.float32), (0, 0), 1.0), 0, 1)
    joined, mask, info = post.join_stars(base, other, footprint, [(120.0, 120.0, 12.0)], disc, 1.0)
    sky_b = float(np.median(base[1][r > 100]))
    for r0 in (14, 20, 30, 45):
        ring = (r >= r0) & (r < r0 + 2)
        got = float(np.median(joined[1][ring])) - sky_b
        want = float(np.median(wide[ring]))
        assert abs(got - want) < 0.15 * want + 0.0002, (r0, got, want)       # the stack's wing, on the base image's sky
    far = r > 100
    assert abs(float(np.median(joined[1][far])) - sky_b) < 1e-4                # the base image's sky level
    ann = (r > 20) & (r < 40)
    hp = joined[1] - cv2.GaussianBlur(joined[1], (0, 0), 3)
    assert 1.4826 * float(np.median(np.abs(hp[ann]))) < 1.4 * 1.4826 * float(np.median(np.abs((base[1] - cv2.GaussianBlur(base[1], (0, 0), 3))[ann])))
    assert info["extension_max"] > 1.5                                          # followed past the footprint


def test_conserve_star_light_restores_graxperts_lost_light_and_lifts_its_dips():
    """GraXpert's stellar network works on log intensities (IC 434 2026-11-03: stars kept 0.58 of their light, per channel
    differently - green stars - with dark notches beside them).  The projection gives every star its light back per
    channel on GraXpert's own sharper profile, lifts the dip, and leaves the sky and its noise alone."""
    rng = np.random.default_rng(3)
    H = W = 300
    yy, xx = np.mgrid[:H, :W]
    sky, noise = 0.03, 4e-4
    stars = [(60, 60, 0.05), (60, 200, 0.2), (150, 120, 0.8), (230, 70, 0.02), (240, 230, 0.4)]
    ref = np.full((3, H, W), sky, np.float32)
    out = np.full((3, H, W), sky, np.float32)
    colour = np.array([0.7, 1.0, 0.9], np.float32)
    lost = np.array([0.6, 0.75, 0.5], np.float32)                      # GraXpert: a different loss per channel
    for y, x, a in stars:
        r2 = (yy - y) ** 2 + (xx - x) ** 2
        g_ref = np.exp(-r2 / (2 * 1.8 ** 2))
        dip = -0.3 * a * np.exp(-((np.sqrt(r2) - 4.0) ** 2) / 2) * (yy > y)  # a notch on one side
        for c, s_out in enumerate((1.3, 1.4, 0.9)):                       # sharper, each channel differently (blue core, green halo)
            g_out = np.exp(-r2 / (2 * s_out ** 2)) * (1.8 / s_out) ** 2
            ref[c] += a * colour[c] * g_ref
            out[c] += a * colour[c] * lost[c] * g_out + 0.02 * dip
    n = rng.normal(0, noise, (3, H, W)).astype(np.float32)
    ref += n
    out += n
    fixed, info = post.conserve_star_light(out, ref, fwhm=1.8 * 2.355)
    assert info["stars"] == len(stars) and info["stars_corrected"] == len(stars)
    assert fixed.max() <= max(ref.max(), out.max(), 0) + 1e-6 and fixed.max() <= 1.0   # no core pushed past the data's range (RC-Astro rescales it)

    def flux(img, y, x):
        r = np.hypot(yy - y, xx - x)
        return np.array([(img[c][r <= 12] - np.median(img[c][(r > 20) & (r < 30)])).sum() for c in range(3)])

    for y, x, a in stars:
        k = flux(fixed, y, x) / flux(ref, y, x)
        if fixed[:, y - 3:y + 4, x - 3:x + 4].max() < 0.999:
            assert np.all(np.abs(k - 1) < 0.03), (y, x, k)                   # the light, per channel (the colour)
        else:                                                                # more than the sharp profile holds below 1.0:
            assert np.all(k < 1) and np.ptp(k) < 0.03, (y, x, k)             # given up by every channel alike (BXT: 0.43 kept)
        assert flux(out, y, x)[2] / flux(ref, y, x)[2] < 0.6                 # (what GraXpert delivered)
        assert fixed[1, y, x] > ref[1, y, x]                                 # GraXpert's sharper core stays sharper
        r = np.hypot(yy - y, xx - x)
        if a >= 0.2:                                                          # one colour across the star: core and wing alike
            gb = [(fixed[1][z] - sky).sum() / (fixed[2][z] - sky).sum() for z in ((r <= 1.5), (r > 1.5) & (r <= 4))]
            assert abs(gb[0] / gb[1] - 1) < 0.05, (y, x, gb)
        r = np.hypot(yy - y, xx - x)
        ring = (r > 3) & (r < 5) & (yy > y)
        below = cv2.GaussianBlur(fixed[1], (0, 0), 1.0)[ring].min() - sky
        assert below > -3 * noise, (y, x, below / noise)                    # no notch below the sky
    far = np.ones((H, W), bool)
    for y, x, _ in stars:
        far &= np.hypot(yy - y, xx - x) > 30
    assert abs(float(np.median(fixed[1][far]) - np.median(ref[1][far]))) < 0.1 * noise
    assert np.std(fixed[1][far] - out[1][far]) < 0.05 * noise              # the sky's noise untouched
    # the colour noise of a bright star's halo stays (rebuilt from the luminance, Alnitak's halo lost it - a grey disc)
    r = np.hypot(yy - 150, xx - 120)
    halo = (r > 8) & (r < 14)
    hp = lambda img: img - np.stack([cv2.GaussianBlur(img[c], (0, 0), 2.0) for c in range(3)])
    cn_fixed, cn_ref = (hp(fixed)[1] - hp(fixed)[2])[halo].std(), (hp(ref)[1] - hp(ref)[2])[halo].std()
    assert abs(cn_fixed / cn_ref - 1) < 0.15, (cn_fixed, cn_ref)


def test_keep_trail_repairs_keeps_trails_and_refuses_filled_filaments():
    """Cosmic Clarity's satellite remover filled M 42's filaments with a flat sky level (2026-11-04: black streaks in every
    finish).  A trail only adds light: its repair comes down to its surroundings, a false one goes below them."""
    rng = np.random.default_rng(5)
    H, W = 200, 200
    yy, xx = np.mgrid[:H, :W]
    noise = 3e-4
    nebula = 0.004 + 0.006 * np.exp(-((xx - 140) ** 2) / (2 * 30 ** 2))          # smooth nebula on the right
    filament = 0.004 * np.exp(-((xx - 0.5 * yy - 100) ** 2) / (2 * 2.0 ** 2)) * (yy > 40) * (yy < 160)
    base = np.stack([nebula + filament] * 3).astype(np.float32) + rng.normal(0, noise, (3, H, W)).astype(np.float32)
    trail = (np.abs(yy - 0.3 * xx - 20) < 1.5) & (xx < 90)                        # a real trail across the sky on the left
    before = base.copy()
    before[:, trail] += 0.01
    after = before.copy()
    after[:, trail] = base[:, trail]                                              # the trail repaired to its surroundings
    fil = filament > 0.002
    after[:, fil] = 0.004                                                         # the filament "repaired" to the sky level
    out, info = post.keep_trail_repairs(before, after)
    assert info["refused"] == 1 and info["kept"] >= 1, info
    assert np.allclose(out[:, fil], before[:, fil], atol=1e-6)                    # the filament is back
    assert np.allclose(out[:, trail], base[:, trail], atol=1e-6)                  # the trail stays removed
    nothing, info0 = post.keep_trail_repairs(before, before)
    assert info0["regions"] == 0 and np.array_equal(nothing, before)


def test_conserve_star_light_on_a_sloped_sky_paints_no_polygons():
    """M 81 2026-12-11: the sky under each star was one median, on a galaxy's gradient that put a flat patch - cut by the
    Voronoi cells of the neighbouring stars - round every star.  The sky is a plane through each star's annulus."""
    rng = np.random.default_rng(11)
    H = W = 300
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    noise = 3e-4
    sky = (0.02 + 4e-4 * xx + 2e-4 * yy).astype(np.float32)               # a steep gradient (a galaxy's flank)
    ref = np.repeat(sky[None], 3, 0)
    out = ref.copy()
    for y, x, a in ((80, 80, 0.1), (90, 110, 0.05), (200, 150, 0.2), (220, 230, 0.08)):
        r2 = (yy - y) ** 2 + (xx - x) ** 2
        ref += a * np.exp(-r2 / (2 * 1.8 ** 2))[None]
        out += 0.5 * a * (1.8 / 1.2) ** 2 * np.exp(-r2 / (2 * 1.2 ** 2))[None]
    n = rng.normal(0, noise, (3, H, W)).astype(np.float32)
    ref += n
    out += n
    fixed, info = post.conserve_star_light(out, ref, fwhm=1.8 * 2.355)
    assert info["stars_corrected"] == 4
    for y, x, _ in ((80, 80, 0), (90, 110, 0), (200, 150, 0), (220, 230, 0)):
        r = np.hypot(yy - y, xx - x)
        ann = (r > 8) & (r < 25)
        assert abs(float((fixed[1] - out[1])[ann].mean())) < 0.5 * noise, (y, x)    # the sky round the star unchanged


def test_conserve_star_light_rebuilds_a_saturated_star_round_and_no_larger():
    """M 42 2026-12-11: GraXpert keeps 0.1 of a saturated star's light; spreading the rest back made black wedges (bumps
    of its halo taken for neighbours) and a disc wider than the stack's star.  The star is the reference's own profile
    moved inward to GraXpert's plateau (BlurXTerminator's rendering): round, smaller than the stack's, never fainter
    than GraXpert's, its wing nowhere above the reference's."""
    rng = np.random.default_rng(13)
    H = W = 240
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    noise = 3e-4
    r = np.hypot(yy - 120, xx - 120)
    ref_star = np.minimum(3.0 * np.exp(-r ** 2 / (2 * 3.0 ** 2)) + 0.02 / (1 + (r / 4.0) ** 2.5), 1.0)
    bumps = sum(0.004 * np.exp(-((yy - 120 - 14 * np.sin(t)) ** 2 + (xx - 120 - 14 * np.cos(t)) ** 2) / 8.0)
                for t in (0.3, 2.0, 4.1))                                     # halo texture, not stars
    ref = np.stack([0.03 + ref_star * k + bumps for k in (1.0, 0.9, 0.8)]).astype(np.float32)
    gx_star = np.minimum(0.8 * np.exp(-r ** 2 / (2 * 1.5 ** 2)), 1.0)
    out = np.stack([0.03 + gx_star * k + 0.3 * bumps for k in (1.0, 0.9, 0.8)]).astype(np.float32)
    n = rng.normal(0, noise, (3, H, W)).astype(np.float32)
    ref = np.minimum(ref + n, 1.0)
    out += n
    fixed, info = post.conserve_star_light(out, ref, fwhm=2.355 * 2.0)
    assert fixed.max() <= 1.0
    half = lambda img: float(r[img[0] - 0.03 >= 0.5 * float(img[0].max() - 0.03)].max())
    assert half(fixed) < half(ref)                                               # smaller than the stack's star
    assert np.all(fixed[:, 120, 120] >= out[:, 120, 120] - 1e-6)                 # never fainter than GraXpert's
    core = r <= 6
    assert float((fixed[1] - 0.03)[core].sum()) > 1.1 * float((out[1] - 0.03)[core].sum())   # the core's lost light back
    sm = cv2.GaussianBlur(fixed[1], (0, 0), 1.0)
    for lo in (6, 9, 12, 16, 20):                                                 # round: no wedge, no notch below the sky
        ring = (r >= lo) & (r < lo + 2)
        assert sm[ring].min() > 0.03 - 4 * noise, lo
        assert float(np.percentile(fixed[1][ring], 90) - np.percentile(fixed[1][ring], 10)) < \
            float(np.percentile(ref[1][ring], 90) - np.percentile(ref[1][ring], 10)) + 6 * noise, lo
        assert float(np.median(fixed[1][ring])) <= float(np.median(ref[1][ring])) + 3 * noise, lo   # wing never raised


def test_conserve_star_light_keeps_a_companion_of_a_saturated_star_sharp():
    """M 42 2026-12-11: a companion 15 px from a saturated star took the stack's broad star (the saturated core in its
    window read as "the profile exceeds 1.0"), and the saturated star's ring means took in the companion and spread it
    inward as a flat disc."""
    rng = np.random.default_rng(17)
    H = W = 240
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    noise = 3e-4
    r1, r2 = np.hypot(yy - 120, xx - 120), np.hypot(yy - 105, xx - 124)
    ref = 0.03 + np.minimum(3.0 * np.exp(-r1 ** 2 / (2 * 3.0 ** 2)), 1.0) + 0.06 * np.exp(-r2 ** 2 / (2 * 3.0 ** 2))
    out = 0.03 + np.minimum(1.5 * np.exp(-r1 ** 2 / (2 * 1.4 ** 2)), 1.0) + 0.05 * np.exp(-r2 ** 2 / (2 * 1.0 ** 2))
    ref = np.minimum(np.repeat(ref[None], 3, 0) + rng.normal(0, noise, (3, H, W)), 1.0).astype(np.float32)
    out = (np.repeat(out[None], 3, 0) + rng.normal(0, noise, (3, H, W))).astype(np.float32)
    fixed, info = post.conserve_star_light(out, ref, fwhm=2.355 * 3.0)
    assert fixed.max() <= 1.0

    def hwhm(img, d):                                                           # half width at half maximum inside 7 px
        win = d <= 7
        v = img[1] - float(np.median(img[1][(d > 5) & win]))
        pk = float(v[d <= 1].max())
        return float(d[win & (v >= 0.5 * pk)].max())

    assert hwhm(fixed, r2) <= 1.3 * hwhm(out, r2) < hwhm(ref, r2)                 # the companion stays GraXpert's sharp star
    ring = (r1 > 10) & (r1 < 14) & (r2 > 6)
    assert float(np.median(fixed[1][ring])) <= float(np.median(ref[1][ring])) + 3 * noise   # no shelf at the companion's radius


def test_conserve_star_light_leaves_no_coloured_ring_round_a_neighbour_in_a_bright_stars_halo():
    """C 31 2026-12-11: a red star 17 px from a bright blue one lay in the blue star's region; the 2 px Gaussian of the
    halo the base gives up took the red core across the region's edge, and the red channel was left 4.5e-4 below the sky in
    a ring round the red star (cyan once stretched)."""
    rng = np.random.default_rng(23)
    H = W = 240
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    noise = 3e-5
    r1, r2 = np.hypot(yy - 120, xx - 120), np.hypot(yy - 130, xx - 134)
    blue, red = np.array([0.7, 0.9, 1.0])[:, None, None], np.array([1.0, 0.75, 0.7])[:, None, None]
    wing = lambda r, a, s: a * np.exp(-r ** 2 / (2 * s ** 2)) + 0.03 * a / (1 + (r / 3.0) ** 2.2)
    ref = 0.005 + blue * wing(r1, 0.5, 2.2) + red * 0.03 * np.exp(-r2 ** 2 / (2 * 1.6 ** 2))
    out = 0.005 + blue * wing(r1, 0.5, 1.3) * 0.7 + red * 0.08 * np.exp(-r2 ** 2 / (2 * 0.8 ** 2))
    n = rng.normal(0, noise, (3, H, W))
    ref, out = (ref + n).astype(np.float32), (out + n).astype(np.float32)
    fixed, info = post.conserve_star_light(out, ref, fwhm=2.355 * 1.6)
    ring = (r2 >= 3.5) & (r2 < 6.5) & (r1 > 14)
    for c in range(3):
        drop = float(np.median(out[c][ring]) - np.median(fixed[c][ring]))
        assert drop < 3 * noise, (c, drop)                                       # no channel taken below what was there


def test_conserve_star_light_leaves_a_saturated_nebula_core_and_its_knots_alone():
    """M 42 2026-12-11: the nebula's saturated core (an irregular area 60 px across) was taken for a saturated star and
    every star beside it took its pixels in - rebuilt as discs round the core - and nebula knots GraXpert had left as
    they were came out as patches with straight colour edges.  A saturated area that is not a star's disc keeps the
    reference's clipped pixels, fading to GraXpert's round it (nothing outside the two: no disc); a peak whose light
    GraXpert kept stays GraXpert's; a star beside them is still corrected."""
    rng = np.random.default_rng(23)
    H, W = 260, 300
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    noise = 3e-4
    th = np.arctan2(yy - 130, xx - 120)
    rad = 35 + 12 * np.sin(3 * th) + 8 * np.cos(5 * th)                       # an irregular core, not a disc
    rr = np.hypot(yy - 130, xx - 120)
    core = np.clip(1.6 - 1.0 * rr / rad, 0, None) + 0.4 * np.exp(-np.clip(rr - rad, 0, None) / 25.0)
    knot = 0.05 * np.exp(-((yy - 200) ** 2 + (xx - 60) ** 2) / (2 * 6.0 ** 2))  # a nebula knot, 6 px sigma
    rs = np.hypot(yy - 60, xx - 250)
    neb = 0.03 + core + knot
    ref = np.stack([np.minimum(neb * k + 0.4 * np.exp(-rs ** 2 / (2 * 2.0 ** 2)), 1.0) for k in (1.0, 0.9, 0.8)])
    gx = np.stack([np.minimum(neb * k * 1.01 + 0.4 * np.exp(-rs ** 2 / (2 * 1.0 ** 2)), 1.0) for k in (1.0, 0.9, 0.8)])
    n = rng.normal(0, noise, (3, H, W))
    ref, gx = np.minimum(ref + n, 1.0).astype(np.float32), (gx + n).astype(np.float32)
    fixed, info = post.conserve_star_light(gx, ref, fwhm=2.355 * 2.0)
    assert info["saturated_areas_not_stars"] >= 1
    near_core = rr < rad + 25
    lo_, hi_ = np.minimum(ref, gx) - 1e-6, np.maximum(ref, gx) + 1e-6
    assert np.all(((fixed >= lo_) & (fixed <= hi_))[:, near_core])               # no disc round the core: the stack's or GraXpert's
    plateau = ref.max(0) >= post.CONSERVE_SATURATED
    assert np.abs(fixed - ref)[:, plateau].max() < 1e-6                         # the clip is the stack's own
    assert np.abs(fixed - gx)[:, (rr > rad + 45) & (rs > 20)].max() < 1e-6          # away from it, GraXpert's
    near_knot = np.hypot(yy - 200, xx - 60) < 20
    assert np.abs(fixed - gx)[:, near_knot].max() < 1e-6                        # the knot as GraXpert left it
    ap = rs <= 8
    assert float(fixed[1][ap].sum()) > 1.5 * float(gx[1][ap].sum() - 0.03 * 0.9 * ap.sum()) + 0.03 * 0.9 * ap.sum()   # the star is corrected


def test_conserve_star_light_gives_a_core_saturated_star_a_white_core_no_wider_than_the_stacks():
    """M 42 2026-12-11: a star whose clip covered 10 px - inside the PSF's half-maximum disc - was rebuilt from the
    stack's profile and kept the stack's size; capped until no pixel reached 1.0 it became a 1-2 px dot.  It takes
    GraXpert's sharp profile, its light filling a saturated core no larger than the stack's own."""
    rng = np.random.default_rng(29)
    H = W = 160
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    r = np.hypot(yy - 80, xx - 80)
    noise = 3e-4
    ref = np.stack([0.05 + np.minimum(1.05 * k * np.exp(-r ** 2 / (2 * 2.0 ** 2)), 1.0) for k in (0.6, 0.55, 1.0)])
    gx = np.stack([0.05 + np.minimum(0.9 * k * np.exp(-r ** 2 / (2 * 0.8 ** 2)), 1.0) for k in (0.6, 0.55, 1.0)])
    n = rng.normal(0, noise, (3, H, W))
    ref, gx = np.minimum(ref + n, 1.0).astype(np.float32), (gx + n).astype(np.float32)
    n_sat = int((ref.max(0) >= post.CONSERVE_SATURATED).sum())
    assert 0 < np.sqrt(n_sat / np.pi) <= 2.355 * 2.0 / 2                       # clipped inside the half-maximum disc
    fixed, info = post.conserve_star_light(gx, ref, fwhm=2.355 * 2.0)
    assert fixed.max() <= 1.0
    assert 1 <= int((fixed.max(0) >= 1.0 - 1e-6).sum()) <= n_sat                # a saturated core, no wider than the stack's
    half = lambda img: float(r[img[2] - 0.05 >= 0.5 * float(img[2].max() - 0.05)].max())
    assert half(fixed) < half(ref)                                              # sharper than the stack's star
    assert float(fixed[1, 80, 80]) > float(gx[1, 80, 80]) + 0.1                 # its core brighter than GraXpert's


def test_conserve_star_light_rebuilds_a_saturated_stars_wing_as_far_as_graxpert_flattened_it():
    """M 42 2026-12-11: on the bright nebula a saturated star's profile met the local noise at 12 px while GraXpert had
    flattened its wing out to 20 - rebuilt inside, GraXpert's flat level outside: a disc with a step at its edge.  The
    star's region holds everything the deconvolution changed of it (the aperture of a conservation)."""
    rng = np.random.default_rng(31)
    H = W = 200
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    r = np.hypot(yy - 100, xx - 100)
    noise = 4e-3                                                                  # a bright nebula's photon noise
    wing = lambda rad: 0.02 / (1 + (rad / 6.0) ** 2.5)
    neb = 0.15
    star = np.minimum(3.0 * np.exp(-r ** 2 / (2 * 2.5 ** 2)) + wing(r), 1.0)
    gx_star = np.minimum(0.9 * np.exp(-r ** 2 / (2 * 1.2 ** 2)), 1.0) + wing(r) * np.clip((r - 6.0) / 16.0, 0, 1)
    n = rng.normal(0, noise, (3, H, W))
    ref = np.minimum(np.stack([neb + star * k for k in (1.0, 0.95, 0.9)]) + n, 1.0).astype(np.float32)
    gx = (np.stack([neb + gx_star * k for k in (1.0, 0.95, 0.9)]) + n).astype(np.float32)
    fixed, info = post.conserve_star_light(gx, ref, fwhm=2.355 * 2.5)
    sm = lambda a: cv2.GaussianBlur(a[1], (0, 0), 1.5)
    ring = (r >= 10) & (r < 13)
    assert float(np.median((sm(fixed) - sm(gx))[ring])) > 1e-3                  # the wing rebuilt past the profile's reach
    prof = np.array([float(np.median(sm(fixed)[(r >= q) & (r < q + 1)])) for q in range(6, 30)])
    assert np.all(np.diff(prof) < noise / 10), np.round(prof - neb, 5)            # and falling to the sky


def test_clipped_mask_finds_a_star_clipped_below_one_and_nothing_a_psf_or_a_bulge_draws():
    """M 81 four nights 2026-12-11: stars clipped at 0.70-0.76 (the nights' scaled sensor limits) beside others at 1.0 were
    read as unsaturated.  A clip is a flat top wider than the PSF's half maximum with a PSF's edge round it; an unsaturated
    star centred on a pixel corner (four equal pixels) and a galaxy's flat-topped bulge are not."""
    rng = np.random.default_rng(37)
    H = W = 200
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    s = 1.4                                                                       # FWHM 3.3 px
    img = 0.02 + np.minimum(2.0 * np.exp(-((yy - 50) ** 2 + (xx - 50) ** 2) / (2 * s ** 2)), 0.76)   # clipped at 0.76
    img += 0.5 * np.exp(-((yy - 50.5) ** 2 + (xx - 150.5) ** 2) / (2 * s ** 2))                  # a corner-centred star
    img += 0.6 * np.exp(-((yy - 140) ** 2 + (xx - 100) ** 2) / (2 * 25.0 ** 2))                  # a bulge
    img = np.repeat(img[None], 3, 0) + rng.normal(0, 2e-4, (3, H, W))
    m = post.clipped_mask(img.astype(np.float32), fwhm=2.355 * s)
    assert m[48:53, 48:53].sum() >= 9                                            # the clipped star's plateau
    assert not m[45:57, 145:157].any()                                           # the unsaturated star
    assert not m[100:180, 60:140].any()                                          # the bulge


def test_conserve_star_light_rebuilds_a_star_clipped_below_one_round_where_graxpert_drew_a_bar():
    """M 81 2026-12-11: a star clipped at 0.76 came out of GraXpert's stellar model a 2:1 bar, kept as it was (the star read
    as unsaturated, and GraXpert's pixels won over the rebuild on its plateau) - a spiked blotch once finished."""
    rng = np.random.default_rng(41)
    H = W = 200
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    r = np.hypot(yy - 100, xx - 100)
    s = 1.4
    ref = 0.03 + np.minimum(3.0 * np.exp(-r ** 2 / (2 * s ** 2)), 0.76) + 0.01 / (1 + (r / 3.0) ** 2.5)
    bar = 0.55 * np.exp(-((yy - 100) ** 2 / (2 * 0.8 ** 2) + (xx - 100) ** 2 / (2 * 2.2 ** 2)))
    gx = 0.03 + bar + 0.004 / (1 + (r / 3.0) ** 2.5)
    n = rng.normal(0, 2e-4, (3, H, W))
    ref, gx = (np.repeat(ref[None], 3, 0) + n).astype(np.float32), (np.repeat(gx[None], 3, 0) + n).astype(np.float32)
    fixed, info = post.conserve_star_light(gx, ref, fwhm=2.355 * s)
    def elongation(img, rad=6):                                                 # flux-weighted second moments within rad px
        w = np.clip(img[1] - 0.03, 0, None) * (r < rad)
        cy, cx = float((w * yy).sum() / w.sum()), float((w * xx).sum() / w.sum())
        cyy, cxx = float((w * (yy - cy) ** 2).sum() / w.sum()), float((w * (xx - cx) ** 2).sum() / w.sum())
        cxy = float((w * (yy - cy) * (xx - cx)).sum() / w.sum())
        ev = np.linalg.eigvalsh(np.array([[cyy, cxy], [cxy, cxx]]))
        return float(np.sqrt(ev[1] / ev[0]))
    assert elongation(gx) > 1.5                                                   # GraXpert's bar
    assert elongation(fixed, 3) < 1.1                                             # round on the clipped plateau
    assert elongation(fixed) < 0.8 * elongation(gx)                               # and less of a bar round it


def test_conserve_star_light_rebuilds_a_star_whose_channels_graxpert_shaped_apart_with_their_light_kept():
    """Sh2-157 2026-12-11: GraXpert pulled a white cluster star's red into its core and spread green and blue, every channel's
    total kept - the skip for stars GraXpert left as they were let it through, a red core in a cyan ring."""
    rng = np.random.default_rng(43)
    H = W = 120
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    r2 = (yy - 60) ** 2 + (xx - 60) ** 2
    g = lambda a, s: a * np.exp(-r2 / (2 * s ** 2))
    ref = np.stack([0.07 + g(0.4, 1.5) for _ in range(3)])
    gx = np.stack([0.07 + g(0.4 * (1.5 / 0.9) ** 2, 0.9), 0.07 + g(0.4 * (1.5 / 1.8) ** 2, 1.8), 0.07 + g(0.4 * (1.5 / 1.8) ** 2, 1.8)])
    n = rng.normal(0, 5e-5, (3, H, W))
    ref, gx = (ref + n).astype(np.float32), (gx + n).astype(np.float32)
    fixed, info = post.conserve_star_light(gx, ref, fwhm=2.355 * 1.5)
    core = r2 <= 1
    ratio = lambda img: float((img[0][core] - 0.07).sum() / (img[1][core] - 0.07).sum())
    assert ratio(gx) > 2.0                                                        # GraXpert's red core
    assert abs(ratio(fixed) - 1.0) < 0.1                                          # white again


def test_deconvolve_luminance_sharpens_the_luminance_and_keeps_the_datas_colour():
    """GraXpert on RGB shaped each channel apart (Sh2-157 2026-12-11: red cores in cyan rings).  The luminance is
    deconvolved and goes back into each channel in its local share: the result's luminance is the deconvolved one, a star
    keeps its colour at every radius."""
    from sirilpipe import finish
    H = W = 80
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    r2 = (yy - 40) ** 2 + (xx - 40) ** 2
    col = np.array([1.0, 0.7, 0.4], np.float32)[:, None, None]
    rgb = (0.05 + col * 0.3 * np.exp(-r2 / (2 * 2.0 ** 2))).astype(np.float32)
    lum = finish.luminance(rgb)
    sky = float(finish.luminance(np.full((3, 1, 1), 0.05, np.float32))[0, 0])
    lum_dec = (sky + (lum - sky).sum() / (2 * np.pi * 1.2 ** 2) * np.exp(-r2 / (2 * 1.2 ** 2))).astype(np.float32)
    out = post.deconvolve_luminance(rgb, lum, lum_dec)
    assert np.abs(finish.luminance(out) - lum_dec).max() < 2e-3                  # the deconvolved luminance
    for rad in (0, 1, 2):                                                         # the star's colour at every radius
        v = out[:, 40, 40 + rad] - 0.05
        assert abs(float(v[0] / v[1]) - 1.0 / 0.7) < 0.05 and abs(float(v[2] / v[1]) - 0.4 / 0.7) < 0.05, rad


def test_deconvolve_luminance_leaves_no_colour_on_a_drawn_in_stars_old_footprint():
    """A soft star whose red is broader than its green (the stack's chromatic PSF at Sh2-157's field edge, FWHM 5-6 px)
    drawn in to a compact core: the channels' detail goes with the light, so where the luminance fell to the sky the
    pixels are the sky's colour - kept as it was it stood there as a red ring round a green core."""
    from sirilpipe import finish
    H = W = 80
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    r2 = (yy - 40) ** 2 + (xx - 40) ** 2
    sky = 0.05
    star = lambda s: np.exp(-r2 / (2 * s ** 2)) / (2 * np.pi * s ** 2)
    rgb = np.stack([sky + 2.0 * star(3.0), sky + 2.0 * star(2.2), sky + 2.0 * star(2.2)]).astype(np.float32)
    lum = finish.luminance(rgb)
    lum_dec = (sky + 2.0 * star(0.9)).astype(np.float32)
    out = post.deconvolve_luminance(rgb, lum, lum_dec)
    ring = (r2 >= 5 ** 2) & (r2 <= 8 ** 2)                                     # the old footprint, the sky in lum_dec
    exc = [float(np.abs(out[c][ring] - sky).max()) for c in range(3)]
    old = [float(np.abs(rgb[c][ring] - sky - (lum[ring] - sky)).max()) for c in range(3)]   # the colour detail it had there
    assert max(exc) < 0.25 * max(old), (exc, old)
    assert np.abs(finish.luminance(out) - lum_dec).max() < 2e-3
    assert out.min() >= 0.0


def test_conserve_star_light_keeps_a_nebula_knots_colour_round_the_stars_in_it():
    """Two white stars on a compact red knot (Sh2-157 2026-12-11): the stars' regions take in the knot, and placed in one
    colour the knot's red went into the mix - R/G 2.7 -> 1.6, a grey knot.  Each channel is placed in the region's own
    colour: the knot stays red, the stars white, each channel's light conserved."""
    from sirilpipe import finish
    H = W = 96
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    rng = np.random.default_rng(5)
    sky = 0.05
    knot = 4e-3 * np.exp(-((yy - 48) ** 2 + (xx - 48) ** 2) / (2 * 6.0 ** 2))
    knot_c = np.array([1.0, 0.37, 0.37], np.float32)[:, None, None] * knot
    def stars(s):
        return sum(f * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * s ** 2)) / (2 * np.pi * s ** 2) for y, x, f in ((46, 46, 0.3), (51, 50, 0.2)))
    noise = rng.normal(0, 3e-5, (3, H, W)).astype(np.float32)
    ref = (sky + knot_c + stars(1.6)[None] + noise).astype(np.float32)
    gx = (sky + 0.8 * knot_c + 0.6 * stars(0.9)[None] + noise).astype(np.float32)     # GraXpert: stars drawn in, light lost, knot dimmed
    out, _ = post.conserve_star_light(gx, ref, 2.78)
    r = np.hypot(yy - 48, xx - 48)
    ring = (r >= 7) & (r <= 11)
    e = [float(np.median(out[c][ring] - sky)) for c in range(3)]
    assert e[0] / e[1] > 2.2, e                                                     # the knot red (it is 2.7)


def test_deconvolve_luminance_takes_an_undershoot_below_the_sky_in_the_skys_colour():
    """A sharpened red filament on a blue-white nebula, the deconvolution undershooting beside it (M 42's Huygens edges
    2026-12-11): the flanks taken below the background lost red in the filament's colour - teal specks.  Below the
    background the change goes in the background's colour."""
    from sirilpipe import finish
    H = W = 80
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    rng = np.random.default_rng(1)
    bgc = np.array([0.3, 0.35, 0.45], np.float32)[:, None, None]
    fc = np.array([0.25, 0.08, 0.05], np.float32)[:, None, None]
    fil = np.exp(-(xx - 40) ** 2 / (2 * 2.0 ** 2))
    rgb = (bgc + fc * fil + rng.normal(0, 1e-3, (3, H, W))).astype(np.float32)
    lum = finish.luminance(rgb)
    k = float(finish.luminance(fc)[0, 0])
    sharp = k * (np.exp(-(xx - 40) ** 2 / (2 * 0.9 ** 2)) * 2.0 / 0.9 - 0.25 * ((np.abs(xx - 40) >= 2) & (np.abs(xx - 40) <= 5)))
    out = post.deconvolve_luminance(rgb, lum, (lum - k * fil + sharp).astype(np.float32))
    flank = (np.abs(xx - 40) >= 3) & (np.abs(xx - 40) <= 5)
    assert abs(float(np.median((out[0] / out[1])[flank])) / (0.3 / 0.35) - 1) < 0.02           # the sky's colour, not teal
    assert abs(float(np.median((out[2] / out[1])[flank])) / (0.45 / 0.35) - 1) < 0.02


def test_deconvolve_luminance_never_amplifies_a_pixels_colour_noise():
    """A sharpened knot on a bright nebula, in a frame whose sky is dark and quiet (M 42 2026-12-11): the regulariser (three
    of the sky's sigmas) is tiny against the nebula's photon noise, the knot's edge is where its light crosses the background
    map, and the colour detail's scale t reached 20 there - single pixels came out yellow and teal.  The colour noise round
    the knot is no larger than the data's."""
    from sirilpipe import finish
    H, W = 240, 480
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    rng = np.random.default_rng(7)
    bright = xx >= 240
    r = np.hypot(yy - 120, xx - 360)
    neb = cv2.GaussianBlur(np.where(bright, 0.12, 0.01).astype(np.float32), (0, 0), 6.0)
    neb = neb - 0.02 * np.exp(-r ** 2 / (2 * 10.0 ** 2)) + 0.03 * np.exp(-r ** 2 / (2 * 3.0 ** 2))   # a knot in a dark lane: below the map round it
    col = np.array([0.9, 1.0, 1.2], np.float32)[:, None, None]
    noise = np.where(bright, 4e-3, 1e-4).astype(np.float32)                                # photon noise on the nebula, a quiet sky
    rgb = (col * neb[None] + noise[None] * rng.normal(0, 1, (3, H, W))).astype(np.float32)
    lum = finish.luminance(rgb)
    lum_dec = (lum + 0.03 * np.exp(-((r - 6.0) ** 2) / (2 * 2.0 ** 2))).astype(np.float32)  # the ring lifted across the map
    out = post.deconvolve_luminance(rgb, lum, lum_dec)
    ring = (r >= 3) & (r <= 14)
    chroma = lambda a: (a[2] - a[0] * 1.2 / 0.9)[ring]                                    # colour noise: B against R in the knot's colour
    assert np.std(chroma(out)) <= 1.1 * np.std(chroma(rgb)), (np.std(chroma(out)), np.std(chroma(rgb)))


def test_annulus_plane_falls_back_to_the_constant_where_a_crescent_cannot_fix_the_tilt():
    """The star's sky from a crescent of its annulus (its neighbours' regions cut away the rest) extrapolated a tilt to the
    star, each channel its own - a cluster star rebuilt cyan-green (Sh2-157 2026-12-11).  A whole annulus still fits its plane."""
    yy, xx = np.mgrid[-18:19, -18:19].astype(np.float32)
    d = np.hypot(yy, xx)
    rng = np.random.default_rng(3)
    ann = (d > 10) & (d <= 16)
    crescent = ann & (xx > 9)
    img = (0.07 + rng.normal(0, 1e-4, d.shape) + 3e-4 * np.clip(xx - 12, 0, None) ** 2 / 16).astype(np.float32)  # a neighbour's wing on one side
    c = post._annulus_plane(img, crescent, yy, xx, True)
    assert abs(float(c[18, 18]) - float(np.median(img[crescent]))) < 1e-6                # the constant
    ramp = (0.07 + 2e-5 * xx + rng.normal(0, 1e-5, d.shape)).astype(np.float32)        # a whole annulus on a gradient
    p = post._annulus_plane(ramp, ann, yy, xx, True)
    assert abs(float(p[18, 30]) - (0.07 + 2e-5 * 12)) < 1e-5
