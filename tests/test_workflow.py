"""workflow.py: decisions and generated Siril scripts."""
from __future__ import annotations

import os

import pytest

from sirilpipe import workflow as w
from sirilpipe.dataset import Frame


def _stats(n=40, bad=()):
    out = []
    for i in range(n):
        out.append({"registered": True, "nbstars": 100, "roundness": 0.85, "wfwhm": 3.0 + 0.01 * i, "fwhm": 3.0})
    for i, kw in dict(bad).items():
        out[i].update(kw)
    return out


def test_keep_percent_matches_design_points():
    assert w.keep_percent(1.0) == 90.0 and w.keep_percent(0.5) == 97.0 and w.keep_percent(2.0) == 75.0
    assert 90 > w.keep_percent(1.5) > 75 and w.keep_percent(0.1) == 100.0 and w.keep_percent(10) >= 50


def test_frames_registered_on_hot_pixels_are_excluded():
    """SNR G180.0-01.7 (2026-10-18, clouded out): Siril matched 12-15 hot pixels (FWHM 1.37 px) as stars."""
    st = _stats(12, {i: {"fwhm": 1.37, "nbstars": 13} for i in range(4)})
    why = w.select_frames(st, 1.0)
    assert all("pixel defects" in why[i][0] for i in range(4)) and not any(why[i] for i in range(4, 12))


def test_select_frames_rules():
    st = _stats(40, {3: {"registered": False}, 4: {"nbstars": 2}, 5: {"roundness": 0.2}})
    why = w.select_frames(st, 1.0)
    assert "registration failed" in why[3][0] and "fewer than 5 stars" in why[4][0] and "elongated" in why[5][0]
    # worst 10 % by wFWHM among the remaining frames are dropped, the best are kept
    cut = [i for i, r in enumerate(why) if r and i not in (3, 4, 5)]
    assert cut and min(cut) > 30 and all("weighted FWHM" in why[i][0] for i in cut)
    assert not any(why[i] for i in range(0, 30) if i not in (3, 4, 5))
    # sensitivity 0.5 keeps more, 2.0 keeps fewer
    n = lambda s: sum(1 for r in w.select_frames(_stats(100), s) if r)
    assert n(0.5) < n(1.0) < n(2.0)
    # few frames: no percentage cut
    assert not any(w.select_frames(_stats(8), 2.0))


def test_registration_exclusion_states_the_measurement_not_a_guess():
    """C 20 (2026-10-31): 34 of 157 subs were discarded on a cause this function invented - "clouds, or too few
    stars" - while it had measured no star field for them at all (nbstars/fwhm None).  Checking the files: 31 of the
    34 were the telescope's own failed_* captures, so the telescope's verdict is a recorded fact and gets stated; the
    other 3 are unexplained, which is precisely why the invented cause goes and the measurements come instead."""
    st = _stats(12, {0: {"registered": False},
                     1: {"registered": False, "nbstars": 241, "fwhm": 3.1},
                     2: {"registered": False, "device_rejected": True}})
    why = w.select_frames(st, 1.0)
    assert "registration failed" in why[0][0] and "no transform" in why[0][0]
    assert "cloud" not in why[0][0].lower() and "too few stars" not in why[0][0]
    assert "failed capture" not in why[0][0]                                    # nothing claims the telescope rejected it
    assert "nbstars 241" in why[1][0] and "fwhm 3.1" in why[1][0]
    assert "failed capture" in why[2][0] and "cloud" not in why[2][0].lower()


def test_decide_resampling_default_is_bayer_drizzle_1x():
    r = w.decide_resampling({}, 148, 3.6)
    assert (r["mode"], r["scale"], r["pixfrac"], r["kernel"]) == ("drizzle", 1.0, 1.0, "square")


def test_the_requested_drizzle_scale_is_delivered():
    """2x asked for is 2x stacked, whatever the frame count or FWHM (the Seestar's ~3 px subs were refused and the exports
    came out at 1x with nothing else upscaling); the sampling is recorded as information."""
    for n, fwhm in ((300, 1.7), (99, 1.7), (300, 3.1), (25, 2.96), (300, None)):
        r = w.decide_resampling({"scale": 2}, n, fwhm)
        assert (r["mode"], r["scale"], r["pixfrac"]) == ("drizzle", 2.0, 0.5), (n, fwhm, r)
        assert "as requested" in r["reason"] and f"{n} frames" in r["reason"]
    assert w.decide_resampling({"scale": 3}, 25, 3.0)["pixfrac"] == round(1 / 3, 3)


def test_demosaic_mode():
    r = w.decide_resampling({"mode": "demosaic", "scale": 2}, 300, 1.5)
    assert r["mode"] == "demosaic" and r["scale"] == 1.0 and r["interp"] == "lanczos4"


def test_rejection_winsorized_never_gesdt():
    rs = w.decide_resampling({}, 100, 3.0)
    assert w.rejection({}, rs) == {"type": "n", "name": "compare_warp", "low": 4.0, "high": 3.0, "compare_warp": True}
    assert w.rejection({"rejection": "winsorized"}, rs) == {"type": "w", "name": "winsorized", "low": 4.0, "high": 3.0}
    assert w.rejection({"sigma_low": 3, "sigma_high": 2.5}, rs)["low"] == 3.0
    two = w.decide_resampling({"scale": 2}, 300, 1.5)
    assert w.rejection({}, two)["type"] == "a"
    for p in ({}, {"scale": 2}, {"mode": "demosaic"}):
        assert w.rejection(p, w.decide_resampling(p, 300, 1.5))["type"] != "g"


def test_apply_script_unselect_ranges_are_one_based_and_filter_included():
    rs = w.decide_resampling({}, 20, 3.0)
    s = w.apply_script("/a b/process", "pp_light", 20, [1, 2, 3, 9], rs)
    lines = s.splitlines()
    assert lines[0] == 'cd "/a b/process"' and lines[1] == "select pp_light 1 20"
    assert "unselect pp_light 2 4" in lines and "unselect pp_light 10 10" in lines
    last = lines[-1]
    assert last.startswith("seqapplyreg pp_light -framing=max -scale=1 -drizzle -pixfrac=1 -kernel=square")
    assert last.endswith("-filter-included")
    d = w.apply_script("/p", "pp_light", 5, [], w.decide_resampling({"mode": "demosaic"}, 5, 3.0))
    assert "-drizzle" not in d and "-interp=lanczos4" in d


def test_max_framing_without_offsets_is_detected(tmp_path):
    """SNR G180.0-01.7 (2026-10-18): four frames within 0.02 px of each other, all at offset 0 on the max canvas, one a
    row short - Siril: "different image sizes but no registration data, cannot stack"."""
    bad = tmp_path / "r_bad_.seq"
    bad.write_text("S 'r_pp_light_' 1 3 3 5 2 6 1 0 1\nL 3\nI 1 1 3840,2160\nI 2 1 3840,2159\nI 3 1 3840,2160\n"
                   "R1 1.3 1.7 0.98 0 0.0008 13 H 1 0 -0 0 1 0 0 0 1\nR1 1.3 1.5 0.97 0 0.0008 14 H 1 0 -0 0 1 -0 0 0 1\n"
                   "R1 1.3 1.3 0.96 0 0.0008 15 H 1 0 0 0 1 0 0 0 1\n")
    assert w.unstackable_max_framing(str(bad))
    ok = tmp_path / "r_ok_.seq"
    ok.write_text("S 'r_pp_light_' 1 2 2 5 1 6 1 0 1\nL 3\nI 1 1 100,80\nI 2 1 98,76\n"
                  "R1 3.5 4 0.8 0 0.0004 100 H 1 0 -1 0 1 0 0 0 1\nR1 3.5 4 0.8 0 0.0004 100 H 1 0 3 0 1 2 0 0 1\n")
    assert not w.unstackable_max_framing(str(ok))
    rs = {**w.decide_resampling({}, 20, 3.0), "framing": "current"}
    assert "-framing=current" in w.apply_script("/p", "pp_light", 4, [], rs)


def test_stack_script_flags():
    rs = w.decide_resampling({}, 100, 3.0)
    s = w.stack_script("/p", "pp_light", w.rejection({"rejection": "winsorized"}, rs), 100, weight="wfwhm")
    assert "stack r_pp_light rej w 4 3 -norm=addscale -output_norm -rgb_equal -maximize -32b -rejmap -weight=wfwhm -filter-included -out=stack_raw" in s
    s2 = w.stack_script("/p", "pp_light", w.rejection({}, rs), 100, weight=w.weighting({}))
    assert "stack r_pp_light rej n 4 3 " in s2 and "-weight=noise" in s2      # the defaults: compare-warp's linear mean, noise weights
    assert "-fastnorm" not in s
    assert "-fastnorm" in w.stack_script("/p", "pp_light", w.rejection({}, rs), 1001)
    assert "-output_norm" not in w.stack_script("/p", "light", w.rejection({}, rs), 10, output_norm=False)
    assert "GESDT" not in s and " rej g " not in s


def _unit(tmp_path, masters):
    return w.Unit(index=0, dir=str(tmp_path / "process"), frames=[], masters=masters)


def test_calibrate_script_dwarf_with_dark_and_flat(tmp_path):
    u = _unit(tmp_path, {"dark": "/lib/CALI FRAME/dark.fits", "flat": "/c/flat.fit", "bias": "/lib/b.fits"})
    s = w.calibrate_script(u, debayer=False)
    cal = [ln for ln in s.splitlines() if ln.startswith("calibrate")][0]
    assert '"-dark=/lib/CALI FRAME/dark.fits"' in cal and "-flat=/c/flat.fit" in cal
    assert "-bias" not in cal                       # never bias together with a dark
    assert "-cc=dark 3 3 -cfa -equalize_cfa -prefix=pp_" in cal and "-debayer" not in cal
    assert s.startswith(f"cd {u.dir}/src\nlink light -out={u.dir}")


def test_calibrate_script_no_masters_skips_calibrate_unless_demosaic(tmp_path):
    u = _unit(tmp_path, {})
    assert "calibrate light" not in w.calibrate_script(u, False)
    assert w.seq_name([u], False) == "light" and w.seq_name([u], True) == "pp_light"
    assert "calibrate light -debayer -prefix=pp_" in w.calibrate_script(u, True)


def test_calibrate_script_bias_only_when_no_dark(tmp_path):
    u = _unit(tmp_path, {"bias": "/b.fit"})
    assert "-bias=/b.fit" in w.calibrate_script(u, False) and "-cc=dark" not in w.calibrate_script(u, False)


def test_master_scripts():
    d = w.master_script("dark", "/c/work_d", "/c/master_dark_x")
    assert "stack dark rej 3 3 -nonorm -out=/c/master_dark_x" in d and "link dark -out=/c/work_d" in d
    f = w.master_script("flat", "/c/work_f", "/c/master_flat_x", bias="/c/bias.fit")
    assert "calibrate flat -bias=/c/bias.fit" in f and "stack pp_flat rej 3 3 -norm=mul -out=/c/master_flat_x" in f
    assert "calibrate_single" in w.flat_bias_script("/c", "/f.fits", "/b.fits")


def test_register_and_merge_scripts(tmp_path):
    r = w.register_script("/p", "pp_light", 30)
    assert "select pp_light 1 30" in r and "register pp_light -2pass -transf=homography -minpairs=10 -maxstars=2000" in r
    us = [w.Unit(0, "/p/u1", []), w.Unit(1, "/p/u 2", [])]
    m = w.merge_script(us, "/p", "pp_light")
    assert 'merge /p/u1/pp_light "/p/u 2/pp_light" pp_light' in m


def test_platesolve_script_has_no_coordinates():
    f = Frame(path="/x", name="x", folder="/", object="M 42", filter="", exptime=15, gain=60, temp=None, date_obs="",
              timestamp=0, bayer="RGGB", width=10, height=10, ra=83.8, dec=-5.4, focallen=150.0, pixsize=2.0)
    s = w.platesolve_script("/s", "stack", f)
    assert "platesolve -force -focal=150 -pixelsize=2" in s and "83.8" not in s and "save stack_solved" in s


def test_stage_inputs_links_only_selected_and_cleans(tmp_path):
    subs = []
    for i in range(3):
        p = tmp_path / "raw" / f"s {i}.fits"
        p.parent.mkdir(exist_ok=True)
        p.write_bytes(b"x")
        subs.append(str(p))
    u = _unit(tmp_path, {})
    os.makedirs(u.dir)
    for stale in ("pp_light_00001.fit", "light_.seq", "r_pp_light_00001.fit"):
        open(os.path.join(u.dir, stale), "w").close()
    os.makedirs(os.path.join(u.dir, "logs"))
    open(os.path.join(u.dir, "logs", "keep.log"), "w").close()
    src = w.stage_inputs(u, subs[:2])
    assert sorted(os.listdir(src)) == ["light_00001.fit", "light_00002.fit"]
    assert os.path.realpath(os.path.join(src, "light_00002.fit")) == subs[1]
    assert not os.path.exists(os.path.join(u.dir, "pp_light_00001.fit")) and os.path.exists(os.path.join(u.dir, "logs", "keep.log"))
    assert os.listdir(u.dir).count("light_.seq") == 0


def test_every_community_constant_has_a_source_comment():
    src = open(w.__file__, encoding="utf-8").read()
    for token in ("REGISTER_ARGS", "ROUNDNESS_K", "DRIZZLE_1X", "DRIZZLE_2X", "KEEP_PERCENT", "FASTNORM_FRAMES"):
        i = src.index(token + " =") if token + " =" in src else src.index(token)
        assert "#" in src[max(0, i - 400):i + 200], token


def _cfa_sub(tmp_path, name, nebula=True, bands=0.0, seed=0):
    """A 16-bit CFA sub: sky, stars, optionally a bright nebula over rows 300-700 with filaments across the rows, optionally readout bands."""
    import numpy as np
    from astropy.io import fits
    rng = np.random.default_rng(seed)
    H, W = 1000, 800
    yy, xx = np.mgrid[:H, :W].astype(np.float64)
    img = 2000.0 + rng.normal(0, 20, (H, W))
    if nebula:                                   # bright, structured along rows (what a whole-row median reads as banding)
        img += 600 * np.exp(-((yy - 500) / 120) ** 2) * (1 + 0.3 * np.sin((yy + 0.6 * xx) / 7.0)) * np.exp(-((xx - 400) / 150) ** 2)
    for _ in range(60):
        y, x = rng.integers(10, H - 10), rng.integers(10, W - 10)
        img += 3000 * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * 1.5 ** 2))
    if bands:
        img += bands * rng.normal(0, 1, H)[:, None]
    p = tmp_path / name
    fits.PrimaryHDU(np.clip(np.rint(img), 0, 65535).astype(np.uint16)).writeto(p)
    return str(p), img


def test_sub_banding_reads_the_sky_not_the_nebula_and_removes_only_banding(tmp_path):
    """Siril's fixbanding took every row's median: on M 42 it moved rows by up to 196 ADU along the nebula and the stack got a seam
    (2026-12-11).  The gate and the correction work on the sky rows common to the column blocks: a nebula is not banding, real bands are."""
    import numpy as np
    from astropy.io import fits
    neb = [_cfa_sub(tmp_path, f"n{i}.fit", nebula=True, seed=i)[0] for i in range(4)]
    assert w.row_banding_ratio(neb)["banded"] is False
    whole_rows = [w._plane_ratio(fits.getdata(q).astype(np.float64)[oy::2, ox::2]) for q in neb for oy in (0, 1) for ox in (0, 1)]
    assert w.banding_gate(whole_rows, 500)["banded"] is True                       # what the whole-row measure made of it
    banded = [_cfa_sub(tmp_path, f"b{i}.fit", nebula=True, bands=15.0, seed=10 + i)[0] for i in range(4)]
    assert w.row_banding_ratio(banded)["banded"] is True
    # the correction: the bands out, the nebula's rows kept, 16-bit kept, a symlink replaced (not its target)
    p, img = _cfa_sub(tmp_path, "raw.fit", nebula=True, bands=15.0, seed=42)
    link = str(tmp_path / "light_00001.fit")
    os.symlink(p, link)
    before = fits.getdata(link).astype(np.float64)
    w.deband_sub(link)
    after = fits.getdata(link).astype(np.float64)
    assert fits.getdata(link).dtype == np.uint16 and os.path.islink(link) is False    # its own format: Siril merges no nights of different formats
    assert np.array_equal(fits.getdata(p).astype(np.float64), before)              # the raw sub untouched
    sky_rows = lambda a: np.median(a[:, 600:], axis=1)                              # columns right of the nebula: sky
    hp = lambda v: v - np.convolve(v, np.ones(51) / 51, "same")
    assert np.std(hp(sky_rows(after))[30:-30]) < 0.4 * np.std(hp(sky_rows(before))[30:-30])
    # on the nebula's rows the correction is the row's offset and nothing else (the nebula's own structure untouched)
    corr = after - before
    neb, sky = np.median(corr[300:700, 300:500], axis=1), np.median(corr[300:700, 600:], axis=1)
    assert np.abs(neb - sky).max() <= 1.0


def test_debanding_keeps_the_format_and_removes_bands_under_one_step(tmp_path, monkeypatch):
    """M 42 2026-12-24: one banded night of nine was written as 32-bit and ``merge`` refused it.  In 16 bits the faint bands still have to go: a
    fixed pattern of 0.4 ADU over many subs is out of their mean after the correction."""
    import numpy as np
    from astropy.io import fits
    rng = np.random.default_rng(5)
    band = np.repeat(rng.normal(0, 0.4, 100), 2)
    monkeypatch.setattr(w, "plane_sky", lambda pl: None)
    monkeypatch.setattr(w, "sky_row_profile", lambda pl, sky: (None, band[::2]))
    mean = np.zeros((200, 300))
    for i in range(40):
        p = str(tmp_path / f"light_{i:05d}.fit")
        fits.PrimaryHDU(np.rint(1000 + band[:, None] + rng.normal(0, 10, (200, 300))).astype(np.uint16)).writeto(p)
        w.deband_sub(p)
        with fits.open(p) as h:
            assert h[0].header["BITPIX"] == 16 and h[0].data.dtype == np.uint16
            mean += np.asarray(h[0].data, float) / 40
    left = np.polyfit(band, mean.mean(axis=1), 1)[0]                                # the share of the band pattern that is still there
    assert abs(left) < 0.15
    f = str(tmp_path / "pp_light_00001.fit")
    fits.PrimaryHDU(np.full((200, 300), 0.02, np.float32)).writeto(f)
    w.deband_sub(f)
    assert fits.getheader(f)["BITPIX"] == -32                                       # a calibrated 32-bit sub stays one


def test_frame_background_scripts_follow_the_official_siril_script(tmp_path):
    """Per-frame background (local_norm): seqsubsky degree 1 as Siril's OSC_Preprocessing_BackgroundExtraction script does, on each Bayer plane of a mosaic."""
    u = _unit(tmp_path, {"dark": "/d.fit"})
    assert w.frame_bkg_script(u, "pp_light", None).splitlines()[1:] == ["seqsubsky pp_light 1"]
    cfa = w.frame_bkg_script(u, "light", "grbg").splitlines()[1:]
    assert cfa == ["seqsplit_cfa light"] + [f"seqsubsky CFA{k}_light 1" for k in range(4)] + [
        "seqmerge_cfa bkg_CFA0_light bkg_CFA1_light bkg_CFA2_light bkg_CFA3_light GRBG"]
    assert w.frame_bkg_prefix(None) == "bkg_" and w.frame_bkg_prefix("RGGB") == "mCFA_bkg_CFA0_"


def test_banding_install_restores_filter_and_replaces_links(tmp_path):
    import numpy as np
    from astropy.io import fits
    d = str(tmp_path)
    raw = os.path.join(d, "raw.fit")
    fits.PrimaryHDU(np.zeros((4, 4), np.float32), header=fits.Header({"FILTER": "Duo-Band"})).writeto(raw)
    os.symlink(raw, os.path.join(d, "light_00001.fit"))                  # lights-only sets: the sequence links to the raw sub
    fits.PrimaryHDU(np.ones((4, 4), np.float32), header=fits.Header({"FILTER": "Duo-Band_CFA0"})).writeto(os.path.join(d, "mCFA_unband_CFA0_light_00001.fit"))
    open(os.path.join(d, "mCFA_unband_CFA0_light_.seq"), "w").close()
    assert w.banding_install(d, "light") == 1
    assert not os.path.islink(os.path.join(d, "light_00001.fit"))
    assert fits.getheader(os.path.join(d, "light_00001.fit"))["FILTER"] == "Duo-Band"
    assert fits.getdata(raw).max() == 0                                   # the raw sub is never written
    w.banding_cleanup(d, "light", ("mCFA_unband_CFA",))
    assert not os.path.exists(os.path.join(d, "mCFA_unband_CFA0_light_.seq"))


def test_image_banding_ratio_reference_noise_and_gate():
    import numpy as np
    rng = np.random.default_rng(1)
    rows = rng.normal(0, 0.02, (400, 1)).astype(np.float32)               # row stripes
    noisy = rng.normal(0, 1.0, (3, 400, 600)).astype(np.float32) + rows
    smooth = rows + rng.normal(0, 0.02, (3, 400, 600)).astype(np.float32)  # a "denoised" image: white noise gone, stripes kept
    own = w.image_banding_ratio(smooth)
    ref = w.image_banding_ratio(smooth, noise_from=noisy)
    assert own["banded"] and own["ratio"] > ref["ratio"]                   # against the denoised noise the ratio is inflated
    assert ref["needed"] == pytest.approx(1 + 5 / (800 ** 0.5), abs=1e-3)
    assert not w.image_banding_ratio(rng.normal(0, 1, (3, 400, 600)))["banded"]


def test_platesolve_script_uses_the_local_catalogue_when_given(tmp_path):
    lines = w.platesolve_script(str(tmp_path), "stack", None, catalog_lines=['set "core.catalogue_gaia_astro=/c.dat"']).splitlines()
    assert lines[2] == 'set "core.catalogue_gaia_astro=/c.dat"' and lines[3] == "platesolve -force -catalog=localgaia"
    assert "localgaia" not in w.platesolve_script(str(tmp_path), "stack", None)


def test_sky_row_banding_measured_and_removed_beside_a_galaxy():
    """M 31 2026-12-11: a whole-image row profile read the galaxy crossing the rows as banding (13.5; 2.4-3.5 on the sky), Siril's fixbanding
    raised it and the stripes stayed in the export.  Measured on the sky pixels and removed as per-row offsets, the bands go and the galaxy stays."""
    import numpy as np
    w = __import__("sirilpipe.workflow", fromlist=["x"])
    rng = np.random.default_rng(4)
    H, W = 1200, 900
    yy, xx = np.mgrid[:H, :W].astype(np.float64)
    galaxy = 0.05 * np.exp(-(((xx - 450) / 120) ** 2 + ((yy - 600) / 140) ** 2))     # every row keeps some sky at its ends
    bands = 6e-5 * np.sin(yy[:, 0] / 4.0) + 9e-5 * np.sign(np.sin(yy[:, 0] / 13.0))     # stripes 25-80 rows tall, ~6x a row median's noise
    clean = 0.02 + galaxy + rng.normal(0, 4e-4, (H, W))
    img = clean + bands[:, None]
    sky = galaxy < 4e-5                                                              # the subject masked to 0.1 sigma
    assert w.image_banding_ratio(img, sky=sky)["banded"]
    assert not w.image_banding_ratio(clean, sky=sky)["banded"]
    offs = w.sky_row_offsets(img, sky)[0]
    fixed = img - offs[:, None]
    assert not w.image_banding_ratio(fixed, sky=sky)["banded"]
    core = galaxy > 0.01
    assert np.abs((fixed - clean)[core].mean()) < 2e-5                              # the galaxy is not flattened
    hp = lambda a: a - np.median(a)
    row_se = 1.2533 * 4e-4 / np.sqrt(sky.sum(1).min())
    left = np.std(hp(np.median(fixed - clean, axis=1)))
    assert left < 1.5 * row_se and left < 0.5 * np.std(hp(bands))                  # the bands are gone, to the estimate's own noise


def test_sky_row_banding_leaves_a_frame_filling_nebula_unstriped():
    """M 42 2026-12-11: faint nebula fills the frame and the sky mask keeps it; its row medians read 22.7 as banding, Siril's fixbanding cut a
    seam across the nebula and whole-row offsets striped it.  Structure that differs from column block to column block is not banding: the
    correction is the row signal the blocks share, which here is next to nothing."""
    import numpy as np
    from scipy.ndimage import gaussian_filter
    w = __import__("sirilpipe.workflow", fromlist=["x"])
    rng = np.random.default_rng(7)
    H, W = 1200, 900
    neb = gaussian_filter(rng.normal(0, 1, (H, W)), 25)
    neb = 3e-3 * neb / neb.std()                                       # ~8x the pixel noise, structure 25 px wide
    img = 0.02 + neb + rng.normal(0, 4e-4, (H, W))
    sky = np.ones((H, W), bool)
    from scipy.ndimage import gaussian_filter1d
    prof = np.median(img, axis=1)
    rowsig = np.std(prof - gaussian_filter1d(prof, w.SKY_ROW_SCALE, mode="nearest"))
    offs = w.sky_row_offsets(img, sky)[0]
    assert np.std(offs) < 0.2 * rowsig                                 # whole-row offsets would subtract all of it
    bands = rowsig * np.sign(np.sin(np.arange(H) / 13.0))            # stripes as strong as the nebula's own row signal
    offs_b = w.sky_row_offsets(img + bands[:, None], sky)[0]
    assert np.corrcoef(offs_b, bands)[0, 1] > 0.6                      # are still found under it
