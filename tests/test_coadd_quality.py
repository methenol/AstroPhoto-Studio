"""Compare-warp artifact rejection (HSC PDR2 4.3), warm pixels from the lights, ImageMM's cosmetic method, Siril dark optimisation."""
import os

import numpy as np
import pytest
from astropy.io import fits

from sirilpipe import compare_warp, defects, imagemm_stage, photonorm, workflow


def _gauss(n, x0, y0, fwhm, flux):
    s = fwhm / 2.3548
    yy, xx = np.mgrid[:n, :n]
    return flux * np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * s * s)) / (2 * np.pi * s * s)


STARS = [(20.3, 22.7, 0.5), (60.1, 30.4, 2.0), (40.6, 70.2, 8.0), (75.5, 75.5, 1.0)]


def _frames(tmp_path, n=12, size=96, seed=3):
    """n registered frames (3, size, size) of one sky, seeing 2.0-3.6 px, sky noise 1e-3; a satellite in frame 3."""
    rng = np.random.default_rng(seed)
    paths, fw = {}, {}
    for k in range(1, n + 1):
        f = 2.0 + 1.6 * (k - 1) / (n - 1)
        img = np.full((3, size, size), 0.01)
        for x, y, fl in STARS:
            img += _gauss(size, x, y, f, fl)[None] * np.array([1.0, 0.8, 0.6])[:, None, None]
        img += rng.normal(0, 1e-3, img.shape)
        if k == 3:
            img[:, 50:52, 5:90] += 0.05                       # a satellite trail, 50 sigma, in this frame only
        p = tmp_path / f"r_x_{k:05d}.fit"
        fits.writeto(p, img.astype(np.float32))
        paths[k], fw[k] = str(p), f
    return paths, fw


def test_compare_warp_clips_the_trail_and_keeps_every_star(tmp_path, monkeypatch):
    paths, fw = _frames(tmp_path)
    monkeypatch.setattr(photonorm, "_placements", lambda seq: ({k: (0, 0, 96, 96) for k in paths}, (96, 96)))
    rep = compare_warp.run("unused.seq", paths, fw, write=True)
    assert rep["applied"] and rep["transient_footprints"] >= 1
    d3 = fits.getdata(paths[3])
    assert (d3[:, 50:52, 10:85] == 0).all()                   # the trail is no data now (Siril's stack ignores 0)
    for k, p in paths.items():
        d = fits.getdata(p)
        for x, y, _ in STARS:                                  # no star pixel was taken from any frame, whatever its seeing
            assert (d[:, int(y) - 3:int(y) + 4, int(x) - 3:int(x) + 4] != 0).all(), (k, x, y)
    # the linear mean of the frames' valid pixels keeps each star's light (no per-pixel clipping)
    cube = np.array([fits.getdata(p) for p in paths.values()], dtype=np.float64)
    cube[cube == 0] = np.nan
    mean = np.nanmean(cube, 0)
    for x, y, fl in STARS:
        yy, xx = np.mgrid[:96, :96]
        ap = np.hypot(xx - x, yy - y) <= 8
        got = (mean[1][ap] - 0.01).sum()
        assert got == pytest.approx(0.8 * fl, rel=0.02)
    assert rep["rejection_map"].shape == (96, 96) and rep["rejection_map"][51, 40] > 0


def test_compare_warp_epoch_threshold_matches_the_paper():
    # PDR2 4.3: N = 3-4 -> 1, N = 5 -> 2, N > 5 -> 2 + 0.03 N (LSST maxNumEpochs 2, maxFractionEpochsHigh 0.03, ...Low 0.4)
    assert [compare_warp.max_epochs(n) for n in (2, 3, 4, 5)] == [0, 1, 1, 2]
    assert compare_warp.max_epochs(100) == 5 and compare_warp.max_epochs(200) == 8


def _cfa_frames(tmp_path, move: bool, n=16, size=64, seed=5):
    rng = np.random.default_rng(seed)
    warm = [(10, 13), (40, 41), (50, 22)]
    paths, Hs = [], []
    for k in range(n):
        dx = 3.0 * k if move else 0.0
        img = np.full((size, size), 0.02) + rng.normal(0, 1e-3, (size, size))
        img += _gauss(size, 30 + dx % 20, 30, 2.6, 0.05)       # a star the sky carries across the sensor (or not)
        for y, x in warm:
            img[y, x] += 0.01                                   # 10 sigma, every frame
        p = tmp_path / f"pp_{k:05d}.fit"
        fits.writeto(p, img.astype(np.float32))
        paths.append(str(p))
        Hs.append([1, 0, dx, 0, 1, 0, 0, 0, 1])
    return paths, Hs, warm


def test_defect_map_finds_fixed_warm_pixels_and_spares_moving_stars(tmp_path):
    paths, Hs, warm = _cfa_frames(tmp_path, move=True)
    m, rep = defects.find(paths, Hs, 2.6)
    for y, x in warm:
        assert m[y, x] == 1
    assert rep["hot"] == len(warm) and rep["unjudged_fraction"] == 0.0
    lst = tmp_path / "d.lst"
    assert defects.write_list(m, str(lst)) == len(warm)
    lines = lst.read_text().split("\n")
    assert f"P {warm[0][1]} {64 - 1 - warm[0][0]} H" in lines         # Siril's y counts from the array's last row


def test_defect_map_judges_nothing_where_the_sky_never_moved(tmp_path):
    paths, Hs, warm = _cfa_frames(tmp_path, move=False)
    m, rep = defects.find(paths, Hs, 2.6)
    assert not m.any() and rep["unjudged_fraction"] == 1.0           # a star could sit on one pixel all night


def _add(paths, y, x, v):
    for p in paths:
        a = fits.getdata(p).copy()
        a[y, x] += v
        fits.writeto(p, a, overwrite=True)


def _sessions(tmp_path, *spec):
    """Sessions of (frames, moving sky): (paths, Hs, unit of each frame, paths per session)."""
    P, H, U, per = [], [], [], []
    for k, (n, move) in enumerate(spec):
        d = tmp_path / f"s{k}"
        d.mkdir()
        p, h, _ = _cfa_frames(d, move=move, n=n, seed=5 + k)
        P += p
        H += h
        U += [k] * n
        per.append(p)
    return P, H, U, per


def test_defect_map_finds_pixels_that_went_warm_after_the_first_sessions(tmp_path):
    # IC 1805, 2026-12-27: pixels normal in 451 of 837 subs and hot in every later one were never warm in half of all subs
    P, H, U, per = _sessions(tmp_path, (20, True), (12, True))
    _add(per[1], 12, 50, 0.1)
    m, rep = defects.find_units(P, H, 2.6, U)
    assert m[1][12, 50] == 1 and m[0][12, 50] == 0                    # corrected since it is a defect, its light kept before that
    assert m[0][10, 13] == m[1][10, 13] == 1
    assert [r["hot"] for r in rep["units"]] == [3, 4] and rep["hot"] == 4


def test_defect_map_short_or_still_sessions_need_a_defect_proven_elsewhere(tmp_path):
    P, H, U, per = _sessions(tmp_path, (12, True), (12, False), (2, True))
    _add(per[1] + per[2], 20, 52, 0.1)                                # only in sessions that cannot tell it from a star
    m, rep = defects.find_units(P, H, 2.6, U)
    for k in range(3):
        assert m[k][10, 13] == 1 and m[k][20, 52] == 0
    assert not m[1][28:33, 28:33].any()                               # the star that stood still
    assert [r["unjudged_fraction"] for r in rep["units"]] == [0.0, 1.0, 1.0]


def test_defect_map_many_short_sessions_are_judged_together(tmp_path):
    P, H, U, per = _sessions(tmp_path, *[(16, True)])
    U = [i // 4 for i in range(16)]
    m, rep = defects.find_units(P, H, 2.6, U)
    assert all(m[k][y, x] == 1 for k in range(4) for y, x in [(10, 13), (40, 41), (50, 22)])


def test_imagemm_cosmetic_method_mapping():
    f = imagemm_stage.cosmetic_method
    assert f(None) == f(True) == f("compare_warp") == "compare_warp"
    assert f("siril") == f("find_cosme") == "siril"
    assert f(False) == f("off") == f("false") == "off"


def test_calibrate_script_dark_optimisation(tmp_path):
    u = workflow.Unit(index=0, dir=str(tmp_path), frames=[], masters={"dark": "/m/d.fit", "bias": "/m/b.fit", "flat": "/m/f.fit"})
    s = workflow.calibrate_script(u, debayer=False)
    assert "-bias=" not in s and "-opt" not in s                       # bias never with a dark unless optimising
    u.dark_opt = True
    s = workflow.calibrate_script(u, debayer=False)
    assert '-bias=/m/b.fit' in s and '-dark=/m/d.fit' in s and " -opt " in s


def test_dark_optimisation_refuses_a_bias_above_the_dark(tmp_path):
    from sirilpipe.session import Session
    b, d = tmp_path / "b.fit", tmp_path / "d.fit"
    fits.writeto(b, np.full((16, 16), 200.0, np.float32))
    fits.writeto(d, np.full((16, 16), 190.0, np.float32))
    s = Session.__new__(Session)
    u = workflow.Unit(index=0, dir=str(tmp_path), frames=[])
    assert s._bias_fits_dark(str(b), str(d), u) is False and "above the dark" in u.dark_opt_refused
    fits.writeto(d, np.full((16, 16), 230.0, np.float32), overwrite=True)
    assert s._bias_fits_dark(str(b), str(d), workflow.Unit(index=0, dir=str(tmp_path), frames=[])) is True


def test_compare_warp_keeps_a_frames_odd_psf_but_not_a_trail_through_a_star(tmp_path, monkeypatch):
    # two frames with stars elongated along x (wind, roundness 0.8): their residuals light up pixels no other frame does - inside the star's
    # compact template source, so they stay (LSST doPreserveContainedBySource); a trail crossing a star in another frame goes
    rng = np.random.default_rng(9)
    size, paths, fw = 96, {}, {}
    yy, xx = np.mgrid[:size, :size]
    for k in range(1, 13):
        img = np.full((3, size, size), 0.01)
        sx = 1.1 / 0.8 if k in (5, 9) else 1.1                   # roundness 0.8: at the frame selection's limit (0.79)
        for x, y, fl in STARS:
            g = np.exp(-((xx - x) ** 2 / (2 * sx * sx) + (yy - y) ** 2 / (2 * 1.1 ** 2)))
            img += (fl * g / g.sum())[None]
        img += rng.normal(0, 1e-3, img.shape)
        if k == 7:
            img[:, 69:71, :] += 0.05                              # a trail through the star at (40.6, 70.2)
        p = tmp_path / f"r_y_{k:05d}.fit"
        fits.writeto(p, img.astype(np.float32))
        paths[k], fw[k] = str(p), 2.6 if k not in (5, 9) else 2.9
    monkeypatch.setattr(photonorm, "_placements", lambda seq: ({k: (0, 0, size, size) for k in paths}, (size, size)))
    rep = compare_warp.run("unused.seq", paths, fw, write=True)
    for k in (5, 9):
        d = fits.getdata(paths[k])
        for x, y, _ in STARS:
            assert (d[:, int(y) - 2:int(y) + 3, int(x) - 4:int(x) + 5] != 0).all(), (k, x, y)
    d7 = fits.getdata(paths[7])
    assert (d7[:, 69:71, 5:90] == 0).all()                       # the whole trail, through the star too
    assert rep["kept_inside_compact_sources"] >= 1
