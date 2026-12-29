"""Dark pattern scaling (darkscale), per-channel alignment (chanalign) and the linear Ha leak (haleak)."""
import json
import os

import numpy as np
import pytest
from astropy.io import fits

from sirilpipe import chanalign, darkscale, haleak, post, pro, workflow
from sirilpipe.imagemm_stage import read_seq
from sirilpipe.session import Session


# --------------------------------------------------------------------------- dark scaling
def _dark_case(tmp_path, k, n=12, shape=(240, 320), pattern=12.0):
    rng = np.random.default_rng(3)
    y = np.linspace(0, 1, shape[0])[:, None]
    pat = rng.gamma(0.6, pattern, shape) - 0.6 * pattern
    pat[40, 60] = 4000.0                                                    # a hot pixel
    dark = tmp_path / "dark.fits"
    fits.writeto(dark, np.clip(np.round(500 + 30 * y + pat), 0, 65535).astype(np.uint16))
    subs = []
    for i in range(n):
        a = 900 + 50 * y + k * pat + rng.normal(0, 15, shape)
        p = tmp_path / f"l{i:03d}.fits"
        fits.writeto(p, np.clip(np.round(a), 0, 65535).astype(np.uint16))
        subs.append(str(p))
    return str(dark), subs


def test_dark_scaling_finds_the_lights_share_of_the_pattern(tmp_path):
    dark, subs = _dark_case(tmp_path, 0.4)
    before = open(dark, "rb").read()
    path, rep = darkscale.scaled_master(dark, subs, str(tmp_path / "calib"))
    assert rep["applied"] and rep["k"] == pytest.approx(0.4, abs=0.04)
    assert rep["left_adu"]["scaled"] < rep["left_adu"]["as_is"] and rep["left_adu"]["scaled"] < rep["left_adu"]["no_dark"]
    assert path != dark and open(dark, "rb").read() == before                # the user's master is never written
    new, old = fits.getdata(path) * 65535.0, fits.getdata(dark).astype(float)
    assert fits.getheader(path)["BITPIX"] == -32
    assert np.median(new) == pytest.approx(np.median(old), abs=2.0)          # the level stays
    assert new[40, 60] - np.median(new) > 20 * np.std(new[100:140, 100:140])  # and -cc=dark still sees the hot pixel
    # asked again: nothing measured or written anew, the master keeps the original's time (the registration's signature)
    t = os.stat(path)
    assert darkscale.scaled_master(dark, subs, str(tmp_path / "calib")) == (path, rep)
    assert os.stat(path).st_mtime_ns == t.st_mtime_ns and int(t.st_mtime) == int(os.stat(dark).st_mtime)


def test_dark_scaling_scales_the_glow_with_the_pattern(tmp_path):
    """2026-12-26: the glow of a 39 C master, subtracted whole from 16 C lights, left its negative in every stack."""
    rng = np.random.default_rng(5)
    shape = (240, 320)
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    glow = 60.0 * np.exp(-((xx - 250) ** 2 + (yy - 60) ** 2) / (2 * 30.0 ** 2))
    pat = rng.gamma(0.6, 12.0, shape)
    fits.writeto(tmp_path / "dark.fits", np.round(500 + glow + pat).astype(np.uint16))
    subs = []
    for i in range(12):
        subs.append(str(tmp_path / f"l{i:03d}.fits"))
        fits.writeto(subs[-1], np.round(900 + 0.3 * (glow + pat) + rng.normal(0, 15, shape)).astype(np.uint16))
    path, rep = darkscale.scaled_master(str(tmp_path / "dark.fits"), subs, str(tmp_path / "calib"))
    left = np.mean([fits.getdata(p).astype(float) for p in subs], 0) - fits.getdata(path) * 65535.0
    on, off = np.median(left[50:70, 240:260]), np.median(left[150:230, 20:120])
    assert rep["k"] == pytest.approx(0.3, abs=0.04) and abs(on - off) < 3.0       # (60 ADU of glow: 42 too much with it whole)


def test_dark_scaling_leaves_a_dark_that_cannot_be_judged(tmp_path):
    dark, subs = _dark_case(tmp_path, 1.0, n=3)
    path, rep = darkscale.scaled_master(dark, subs, str(tmp_path / "calib"))
    assert path == dark and not rep["applied"] and "at least" in rep["why"]
    big = tmp_path / "big.fits"
    fits.writeto(big, np.full((100, 100), 500, np.uint16))
    rep = darkscale.measure(darkscale.read_adu(str(big)), subs * 2)
    assert not rep["applied"] and "100 x 100" in rep["why"]


def test_dark_scaling_never_loses_the_hot_pixels(tmp_path):
    dark, subs = _dark_case(tmp_path, 0.0)
    path, rep = darkscale.scaled_master(dark, subs, str(tmp_path / "calib"))
    assert rep["applied"] and rep["k"] == darkscale.K_MIN


def test_dark_scaling_param_and_report():
    f = Session._dark_scaling_param
    assert f({}) is None and f({"dark_scaling": False}) is False and f({"dark_scaling": "off"}) is False and f({"dark_scaling": True}) is True
    assert Session._dark_scaling_report([], False)["why"].endswith("off (setting)")
    u = workflow.Unit(index=0, dir="", frames=[type("F", (), {"exptime": 30.0, "gain": 60.0})()], masters={"dark": "d.fit"}, dark_opt=True)
    assert "dark_optimisation" in Session._dark_scaling_report([u], True)["units"][0]["why"]   # an explicit -opt wins
    u.dark_scale = {"applied": True, "k": 0.4}
    assert Session._dark_scaling_report([u], True)["applied"]


# --------------------------------------------------------------------------- channel alignment
def _mosaic(path, pattern, shift, shape=(600, 800), n=80, fwhm=4.0, seed=1):
    """A Bayer mosaic of stars whose R / B images lie ``shift`` (dx, dy in array pixels) off the green ones."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float32)
    gx, gy = np.meshgrid(np.arange(60, shape[1] - 50, 70), np.arange(60, shape[0] - 50, 70))
    st = np.stack([gx.ravel(), gy.ravel()], 1)[:n] + rng.uniform(-3, 3, (min(n, gx.size), 2))
    amp = rng.uniform(0.02, 0.1, len(st))
    m = chanalign.colour_masks(shape, pattern)
    img = np.full(shape, 0.01, np.float32)
    s2 = 2 * (fwhm / 2.3548) ** 2
    for c in "RGB":
        dx, dy = shift.get(c, (0, 0))
        for (x, y), a in zip(st, amp):
            y0, x0 = int(y) - 14, int(x) - 14
            sl = np.s_[y0:y0 + 29, x0:x0 + 29]
            img[sl] += np.where(m[c][sl], a * np.exp(-((xx[sl] - x - dx) ** 2 + (yy[sl] - y - dy) ** 2) / s2), 0)
    img += rng.normal(0, 3e-4, shape).astype(np.float32)
    fits.writeto(path, img, overwrite=True)
    return str(path)


@pytest.mark.parametrize("pattern", ["RGGB", "GRBG"])
def test_channel_shift_is_measured_on_the_mosaic(tmp_path, pattern):
    p = _mosaic(tmp_path / "a.fit", pattern, {"R": (0.30, -0.20), "B": (-0.10, 0.15)})
    m = chanalign.measure_sub(p, pattern, 4.0)
    assert np.allclose(m["R"][0], (0.30, -0.20), atol=0.03) and np.allclose(m["B"][0], (-0.10, 0.15), atol=0.03)


def test_channel_shifts_follow_the_session_and_ignore_a_bad_sub():
    at = np.arange(30.0)
    v = np.stack([0.01 * at, -0.005 * at], 1)
    v[12] = (3.0, 3.0)
    s, e = chanalign.smooth(at, v, np.full(30, 0.02), at)
    assert np.abs(s - np.stack([0.01 * at, -0.005 * at], 1)).max() < 0.03 and e.max() <= 0.02
    # poor measurements: more of the neighbours are averaged
    _, e = chanalign.smooth(at, v, np.full(30, 0.08), at)
    assert e.max() <= 0.025


def test_channels_already_aligned_or_unmeasurable_are_left_alone(tmp_path):
    subs = [{"num": i + 1, "unit": 0, "fwhm": 4.0, "path": _mosaic(tmp_path / f"{i}.fit", "RGGB", {}, seed=i)} for i in range(3)]
    m = chanalign.measure(subs, "RGGB")
    assert not m["applied"] and "within" in m["why"]
    blank = [{"num": 1, "unit": 0, "fwhm": 4.0, "path": _mosaic(tmp_path / "e.fit", "RGGB", {}, n=2)}] * 4
    m = chanalign.measure(blank, "RGGB")
    assert not m["applied"] and "stars" in m["why"] and m["shifts"] == {}


def test_channel_sequence_keeps_an_unshifted_copy_of_the_reference(tmp_path):
    f = tmp_path / "pp_light_.seq"
    f.write_text("S 'pp_light_' 1 3 3 5 1 6 0 0 0\nL 1\nI 1 1\nI 2 1\nI 3 1\n"
                 + "".join(f"R0 3 3 0.9 0 0.001 100 H 1 0 {t} 0 1 {-t} 0 0 1\n" for t in (5, 0, 7)))
    lines = chanalign.channel_lines(read_seq(str(f)), {1: {"R": [0.3, -0.2]}, 2: {"R": [0.3, -0.2]}, 3: {"R": [0.3, -0.2]}}, "R", [1, 2, 3], 2, "chal", 4)
    (tmp_path / "chal_.seq").write_text("\n".join(lines) + "\n")
    q = read_seq(str(tmp_path / "chal_.seq"))
    assert q["nums"] == [1, 2, 3, 4] and q["nums"][int(q["S"][6])] == 4
    H = [[float(x) for x in ln.split(" H ")[1].split()] for ln in q["R"][0]]
    assert H[1][2] == pytest.approx(-0.3) and H[1][5] == pytest.approx(-0.2)     # the reference's own R moves too (rows run against Siril's y)
    assert H[3] == [1, 0, 0, 0, 1, 0, 0, 0, 1]


def test_paste_keeps_no_data_where_the_channel_frame_ends(tmp_path):
    a, b = str(tmp_path / "a.fit"), str(tmp_path / "b.fit")
    fits.writeto(a, np.ones((3, 6, 8), np.float32))
    fits.writeto(b, np.full((3, 6, 8), 2.0, np.float32))
    chanalign._paste(a, b, 0, (1, 0))
    d = fits.getdata(a)
    assert (d[0, :, 0] == 0).all() and (d[0, :, 1:] == 2).all() and (d[1:] == 1).all()


# --------------------------------------------------------------------------- Ha leak
@pytest.fixture
def spcc_db(tmp_path, monkeypatch):
    db = tmp_path / ".local" / "share" / "siril-spcc-database"
    wl = list(range(400, 701, 10))

    def put(folder, name, entries):
        (db / folder).mkdir(parents=True, exist_ok=True)
        (db / folder / name).write_text(json.dumps(entries))
    curve = lambda hi, lo: [hi if (w >= 600) else lo for w in wl]                # noqa: E731
    put("osc_sensors", "s.json", [{"model": "Cam", "channel": c, "wavelength": {"value": wl, "units": "nm"}, "values": {"value": v}}
                                  for c, v in (("RED", curve(1.0, 0.0)), ("GREEN", curve(0.2, 0.8)), ("BLUE", curve(0.1, 0.9)))])
    put("wb_refs", "w.json", [{"name": "Flat", "wavelength": {"value": wl, "units": "nm"}, "values": {"value": [1.0 / w for w in wl]}}])   # flat in photons
    monkeypatch.setenv("HOME", str(tmp_path))
    haleak._curves.cache_clear()
    yield ["-oscsensor=Cam", "-whiteref=Flat", "-narrowband", "-rwl=656.28", "-rbw=20", "-gwl=500.70", "-gbw=20", "-bwl=500.70", "-bbw=20"]
    haleak._curves.cache_clear()


def test_leak_is_the_sensor_s_ha_response_on_the_white_reference_scale(spcc_db):
    m = haleak.predict(spcc_db)
    # white in R = 1 band x 1.0; in G = 0.2 + 0.8, in B = 0.1 + 0.9: all 1
    assert m["g"] == pytest.approx(0.2, abs=0.01) and m["b"] == pytest.approx(0.1, abs=0.01)
    with pytest.raises(ValueError, match="sensor"):
        haleak.predict(["-oscsensor=Other", "-whiteref=Flat"])
    assert "SPCC" in haleak.of_restore({"spcc": {"failed": "x"}})["why"] and haleak.of_restore({"spcc": {"args": spcc_db}})["g"] == m["g"]


def test_leak_removal_keeps_the_sky_and_the_oiii():
    ha, o = np.zeros((20, 20), np.float32), np.zeros((20, 20), np.float32)
    ha[5:10], o[12:16] = 0.4, 0.1
    img = np.stack([0.01 + ha, 0.02 + o + 0.25 * ha, 0.03 + o + 0.15 * ha])
    out = haleak.remove(img, {"g": 0.25, "b": 0.15}, np.array([0.01, 0.02, 0.03]))
    assert np.allclose(out[0], img[0]) and np.allclose(out[1], 0.02 + o, atol=1e-6) and np.allclose(out[2], 0.03 + o, atol=1e-6)


@pytest.mark.parametrize("params,expected", [({"palette": "sho"}, True), ({"palette": "foraxx"}, True), ({"palette": "sho", "hubble_formula": "improved"}, False), ({"palette": "sho", "hubble_formula": "classic"}, True),
                                             ({"palette": "hoo_improved"}, False), ({"palette": "nbn"}, False), ({"palette": "natural"}, False)])
def test_leak_is_removed_for_our_own_recoloured_palettes_only(tmp_path, params, expected):
    fin = pro.Finisher(str(tmp_path), {}, {**post.DEFAULTS, **params}, True, external=False, keep_pictures=False, ha_leak={"g": 0.2, "b": 0.1})
    assert fin.leak_known() is expected
    assert pro.Finisher(str(tmp_path), {}, {**post.DEFAULTS, **params}, True, external=False, keep_pictures=False, ha_leak={"why": "no curves"}).leak_known() is False
    assert pro.Finisher(str(tmp_path), {}, {**post.DEFAULTS, **params}, False, external=False, keep_pictures=False, ha_leak={"g": 0.2, "b": 0.1}).leak_known() is False


def test_the_stretched_formula_does_not_subtract_a_leak_already_removed(tmp_path):
    rng = np.random.default_rng(0)
    arr = np.clip(np.stack([0.1 + 0.5 * np.exp(-((np.mgrid[0:256, 0:256] - 128) ** 2).sum(0) / 3000.0)] * 3) * np.array([1, 0.6, 0.5])[:, None, None]
                  + rng.normal(0, 0.01, (3, 256, 256)), 0, 1).astype(np.float32)
    said = {}
    for removed in (True, False):
        fin = pro.Finisher(str(tmp_path), {}, dict(post.DEFAULTS), True, external=False, keep_pictures=False)
        fin.leak_removed = removed
        fin._normalise_oiii(arr, 1.0)
        said[removed] = fin.records[-1]
    assert "G+B-0*" in said[True]["commands"][0] and "linear" in said[True]["params"]["ha_leak"] and "G+B-0.3*" in said[False]["commands"][0]


def test_apply_places_every_part_of_the_sequence_by_the_reference(tmp_path, monkeypatch):
    """Siril counts a registered sequence's positions from the corner of the box round its frames: a part of the sequence has its own corner.  Taken
    as they are, the red and blue of every part after the first landed tens of pixels off (C 31 Seestar, 2026-12-24: factors of 24)."""
    monkeypatch.setattr(chanalign, "CHUNK", 1)
    at = {1: (0, 0), 2: (3, 2), 3: (5, 4)}                                      # where each frame lies (x, rows)
    sky = np.random.default_rng(0).random((40, 40)).astype(np.float32)

    def write(name, frames):                                                     # {number: the frame it shows}
        x0, top = min(at[f][0] for f in frames.values()), max(at[f][1] for f in frames.values())
        (tmp_path / f"{name}_.seq").write_text(
            f"S '{name}_' 1 {len(frames)} {len(frames)} 5 0 6 1 0 1\nL 3\n" + "".join(f"I {n} 1 12,10\n" for n in frames)
            + "".join(f"R1 3 3 0.9 0 0.001 100 H 1 0 {at[f][0] - x0} 0 1 {top - at[f][1]} 0 0 1\n" for f in frames.values()))
        for n, f in frames.items():
            x, y = at[f]
            fits.writeto(tmp_path / f"{name}_{n:05d}.fit", np.stack([sky[y:y + 10, x:x + 12]] * 3), overwrite=True)
    (tmp_path / "pp_.seq").write_text("S 'pp_' 1 3 3 5 1 6 0 0 0\nL 1\nI 1 1\nI 2 1\nI 3 1\n" + "R0 3 3 0.9 0 0.001 100 H 1 0 0 0 1 0 0 0 1\n" * 3)
    write("r_pp", {1: 1, 2: 2, 3: 3})

    class Runner:
        def run(self, script, stage, **kw):
            nums = [n for n in read_seq(str(tmp_path / "chal_.seq"))["nums"]]
            write("r_chal", {n: 2 if n == 4 else n for n in nums})
    chanalign.apply(Runner(), str(tmp_path), "pp", [1, 2, 3], 2, "-scale=1", {n: {"R": [0.3, 0], "B": [0, 0.3]} for n in (1, 2, 3)})
    for n, (x, y) in at.items():
        assert np.array_equal(fits.getdata(tmp_path / f"r_pp_{n:05d}.fit"), np.stack([sky[y:y + 10, x:x + 12]] * 3))


def test_apply_moves_the_drizzle_weights_with_the_pixels(tmp_path):
    """Siril's stack is the mean weighted by drizztmp's planes: a red plane with the weights of its old place stays there in the stack."""
    (tmp_path / "drizztmp").mkdir()
    reg = "".join("R0 3 3 0.9 0 0.001 100 H 1 0 0 0 1 0 0 0 1\n" for _ in range(2))
    (tmp_path / "pp_.seq").write_text("S 'pp_' 1 2 2 5 0 6 0 0 0\nL 1\nI 1 1\nI 2 1\n" + reg)

    def frames(name, nums, v):
        (tmp_path / f"{name}_.seq").write_text(f"S '{name}_' 1 {len(nums)} {len(nums)} 5 0 6 1 0 1\nL 3\n" + "".join(f"I {n} 1 8,6\n" for n in nums)
                                               + "".join("R1 3 3 0.9 0 0.001 100 H 1 0 0 0 1 6 0 0 1\n" for _ in nums))
        for n in nums:
            fits.writeto(tmp_path / f"{name}_{n:05d}.fit", np.full((3, 6, 8), v, np.float32), overwrite=True)
            fits.writeto(tmp_path / "drizztmp" / f"{name}_{n:05d}.fit", np.full((3, 6, 8), int(v * 10), np.uint8), overwrite=True)
    frames("r_pp", [1, 2], 1.0)

    class Runner:
        calls = 0

        def run(self, script, stage, **kw):
            Runner.calls += 1
            assert "seqapplyreg chal -scale=1" in script and os.path.islink(tmp_path / "chal_00003.fit")
            frames("r_chal", [1, 2, 3], 1.0 + Runner.calls)
    chanalign.apply(Runner(), str(tmp_path), "pp", [1, 2], 1, "-scale=1", {n: {"R": [0.3, 0], "B": [0, 0.3]} for n in (1, 2)})
    for n in (1, 2):
        assert [float(p.mean()) for p in fits.getdata(tmp_path / f"r_pp_{n:05d}.fit")] == [2.0, 1.0, 3.0]
        assert [int(p.mean()) for p in fits.getdata(tmp_path / "drizztmp" / f"r_pp_{n:05d}.fit")] == [20, 10, 30]
    assert not [f for f in os.listdir(tmp_path) + os.listdir(tmp_path / "drizztmp") if "chal" in f]
