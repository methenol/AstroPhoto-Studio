"""SII of a dual-band picture measured from a broadband stack (sirilpipe/sii.py)."""
import json

import cv2
import numpy as np
import pytest
from astropy.wcs import WCS

from sirilpipe import fitsio, haleak, post, pro, sii, skyref

OWN, BROAD = ["-oscsensor=Cam", "-whiteref=Flat", "-oscfilter=Dual"], ["-oscsensor=Cam", "-whiteref=Flat", "-oscfilter=UVIR"]
SCALE = 3.0                                       # the broadband stack's exposure over the dual-band one's


@pytest.fixture
def spcc(tmp_path, monkeypatch):
    wl = list(range(380, 721, 1))
    db = tmp_path / "home" / ".local" / "share" / "siril-spcc-database"

    def put(folder, entries):
        (db / folder).mkdir(parents=True, exist_ok=True)
        (db / folder / "x.json").write_text(json.dumps(entries))
    entry = lambda key, name, v, **k: {key: name, "wavelength": {"value": wl, "units": "nm"}, "values": {"value": v}, **k}     # noqa: E731
    put("osc_sensors", [entry("model", "Cam", [1.0 if w >= 590 else 0.03 for w in wl], channel="RED"),
                        entry("model", "Cam", [0.2 if w >= 590 else 0.8 if w > 495 else 0.6 for w in wl], channel="GREEN"),
                        entry("model", "Cam", [0.08 if w >= 590 else 0.4 if w > 495 else 0.7 for w in wl], channel="BLUE")])
    put("osc_filters", [entry("name", "UVIR", [1.0 if 395 <= w <= 705 else 0.0 for w in wl]),
                        entry("name", "Dual", [1.0 if 478 <= w <= 508 or 645 <= w <= 668 else 0.0 for w in wl])])
    put("wb_refs", [entry("name", "Flat", [1.0 / w for w in wl])])
    monkeypatch.setenv("HOME", str(tmp_path / "home"))

    def offline(*_a, **_k):
        raise OSError("no network")
    monkeypatch.setattr(skyref, "fetch", offline)                     # (the tests that want the sky survey bring their own)
    haleak._curves.cache_clear()
    yield
    haleak._curves.cache_clear()


def _wcs(shape, px):
    w = WCS(naxis=2)
    w.wcs.ctype, w.wcs.crval, w.wcs.cdelt = ["RA---TAN", "DEC--TAN"], [42.0, 60.0], [-px / 3600, px / 3600]
    w.wcs.crpix = [shape[1] / 2 + 0.5, shape[0] / 2 + 0.5]
    return w


def _sky(shape, px):
    """The nebula's lines and the stars at the pixels of a stack with ``px`` arcsec pixels; surface brightness per 4 arcsec^2."""
    y, x = np.mgrid[0:shape[0], 0:shape[1]].astype(float)
    X, Y = (x - (shape[1] - 1) / 2) * px, (y - (shape[0] - 1) / 2) * px
    blob = lambda cx, cy, s: np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2 * s * s))        # noqa: E731
    area = (px / 2.0) ** 2
    # (SII: 0.15 x Ha as everywhere in a nebula, and a front)
    lines = {"Ha": 0.05 * blob(0, 0, 120), "SII": 0.0075 * blob(0, 0, 120) + 0.02 * blob(90, 40, 30), "OIII": 0.02 * blob(-80, 0, 70)}
    rng = np.random.default_rng(4)
    stars = np.zeros((3,) + shape)
    for cx, cy, f, c in zip(rng.uniform(-420, 420, 90), rng.uniform(-420, 420, 90), rng.uniform(0.5, 3, 90), rng.normal(0, 0.25, 90)):
        p = np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2 * 2.2 ** 2)) * (px ** 2) / (2 * np.pi * 2.2 ** 2)
        stars += f * np.array([np.exp(-c / 2), 1.0, np.exp(c / 2)])[:, None, None] * p
    return {k: v * area for k, v in lines.items()}, 0.01 * blob(40, -90, 80) * area, stars


def _stack(d, filt, args, shape, px, scale, telescope="S50 Pro_1", dual=False):
    lines, cont, stars = _sky(shape, px)
    unit = haleak.response(BROAD, {656.28: 1.0})[0]
    img = sum(haleak.response(args, sii.LINES[k])[:, None, None] / unit * v for k, v in lines.items()) + cont
    img = img + haleak.response(args, {nm: v * 10 ** (-0.4 * a * sii.DUST_AV) for nm, (v, a) in sii.WITH_HA.items()})[:, None, None] / unit * lines["Ha"]
    rng = np.random.default_rng(1 + dual)
    starless = (scale * img + 0.01 + rng.normal(0, 1e-4, (3,) + shape)).astype(np.float32)
    h = _wcs(shape, px).to_header()
    h["TELESCOP"] = telescope
    d.mkdir(parents=True)
    fitsio.write_rgb(str(d / "starless.fits"), starless, h)
    fitsio.write_rgb(str(d / "linear.fits"), starless + (0.1 * scale * stars).astype(np.float32), h)
    fitsio.write_rgb(str(d / "stack.fits"), (starless + (0.1 * scale * stars).astype(np.float32)) / np.array([2.0, 1.0, 1.5], np.float32)[:, None, None], h)
    (d / "stack_meta.json").write_text(json.dumps({"filter": filt, "is_dualband": dual, "fwhm_px": 5.2 / px, "n_frames": 9, "total_exposure": 540 * scale}))
    (d / "restore_meta.json").write_text(json.dumps({"spcc": {"args": args}}))
    return lines


@pytest.fixture
def pair(tmp_path, spcc):
    out = tmp_path / "out"
    truth = _stack(out / "dual", "LP", OWN, (512, 480), 2.0, 1.0, dual=True)
    _stack(out / "broad", "IRCUT", BROAD, (520, 500), 2.0, SCALE)
    _stack(out / "coarse", "IRCUT", BROAD, (300, 290), 3.5, SCALE)
    _stack(out / "s30", "IRCUT", BROAD, (520, 500), 2.0, SCALE, telescope="S30 Pro_2")
    return out, truth


@pytest.mark.parametrize("name", ["broad", "coarse"])
def test_sii_is_recovered_and_ha_is_not_in_it(pair, name):
    out, truth = pair
    m = sii.measure(str(out / "dual"), name)
    assert m["info"]["star_scale"]["k"] == pytest.approx(SCALE, rel=0.03) and m["covered"].mean() > 0.99
    json.dumps(m["info"])                                             # (it goes into the export's settings file)
    s = (slice(40, -40),) * 2
    A = np.stack([truth[k][s].ravel() for k in ("SII", "Ha", "OIII")] + [np.ones(truth["SII"][s].size)], 1)
    c = np.linalg.lstsq(A, m["sii"][s].ravel(), rcond=None)[0]
    assert 0.5 < c[0] < 1.1 and abs(c[1]) < 0.2 and abs(c[2]) < 0.1, c      # (what is as broad as the sky's own gradients follows Ha, by design)
    at = lambda plane: np.corrcoef(plane[s].ravel(), truth["SII"][s].ravel())[0, 1]                     # noqa: E731
    assert 1 - at(m["sii"]) < 0.2 * (1 - at(truth["Ha"])), (at(m["sii"]), at(truth["Ha"]))


def _survey(monkeypatch, truth, coverage=1.0):
    """The sky survey: the true SII in units of its own, with its own noise and star residues, on the cells asked for."""
    calls = []

    def fetch(_wcs, shape, n, _timeout, maps):
        assert maps == skyref.SII
        calls.append(1)
        h, w = -(-shape[0] // n), -(-shape[1] // n)
        a = cv2.resize(truth["SII"].astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) * 700.0
        rng = np.random.default_rng(8)
        a += rng.normal(0, 0.02 * a.max(), a.shape).astype(np.float32)
        a[rng.integers(0, h, 30), rng.integers(0, w, 30)] += a.max()
        a[:, :int(round((1.0 - coverage) * w))] = np.nan
        return a[..., None], "test"
    monkeypatch.setattr(skyref, "fetch", fetch)
    monkeypatch.setattr(skyref, "bright_stars", lambda *a, **k: [])
    return calls


def _nights_that_do_not_match(out):
    """The broadband red 3.5 % too bright for the other stack, as measured on C 49, and a glow over its frame."""
    d = out / "broad"
    for f in ("stack.fits", "starless.fits", "linear.fits"):
        a, h = fitsio.read_rgb(str(d / f))
        y, x = np.mgrid[:a.shape[1], :a.shape[2]] / float(max(a.shape[1:])) - 0.5
        a[0] *= 1.035
        if f == "stack.fits":
            a[0] += (0.004 * (x + 1.5 * x * y)).astype(np.float32)
        fitsio.write_rgb(str(d / f), a.astype(np.float32), h)


def test_the_sky_survey_says_what_the_two_filters_cannot(pair, monkeypatch):
    """C 49 2026-12-29: Ha left in the SII by the scale between the stacks, a glow, and departures held down by the noise: a violet core, brown rims."""
    out, truth = pair
    _nights_that_do_not_match(out)
    s = (slice(40, -40),) * 2

    def error(m):
        a, b = (cv2.GaussianBlur(p[s].astype(np.float64), (0, 0), 6.0).ravel() for p in (m["sii"], truth["SII"]))
        a, b = a - a.mean(), b - b.mean()
        return float(np.std(a * (a @ b) / (a @ a) - b) / np.std(b))
    alone = sii.measure(str(out / "dual"), "broad")
    assert "no network" in alone["info"]["survey"]                    # (said, not silent)
    calls = _survey(monkeypatch, truth)
    m = sii.measure(str(out / "dual"), "broad")
    json.dumps(m["info"])
    assert m["info"]["survey"]["name"] == skyref.NAME and m["info"]["survey"]["sigma"] > 3 and m["info"]["survey"]["ha_left"] > 0.01
    assert error(m) < 0.15 and error(m) < 0.8 * error(alone), (error(m), error(alone))
    sii.measure(str(out / "dual"), "broad")
    assert len(calls) == 1 and (out / "dual" / "skyref_sii.npz").exists()


def test_the_surveys_sky_does_not_tint_the_empty_sky():
    """C 49 2026-12-29: faint SII in half of the survey's sky, where the picture has no Ha, failed the sky colour gate.  The rims keep theirs."""
    y, x = np.mgrid[:160, :160] - 80.0
    r = np.hypot(x, y)
    ha = np.exp(-(r / 32.0) ** 4)
    true = 0.02 * ha * np.clip(r / 22.0, 0.4, 1.8)                     # little SII in the middle, much on the rim
    s = true + 0.01 * ha + np.random.default_rng(3).normal(0, 0.004, ha.shape)         # noise, and Ha left in it
    survey = 500.0 * (true + 0.002 * (y > 0))
    k, _e, dep, _share, fit = sii.combine(s, ha, np.ones(ha.shape, bool), np.stack([ha, 0.2 * ha]), survey)
    assert fit["survey"]["sigma"] > 3
    got = k * ha + dep
    core, rim = r < 10, (r > 30) & (r < 36)
    assert (got[rim].sum() / ha[rim].sum()) / (got[core].sum() / ha[core].sum()) > 2.5                 # (true: 3.6)
    sky = r > 55
    assert abs(np.median(got[sky & (y > 10)]) - np.median(got[sky & (y < -10)])) < 0.0004


def test_a_field_the_survey_does_not_cover_is_measured_without_it(pair, monkeypatch):
    out, truth = pair
    _survey(monkeypatch, truth, coverage=0.7)
    m = sii.measure(str(out / "dual"), "broad")
    assert "covers 71 %" in m["info"]["survey"]


def test_an_sii_the_stacks_do_not_hold_is_not_taken_from_the_survey(pair, monkeypatch):
    """The survey anchors a measurement; it is not one: stacks without SII stay refused."""
    out, truth = pair
    _survey(monkeypatch, truth)
    monkeypatch.setattr(sii, "_anchor", lambda s, *a: (0.0, 1.0, 0.0, np.zeros_like(s)))
    monkeypatch.setattr(np, "tensordot", lambda row, cells, ax: np.random.default_rng(2).normal(0, 1e-3, cells.shape[1:]))
    with pytest.raises(sii.SiiError, match="no SII above its error"):
        sii.measure(str(out / "dual"), "broad")


def test_filters_that_pass_sii_alike_are_refused(pair):
    out, _ = pair
    f = out / "dual" / "restore_meta.json"
    f.write_text(json.dumps({"spcc": {"args": BROAD}}))
    with pytest.raises(sii.SiiError, match="do not tell SII"):
        sii.measure(str(out / "dual"), "broad")


def test_the_channel_gains_come_out_right_on_a_nebula(pair):
    """2026-12-27: stars measured with the nebula under them against a star layer without it gave 1.12 for a gain of 2."""
    out, _ = pair
    d = out / "dual"
    lin, h = fitsio.read_rgb(str(d / "linear.fits"))
    raw, _lit = sii._raw(str(d), lin, fitsio.read_rgb(str(d / "starless.fits"))[0], sii._wcs(h), 2.6)
    assert np.median(raw / lin, axis=(1, 2)) == pytest.approx([1.0, 1.0, 1.0], abs=0.005)


def test_no_sii_in_the_data_is_said(pair):
    """Two dual-band-like stacks hold no SII: the ratio is not above its error, and nothing is made up."""
    rng = np.random.default_rng(5)
    y, x = np.mgrid[0:120, 0:100]
    ha = np.exp(-((x - 50) ** 2 + (y - 60) ** 2) / 300.0)
    good = np.ones(ha.shape, bool)
    fit = sii.combine(rng.normal(0, 0.3, ha.shape), ha, good)
    assert not fit[4]["ratio"] > sii.SIGNIFICANT * fit[1]
    k, e, dep, *_ = sii.combine(0.3 * ha + rng.normal(0, 0.01, ha.shape), ha, good)
    assert k == pytest.approx(0.3, abs=0.02) and k > sii.SIGNIFICANT * e and np.abs(dep).max() < 0.03


def _cavity(noise):
    """A nebula that fills half the frame, its SII / Ha 0.2 in a broad cavity and 1.6 on the rim, under a sky gradient as strong as the SII."""
    rng = np.random.default_rng(7)
    y, x = np.mgrid[0:240, 0:160]
    r = np.hypot(x - 80, y - 120)
    ha = 1.0 / (1.0 + np.exp((r - 62) / 4.0))
    ratio = 0.1 * (0.2 + 1.4 / (1.0 + np.exp(-(r - 42) / 4.0)))
    sky = 0.05 * (x / 160.0) - 0.08 * (y / 240.0) ** 2 + 0.3
    return ratio * ha + sky + rng.normal(0, noise, ha.shape), ha, ratio * ha, r


def test_a_broad_cavity_keeps_its_own_sii():
    """2026-12-29, IC 1848 SHO: departures broader than an eighth of the frame followed Ha, the OIII cavity got the field's mean SII and came out purple."""
    s, ha, truth, r = _cavity(0.004)
    k, _e, dep, _share, fit = sii.combine(s, ha, np.ones(ha.shape, bool))
    got = k * ha + dep
    got = got - np.median(got[r > 85])
    cavity, rim = got[r < 25].mean() / ha[r < 25].mean(), got[(r > 48) & (r < 58)].mean() / ha[(r > 48) & (r < 58)].mean()
    assert fit["broad"] and cavity < 0.4 * rim, (cavity, rim, fit)
    assert np.abs(got - truth)[r < 85].mean() < 0.15 * truth.max()


def test_a_wide_hole_is_not_filled_with_the_frames_median():
    """2026-12-29, IC 1848: a star's hole in the cavity beside the rim got the frame's median, a hard-edged pink patch."""
    s, ha, truth, r = _cavity(0.004)
    y, x = np.mgrid[0:240, 0:160]
    good = np.hypot(x - 80, y - 120) > 24                             # the cluster in the middle of the cavity, where the OIII peaks
    k, _e, dep, _share, fit = sii.combine(s, ha, good, np.stack([ha, np.clip(1.0 - r / 42.0, 0, None) * ha]))
    got = k * ha + dep
    got -= np.median(got[r > 85])
    off, rim = np.abs(got - truth) / truth.max(), np.abs(np.diff(got, axis=1))[~good[:, 1:]].max() / truth.max()
    assert fit["broad"] and off[~good].mean() < 0.3 and rim < 0.2, (off[~good].mean(), rim)         # (0.17 and 0.03; with the median 0.57 and 0.89)


def _glow(size, seed):
    """Blobs broader than star haloes and as strong as faint SII, as two nights' haze leaves them."""
    a = cv2.GaussianBlur(np.random.default_rng(seed).normal(size=(240, 160)), (0, 0), 7.0)
    return size * a / a.std()


def test_faint_places_take_no_sii_from_a_glow():
    """2026-12-29, IC 1848 SHO: blobs of glow, far above the pixel noise, passed for SII where Ha is faint: purple patches, others with every IRCUT stack."""
    s, ha, truth, r = _cavity(0.004)
    guide, got = np.stack([ha, np.clip(1.0 - r / 42.0, 0, None) * ha]), []
    for seed in (1, 2):
        k, _e, dep, _share, fit = sii.combine(s + _glow(0.012, seed), ha, np.ones(ha.shape, bool), guide)
        assert fit["broad"] and not fit["glow"]
        got.append(k * ha + dep - np.median((k * ha + dep)[r > 85]))
    faint = r > 80
    for g in got:
        assert g[faint].std() < 0.25 * 0.012, g[faint].std()          # the glow is not in the faint places
        assert np.abs(g - truth)[r < 70].mean() < 0.15 * truth.max()  # and the nebula keeps its SII
    assert np.sqrt(((got[0] - got[1]) ** 2).mean()) < 0.6 * np.sqrt(((_glow(0.012, 1) - _glow(0.012, 2)) ** 2).mean())      # two stacks, one picture


def test_a_glow_that_outweighs_the_sii_is_said(pair, monkeypatch):
    """2026-12-29, IC 1848 with one night of broadband: over the nebula the SII came out below zero, its details above."""
    s, ha, _truth, _r = _cavity(0.002)
    _k, _e, _dep, _share, fit = sii.combine(s - 0.2 * cv2.GaussianBlur(ha, (0, 0), 16.0), ha, np.ones(ha.shape, bool), np.stack([ha, 0.3 * ha]))
    assert fit["glow"] and not fit["broad"]
    out, _ = pair
    whole = sii.combine
    monkeypatch.setattr(sii, "combine", lambda *a: (lambda v: v[:4] + ({**v[4], "glow": True},))(whole(*a)))
    with pytest.raises(sii.SiiError, match="a glow"):
        sii.measure(str(out / "dual"), "broad")


def test_the_blue_hydrogen_lines_are_not_sii(spcc):
    """2026-12-29, C 49: H-gamma passes the broadband filter only, as SII does, and was not in the model: 0.05 x Ha of SII that is none, a purple OIII core."""
    M = sii.design(BROAD, OWN)
    unit = haleak.response(BROAD, {656.28: 1.0})[0]
    gas = {656.28: 1.0, **{nm: v * 10 ** (-0.4 * a * sii.DUST_AV) for nm, (v, a) in sii.WITH_HA.items()}}
    seen = np.concatenate([haleak.response(a, gas) for a in (BROAD, OWN)]) / unit
    assert abs((np.linalg.pinv(M) @ seen)[1]) < 0.002
    assert sii.WITH_HA[486.13][0] == pytest.approx(1 / 2.86, abs=0.001) and sii.WITH_HA[434.05][0] == pytest.approx(0.468 / 2.86, abs=0.001)


def test_only_the_same_telescope_and_a_broadband_filter(pair):
    out, _ = pair
    names = [c["name"] for c in sii.candidates(str(out / "dual"))]
    assert sorted(names) == ["broad", "coarse"]
    with pytest.raises(sii.SiiError, match="another telescope"):
        sii.measure(str(out / "dual"), "s30")
    with pytest.raises(sii.SiiError, match="dual-band"):
        sii.measure(str(out / "broad"), "dual")
    for bad in ("../out/broad", "", ".."):
        with pytest.raises(sii.SiiError, match="not the name"):
            sii.measure(str(out / "dual"), bad)


def _finisher(tmp_path, source, **p):
    return pro.Finisher(str(tmp_path / "w"), {}, {**post.DEFAULTS, **post.EXTRA_DEFAULTS, "palette": "sho", **p}, True, external=False, keep_pictures=False, sii=source)


def test_the_palette_uses_the_measured_sii(pair, tmp_path):
    out, truth = pair
    lin = fitsio.read_rgb(str(out / "dual" / "starless.fits"))[0]
    arr = np.clip(0.1 + 0.8 * np.sqrt(np.clip((lin - 0.01) / 0.3, 0, 1)), 0, 1).astype(np.float32)
    src = sii.Source(str(out / "dual"))
    real, syn = _finisher(tmp_path, src, sii_stack="broad"), _finisher(tmp_path, src)
    a, b = real.colour(arr.copy()), syn.colour(arr.copy())
    r = next(x for x in real.records if x["step"] == "SII (measured)")
    assert r["status"] == "done" and not any(x["step"] == "SII (measured)" for x in syn.records)
    at = np.unravel_index(np.argmax(truth["SII"]), truth["SII"].shape)
    mirror = (at[0], arr.shape[2] - 1 - at[1])                         # as much Ha, no SII
    assert a[0][at] - a[0][mirror] > 0.1 and abs(b[0][at] - b[0][mirror]) < 0.03
    foraxx = _finisher(tmp_path, src, sii_stack="broad", palette="foraxx")
    assert not foraxx.wants_sii("foraxx")


def test_an_sii_that_cannot_be_measured_is_said_and_replaced_by_nothing(pair, tmp_path):
    out, _ = pair
    arr = np.clip(fitsio.read_rgb(str(out / "dual" / "starless.fits"))[0] * 3, 0, 1)
    fin = _finisher(tmp_path, sii.Source(str(out / "dual")), sii_stack="s30")
    got = fin.colour(arr.copy())
    r = next(x for x in fin.records if x["step"] == "SII (measured)")
    assert r["status"] == "failed" and "another telescope" in r["note"] and np.array_equal(got, arr)


def test_the_measured_sii_has_no_edges_of_its_own(pair, tmp_path):
    """2026-12-27, IC 1848: the median knee of the OIII normalisation cut hard-edged purple patches into a smooth SII."""
    out, _ = pair
    lin = fitsio.read_rgb(str(out / "dual" / "starless.fits"))[0]
    arr = np.clip(0.1 + 0.8 * np.sqrt(np.clip((lin - 0.01) / 0.3, 0, 1)), 0, 1).astype(np.float32)
    fin = _finisher(tmp_path, sii.Source(str(out / "dual")), sii_stack="broad")
    s = fin.measured_sii(arr[0])
    got = fin._palette_normalised(np.stack([arr[0]] * 3), "sho")[0]
    assert np.allclose(got, s, atol=1e-6)


class _Session:
    """A broadband session whose stages only leave their files."""

    def __init__(self, d, subs, filt="IRCUT"):
        from types import SimpleNamespace
        self.dir, self.subs, self.filt, self.ran, self.sp = str(d), subs, filt, [], None
        d.mkdir()
        self.fs = None
        self._ns = SimpleNamespace

    def _p(self, *n):
        import os
        return os.path.join(self.dir, *n)

    @property
    def meta(self):
        return sii._json(self._p("stack_meta.json"))

    def _write(self, name, v):
        with open(self._p(name), "w") as f:
            json.dump(v, f)

    def _load_rows(self):
        try:
            return json.load(open(self._p("frames.json")))
        except OSError:
            return None

    def scan(self, progress=None):
        self.fs = self._ns(frames=[self._ns(path=p) for p in self.subs], exposure_groups=[], is_dualband=self.filt == "LP", filter=self.filt)

    def run_analysis(self, sensitivity, progress, sp):
        self._write("frames.json", [{"path": p} for p in self.subs])

    def run_stack(self, sp, progress):
        self.ran.append("stack")
        self.sp = sp
        self._write("stack.fits", 1)
        self._write("stack_meta.json", {"n_total": len(self.subs)})

    def plate_solve(self, progress):
        pass

    def run_denoise(self, sp, progress, params):
        self.ran.append("restore")
        self._write("linear.fits", 1)
        self._write("restore_meta.json", {"spcc": {"args": ["x"]}})
        self._write("stack_meta.json", {k: v for k, v in self.meta.items() if k != "roi"})

    def train_star_remover(self, params, sp, progress):
        self.ran.append("stars")
        self._write("starless.fits", 1)


def test_the_broadband_stack_is_made_once_and_again_when_it_is_old(tmp_path):
    s = _Session(tmp_path / "b", ["a", "b"])
    sp = {"roi_crop_arcmin": 30, "sii_folders": ["b"], "star_remover": False, "autofinish": True, "scale": 1.0}
    assert sii.prepare(s, sp) == {"name": "b", "stages": ["stack", "restore", "stars"]} and s.ran == ["stack", "restore", "stars"]
    assert s.sp == {"scale": 1.0, "star_remover": True, "autofinish": False, "hypertune": False}      # whole, not finished
    assert sii.prepare(s, sp)["stages"] == []
    s.subs = ["a", "b", "c"]                                           # another night
    assert sii.prepare(s, sp)["stages"][0] == "stack" and sii.prepare(s, sp)["stages"] == []
    s._write("stack_meta.json", {**s.meta, "roi": {"percent": 40}})     # cropped in the web UI
    assert sii.prepare(s, sp)["stages"] == ["restore", "stars"]
    with pytest.raises(sii.SiiError, match="dual-band"):
        sii.prepare(_Session(tmp_path / "lp", ["a"], "LP"), sp)


def test_the_page_is_offered_the_stacks_that_fit(pair, monkeypatch):
    from types import SimpleNamespace

    from webui import server
    out, _ = pair
    monkeypatch.setattr(server, "get_session", lambda f: SimpleNamespace(dir=str(out / f)))
    assert {s["name"] for s in server.sii_stacks("dual")["stacks"]} == {"broad", "coarse"}
    assert server.sii_stacks("broad")["stacks"] == [] and server.sii_stacks("nothing")["stacks"] == []
