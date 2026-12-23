"""Photometric normalisation of registered frames (sirilpipe.photonorm)."""
from __future__ import annotations

import numpy as np
from astropy.io import fits

from sirilpipe import photonorm


def _star_field(h, w, rng, n=120):
    img = np.zeros((h, w), np.float64)
    yy, xx = np.mgrid[:h, :w]
    for _ in range(n):
        x, y = rng.uniform(20, w - 20), rng.uniform(20, h - 20)
        img += rng.uniform(0.02, 0.3) * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 1.5 ** 2))
    return img


def test_factors_follow_the_stars_not_the_sky(tmp_path):
    """Frames of one field with different transmission (per channel) and very different sky levels and noise: the
    factor is the transmission ratio, whatever the sky (Siril's addscale divides by the sky noise)."""
    rng = np.random.default_rng(1)
    h, w = 300, 260
    stars = _star_field(h, w, rng)
    trans = {1: (1.0, 1.0, 1.0), 2: (0.8, 0.75, 0.7), 3: (0.5, 0.55, 0.6)}
    sky = {1: 0.02, 2: 0.06, 3: 0.12}
    seq = ["S 'r_light_' 1 3 3 5 0 4 0 0 0", "L 3"]
    rows = []
    for k in (1, 2, 3):
        planes = [stars * trans[k][c] + sky[k] + rng.normal(0, 0.002 * (1 + 10 * sky[k]), (h, w)) for c in range(3)]
        a = np.clip(np.stack(planes).astype(np.float32), 1e-4, None)
        a[:, :, :3] = 0                                              # a strip without data
        fits.PrimaryHDU(a).writeto(tmp_path / f"r_light_{k:05d}.fit")
        seq.append(f"I {k} 1 {w},{h}")
        rows.append({"name": f"f{k}", "weight": 1.0 if k == 2 else 0.5})
    (tmp_path / "r_light_.seq").write_text("\n".join(seq) + "\n")
    (tmp_path / "light_.seq").write_text("\n".join(seq).replace("r_light_", "light_") + "\n")
    rep = photonorm.normalise_sequence(str(tmp_path), "light", rows, [0, 1, 2], [1, 2, 3], radius=4.0)
    assert rep["applied"], rep
    assert rep["reference_frame"] == "f2"                            # the best-weighted frame with data everywhere
    for k, name in ((1, "f1"), (3, "f3")):
        want = [trans[2][c] / trans[k][c] for c in range(3)]
        got = rep["factors"][name]
        assert np.allclose(got, want, rtol=0.03), (name, got, want)
    # applied in place: frame 3's stars now carry frame 2's transmission, its empty strip still empty
    a3 = fits.getdata(tmp_path / "r_light_00003.fit")
    assert (a3[:, :, :3] == 0).all()


def test_too_few_stars_is_not_applied(tmp_path):
    h, w = 100, 100
    seq = ["S 'r_light_' 1 2 2 5 0 4 0 0 0", "L 3"]
    for k in (1, 2):
        fits.PrimaryHDU(np.full((3, h, w), 0.1, np.float32) + np.random.default_rng(k).normal(0, 0.001, (3, h, w)).astype(np.float32)).writeto(tmp_path / f"r_light_{k:05d}.fit")
        seq.append(f"I {k} 1 {w},{h}")
    (tmp_path / "r_light_.seq").write_text("\n".join(seq) + "\n")
    before = fits.getdata(tmp_path / "r_light_00002.fit").copy()
    rep = photonorm.normalise_sequence(str(tmp_path), "light", [{"name": "a"}, {"name": "b"}], [0, 1], [1, 2], radius=4.0)
    assert not rep["applied"]
    assert np.array_equal(before, fits.getdata(tmp_path / "r_light_00002.fit"))


def test_a_bayer_lattice_frame_gets_its_factor(tmp_path):
    """The 1x Bayer drizzle's identity frame holds one colour per pixel (R / B in 25 % of the pixels): it must still be
    measured (M 81 2026-11-23: it had no factor and the whole stack fell back to addscale)."""
    rng = np.random.default_rng(3)
    h, w = 300, 260
    stars = _star_field(h, w, rng)
    seq = ["S 'r_light_' 1 3 3 5 0 4 0 0 0", "L 3"]
    rows = []
    for k, t in ((1, 1.0), (2, 1.0), (3, 0.6)):
        a = np.stack([stars * t + 0.05 + rng.normal(0, 0.001, (h, w)) for _ in range(3)]).astype(np.float32)
        if k == 3:                                                   # GRBG lattice: one colour per pixel
            m = np.zeros((3, h, w), bool)
            m[1, 0::2, 0::2] = m[1, 1::2, 1::2] = True
            m[0, 0::2, 1::2] = True
            m[2, 1::2, 0::2] = True
            a = np.where(m, a, 0).astype(np.float32)
        fits.PrimaryHDU(a).writeto(tmp_path / f"r_light_{k:05d}.fit")
        seq.append(f"I {k} 1 {w},{h}")
        rows.append({"name": f"f{k}", "weight": 1.0 if k == 1 else 0.5})
    (tmp_path / "r_light_.seq").write_text("\n".join(seq) + "\n")
    rep = photonorm.normalise_sequence(str(tmp_path), "light", rows, [0, 1, 2], [1, 2, 3], radius=4.0)
    assert rep["applied"], rep
    assert np.allclose(rep["factors"]["f3"], [1 / 0.6] * 3, rtol=0.05), rep["factors"]["f3"]


def test_scattered_empty_pixels_do_not_refuse_the_stars():
    """A dark-subtracted short sub holds single pixels at exactly 0; the border and real gaps still count."""
    rng = np.random.default_rng(5)
    img = 0.02 + _star_field(400, 500, rng) + rng.normal(0, 1e-4, (400, 500))
    img = np.stack([img] * 3).astype(np.float32)
    whole = len(photonorm.detect_stars(img, 4.0))
    img[:, rng.random((400, 500)) < 0.01] = 0.0
    assert whole > 20 and len(photonorm.detect_stars(img, 4.0)) > 0.5 * whole
    img[:, :200] = 0.0
    assert all(y > 200 for _x, y in photonorm.detect_stars(img, 4.0))


def _field(seed, hot, scale=1.0, sky_shift=(0, 0)):
    """A registered frame: the same 40 stars on the sky, and hot pixels where this frame's dither put them."""
    rng = np.random.default_rng(seed)
    img = rng.normal(0.02, 5e-4, (3, 400, 400)).astype(np.float32)
    y, x = np.mgrid[-6:7, -6:7]
    psf = np.exp(-(x ** 2 + y ** 2) / (2 * 1.4 ** 2))
    pos = [(40 + 50 * (i % 7), 40 + 50 * (i // 7)) for i in range(40)]
    for n, (sx, sy) in enumerate(pos):
        img[:, sy - 6:sy + 7, sx - 6:sx + 7] += (scale * (0.05 + 0.002 * n) * psf).astype(np.float32)
    for hx, hy in hot:
        img[1, hy:hy + 2, hx:hx + 2] += 0.3
    return img, pos


def test_a_star_is_what_several_frames_show_and_not_a_hot_pixel(monkeypatch):
    frames, places = {}, {}
    imgs = {}
    for k in range(1, 7):
        hot = [(65 + 50 * i + 3 * k, 65 + 50 * j + 4 * k) for i in range(6) for j in range(5)]      # walks with the dither
        imgs[str(k)], pos = _field(k, hot, scale=0.8 + 0.05 * k)
        frames[k], places[k] = str(k), (0, 0, 400, 400)
    monkeypatch.setattr(photonorm, "_read", lambda p, rows=None: imgs[p])
    lone = photonorm.detect_stars(imgs["1"], 4.0)
    near = lambda p: min(np.hypot(p[0] - a, p[1] - b) for a, b in pos) < 1.5      # noqa: E731
    assert sum(not near(p) for p in lone) >= 5                                     # one frame alone takes hot pixels for stars
    got = photonorm.confirmed_stars(frames, places, 1, 4.0)
    assert len(got) >= 15 and all(near(p) for p in got)


def test_a_group_takes_the_scale_of_its_typical_sub():
    """The reference (1) lost four fifths of its light to cloud: scaled to it, its whole group was 5 x too faint."""
    f = {1: [1.0, 1.0], 2: [0.2, 0.15], 3: [0.21, 0.16], 4: [0.19, 0.14], 5: [1.0, 1.0], 6: [1.1, 1.1], 7: [0.05, 0.05]}
    groups = {1: 0, 2: 0, 3: 0, 4: 0, 7: 0, 5: 1, 6: 1}
    out = photonorm.typical_scale(f, groups, {**{k: 15.0 for k in f}, 5: 60.0, 6: 60.0, 7: 20.0}, {0: 1, 1: 5})
    med = np.median([out[k] for k in (1, 2, 3, 4)], axis=0)
    assert np.allclose(med, 1.0) and out[1][0] > 4.5                       # the cloudy one is the one that is raised
    assert np.isclose(out[2][0] / out[3][0], f[2][0] / f[3][0])            # relative scales inside the group unchanged
    assert np.isclose(out[7][0] / out[2][0], f[7][0] / f[2][0])
