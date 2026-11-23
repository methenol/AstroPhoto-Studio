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
