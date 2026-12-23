"""The survey's coverage is the survey's, not what a deep stack's own faint stars leave of the field."""
import numpy as np
import pytest

from sirilpipe import skyref


def _field(starry: float, finite: float, seed=1):
    rng = np.random.default_rng(seed)
    h = w = 640
    y, x = np.mgrid[0:h // 8, 0:w // 8]
    em = np.exp(-(((x - 40) ** 2 + (y - 40) ** 2) / 200.0)).astype(np.float32)
    n = len(skyref.SURVEYS)
    refs = np.stack([em * (1.0 if k == 0 else 0.3) + rng.normal(0, 1e-3, em.shape) for k in range(n)], -1).astype(np.float32)
    refs[int(finite * h // 8):] = np.nan
    img = np.repeat(np.repeat(em, 8, 0), 8, 1)[..., None] * 0.01 + 0.05 + rng.normal(0, 1e-4, (h, w, 3))
    mask = np.repeat(np.repeat(rng.random((h // 8, w // 8)) < starry, 8, 0), 8, 1)
    return img.astype(np.float32), refs, mask


def test_a_crowded_field_the_survey_maps_is_fitted():
    img, refs, mask = _field(starry=0.5, finite=1.0)
    _bg, info = skyref.fit(img, refs, 8.0, star_mask=mask)
    assert info["coverage"] > 0.95 and info["star_free"] < 0.6


def test_a_field_outside_the_survey_is_refused_and_says_so():
    img, refs, mask = _field(starry=0.1, finite=0.4)
    with pytest.raises(ValueError, match="has survey data"):
        skyref.fit(img, refs, 8.0, star_mask=mask)


def test_too_little_sky_between_the_stars_is_its_own_reason():
    img, refs, mask = _field(starry=0.95, finite=1.0)
    with pytest.raises(ValueError, match="free of stars"):
        skyref.fit(img, refs, 8.0, star_mask=mask)


def test_a_vignette_is_not_taken_for_the_survey_s_emission():
    """A centred glow in every channel (no flat) over a centred H-alpha nebula that only red sees: the green and blue factors stay near zero."""
    img, refs, mask = _field(starry=0.1, finite=1.0)
    y, x = np.mgrid[0:640, 0:640]
    ripple = (0.004 * np.sin(x / 14.0) * np.sin(y / 17.0) * np.exp(-(((x - 320) ** 2 + (y - 320) ** 2) / 12800.0))).astype(np.float32)
    blk = ripple.reshape(80, 8, 80, 8).mean((1, 3))
    refs[..., 0] += 100.0 * blk                                  # real nebula structure, in the survey and in red
    glow = 0.02 * np.exp(-(((x - 320) ** 2 + (y - 320) ** 2) / (2 * 200.0 ** 2))).astype(np.float32)
    img = 0.05 + glow[..., None] + np.random.default_rng(0).normal(0, 1e-4, (640, 640, 3))
    img[..., 0] += 0.01 * np.repeat(np.repeat(refs[..., 0], 8, 0), 8, 1)
    _bg, info = skyref.fit(img.astype(np.float32), refs, 8.0, star_mask=mask)
    ha = info["survey_coefficients"][skyref.SURVEYS[0][0]]
    assert ha[0] > 0.005 and max(ha[1], ha[2]) < 0.15 * ha[0], ha
