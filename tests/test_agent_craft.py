"""The agent's single-step tools (webui.agent.craft) that run without Siril: what they refuse, and the integration steps on small synthetic data."""
from __future__ import annotations

import os

import numpy as np
import pytest
from astropy.io import fits

from sirilpipe import fitsio
from webui.agent import analysis, craft, ops


def noop(*_a, **_k):
    return None


def _field(h=300, w=260, n=70, seed=4, sigma=1.5):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:h, :w]
    img = np.zeros((h, w))
    for _ in range(n):
        x, y = rng.uniform(25, w - 25), rng.uniform(25, h - 25)
        img += rng.uniform(0.02, 0.3) * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma ** 2))
    return img


def _sequence(folder, trans, exps):
    """A sequence as ``seqapplyreg -framing=current`` writes it: one size, none given per frame, statistics (M lines) kept from an earlier stack."""
    rng, stars, n = np.random.default_rng(1), _field(), len(trans)
    lines = [f"S 'r_a_' 1 {n} {n} 5 -1 6 0 0 0", "L 3"] + [f"I {k} 1" for k in range(1, n + 1)]
    lines += [f"R1 3.5 {5 + k} 0.8 0 0.01 60 H 1 0 0 0 1 0 0 0 1" for k in range(n)] + [f"M0-{k} 1 2 3 4" for k in range(n)]
    for k, (t, e) in enumerate(zip(trans, exps), 1):
        d = np.stack([stars * t * c + 0.02 + rng.normal(0, 0.0005, stars.shape) for c in (1.0, 0.9, 0.8)]).astype(np.float32)
        fits.PrimaryHDU(d, fits.Header({"EXPTIME": e})).writeto(folder / f"r_a_{k:05d}.fit")
    seq = folder / "r_a_.seq"
    seq.write_text("\n".join(lines) + "\n")
    return str(seq)


def test_normalise_scales_the_frames_and_drops_the_stale_statistics(tmp_path):
    seq = _sequence(tmp_path, [1.0, 0.8, 1.0, 0.5], [60.0] * 4)
    r = ops.run({"op": "normalise", "seq": seq, "scale": "one"}, noop, lambda: False)
    assert r["ok"] and r["frames"] == 4, r
    assert next(v for k, v in r.items() if k.startswith("faint_frames")).keys() == {"4"}
    peak = [(d := fits.getdata(tmp_path / f"r_a_{k:05d}.fit")[1]).max() - np.median(d) for k in (1, 2, 3, 4)]
    assert np.ptp(peak) < 0.06 * np.mean(peak)
    assert not any(ln.startswith("M") for ln in open(seq)) and "I 4 1" in open(seq).read()


def test_a_short_exposure_is_not_reported_as_a_hazy_frame(tmp_path):
    seq = _sequence(tmp_path, [1.0, 1.0, 1.0, 0.25, 0.25, 0.25], [60.0] * 3 + [15.0] * 3)
    r = craft.normalise(seq, "one", noop, noop)
    assert not next(v for k, v in r.items() if k.startswith("faint_frames")) and r["factor_range"][0][1] > 3.5


def test_normalise_never_writes_through_a_link(tmp_path):
    seq = _sequence(tmp_path, [1.0, 0.8, 1.0], [60.0] * 3)
    src = tmp_path / "library.fits"
    os.rename(tmp_path / "r_a_00002.fit", src)
    os.symlink(src, tmp_path / "r_a_00002.fit")
    before = src.read_bytes()
    r = ops.run({"op": "normalise", "seq": seq}, noop, lambda: False)
    assert not r["ok"] and "link" in r["error"] and src.read_bytes() == before


def test_blend_matches_the_exposures_and_checks_their_times(tmp_path):
    rng, stars = np.random.default_rng(3), _field()
    sky = 0.02
    for name, t, noise in (("l", 60.0, 2e-4), ("s", 15.0, 2e-4)):
        a = np.stack([np.clip((stars + sky) * t / 60.0, 0, 0.2) + rng.normal(0, noise, stars.shape)] * 3).astype(np.float32)
        fitsio.write_rgb(str(tmp_path / f"{name}.fit"), a, fits.Header({"EXPTIME": t}))
    stacks = [{"path": str(tmp_path / "l.fit")}, {"path": str(tmp_path / "s.fit")}]
    r = ops.run({"op": "blend", "stacks": stacks, "output": str(tmp_path / "o.fit")}, noop, lambda: False)
    assert r["ok"], r
    short = next(g for g in r["blend"]["inputs"] if g["exptime"] == 15.0)
    assert all(abs(g[0] - 1.0) < 0.05 for g in short["gain_offset"])
    o = fitsio.read_rgb(str(tmp_path / "o.fit"))[0] * r["blend"]["divided_by"]
    assert o.max() > 0.25                                       # the long stack clips at 0.2: the cores come from the short one
    bad = ops.run({"op": "blend", "stacks": [stacks[0], {**stacks[1], "exptime": 30}], "output": str(tmp_path / "p.fit")}, noop, lambda: False)
    assert not bad["ok"] and "header says 15" in bad["error"] and not (tmp_path / "p.fit").exists()


@pytest.mark.parametrize("tool,opts,why", [("palette", {"palette": "gold"}, "one of"), ("palette", {"palette": "sho", "boost": 2}, "unknown option"),
                                           ("own_colour", {}, "linear"), ("hms", {"sky": 0.9}, "outside"), ("survey_bge", {}, "plate solution")])
def test_a_step_that_cannot_run_says_why_and_leaves_nothing(tmp_path, tool, opts, why):
    a = np.random.default_rng(0).normal(0.1, 0.01, (3, 64, 64)).astype(np.float32)
    src = str(tmp_path / "a.fit")
    fitsio.write_rgb(src, a, None)
    r = ops.run({"op": "tool", "tool": tool, "input": src, "output": str(tmp_path / "b.fit"), "options": opts}, noop, lambda: False)
    assert not r["ok"] and why in r["error"], r
    assert os.listdir(tmp_path) == ["a.fit"]


def test_quality_report_sees_a_bleached_subject_only_with_the_linear_image():
    rng = np.random.default_rng(2)
    yy, xx = np.mgrid[:240, :240]
    neb = np.exp(-((xx - 120) ** 2 + (yy - 120) ** 2) / (2 * 25.0 ** 2))
    lin = (np.stack([neb * 0.05, neb * 0.02, neb * 0.02]) + 0.005 + rng.normal(0, 1e-4, (3, 240, 240))).astype(np.float32)
    grey = np.clip(np.stack([neb * 0.6] * 3) + 0.1 + rng.normal(0, 0.003, (3, 240, 240)), 0, 1).astype(np.float32)
    assert "subject_colour" in analysis.quality_report(grey, None, lin)["failed"]
    assert "subject_colour" not in analysis.quality_report(grey)["failed"]
