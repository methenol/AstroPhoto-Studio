"""Intermediate files removed after a job (sirilpipe.cleanup)."""
from __future__ import annotations

import os

from sirilpipe import cleanup


def _touch(p, n=1000):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "wb") as f:
        f.write(b"x" * n)


def _session(tmp_path):
    d = tmp_path / "sess"
    kept = ["stack.fits", "linear.fits", "starless.fits", "stars.fits", "coverage.fits", "rejection_map.fits", "stack_meta.json",
            "frames.json", "overrides.json", "exports/M81.jpg", "exports/M81.tif", "thumbs/a.jpg", "process/state.json",
            "process/logs/stack.log", "process/scripts/stack.ssf", "process/preview/p.jpg", "process/restore/logs/x.log"]
    scratch = ["process/restore/bxt_in.fits", "process/restore/nxt_out.fits", "process/finish/finish.fits", "process/finish/steps/s1.fits",
               "process/stack_raw.fit", "process/stack_raw_low+high_rejmap.fit", "process/r_light_00001.fit", "process/r_light_.seq",
               "process/drizztmp/a.fit"]
    calibrated = ["process/light_00001.fit", "process/light_00002.fit", "process/light_.seq", "process/cache/light_00001.lst",
                  "process/src/light_00001.fit"]
    for f in kept + scratch + calibrated:
        _touch(str(d / f))
    return d, kept, scratch, calibrated


def test_scratch_keeps_the_products_and_the_calibrated_subs(tmp_path):
    d, kept, scratch, calibrated = _session(tmp_path)
    freed = cleanup.session_scratch(str(d))
    assert freed >= 1000 * len(scratch)
    assert all(os.path.exists(d / f) for f in kept + calibrated)
    assert not any(os.path.exists(d / f) for f in scratch)


def test_calibrated_level_removes_the_registration_cache_too(tmp_path):
    d, kept, scratch, calibrated = _session(tmp_path)
    cleanup.session_calibrated(str(d))
    assert all(os.path.exists(d / f) for f in kept)
    assert not any(os.path.exists(d / f) for f in scratch + calibrated)


def test_agent_task_loses_its_sequences_not_its_images(tmp_path):
    t = tmp_path / "task"
    kept = ["task.json", "TASK.md", "captures/c.jpg", "work/stackM.fit", "work/x_a.fit", "work/psf.fit", "work/logs/a.log",
            "work/script.ssf", "work/process/stack_raw.fit"]
    gone = ["work/process/r_allc_00001.fit", "work/process/r_allc_00002.fit", "work/process/r_allc_.seq", "work/process/allc_00001.fit",
            "work/process/allc_.seq", "work/process/drizztmp/r_allc_00001.fit", "work/process/cache/r_allc_00001.lst"]
    for f in kept + gone:
        _touch(str(t / f))
    assert cleanup.agent_task(str(t)) >= 1000 * len(gone)
    assert all(os.path.exists(t / f) for f in kept), [f for f in kept if not os.path.exists(t / f)]
    assert not any(os.path.exists(t / f) for f in gone), [f for f in gone if os.path.exists(t / f)]
