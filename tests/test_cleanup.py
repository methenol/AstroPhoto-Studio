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
    scratch = ["process/restore/bxt_in.fits", "process/restore/nxt_out.fits", "process/finish/finish.fits", "process/finish/steps/s1.fits", "process/finish/steps/03_saturation.png",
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


def test_agent_task_loses_every_work_image(tmp_path):
    t = tmp_path / "task"
    kept = ["task.json", "TASK.md", "captures/c.jpg", "outputs/final.tif", "sessions/s.jsonl", "work/logs/a.log",
            "work/script.ssf", "work/notes.txt", "work/process/cache/r_allc_00001.txt"]
    gone = ["work/stackM.fit", "work/x_a.fit", "work/psf.fits", "work/mask.npy", "work/mix.tif", "work/process/stack_raw.fit",
            "work/process/r_allc_00001.fit", "work/process/r_allc_00002.fit", "work/process/r_allc_.seq", "work/process/allc_00001.fit",
            "work/process/allc_.seq", "work/process/drizztmp/r_allc_00001.fit", "work/process/cache/r_allc_00001.lst"]
    for f in kept + gone:
        _touch(str(t / f))
    assert cleanup.agent_task(str(t)) >= 1000 * len(gone)
    assert all(os.path.exists(t / f) for f in kept), [f for f in kept if not os.path.exists(t / f)]
    assert not any(os.path.exists(t / f) for f in gone), [f for f in gone if os.path.exists(t / f)]


def test_session_dirs_skips_agent_uploads_and_dev(tmp_path):
    for name in ("A-1", "B-2", "agent", "uploads", ".home", "dev_x"):
        os.makedirs(tmp_path / name / "process")
    os.makedirs(tmp_path / "C-3")                       # no process folder: not a session
    assert [os.path.basename(p) for p in cleanup.session_dirs(str(tmp_path))] == ["A-1", "B-2"]


class _S:
    def __init__(self, d):
        import threading
        self.dir, self.lock = str(d), threading.Lock()


def test_job_end_levels(tmp_path, monkeypatch):
    """A successful Calibrate / Analyse keeps the calibrated subs; any other job, and any failed or cancelled one, removes them."""
    from webui import server
    for kind, ended, subs_kept in (("analyse", True, True), ("calibrate", True, True), ("stack", True, False),
                                   ("all", True, False), ("export", True, False), ("all", False, False), ("analyse", False, False)):
        d, kept, scratch, calibrated = _session(tmp_path / f"{kind}-{ended}")
        job = {"id": "j"}
        server._cleanup_after(kind, _S(d), {}, job, ended=ended)
        assert all(os.path.exists(d / f) for f in kept), (kind, ended)
        assert not any(os.path.exists(d / f) for f in scratch), (kind, ended)
        assert all(os.path.exists(d / f) == subs_kept for f in calibrated), (kind, ended)
        assert job["cleanup"]["level"] == ("scratch" if subs_kept else "calibrated")
    d, kept, scratch, calibrated = _session(tmp_path / "off")
    server._cleanup_after("all", _S(d), {"cleanup_intermediates": False}, {}, ended=False)
    assert all(os.path.exists(d / f) for f in kept + scratch + calibrated)


def test_interrupted_jobs_sessions_are_swept_at_start(tmp_path, monkeypatch):
    """A job the last server stop interrupted (it had started) leaves its session cleaned at the next start; one that was
    only queued, and a tools job, touch nothing; a dead job's local copy is reaped though local copy is off."""
    import json
    import time
    from webui import server
    d, kept, scratch, calibrated = _session(tmp_path / "sess")
    other, _, _, other_cal = _session(tmp_path / "other")
    sessions = {"/img/A": _S(d), "/img/B": _S(other)}
    monkeypatch.setattr(server, "get_session", lambda folder: sessions[folder])
    work = tmp_path / "work"
    stale = work / ".local_copy" / "X-99999999-abcdef12"
    _touch(str(stale / "a.fit"))
    from sirilpipe.session import LOCAL_STALE_SECONDS
    old = time.time() - 2 * LOCAL_STALE_SECONDS
    os.utime(stale, (old, old))
    monkeypatch.setitem(server.CONFIG, "workdir", str(work))
    (work / "jobs.json").write_text(json.dumps({"jobs": [
        {"id": "a", "kind": "all", "folder": "/img/A", "state": "running", "started": 1.0},
        {"id": "b", "kind": "all", "folder": "/img/B", "state": "queued", "started": None},
        {"id": "c", "kind": "tools", "folder": "", "state": "running", "started": 1.0}], "queue": ["b"]}))
    monkeypatch.setattr(server, "_jobs_file", lambda: str(work / "jobs.json"))
    monkeypatch.setattr(server, "JOBS", {})
    started = []
    real = server.threading.Thread

    def thread(*a, **k):
        t = real(*a, **k)
        started.append(t)
        return t
    monkeypatch.setattr(server.threading, "Thread", thread)
    server._load_jobs()
    for t in started:
        t.join(10)
    assert {j["state"] for j in server.JOBS.values()} == {"interrupted"}
    assert all(os.path.exists(d / f) for f in kept)
    assert not any(os.path.exists(d / f) for f in scratch + calibrated)
    assert all(os.path.exists(other / f) for f in other_cal)
    assert not stale.exists()
