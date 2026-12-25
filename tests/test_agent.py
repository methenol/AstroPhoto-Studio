"""The processing agent: settings, the MCP server, omp's generated config, the RPC bridge (against a fake omp), the agent
queue and the /api/v1 agent task routes.  No LLM, no Siril: tools that need them are not called here."""
from __future__ import annotations

import json
import os
import stat
import sys
import time

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
FAKE = os.path.join(ROOT, "tests", "fake_omp.py")


@pytest.fixture()
def env(tmp_path, monkeypatch):
    from webui import server
    from webui.agent import routes
    from fastapi.testclient import TestClient
    for var in ("AGENT_ENABLED", "LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY", "AGENT_MAX_WORKING"):
        monkeypatch.delenv(var, raising=False)
    wrapper = tmp_path / "omp"
    wrapper.write_text(f"#!/bin/sh\nexec {sys.executable} {FAKE} \"$@\"\n")
    wrapper.chmod(wrapper.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("OMP_COMMAND", str(wrapper))
    monkeypatch.setenv("FAKE_OMP_LOG", str(tmp_path / "omp.log"))
    work = tmp_path / "out"
    images = tmp_path / "images"
    (images / "session").mkdir(parents=True)
    monkeypatch.setitem(server.CONFIG, "workdir", str(work))
    monkeypatch.setitem(server.CONFIG, "images", str(images))
    m = routes.manager()
    assert not m._started, "the agent's background threads must only run in the real server"
    m.stop_all()
    m._cache.clear()
    m._seeded = False
    client = TestClient(server.app)
    yield {"client": client, "server": server, "m": m, "tmp": tmp_path, "images": images}
    m.stop_all()


def _configure(client, **extra):
    body = {"enabled": True, "base_url": "http://llm.invalid/v1", "model": "qwen3.5-test", "api_key": "secret-key-1234", **extra}
    r = client.put("/api/agent/settings", json=body)
    assert r.status_code == 200, r.text
    return r.json()


# ----------------------------------------------------------------------------------------------- settings

def test_settings_masks_key_and_validates(env):
    c = env["client"]
    s = _configure(c)["settings"]
    assert s["api_key_set"] and s["api_key_hint"] == "…1234" and "api_key" not in s
    p = os.path.join(env["server"].CONFIG["workdir"], "agent", "settings.json")
    assert stat.S_IMODE(os.stat(p).st_mode) == 0o600
    # absent api_key keeps it, "" clears it
    c.put("/api/agent/settings", json={"model": "other"})
    assert c.get("/api/agent/settings").json()["settings"]["api_key_set"]
    c.put("/api/agent/settings", json={"api_key": ""})
    assert not c.get("/api/agent/settings").json()["settings"]["api_key_set"]
    assert c.put("/api/agent/settings", json={"base_url": "ftp://x"}).status_code == 400
    assert c.put("/api/agent/settings", json={"reasoning_effort": "huge"}).status_code == 400


def test_env_disable_wins(env, monkeypatch):
    _configure(env["client"])
    monkeypatch.setenv("AGENT_ENABLED", "false")
    s = env["client"].get("/api/agent/settings").json()["settings"]
    assert s["enabled"] is False and s["env_disabled"] is True
    r = env["client"].post("/api/agent/tasks", json={"folder": str(env["images"] / "session"), "goal": "x"})
    assert r.status_code == 409


# ----------------------------------------------------------------------------------------------- MCP

def _task_on_disk(m, tid="abc123abc123", token="tok"):
    d = m.task_dir(tid)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "task.json"), "w") as f:
        json.dump({"id": tid, "token": token, "folder": None, "outputs": [], "jobs": [], "state": "waiting"}, f)
    return tid


def test_mcp_protocol_and_auth(env):
    c, m = env["client"], env["m"]
    tid = _task_on_disk(m)
    h = {"Authorization": "Bearer tok"}
    r = c.post(f"/mcp/{tid}", json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}}, headers=h)
    assert r.json()["result"]["protocolVersion"] == "2025-03-26"
    assert c.post(f"/mcp/{tid}", json={"jsonrpc": "2.0", "method": "notifications/initialized"}, headers=h).status_code == 202
    names = {t["name"] for t in c.post(f"/mcp/{tid}", json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, headers=h).json()["result"]["tools"]}
    for n in ("view_image", "image_stats", "histogram", "diff_images", "star_analysis", "background_map", "quality_report", "siril_run",
              "run_pipeline", "reference_image", "save_output", "finish_task", "plan_mosaic"):
        assert n in names
    assert c.post(f"/mcp/{tid}", json={"jsonrpc": "2.0", "id": 3, "method": "tools/list"}, headers={"Authorization": "Bearer nope"}).status_code == 401
    bad = c.post(f"/mcp/{tid}", json={"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "view_image", "arguments": {"nope": 1}}}, headers=h).json()
    assert bad["result"]["isError"] and "required" in bad["result"]["content"][0]["text"]
    batch = c.post(f"/mcp/{tid}", json=[{"jsonrpc": "2.0", "id": 5, "method": "ping"}, {"jsonrpc": "2.0", "method": "notifications/x"}], headers=h).json()
    assert batch == [{"jsonrpc": "2.0", "id": 5, "result": {}}]


def test_view_and_stats_tools_on_a_fits(env, tmp_path):
    from astropy.io import fits
    c, m = env["client"], env["m"]
    tid = _task_on_disk(m)
    rng = np.random.default_rng(1)
    img = (0.02 + 0.001 * rng.standard_normal((3, 200, 300))).astype(np.float32)
    yy, xx = np.mgrid[0:200, 0:300]
    for x0, y0 in ((50, 60), (200, 120), (150, 40)):
        img += (0.5 * np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * 1.5 ** 2)))[None].astype(np.float32)
    p = tmp_path / "t.fits"
    fits.PrimaryHDU(img).writeto(p)
    h = {"Authorization": "Bearer tok"}

    def call(name, args):
        return c.post(f"/mcp/{tid}", json={"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": name, "arguments": args}}, headers=h).json()["result"]
    r = call("view_image", {"path": str(p), "region": "center", "one_to_one": True})
    assert not r.get("isError"), r
    kinds = [x["type"] for x in r["content"]]
    assert "image" in kinds and "[capture:" in r["content"][-1]["text"]
    st = json.loads(call("image_stats", {"path": str(p)})["content"][0]["text"])
    assert st["looks_linear"] and abs(st["sky"]["median"] - 0.02) < 0.002
    for name in ("histogram", "background_map"):
        assert not call(name, {"path": str(p)}).get("isError")
    d = call("diff_images", {"a": str(p), "b": str(p)})
    assert not d.get("isError")
    q = call("quality_report", {"path": str(p)})
    assert q.get("isError") and "linear" in q["content"][0]["text"]


# ----------------------------------------------------------------------------------------------- omp config, bridge, queue

def _wait(cond, t=15.0):
    end = time.time() + t
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.05)
    return False


def test_task_runs_against_fake_omp_and_queues(env):
    c, m = env["client"], env["m"]
    _configure(c, max_working=1, max_running=2)
    folder = str(env["images"] / "session")
    t1 = c.post("/api/agent/tasks", json={"folder": folder, "goal": "make it nice"})
    assert t1.status_code == 200, t1.text
    t1 = t1.json()
    tid = t1["id"]
    d = m.task_dir(tid)
    models = open(os.path.join(d, "omp", "models.yml")).read()
    assert "qwen3.5-test" in models and "thinkingFormat: \"qwen\"" in models and "secret-key" not in models
    mcp = json.load(open(os.path.join(d, "omp", "mcp.json")))["mcpServers"]["studio"]
    assert mcp["url"].endswith(f"/mcp/{tid}") and mcp["headers"]["Authorization"].startswith("Bearer ")
    cfg = open(os.path.join(d, "omp", "config.yml")).read()
    assert 'restrictedFolders' in cfg and '"/app/sirilpipe"' in cfg and '"*/app/webui*", approval: deny' in cfg
    assert os.path.isfile(os.path.join(m.workspace, ".omp", "skills", "processing-workflow", "SKILL.md"))
    # the bridge starts, the kickoff prompt is sent, the fake turn streams into the chat
    # (a finished call: its images and status come with the end of it, after the entry itself)
    assert _wait(lambda: m.bridges.get(tid) and any(e["kind"] == "tool" and "captures" in e for e in m.bridges[tid].chat.entries))
    b = m.bridges[tid]
    kinds = [e["kind"] for e in b.chat.entries]
    assert "user" in kinds and "assistant" in kinds
    tool = next(e for e in b.chat.entries if e["kind"] == "tool")
    assert tool["name"] == "status" and tool["captures"] == ["123_x.jpg"] and tool["status"] == "ok"
    sent = [json.loads(ln) for ln in open(env["tmp"] / "omp.log")]
    prompt = next(x for x in sent if x["type"] == "prompt")
    assert folder in prompt["message"] and "make it nice" in prompt["message"]
    assert _wait(lambda: m.load(tid)["state"] == "waiting")
    # a second task: one working slot, the first is waiting -> it starts; force a working first task to see queueing
    m.update(tid, lambda t: t.update(state="working"))
    t2 = c.post("/api/agent/tasks", json={"folder": folder, "goal": "second"}).json()
    assert t2["state"] == "queued" and t2["position"] == 1
    assert c.post(f"/api/agent/tasks/{t2['id']}/message", json={"text": "keep the stars small"}).status_code == 200
    assert "keep the stars small" in m.load(t2["id"])["goal"] and m.load(t2["id"])["state"] == "queued"
    m.update(tid, lambda t: t.update(state="done"))
    m.dispatch()
    assert m.load(t2["id"])["state"] in ("starting", "working", "waiting")
    # a user message reaches the agent
    assert c.post(f"/api/agent/tasks/{tid}/message", json={"text": "brighter please"}).status_code == 200
    assert _wait(lambda: any(json.loads(ln).get("message") == "brighter please" for ln in open(env["tmp"] / "omp.log")))
    # cancel stops the agent
    c.post(f"/api/agent/tasks/{tid}/cancel")
    assert m.load(tid)["state"] == "cancelled" and tid not in m.bridges


def test_v1_agent_tasks_idempotent(env):
    c = env["client"]
    from astropy.io import fits
    folder = env["images"] / "session"
    for i in range(3):
        fits.PrimaryHDU(np.zeros((8, 8), np.uint16), header=fits.Header({"OBJECT": "M 42", "EXPTIME": 10.0, "IMAGETYP": "Light"})).writeto(folder / f"light_{i}.fits")
    assert c.post("/api/v1/agent/tasks", json={"path": "session"}).status_code == 409        # not configured yet
    _configure(c)
    info = c.get("/api/v1").json()["agent"]
    assert info["enabled"] and info["configured"]
    r1 = c.post("/api/v1/agent/tasks", json={"path": "session", "client_ref": "xfer-1", "goal": "auto"}).json()
    assert r1["duplicate"] is False and r1["unattended"] is True and r1["dataset_info"]["n_fits"] == 3
    r2 = c.post("/api/v1/agent/tasks", json={"path": "session", "client_ref": "xfer-1"}).json()
    assert r2["duplicate"] is True and r2["id"] == r1["id"]
    one = c.get(f"/api/v1/agent/tasks/{r1['id']}").json()
    assert one["id"] == r1["id"] and "outputs" in one and one["chat_url"].endswith(r1["id"])
    lst = c.get("/api/v1/agent/tasks?client_ref=xfer-1").json()["tasks"]
    assert [t["id"] for t in lst] == [r1["id"]]
    assert c.post(f"/api/v1/agent/tasks/{r1['id']}/cancel").json()["state"] == "cancelled"
    assert c.post("/api/v1/agent/tasks", json={"path": "missing"}).status_code == 404


def test_restart_recovery_resumes_interrupted_task(env):
    c, m = env["client"], env["m"]
    _configure(c, max_working=1)
    t = c.post("/api/agent/tasks", json={"folder": str(env["images"] / "session"), "goal": "g"}).json()
    tid = t["id"]
    assert _wait(lambda: m.load(tid)["state"] == "waiting")
    # the server "restarts": the agent is gone, the task was working
    m.stop(tid, state=None)
    m.update(tid, lambda tt: tt.update(state="working"))
    m.recover()
    assert m.load(tid)["state"] == "queued" and m.load(tid)["resume_note"]
    m.dispatch()
    assert _wait(lambda: any("server restarted" in (json.loads(ln).get("message") or "") for ln in open(env["tmp"] / "omp.log")))
    assert not m.load(tid).get("resume_note")


def test_stop_kills_the_agent_and_what_it_started(env, monkeypatch):
    """A busy agent with a child process (a tool's shell running siril) that does not answer abort: Stop agent must end both."""
    c, m = env["client"], env["m"]
    monkeypatch.setenv("FAKE_OMP_HANG_ABORT", "1")
    _configure(c)
    t = c.post("/api/agent/tasks", json={"folder": str(env["images"] / "session"), "goal": "g"}).json()
    tid = t["id"]
    assert _wait(lambda: m.load(tid)["state"] == "waiting")
    pidf = env["tmp"] / "child.pid"
    c.post(f"/api/agent/tasks/{tid}/message", json={"text": f"SPAWN {pidf}"})
    assert _wait(lambda: pidf.exists() and pidf.read_text().strip() and m.bridges[tid].busy)
    child = int(pidf.read_text())
    omp_pid = m.bridges[tid].proc.pid
    t0 = time.time()
    r = c.post(f"/api/agent/tasks/{tid}/stop")
    assert r.status_code == 200 and time.time() - t0 < 30
    def gone(pid):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        with open(f"/proc/{pid}/stat") as f:          # a zombie waiting for its parent counts as gone
            return f.read().split()[2] == "Z"
    assert _wait(lambda: gone(child) and gone(omp_pid), 10)
    assert tid not in m.bridges and m.load(tid)["state"] == "stopped"


def test_view_and_header_of_a_raw_uint16_cfa_sub(env, tmp_path):
    """Raw camera subs are uint16 with BZERO (not memory-mappable): view_image, image_stats and fits_header must read them."""
    from astropy.io import fits
    c, m = env["client"], env["m"]
    tid = _task_on_disk(m)
    rng = np.random.default_rng(2)
    raw = (1000 + 30 * rng.standard_normal((120, 160))).clip(0, 65535).astype(np.uint16)
    p = tmp_path / "sub.fits"
    fits.PrimaryHDU(raw, header=fits.Header({"BAYERPAT": "RGGB", "OBJECT": "B 33"})).writeto(p)
    assert "BZERO" in fits.getheader(p)
    h = {"Authorization": "Bearer tok"}

    def call(name, args):
        return c.post(f"/mcp/{tid}", json={"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": name, "arguments": args}}, headers=h).json()["result"]
    r = call("view_image", {"path": str(p)})
    assert not r.get("isError"), r
    assert "super-pixels" in r["content"][-1]["text"]
    assert not call("image_stats", {"path": str(p), "stars": False}).get("isError")
    fh = json.loads(call("fits_header", {"path": str(p)})["content"][0]["text"])
    assert fh["shape"] == [120, 160] and "BAYERPAT" in fh["header"]


def test_interrupted_task_resumed_by_a_viewer_gets_the_note(env):
    c, m = env["client"], env["m"]
    _configure(c)
    tid = c.post("/api/agent/tasks", json={"folder": str(env["images"] / "session"), "goal": "g"}).json()["id"]
    assert _wait(lambda: m.load(tid)["state"] == "waiting")
    m.stop(tid, state=None)
    m.update(tid, lambda tt: tt.update(state="working"))
    m._launched.discard(tid)                            # a new server process: it did not start this task's agent
    m.ensure_running(tid)                               # what the chat's event stream does when the page reconnects
    assert _wait(lambda: any("server restarted" in (json.loads(ln).get("message") or "") for ln in open(env["tmp"] / "omp.log")))


def test_history_of_a_stopped_task_comes_from_its_session_without_an_agent(env, tmp_path):
    from webui.agent.omp import history_entries, session_messages
    sd = tmp_path / "sessions"
    sd.mkdir()
    lines = [{"type": "session", "id": "s"},
             {"type": "message", "id": "a", "parentId": None, "message": {"role": "user", "content": [{"type": "text", "text": "hello"}], "timestamp": 1}},
             {"type": "message", "id": "b", "parentId": "a", "message": {"role": "assistant", "content": [{"type": "text", "text": "old branch"}]}},
             {"type": "message", "id": "c", "parentId": "a", "message": {"role": "assistant", "content": [
                 {"type": "text", "text": "looking"}, {"type": "toolCall", "id": "t1", "name": "mcp__studio_view_image", "arguments": {"path": "x"}}]}},
             {"type": "custom", "id": "d", "parentId": "c"}]
    (sd / "x.jsonl").write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    msgs = session_messages(str(sd))
    assert [m["role"] for m in msgs] == ["user", "assistant"] and msgs[1]["content"][0]["text"] == "looking"
    e = history_entries(msgs)
    tool = [x for x in e if x["kind"] == "tool"][0]
    assert tool["name"] == "view_image" and tool["status"] == "error" and "interrupted" in tool["result"]
    # through the API: a stopped task's snapshot has its chat, and reading it starts no agent
    c, m = env["client"], env["m"]
    _configure(c)
    tid = c.post("/api/agent/tasks", json={"folder": str(env["images"] / "session"), "goal": "g"}).json()["id"]
    assert _wait(lambda: m.load(tid)["state"] == "waiting")
    c.post(f"/api/agent/tasks/{tid}/stop")
    snap = c.get(f"/api/agent/tasks/{tid}").json()
    assert tid not in m.bridges and snap["status"]["running"] is False
    assert any(x["kind"] == "tool" and x["name"] == "status" for x in snap["history"])


def test_frame_selection_tool(env, monkeypatch):
    from webui.agent import tools as agent_tools
    c, m = env["client"], env["m"]
    tid = _task_on_disk(m)
    rows = [{"name": f"s{i}.fits", "folder": "/x/night1" if i < 3 else "/x/night2", "exptime": 60.0, "fwhm": 3.0 + i, "wfwhm": 4.0 + i,
             "roundness": 0.9, "elongation": 1.1, "nbstars": 400, "bkg": 0.001, "included": i != 4, "overridden": False,
             "reason": None if i != 4 else "weighted FWHM worse than the best 90% cut: 9 < 8 px"} for i in range(5)]

    class FakeSession:
        folder = "/x/night1:/x/night2"
        overrides, analysis = {}, {"sensitivity": 1.0}
        import threading
        lock = threading.RLock()
        def frames_table(self): return rows
        def reselect(self, sens):
            for r in rows:
                if r["name"] in self.overrides:
                    r["included"] = self.overrides[r["name"]]; r["overridden"] = True
            self.analysis["sensitivity"] = sens
            return rows
        def _p(self, n): return str(env["tmp"] / n)
    fake = FakeSession()
    monkeypatch.setattr(agent_tools, "_session", lambda ctx, folder: fake)
    h = {"Authorization": "Bearer tok"}

    def call(args):
        r = c.post(f"/mcp/{tid}", json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "frame_selection", "arguments": args}}, headers=h).json()["result"]
        return r, (json.loads(r["content"][0]["text"]) if not r.get("isError") else r["content"][0]["text"])
    _, summ = call({"folder": "f", "action": "summary"})
    assert summ["total"]["included"] == 4 and summ["by_folder"]["night2"]["subs"] == 2
    assert "weighted FWHM worse than the best #% cut: # < # px" in summ["total"]["excluded_reasons"]
    _, lst = call({"folder": "f", "action": "list", "sort": "fwhm", "included": True})
    assert lst["matched"] == 4 and lst["rows"][0]["name"] == "s0.fits"
    _, after = call({"folder": "f", "action": "set", "reject": ["s0.fits"], "accept": ["s4.fits"], "sensitivity": 0.5})
    assert fake.overrides == {"s0.fits": False, "s4.fits": True} and after["sensitivity"] == 0.5 and after["total"]["overridden"] == 2
    r, err = call({"folder": "f", "action": "set", "reject": ["nope.fits"]})
    assert r.get("isError") and "not subs" in err


def test_siril_session_tool(env, monkeypatch, tmp_path):
    """The live Siril session: commands keep state, errors stop the batch, view shows the image in memory, the session is
    recorded as a script, a long command times out and is read later, and stopping the task ends the session."""
    c, m = env["client"], env["m"]
    fake = tmp_path / "siril-cli"
    fake.write_text(f"#!/bin/sh\nexec {sys.executable} {os.path.join(ROOT, 'tests', 'fake_siril.py')} \"$@\"\n")
    fake.chmod(0o755)
    monkeypatch.setenv("SIRIL_BIN", str(fake))
    tid = _task_on_disk(m)
    h = {"Authorization": "Bearer tok"}

    def call(args):
        r = c.post(f"/mcp/{tid}", json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "siril", "arguments": args}}, headers=h).json()["result"]
        return r
    r = call({"commands": ["load stack.fits", "stat\ncrop 1 2 3 4"], "view": True})
    assert not r.get("isError"), r
    kinds = [x["type"] for x in r["content"]]
    assert "image" in kinds
    body = json.loads(r["content"][1]["text"])
    assert [x["status"] for x in body["results"]] == ["success", "success", "success"]
    r = call({"commands": ["asinh 10", "nosuchcommand", "pwd"]})
    assert r.get("isError")
    body = json.loads(r["content"][0]["text"])
    assert [x["status"] for x in body["results"]] == ["success", "error"]          # stops at the first error
    script = open(os.path.join(m.task_dir(tid), "work", "scripts", "siril-session.ssf")).read()
    assert "load stack.fits" in script and "crop 1 2 3 4" in script and "nosuchcommand" not in script and "stat" not in script.split("\n")[3:]
    sub = os.path.join(m.task_dir(tid), "work", "sub")
    os.makedirs(sub)
    r = call({"commands": ["pwd"], "cwd": sub})                       # a running session moves to cwd first
    body = json.loads(r["content"][0]["text"])
    assert body["results"][0]["command"] == f'cd "{sub}"' and body["results"][0]["status"] == "success"
    r = call({"commands": ["slow 3"], "timeout_s": 5})
    assert json.loads(r["content"][0]["text"])["results"][0]["status"] == "success"
    pid = m.sirils[tid].proc.pid
    m.stop(tid, state=None)
    assert tid not in m.sirils
    from webui.agent.siril_session import _group_alive
    assert _wait(lambda: not _group_alive(pid), 10)


def test_gallery_lists_final_images_of_all_tasks(env, tmp_path):
    from PIL import Image
    c, m = env["client"], env["m"]
    for i, final in enumerate((True, False, True)):
        tid = _task_on_disk(m, tid=f"aaaa0000000{i}", token="t")
        jpg = tmp_path / f"o{i}.jpg"
        Image.new("RGB", (40, 30)).save(jpg)
        m.update(tid, lambda t, jpg=jpg, final=final, i=i: t.update(title=f"task {i}", outputs=[{"name": f"o{i}", "jpg": str(jpg), "tif": None, "final": final, "at": 100 + i}]))
    items = c.get("/api/agent/gallery").json()["items"]
    assert [it["task"] for it in items] == ["aaaa00000002", "aaaa00000000"] and items[0]["size"] == [40, 30]


def test_save_output_finish_task_and_gallery(env, tmp_path):
    """Delivery: save_output writes the JPEG + 16-bit TIFF (task outputs when there is no dataset), final marks it, finish_task
    needs a final output, and the gallery lists it."""
    import tifffile
    from PIL import Image
    c, m = env["client"], env["m"]
    tid = _task_on_disk(m)
    rng = np.random.default_rng(3)
    img = np.clip(0.1 + 0.3 * rng.random((3, 60, 80)), 0, 1).astype(np.float32)
    p = tmp_path / "final.tif"
    tifffile.imwrite(p, (np.moveaxis(img, 0, -1) * 65535).astype(np.uint16), photometric="rgb")
    h = {"Authorization": "Bearer tok"}

    def call(name, args):
        return c.post(f"/mcp/{tid}", json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": args}}, headers=h).json()["result"]
    r = call("finish_task", {"summary": "too early"})
    assert r.get("isError") and "no final output" in r["content"][0]["text"]
    r = call("save_output", {"path": str(p), "name": "B 33 final", "final": True, "notes": "test"})
    assert r.get("isError") and "not inspected" in r["content"][0]["text"]          # the delivered file must be looked at first
    assert not call("view_image", {"path": str(p)}).get("isError")
    r = call("save_output", {"path": str(p), "name": "B 33 final", "final": True, "notes": "test"})
    assert r.get("isError") and "1:1" in r["content"][0]["text"]
    assert not call("view_image", {"path": str(p), "one_to_one": True}).get("isError")
    r = call("save_output", {"path": str(p), "name": "B 33 final", "final": True, "notes": "test"})
    assert not r.get("isError"), r
    outs = m.load(tid)["outputs"]
    assert len(outs) == 1 and outs[0]["final"]
    jpg, tif = outs[0]["jpg"], outs[0]["tif"]
    assert os.path.isfile(jpg) and os.path.isfile(tif) and Image.open(jpg).size == (80, 60)
    assert tifffile.imread(tif).dtype == np.uint16
    from webui.agent import tools as agent_tools
    monkey = pytest.MonkeyPatch()
    monkey.setattr(agent_tools, "_rc_licensed", lambda: ["bxt", "nxt", "sxt"])
    try:
        r = call("finish_task", {"summary": "done"})                               # licensed RC-Astro never run: refused
        assert r.get("isError") and "BXT" in r["content"][0]["text"] and "NXT" in r["content"][0]["text"]
        unseen = tmp_path / "bxt_out.fit"
        unseen.write_bytes(b"x")
        m.update(tid, lambda t: t.setdefault("tool_runs", []).extend(
            [{"tool": k, "outputs": [str(unseen)] if k == "bxt" else []} for k in ("bxt", "nxt", "sxt")]))
        r = call("finish_task", {"summary": "done"})                               # a tool result never looked at: refused
        assert r.get("isError") and "never looked at" in r["content"][0]["text"]
        m.update(tid, lambda t: t.setdefault("viewed", {}).update({os.path.realpath(unseen): {"full": True, "one_to_one": False}}))
        r = call("finish_task", {"summary": "x", "owner_excluded": ["bxt"]})        # an exclusion needs the owner's words
        assert r.get("isError") and "owner_words" in r["content"][0]["text"]
    finally:
        monkey.undo()
    r = call("finish_task", {"summary": "done: the chain was ..."})
    assert not r.get("isError")
    t = m.load(tid)
    assert t["state"] == "done" and t["summary"].startswith("done")
    items = c.get("/api/agent/gallery").json()["items"]
    assert items and items[0]["task"] == tid and items[0]["tif"] == tif
    assert c.get("/api/download", params={"path": jpg}).status_code in (200, 403)    # served only from the output volume


# ----------------------------------------------------------------------------------------------- preprocessing aids
def test_stage_lights_and_sequence_report(env, tmp_path):
    """stage_lights symlinks the scan's subs as Siril sequences (one per night / exposure / gain) without copying;
    sequence_report reads a registered .seq: per-sub measurements, the subs that stand out, groups."""
    from astropy.io import fits
    c, m = env["client"], env["m"]
    tid = _task_on_disk(m)
    sess = env["images"] / "session"
    rng = np.random.default_rng(3)
    for i in range(6):
        hdr = fits.Header({"BAYERPAT": "RGGB", "OBJECT": "T 1", "EXPTIME": 60.0 if i < 3 else 30.0, "GAIN": 40, "IMAGETYP": "Light",
                           "DATE-OBS": f"2026-01-01T00:0{i}:00"})
        fits.PrimaryHDU((1000 + 30 * rng.standard_normal((40, 60))).clip(0, 65535).astype(np.uint16), header=hdr).writeto(sess / f"sub_{i}.fits")
    h = {"Authorization": "Bearer tok"}

    def call(name, args):
        return c.post(f"/mcp/{tid}", json={"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": name, "arguments": args}}, headers=h).json()["result"]
    master = tmp_path / "md.fits"
    fits.PrimaryHDU(np.zeros((40, 60), np.float32)).writeto(master)
    r = call("stage_lights", {"folder": str(sess), "masters": {"dark_a": str(master)}})
    assert not r.get("isError"), r
    out = json.loads(r["content"][0]["text"])
    assert out["total_subs"] == 6 and sorted(q["subs"] for q in out["sequences"]) == [3, 3], out
    files = sorted(os.listdir(out["cwd"]))
    assert "dark_a.fit" in files and all(os.path.islink(os.path.join(out["cwd"], f)) for f in files)
    big = out["sequences"][0]
    assert {q["exptime_s"] for q in out["sequences"]} == {60.0, 30.0}
    assert os.path.realpath(os.path.join(out["cwd"], f"{big['sequence']}_00001.fit")).startswith(str(sess))
    assert not call("stage_lights", {"folder": str(sess)}).get("isError")          # staging again replaces its own links
    assert call("fits_header", {"path": str(sess)}).get("isError")                  # a folder is refused with a message, not a traceback

    seq = os.path.join(out["cwd"], "pp_all_.seq")
    rows = [(3.1, 3.2, 0.85, 5e-4, 500), (3.2, 3.3, 0.84, 5.1e-4, 510), (3.0, 3.1, 0.86, 4.9e-4, 495), (3.3, 3.2, 0.83, 5e-4, 505),
            (3.1, 3.0, 0.85, 5.2e-4, 490), (9.0, 14.0, 0.40, 5e-4, 120)]
    with open(seq, "w") as f:
        f.write("#Siril sequence file\nS 'pp_all_' 1 7 6 5 2 6 0 0 0\nL 1\n")
        f.writelines(f"I {k} {1 if k < 7 else 0}\n" for k in range(1, 8))
        for k, (fw, wf, ro, bg, ns) in enumerate(rows):
            f.write(f"R0 {fw} {wf} {ro} 0 {bg} {ns} H 1 0.001 {k * 2.5} -0.001 1 {k} 0 0 1\n")
        f.write("R0 0 0 0 0 0 0 H 0 0 0 0 0 0 0 0 0\n")
    r = call("sequence_report", {"seq": os.path.join(out["cwd"], "pp_all"), "groups": {"a": [1, 3], "b": [4, 7]}, "list": "all"})
    assert not r.get("isError"), r
    rep = json.loads(r["content"][0]["text"])
    assert rep["subs"] == 7 and rep["registered"] == 6 and rep["selected"] == 6 and rep["reference_index"] == 3
    flagged = {f["index"]: f["why"] for f in next(v for k, v in rep.items() if k.startswith("stand_out"))}
    assert set(flagged) == {6, 7} and "not registered" in flagged[7] and any("soft" in w for w in flagged[6])
    assert rep["groups"]["a"]["registered"] == 3 and rep["groups"]["b"]["registered"] == 3
    assert rep["frames"][1]["shift_px"] == [2.5, 1.0] and abs(rep["frames"][0]["rotation_deg"] + 0.057) < 0.01
    assert call("sequence_report", {"seq": os.path.join(out["cwd"], "nothing")}).get("isError")


def test_image_stats_reports_the_levels_a_stretch_is_set_from(env, tmp_path):
    from astropy.io import fits
    c, m = env["client"], env["m"]
    tid = _task_on_disk(m)
    rng = np.random.default_rng(5)
    img = (0.05 + 0.0002 * rng.standard_normal((3, 200, 300))).astype(np.float32)
    img[:, 80:120, 100:200] += 0.004
    p = tmp_path / "lin.fits"
    fits.PrimaryHDU(img).writeto(p)
    r = c.post(f"/mcp/{tid}", json={"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": "image_stats", "arguments": {"path": str(p), "stars": False}}},
               headers={"Authorization": "Bearer tok"}).json()["result"]
    lv = json.loads(r["content"][0]["text"])["levels"]
    assert 0.049 < lv["black_point_without_clipping"] < 0.05 and 0.0003 < lv["sky_above_that_black_point"] < 0.001
    assert lv["above_sky_in_noise_sigmas"]["p99"] > 10


def _append_delta(cur: str, delta: str, at):
    """webui/static/agent.js appendDelta, the browser's rule for a streamed delta."""
    if not isinstance(at, int) or at > len(cur):
        return cur + delta
    have = len(cur) - at
    return cur if have >= len(delta) else cur + delta[have:]


def test_streamed_thinking_is_not_shown_twice():
    """The events reach the browser holding the chat's live dicts and are serialised later (the SSE queue): the message's first "entry" then
    already holds the deltas queued after it, and the browser showed the first words of the thinking twice ("Hrm, I need toHrm, I need to").
    Each delta says where it starts; the browser appends only what it does not have."""
    from webui.agent.omp import OmpBridge
    held = []
    b = OmpBridge("t", [], {}, "/", lambda kind, payload: held.append((kind, payload)))     # by reference, like the queue
    words = ["Hrm, ", "I need ", "to look ", "at the ", "image."]
    for w in words:
        b._message_update({"messageId": "m1", "assistantMessageEvent": {"type": "thinking_delta", "delta": w}})
    b._message_update({"messageId": "m1", "assistantMessageEvent": {"type": "text_delta", "delta": "Looking."}})
    wire = [json.loads(json.dumps({"kind": k, **p}, default=str)) for k, p in held]          # serialised after the stream, as the queue does
    first = next(e for e in wire if e["kind"] == "entry")
    assert first["entry"]["thinking"] == "".join(words)                                       # the race: the entry already holds every delta

    def replay(use_at: bool):
        e = None
        for ev in wire:
            if ev["kind"] == "entry":
                e = dict(ev["entry"])
            elif ev["kind"] == "delta":
                ch = ev["channel"]
                e[ch] = _append_delta(e.get(ch, ""), ev["delta"], ev["at"] if use_at else None)
        return e
    assert replay(False)["thinking"] == "".join(words) * 2                                    # the bug, without the offsets
    got = replay(True)
    assert got["thinking"] == "".join(words) and got["text"] == "Looking."
    # a chat opened mid-stream: the snapshot has part of it, the queue the deltas from the subscription on
    snap = "Hrm, I need "
    cur = snap
    for ev in [e for e in wire if e["kind"] == "delta" and e["channel"] == "thinking"][1:]:
        cur = _append_delta(cur, ev["delta"], ev["at"])
    assert cur == "".join(words)
    js = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "webui", "static", "agent.js"), encoding="utf-8").read()
    assert "function appendDelta(cur, delta, at)" in js and "appendDelta(e[ch] || \"\", ev.delta, ev.at)" in js


def test_rcastro_tool_input_range_and_fit_extension(tmp_path, monkeypatch):
    """run_tool's RC-Astro path: input above 1 is refused (the CLI would rescale the whole image), and a .fit output is
    written by the CLI as .fits then renamed (the CLI has no writer for .fit), the SXT star image following it."""
    from sirilpipe import fitsio, tools
    from webui.agent import ops
    a = np.full((3, 16, 16), 0.2, np.float32)
    src = str(tmp_path / "in.fit")
    fitsio.write_rgb(src, a * 6, None)
    seen = {}

    def fake_run(name, s, d, **kw):
        seen["dst"] = d
        fitsio.write_rgb(d, a, None)
        stars = d[:-5] + "-stars.fits"
        fitsio.write_rgb(stars, a, None)
        return {"stars_path": stars}
    monkeypatch.setattr(tools.rcastro, "run", fake_run)
    monkeypatch.setattr(ops, "rc_effective", lambda n, o: o)
    noop = lambda *x, **k: None
    r = ops._tool({"tool": "bxt", "input": src, "output": str(tmp_path / "o.fit")}, noop, noop)
    assert not r["ok"] and "> 1" in r["error"] and "dst" not in seen
    fitsio.write_rgb(src, a, None)
    r = ops._tool({"tool": "sxt", "input": src, "output": str(tmp_path / "o.fit"), "options": {"stars": True}}, noop, noop)
    assert r["ok"], r
    assert seen["dst"].endswith(".fits") and os.path.isfile(tmp_path / "o.fit") and not os.path.exists(seen["dst"])
    assert r["meta"]["stars_path"] == str(tmp_path / "o-stars.fit") and os.path.isfile(r["meta"]["stars_path"])


def test_the_craft_tools_run_through_the_agents_own_interface(env):
    """normalise_subs / blend_exposures / the new run_tool steps: listed, queued as jobs, paths held to the task's folder."""
    from sirilpipe import fitsio
    from astropy.io import fits
    c, m = env["client"], env["m"]
    tid = _task_on_disk(m)
    h = {"Authorization": "Bearer tok"}

    def rpc(method, params):
        return c.post(f"/mcp/{tid}", json={"jsonrpc": "2.0", "id": 3, "method": method, "params": params}, headers=h).json()["result"]
    tools = {t["name"]: t for t in rpc("tools/list", {})["tools"]}
    assert {"normalise_subs", "blend_exposures"} <= set(tools)
    assert {"survey_bge", "hms", "ha_leak", "palette", "own_colour"} <= set(tools["run_tool"]["inputSchema"]["properties"]["tool"]["enum"])
    assert "linear" in tools["quality_report"]["inputSchema"]["properties"]
    work = m.ctx(tid).work_dir if hasattr(m, "ctx") else os.path.join(m.task_dir(tid), "work")
    os.makedirs(work, exist_ok=True)
    rng = np.random.default_rng(5)
    for n, t in (("l", 60.0), ("s", 15.0)):
        a = (0.02 * t / 60 + rng.normal(0, 1e-4, (3, 200, 200))).astype(np.float32)
        for y, x in rng.integers(30, 170, (25, 2)) if n == "l" else ():
            a[:, y - 1:y + 2, x - 1:x + 2] += 0.05
        fitsio.write_rgb(os.path.join(work, n + ".fit"), a, fits.Header({"EXPTIME": t}))
    stacks = [{"path": os.path.join(work, "l.fit")}, {"path": os.path.join(work, "s.fit")}]
    r = rpc("tools/call", {"name": "blend_exposures", "arguments": {"stacks": stacks, "output": os.path.join(work, "o.fit"), "wait_s": 60}})
    assert not r.get("isError"), r
    assert os.path.isfile(os.path.join(work, "o.fit"))
    r = rpc("tools/call", {"name": "blend_exposures", "arguments": {"stacks": stacks, "output": str(env["images"] / "o.fit")}})
    assert r.get("isError") and not (env["images"] / "o.fit").exists()
