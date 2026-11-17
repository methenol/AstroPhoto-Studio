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
    assert _wait(lambda: m.bridges.get(tid) and len([e for e in m.bridges[tid].chat.entries if e["kind"] == "tool"]) >= 1)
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
    assert not r.get("isError"), r
    outs = m.load(tid)["outputs"]
    assert len(outs) == 1 and outs[0]["final"]
    jpg, tif = outs[0]["jpg"], outs[0]["tif"]
    assert os.path.isfile(jpg) and os.path.isfile(tif) and Image.open(jpg).size == (80, 60)
    assert tifffile.imread(tif).dtype == np.uint16
    r = call("finish_task", {"summary": "done: the chain was ..."})
    assert not r.get("isError")
    t = m.load(tid)
    assert t["state"] == "done" and t["summary"].startswith("done")
    items = c.get("/api/agent/gallery").json()["items"]
    assert items and items[0]["task"] == tid and items[0]["tif"] == tif
    assert c.get("/api/download", params={"path": jpg}).status_code in (200, 403)    # served only from the output volume
