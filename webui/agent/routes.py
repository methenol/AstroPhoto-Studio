"""HTTP routes of the processing agent: settings, tasks and their chat (Server-Sent Events), the skills and notes the
agent keeps, and the MCP endpoint its omp process calls back on (``/mcp/<task id>``, bearer token per task)."""
from __future__ import annotations

import asyncio
import hmac
import json
import os
import re
import shutil

from fastapi import APIRouter, Body, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse

from . import mcp, settings as settings_mod
from . import tools as _tools  # noqa: F401  (registers the MCP tools)
from .tasks import TaskContext, TaskManager, omp_version

MANAGER: dict = {}
INSTRUCTIONS = """AstroPhoto Studio: the image library, the studio's Siril pipeline, Siril itself (scripts), GraXpert, StarNet2,
RC-Astro, Cosmic Clarity, reference imagery and your eyes (view_image / compare_images / image_stats). Heavy work runs in
the server's job queue one job at a time; tools that queue work wait up to wait_s and otherwise return a job id for
wait_job. Paths may be absolute or relative to your task work folder. Every image you view is also shown to the user."""


def manager() -> TaskManager:
    return MANAGER["m"]


def _same_origin(request: Request):
    """Browser requests that change state must come from this page (no cross-site form posts at the agent)."""
    origin = request.headers.get("origin")
    if origin:
        host = request.headers.get("host", "")
        if not re.match(rf"^https?://{re.escape(host)}$", origin):
            raise HTTPException(403, "cross-site request refused")


def _logging():
    """The agent's own log lines (lifecycle, failures) in the container log: INFO and up of the agent.* loggers on stderr."""
    import logging
    lg = logging.getLogger("agent")
    if not lg.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("[agent] %(asctime)s %(levelname)s %(name)s: %(message)s", "%H:%M:%S"))
        lg.addHandler(h)
        lg.setLevel(logging.INFO)
        lg.propagate = False


def mount(app, srv):
    _logging()
    m = TaskManager(srv)
    MANAGER["m"] = m
    r = APIRouter()

    def task_or_404(tid: str) -> dict:
        try:
            return m.load(tid)
        except KeyError:
            raise HTTPException(404, f"no agent task {tid}") from None

    # ----------------------------------------------------------------------------------- settings
    @r.get("/api/agent/settings")
    def get_settings():
        s = m.settings()
        return {"settings": settings_mod.public(s), "omp": omp_version(), "running": len(m.bridges),
                "reasoning_levels": list(settings_mod.REASONING), "thinking_formats": list(settings_mod.THINKING_FORMATS)}

    @r.put("/api/agent/settings")
    def put_settings(request: Request, body: dict = Body(...)):
        _same_origin(request)
        before = m.settings()
        try:
            s = settings_mod.save(srv.CONFIG["workdir"], body)
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        if not s.get("enabled"):
            m.stop_all()
        elif any(before.get(k) != s.get(k) for k in ("base_url", "model", "api_key", "reasoning_effort", "context_window", "max_tokens",
                                                       "thinking_format", "vision")):
            m.restart_all()
        return get_settings()

    @r.post("/api/agent/settings/test")
    def test_settings(request: Request, body: dict = Body(default={})):
        _same_origin(request)
        s = m.settings()
        for k, v in (body or {}).items():
            if k in settings_mod.FIELDS and v is not None and not (k == "api_key" and v == ""):
                s[k] = settings_mod._coerce(k, v)
        return settings_mod.test_connection(s)

    # ----------------------------------------------------------------------------------- tasks
    @r.get("/api/agent/tasks")
    def list_tasks(folder: str | None = None):
        tasks = m.list()
        if folder:
            tasks = [t for t in tasks if t.get("folder") == folder]
        s = m.settings()
        return {"tasks": tasks, "enabled": bool(s.get("enabled")), "configured": bool(s.get("base_url") and s.get("model")),
                "working": m.working_count(), "max_working": s.get("max_working")}

    @r.post("/api/agent/tasks")
    def create_task(request: Request, body: dict = Body(...)):
        _same_origin(request)
        folder = (body.get("folder") or "").strip() or None
        goal = (body.get("goal") or "").strip()
        if not folder and not goal:
            raise HTTPException(400, "give a dataset folder or tell the agent what to do")
        try:
            return m.create(folder, goal, body.get("title"), origin="ui", unattended=bool(body.get("unattended")),
                            start_now=bool(body.get("start_now")))
        except HTTPException:
            raise
        except RuntimeError as e:
            raise HTTPException(409, str(e)) from None

    @r.get("/api/agent/tasks/{tid}")
    def get_task(tid: str):
        task_or_404(tid)
        snap = m.snapshot(tid)
        return JSONResponse(json.loads(json.dumps(snap, default=str)))

    @r.delete("/api/agent/tasks/{tid}")
    def delete_task(request: Request, tid: str):
        _same_origin(request)
        task_or_404(tid)
        m.delete(tid)
        return {"ok": True}

    @r.post("/api/agent/tasks/{tid}/message")
    def message(request: Request, tid: str, body: dict = Body(...)):
        _same_origin(request)
        task_or_404(tid)
        text = (body.get("text") or "").strip()
        images = [i for i in (body.get("images") or []) if isinstance(i, dict) and isinstance(i.get("data"), str)][:6]
        if not text and not images:
            raise HTTPException(400, "empty message")
        for i in images:
            if len(i["data"]) > 14_000_000:
                raise HTTPException(413, "an attached image is larger than 10 MB")
            i["data"] = re.sub(r"^data:[^;]+;base64,", "", i["data"])
        try:
            m.send(tid, text or "(see the attached image)", images, body.get("mode") or "auto")
        except RuntimeError as e:
            raise HTTPException(409, str(e)) from None
        return {"ok": True}

    @r.post("/api/agent/tasks/{tid}/abort")
    def abort(request: Request, tid: str):
        _same_origin(request)
        task_or_404(tid)
        m.abort(tid)
        return {"ok": True}

    @r.post("/api/agent/tasks/{tid}/stop")
    def stop(request: Request, tid: str):
        _same_origin(request)
        task_or_404(tid)
        cancelled = m.halt(tid)
        return {"ok": True, "cancelled_jobs": cancelled}

    @r.post("/api/agent/tasks/{tid}/start")
    def start_now(request: Request, tid: str):
        _same_origin(request)
        t = task_or_404(tid)
        if t.get("state") != "queued":
            raise HTTPException(409, "the task is not waiting in the queue")
        try:
            m.launch(tid)
        except RuntimeError as e:
            m.update(tid, lambda tt: tt.update(state="queued"))
            raise HTTPException(409, str(e)) from None
        return m.public(tid)

    @r.post("/api/agent/tasks/{tid}/cancel")
    def cancel_task(request: Request, tid: str):
        _same_origin(request)
        task_or_404(tid)
        m.cancel(tid)
        return m.public(tid)

    @r.post("/api/agent/tasks/{tid}/resume")
    def resume(request: Request, tid: str):
        _same_origin(request)
        task_or_404(tid)
        try:
            m.ensure_running(tid)
        except RuntimeError as e:
            raise HTTPException(409, str(e)) from None
        return {"ok": True}

    @r.post("/api/agent/tasks/{tid}/compact")
    def compact(request: Request, tid: str):
        _same_origin(request)
        task_or_404(tid)
        b = m.bridges.get(tid)
        if not b or not b.ready:
            raise HTTPException(409, "the agent is not running")
        b.compact()
        return {"ok": True}

    @r.post("/api/agent/tasks/{tid}/thinking")
    def thinking(request: Request, tid: str, body: dict = Body(...)):
        _same_origin(request)
        task_or_404(tid)
        lvl = body.get("level")
        if lvl not in settings_mod.REASONING:
            raise HTTPException(400, f"level must be one of {', '.join(settings_mod.REASONING)}")
        b = m.bridges.get(tid)
        if not b or not b.ready:
            raise HTTPException(409, "the agent is not running")
        b.set_thinking(lvl)
        return {"ok": True}

    @r.get("/api/agent/gallery")
    def gallery():
        """The final image of every agent task (all tasks, newest first), for the Agent tab's gallery."""
        items = []
        for t in m.list():
            for o in t.get("outputs") or []:
                if o.get("final") and o.get("jpg") and os.path.isfile(o["jpg"]):
                    size = None
                    try:
                        from PIL import Image
                        with Image.open(o["jpg"]) as im:
                            size = list(im.size)
                    except Exception:                                  # noqa: BLE001
                        pass
                    items.append({"task": t["id"], "task_title": t.get("title"), "object": t.get("object"), "name": o.get("name"),
                                  "jpg": o["jpg"], "tif": o.get("tif") if o.get("tif") and os.path.isfile(o["tif"]) else None,
                                  "at": o.get("at") or t.get("finished") or t.get("updated"), "size": size, "summary": t.get("summary")})
        items.sort(key=lambda x: x.get("at") or 0, reverse=True)
        return {"items": items}

    @r.get("/api/agent/tasks/{tid}/captures/{name}")
    def capture(tid: str, name: str):
        task_or_404(tid)
        if not re.fullmatch(r"[A-Za-z0-9_.\-]+\.jpg", name):
            raise HTTPException(400, "bad name")
        p = os.path.join(m.task_dir(tid), "captures", name)
        if not os.path.isfile(p):
            raise HTTPException(404)
        return FileResponse(p, media_type="image/jpeg", headers={"Cache-Control": "max-age=86400, immutable"})

    @r.get("/api/agent/tasks/{tid}/captures")
    def capture_list(tid: str):
        task_or_404(tid)
        d = os.path.join(m.task_dir(tid), "captures")
        names = sorted(os.listdir(d)) if os.path.isdir(d) else []
        return {"captures": names[-400:]}

    @r.get("/api/agent/tasks/{tid}/events")
    async def events(tid: str, request: Request):
        task_or_404(tid)
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue(maxsize=20000)
        sub = m.subscribe(tid, loop, q)
        start_error = None
        if m.load(tid).get("state") not in ("starting", "working"):
            pass        # looking at a chat never starts an agent: queued (its turn comes), stopped, done, waiting (it resumes when you write)
        elif m.settings().get("enabled"):
            try:
                await asyncio.to_thread(m.ensure_running, tid)
            except RuntimeError as e:
                start_error = str(e)
        else:
            start_error = "the processing agent is switched off (Agent settings)"

        async def gen():
            try:
                snap = m.snapshot(tid)
                if start_error:
                    snap["error"] = start_error
                yield f"data: {json.dumps(snap, default=str)}\n\n"
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        ev = await asyncio.wait_for(q.get(), 15)
                    except asyncio.TimeoutError:
                        yield ": ping\n\n"
                        continue
                    yield f"data: {json.dumps(ev, default=str)}\n\n"
            finally:
                m.unsubscribe(tid, sub)
        return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    # ----------------------------------------------------------------------------------- skills / notes / prompt
    def skills_dir() -> str:
        if not m._seeded:
            m.seed_workspace()
        return os.path.join(m.workspace, ".omp", "skills")

    def _skill_meta(p: str) -> dict:
        txt = open(p, encoding="utf-8", errors="replace").read()
        fm = re.match(r"^---\n(.*?)\n---", txt, re.S)
        meta = {}
        if fm:
            for ln in fm.group(1).splitlines():
                if ":" in ln:
                    k, v = ln.split(":", 1)
                    meta[k.strip()] = v.strip().strip("\"'")
        return meta

    @r.get("/api/agent/skills")
    def skills():
        d = skills_dir()
        ledger = {}
        try:
            ledger = json.load(open(os.path.join(m.workspace, ".omp", "shipped.json")))
        except (OSError, ValueError):
            pass
        out = []
        for name in sorted(os.listdir(d)):
            p = os.path.join(d, name, "SKILL.md")
            if not os.path.isfile(p):
                continue
            meta = _skill_meta(p)
            rel = os.path.relpath(p, m.workspace)
            from .tasks import _sha
            shipped = rel in ledger
            out.append({"name": name, "description": meta.get("description", ""), "modified": os.path.getmtime(p),
                        "origin": ("shipped" if shipped and _sha(p) == ledger[rel] else "shipped, edited" if shipped else "agent / user")})
        return {"skills": out, "folder": d}

    def _skill_path(name: str) -> str:
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", name):
            raise HTTPException(400, "a skill name is lower-case letters, digits and dashes")
        return os.path.join(skills_dir(), name, "SKILL.md")

    @r.get("/api/agent/skills/{name}")
    def skill_get(name: str):
        p = _skill_path(name)
        if not os.path.isfile(p):
            raise HTTPException(404)
        return {"name": name, "content": open(p, encoding="utf-8").read()}

    @r.put("/api/agent/skills/{name}")
    def skill_put(request: Request, name: str, body: dict = Body(...)):
        _same_origin(request)
        p = _skill_path(name)
        content = str(body.get("content") or "")
        parts = content.split("---", 2)
        if not content.startswith("---") or len(parts) < 3 or "description:" not in parts[1]:
            raise HTTPException(400, "a skill starts with frontmatter: ---, name: ..., description: ..., ---")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.write(content)
        return {"ok": True}

    @r.delete("/api/agent/skills/{name}")
    def skill_delete(request: Request, name: str):
        _same_origin(request)
        p = _skill_path(name)
        if not os.path.isfile(p):
            raise HTTPException(404)
        shutil.rmtree(os.path.dirname(p), ignore_errors=True)
        return {"ok": True}

    DOCS = {"notes": "NOTES.md", "system": os.path.join(".omp", "SYSTEM.md")}

    @r.get("/api/agent/docs/{doc}")
    def doc_get(doc: str):
        if doc not in DOCS:
            raise HTTPException(404)
        skills_dir()
        p = os.path.join(m.workspace, DOCS[doc])
        return {"doc": doc, "content": open(p, encoding="utf-8").read() if os.path.isfile(p) else ""}

    @r.put("/api/agent/docs/{doc}")
    def doc_put(request: Request, doc: str, body: dict = Body(...)):
        _same_origin(request)
        if doc not in DOCS:
            raise HTTPException(404)
        p = os.path.join(m.workspace, DOCS[doc])
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.write(str(body.get("content") or ""))
        return {"ok": True, "note": "used from the next start of each task's agent" if doc == "system" else ""}

    # ----------------------------------------------------------------------------------- MCP
    import anyio
    # MCP calls run in their own worker threads: one may wait on a job for up to 30 minutes, and several agents' long waits must
    # never take the threads the UI's own requests use (AnyIO's default pool)
    mcp_threads = anyio.CapacityLimiter(64)

    @r.post("/mcp/{tid}")
    async def mcp_endpoint(request: Request, tid: str, request_body: dict | list = Body(...)):
        return await anyio.to_thread.run_sync(_mcp, request, tid, request_body, limiter=mcp_threads)

    def _mcp(request: Request, tid: str, request_body):
        try:
            t = m.load(tid)
        except KeyError:
            raise HTTPException(404, "no such task") from None
        auth = request.headers.get("authorization") or ""
        if not hmac.compare_digest(auth, f"Bearer {t.get('token', '')}"):
            raise HTTPException(401, "bad token")
        ctx = TaskContext(m, tid)
        msgs = request_body if isinstance(request_body, list) else [request_body]
        out = [x for x in (mcp.handle(ctx, msg, INSTRUCTIONS, srv.__version__) for msg in msgs) if x is not None]
        if not out:
            return Response(status_code=202)
        return JSONResponse(out if isinstance(request_body, list) else out[0])

    @r.get("/mcp/{tid}")
    def mcp_get(tid: str):
        return JSONResponse({"jsonrpc": "2.0", "error": {"code": -32000, "message": "Method not allowed."}, "id": None}, status_code=405,
                            headers={"Allow": "POST"})

    @r.delete("/mcp/{tid}")
    def mcp_delete(tid: str):
        return Response(status_code=405, headers={"Allow": "POST"})

    app.include_router(r)


    import atexit
    atexit.register(m.stop_all)
    return m
