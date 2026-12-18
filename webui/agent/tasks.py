"""Agent tasks: one processing request ("make the best picture of this dataset"), its chat, its files and its agent.

Layout under ``<workdir>/agent/``:

    settings.json                the LLM endpoint and the on / off switch (settings.py)
    workspace/                   the agent's own folder, shared by every task (omp's cwd: its skills are found here)
        .omp/SYSTEM.md           the system prompt (tracks the shipped one until you edit it)
        .omp/skills/<n>/SKILL.md the skills: shipped ones (updated while unchanged) and the agent's own
        NOTES.md                 the agent's notes across tasks
        scripts/                 Siril / Python scripts: shipped ones (agent/scripts: the pipeline's ImageMM) and the agent's own
        reference/               the shipped reference documents (replaced on every start)
    tasks/<id>/
        task.json                dataset, goal, state, outputs, the jobs it started, its MCP token
        work/                    the agent's scratch folder for this task (scripts, intermediate FITS)
        captures/                every image the agent looked at (shown in the chat)
        sessions/                omp's session files (the conversation, resumed after a restart)
        omp/                     omp's agent folder for this task (models.yml, config.yml, mcp.json)
        TASK.md                  the task's facts, appended to the system prompt

One omp process per open task, at most ``max_running`` at once; a task's agent stops after ``idle_minutes`` with
nothing to do and nobody watching, and is resumed (same session) when the chat is opened again or a job it started
ends.  The MCP endpoint is ``/mcp/<task id>`` with the task's bearer token.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import secrets
import shutil
import subprocess
import threading
import time
import uuid

from . import settings as settings_mod
from .omp import OmpBridge

log = logging.getLogger("agent.tasks")

OMP_TOOLS = "read,write,edit,grep,glob,bash,eval,todo,web_search"
MCP_TIMEOUT_MS = 40 * 60 * 1000              # one MCP call may wait up to 30 min (wait_s) plus the work it reports
# shell commands that would let the agent idle instead of waiting on a job with wait_job
IDLE_COMMANDS = ("sleep*", "*/sleep *", "*; sleep *", "*&& sleep *", "usleep*", "watch *", "*time.sleep(*", "read -t*")
# the studio's own code: the agent processes with Siril, it does not study or copy the pipeline (read / grep / glob refused there,
# and shell commands naming it denied)
STUDIO_CODE = ("/app/sirilpipe", "/app/webui", "/app/astrophoto", "/app/tools")
TERMINAL = ("done", "error", "cancelled", "interrupted")
UNATTENDED_NUDGES = 3                       # an unattended task whose agent stops without finishing is told to go on this often
TEMPLATE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "agent")


def _yaml(s: str) -> str:
    return json.dumps(s)


def _sha(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _write(path: str, text: str, mode: int | None = None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    if mode is not None:
        os.chmod(tmp, mode)
    os.replace(tmp, path)


def omp_command() -> str:
    return os.environ.get("OMP_COMMAND") or shutil.which("omp") or "omp"


_OMP_VERSION: dict = {}


def omp_version() -> dict:
    """Is Oh My Pi installed (the image's /usr/local/bin/omp), and which version."""
    if _OMP_VERSION.get("t", 0) > time.time() - 300:
        return _OMP_VERSION["v"]
    cmd = omp_command()
    try:
        r = subprocess.run([cmd, "--version"], capture_output=True, text=True, timeout=30)
        v = {"ok": r.returncode == 0, "version": (r.stdout or r.stderr).strip().splitlines()[-1] if (r.stdout or r.stderr).strip() else None, "command": cmd}
    except (OSError, subprocess.TimeoutExpired) as e:
        v = {"ok": False, "version": None, "command": cmd, "error": f"{type(e).__name__}: {e}"}
    _OMP_VERSION.update(t=time.time(), v=v)
    return v


class TaskContext:
    """What a tool call knows about its task (webui/agent/tools.py)."""

    def __init__(self, mgr: "TaskManager", tid: str):
        self.mgr = mgr
        self.task_id = tid
        self.srv = mgr.srv
        self.task_dir = mgr.task_dir(tid)
        self.work_dir = os.path.join(self.task_dir, "work")
        self.captures_dir = os.path.join(self.task_dir, "captures")
        self.workspace = mgr.workspace
        os.makedirs(self.work_dir, exist_ok=True)
        os.makedirs(self.captures_dir, exist_ok=True)

    @property
    def task(self) -> dict:
        return self.mgr.load(self.task_id)

    @property
    def vision(self) -> bool:
        return bool(self.mgr.settings().get("vision", True))

    def capture(self, jpeg: bytes, label: str) -> str:
        name = f"{int(time.time() * 1000)}_{re.sub(r'[^A-Za-z0-9_-]+', '_', label)[:50].strip('_') or 'image'}.jpg"
        with open(os.path.join(self.captures_dir, name), "wb") as f:
            f.write(jpeg)
        self.mgr.broadcast(self.task_id, {"kind": "capture", "name": name, "label": label, "at": int(time.time() * 1000)})
        return name

    def track_job(self, job_id: str):
        self.mgr.update(self.task_id, lambda t: t.setdefault("jobs", []).append({"id": job_id, "seen": False, "at": time.time()}))

    def job_seen(self, job_id: str):
        def f(t):
            for j in t.get("jobs", []):
                if j["id"] == job_id:
                    j["seen"] = True
        self.mgr.update(self.task_id, f)

    def add_output(self, out: dict):
        def f(t):
            outs = t.setdefault("outputs", [])
            outs[:] = [o for o in outs if o.get("jpg") != out.get("jpg")]
            if out.get("final"):
                for o in outs:
                    o["final"] = False
            outs.append(out)
        self.mgr.update(self.task_id, f)
        self.mgr.broadcast(self.task_id, {"kind": "outputs", "outputs": self.task.get("outputs", [])})

    def finish(self, summary: str):
        self.mgr.update(self.task_id, lambda t: t.update(state="done", summary=summary, finished=time.time()))
        self.mgr.broadcast(self.task_id, {"kind": "task", "task": self.mgr.public(self.task_id)})

    def interrupted(self) -> bool:
        return self.task_id in self.mgr.aborted

    def siril(self, restart: bool = False, cwd: str | None = None):
        """This task's live Siril session (started on first use, or restarted)."""
        return self.mgr.siril_session(self.task_id, restart=restart, cwd=cwd)


class TaskManager:
    def __init__(self, srv):
        self.srv = srv
        self.lock = threading.RLock()
        self.bridges: dict[str, OmpBridge] = {}
        self.subs: dict[str, list] = {}
        self.aborted: set[str] = set()
        self._cache: dict[str, dict] = {}
        self._started = False
        self._seeded = False
        self._launched: set[str] = set()           # tasks whose agent this server process started (others were interrupted)
        self.sirils: dict = {}                      # task id -> SirilSession (siril_session.py)

    # ------------------------------------------------------------------------------------------- paths
    @property
    def root(self) -> str:
        return os.path.join(self.srv.CONFIG["workdir"], "agent")

    @property
    def workspace(self) -> str:
        return os.path.join(self.root, "workspace")

    def task_dir(self, tid: str) -> str:
        if not re.fullmatch(r"[a-f0-9]{6,32}", tid or ""):
            raise KeyError(tid)
        return os.path.join(self.root, "tasks", tid)

    def settings(self) -> dict:
        return settings_mod.load(self.srv.CONFIG["workdir"])

    # ------------------------------------------------------------------------------------------- background
    def start_background(self):
        """The job watcher, the queue dispatcher and the idle reaper.  Started by the server's main() once its folders are set
        (never from a request): the threads pin the output folder they were started for and stop if it changes, so they can never
        act on another folder (a test's, or the repository's)."""
        if self._started:
            return
        self._started = True
        self._bg_root = self.root
        threading.Thread(target=self._jobs_loop, name="agent-jobs", daemon=True).start()
        threading.Thread(target=self._reaper_loop, name="agent-reaper", daemon=True).start()

    def _bg_ok(self) -> bool:
        if self.root != self._bg_root:
            log.warning("the output folder changed (%s -> %s): the agent's background threads stop", self._bg_root, self.root)
            self._started = False
            return False
        return True

    def _reaper_loop(self):
        while self._bg_ok():
            time.sleep(60)
            if not self._bg_ok():
                return
            try:
                self.reap()
            except Exception:                                          # noqa: BLE001
                log.exception("agent reaper")

    def reap(self, now: float | None = None):
        """Stop the agents that have nothing to do: idle, nobody watching, no job of theirs running, for idle_minutes."""
        now = now or time.time()
        idle_s = 60 * float(self.settings().get("idle_minutes") or 30)
        with self.lock:
            items = list(self.bridges.items())
        for tid, b in items:
            if b.busy or self.subs.get(tid) or self._has_active_job(tid):
                continue
            if now - max(b.last_activity, b.started_at) > idle_s:
                log.info("agent %s idle for %.0f min: stopping it", tid, (now - b.last_activity) / 60)
                self.stop(tid, state=None)
        for tid, s in list(self.sirils.items()):        # a Siril session whose agent is gone
            if tid not in self.bridges and now - s.last_used > 120:
                self.close_siril(tid)
        self.clean_finished()

    CLEAN_STATES = ("done", "stopped", "cancelled", "error")

    def clean_finished(self) -> int:
        """The agent setting ``cleanup_intermediates`` (default on): every finished task (done / stopped / cancelled / error)
        with no agent alive, no Siril session and no job of its own running loses every image in its work folder - step
        images, Siril sequences, ``drizztmp`` (sirilpipe.cleanup.agent_task); its outputs are in the dataset's exports - once per finish (``cleaned`` >= ``updated``).  Returns the bytes freed."""
        from sirilpipe import cleanup
        if not self.settings().get("cleanup_intermediates", True):
            return 0
        freed = 0
        for t in self._all():
            tid = t.get("id")
            if not tid or t.get("state") not in self.CLEAN_STATES or tid in self.bridges or tid in self.sirils:
                continue
            if (t.get("cleaned") or 0) >= (t.get("updated") or 0) or self._has_active_job(tid, t):
                continue
            try:
                n = cleanup.agent_task(self.task_dir(tid))
                freed += n
                self.update(tid, lambda x: x.update(cleaned=time.time() + 1, cleaned_bytes=(x.get("cleaned_bytes") or 0) + n))
                if n:
                    log.info("agent task %s (%s): intermediate files removed (%s)", tid, t.get("state"), cleanup.human(n))
            except Exception as e:                                    # noqa: BLE001
                log.warning("agent task %s: intermediate files not removed: %s", tid, e)
        return freed

    def _has_active_job(self, tid: str, t: dict | None = None) -> bool:
        t = t or self.load(tid)
        return any((self.srv.JOBS.get(j["id"]) or {}).get("state") in ("queued", "running", "paused") for j in t.get("jobs", []))

    def recover(self):
        """After a server restart: tasks that were starting or working lost their agent.  They resume (same session) with a note,
        in the agent queue's order; when the agent cannot run now they wait, marked as interrupted."""
        s = self.settings()
        ready = bool(s.get("enabled") and s.get("base_url") and s.get("model"))
        for t in sorted(self._all(), key=lambda t: t.get("started") or t.get("created") or 0):
            if t.get("state") not in ("starting", "working") or t["id"] in self.bridges:
                continue
            tid = t["id"]
            if not ready:
                self.update(tid, lambda tt: tt.update(state="waiting", state_detail="interrupted by a server restart"))
                continue
            # back into the queue at its original place; dispatch() starts it when there is room, then it is told what happened
            self._launched.add(tid)                              # launch() / _kickoff send the note when it starts
            self.update(tid, lambda tt: tt.update(state="queued", resume_note=True, queued_at=tt.get("queued_at") or tt.get("created")))
            log.info("agent task %s was interrupted by a server restart: queued to resume", tid)

    def _jobs_loop(self):
        try:
            self.recover()
        except Exception:                                              # noqa: BLE001
            log.exception("agent recovery")
        while True:
            time.sleep(3)
            if not self._bg_ok():
                return
            try:
                self.check_jobs()
                self.dispatch()
            except Exception:                                          # noqa: BLE001
                log.exception("agent job watcher")

    def check_jobs(self):
        """A job a task started has ended and the agent has not seen it (wait_job): tell the agent."""
        if not self.settings().get("enabled") or not self.settings().get("auto_wake", True):
            return
        tdir = os.path.join(self.root, "tasks")
        if not os.path.isdir(tdir):
            return
        for tid in os.listdir(tdir):
            try:
                t = self.load(tid)
            except (KeyError, OSError, ValueError):
                continue
            pending = [j for j in t.get("jobs", []) if not j.get("seen")]
            ended = []
            for j in pending:
                job = self.srv.JOBS.get(j["id"])
                if job is None or job.get("state") in TERMINAL:
                    ended.append((j, job))
            if not ended:
                continue
            ids = {j["id"] for j, _ in ended}

            def mark(task, ids=ids):
                for j in task.get("jobs", []):
                    if j["id"] in ids:
                        j["seen"] = True
            self.update(tid, mark)
            if t.get("state") in ("stopped", "cancelled", "queued", "done"):
                continue                                          # a finished task is not reopened by a leftover job's end
            lines = []
            for j, job in ended:
                if job is None:
                    lines.append(f"- job {j['id']}: gone from the server")
                else:
                    w = f"; {len(job.get('warnings') or [])} warning(s)" if job.get("warnings") else ""
                    lines.append(f"- job {j['id']} ({job.get('label') or job.get('kind')}): {job.get('state')} - {job.get('message')}{w}")
            msg = "[studio] " + ("A job you started has ended" if len(lines) == 1 else "Jobs you started have ended") + ":\n" + "\n".join(lines) + \
                  "\nInspect it with wait_job(job_id=...) and continue the task."
            try:
                self.send(tid, msg, mode="followUp", system=True)
            except Exception as e:                                     # noqa: BLE001
                log.warning("could not wake agent %s: %s", tid, e)

    # ------------------------------------------------------------------------------------------- tasks on disk
    def _task_file(self, tid: str) -> str:
        return os.path.join(self.task_dir(tid), "task.json")

    def load(self, tid: str) -> dict:
        p = self._task_file(tid)
        with self.lock:
            try:
                st = os.stat(p)
            except OSError:
                raise KeyError(tid) from None
            c = self._cache.get(tid)
            if c and c["mtime"] == st.st_mtime_ns:
                return c["task"]
            with open(p) as f:
                t = json.load(f)
            self._cache[tid] = {"mtime": st.st_mtime_ns, "task": t}
            return t

    def update(self, tid: str, fn) -> dict:
        with self.lock:
            t = json.loads(json.dumps(self.load(tid)))
            fn(t)
            t["updated"] = time.time()
            _write(self._task_file(tid), json.dumps(t, indent=1, default=str), 0o600)
            self._cache.pop(tid, None)
            return t

    def list(self) -> list[dict]:
        tdir = os.path.join(self.root, "tasks")
        out = []
        if os.path.isdir(tdir):
            for tid in os.listdir(tdir):
                try:
                    out.append(self.public(tid))
                except (KeyError, OSError, ValueError):
                    continue
        return sorted(out, key=lambda t: t.get("updated") or t.get("created") or 0, reverse=True)

    def public(self, tid: str) -> dict:
        t = self.load(tid)
        v = {k: t.get(k) for k in ("id", "title", "folder", "object", "goal", "state", "state_detail", "created", "updated", "started", "finished",
                                    "summary", "outputs", "origin", "client_ref", "unattended")}
        if t.get("state") == "queued":
            q = [x["id"] for x in self.queued()]
            v["position"] = q.index(tid) + 1 if tid in q else None
        b = self.bridges.get(tid)
        v["agent"] = b.status() if b else {"running": False, "ready": False, "busy": False}
        if b and b.busy:
            v["state"] = "working"
        v["jobs_active"] = [j["id"] for j in t.get("jobs", []) if (self.srv.JOBS.get(j["id"]) or {}).get("state") in ("queued", "running", "paused")]
        return v

    def create(self, folder: str | None, goal: str, title: str | None = None, origin: str = "ui", client_ref: str | None = None,
               unattended: bool = False, start_now: bool = False) -> dict:
        s = self.settings()
        if not s.get("enabled"):
            raise RuntimeError("the processing agent is switched off (Agent settings)")
        if not s.get("base_url") or not s.get("model"):
            raise RuntimeError("set the LLM endpoint and model in the Agent settings first")
        obj = None
        if folder:
            sess = self.srv.get_session(folder)
            try:
                st = sess.status()
                obj = st.get("object") or None
                if obj is None:
                    sess.scan()
                    obj = sess.status().get("object")
            except Exception:                                          # noqa: BLE001
                obj = None
        tid = uuid.uuid4().hex[:12]
        d = self.task_dir(tid)
        for sub in ("work", "captures", "sessions", "omp"):
            os.makedirs(os.path.join(d, sub), exist_ok=True)
        if not title and not folder:
            words = re.sub(r"\s+", " ", goal).strip()
            title = (words[:57].rsplit(" ", 1)[0] + "…") if len(words) > 60 else (words or "Agent task")
        t = {"id": tid, "title": title or (f"{obj or os.path.basename(str(folder).split(os.pathsep)[0])}" if folder else "Agent task"),
             "folder": folder, "object": obj, "goal": goal.strip(), "state": "starting", "created": time.time(), "updated": time.time(),
             "outputs": [], "jobs": [], "token": secrets.token_urlsafe(32), "origin": origin, "client_ref": client_ref,
             "unattended": bool(unattended), "queued_at": time.time(), "state_detail": None}
        if start_now or self.working_count() < int(s.get("max_working") or 1):
            _write(self._task_file(tid), json.dumps(t, indent=1), 0o600)
            self.launch(tid)
        else:
            t["state"] = "queued"
            _write(self._task_file(tid), json.dumps(t, indent=1), 0o600)
            log.info("agent task %s queued (%d working)", tid, self.working_count())
        return self.public(tid)

    def launch(self, tid: str):
        """Start a task's agent and hand it the task (a queued task, when its turn comes)."""
        self._launched.add(tid)
        self.update(tid, lambda t: t.update(state="starting", started=time.time()))
        self.ensure_running(tid)
        threading.Thread(target=self._kickoff, args=(tid,), daemon=True).start()
        self.broadcast(tid, {"kind": "task", "task": self.public(tid)})

    def working_count(self) -> int:
        """Tasks working on their own now: a busy agent, a task starting or working, or a job of theirs in the queue."""
        n = 0
        for t in self._all():
            b = self.bridges.get(t["id"])
            if (b is not None and b.busy) or t.get("state") in ("starting", "working") or self._has_active_job(t["id"], t):
                n += 1
        return n

    def queued(self) -> list[dict]:
        return sorted((t for t in self._all() if t.get("state") == "queued"), key=lambda t: t.get("queued_at") or t.get("created") or 0)

    def _all(self) -> list[dict]:
        tdir = os.path.join(self.root, "tasks")
        out = []
        if os.path.isdir(tdir):
            for tid in os.listdir(tdir):
                try:
                    out.append(self.load(tid))
                except (KeyError, OSError, ValueError):
                    continue
        return out

    def dispatch(self):
        """Start queued tasks, oldest first, while there is room."""
        s = self.settings()
        if not s.get("enabled") or not s.get("base_url") or not s.get("model"):
            return
        for t in self.queued():
            if self.working_count() >= int(s.get("max_working") or 1):
                return
            try:
                self.launch(t["id"])
            except RuntimeError as e:
                log.info("queued agent task %s not started yet: %s", t["id"], e)
                self.update(t["id"], lambda tt: tt.update(state="queued"))
                return

    def _kickoff(self, tid: str):
        b = self.bridges.get(tid)
        if self.load(tid).get("resume_note") and not self.load(tid).get("kicked_off"):
            self.update(tid, lambda t: t.update(resume_note=False))      # interrupted before it had the task: hand it the task
        if self.load(tid).get("resume_note") and b is not None:
            if b.history_loaded.wait(120):
                self.update(tid, lambda t: t.update(resume_note=False, state="working"))
                try:
                    b.prompt("[studio] The server restarted and your previous turn was interrupted. Jobs that were running were stopped "
                             "(state 'interrupted') and your live Siril session was closed (the next siril call starts a new one: load your "
                             "image again - the commands you ran are in work/scripts/siril-session.ssf). Check status and your work folder, rerun "
                             "what was cut short (wait_job shows each job) and continue the task from where you were.")
                except Exception as e:                                 # noqa: BLE001
                    b.note("error", f"Could not resume the agent: {e}")
            return
        if b is None or not b.history_loaded.wait(120):
            self.update(tid, lambda t: t.update(state="error"))
            if b:
                b.note("error", "The agent did not start within two minutes: check the Agent settings (endpoint, model) and the server log.")
            self.broadcast(tid, {"kind": "task", "task": self.public(tid)})
            return
        t = self.load(tid)
        if t.get("kicked_off"):
            return
        goal = t.get("goal") or "Make the most accurate and beautiful finished image this data allows."
        if t.get("folder"):
            text = (f"Process the dataset {t['folder']}" + (f" ({t['object']})" if t.get("object") else "") + " into a finished picture, "
                    "end to end.\n\nThe user's goal and guidance:\n" + goal +
                    "\n\nYou are the operator: read the skill processing-workflow (the map of the job), inspect the data and the object, plan "
                    "(todo), then make each decision yourself from this data - reason about the candidates Siril gives you, try them, compare, "
                    "choose. Judge the picture against the standard in skill image-assessment, and deliver with save_output(final=true) and "
                    "finish_task.")
            if t.get("unattended"):
                text += ("\n\nThis task is UNATTENDED (submitted automatically, nobody is watching the chat): never stop to ask a question - "
                         "decide yourself, note your decisions in the final summary, and keep working until finish_task.")
        else:
            text = goal
        self.update(tid, lambda t: t.update(kicked_off=time.time(), state="working"))
        try:
            b.prompt(text)
        except Exception as e:                                         # noqa: BLE001
            b.note("error", f"Could not send the task to the agent: {e}")

    def delete(self, tid: str):
        self.stop(tid, state=None)
        shutil.rmtree(self.task_dir(tid), ignore_errors=True)
        self._cache.pop(tid, None)

    # ------------------------------------------------------------------------------------------- workspace and omp config
    def seed_workspace(self):
        """Shipped prompt / skills / reference into the workspace; what the agent or the user changed is kept."""
        ws = self.workspace
        os.makedirs(os.path.join(ws, ".omp", "skills"), exist_ok=True)
        os.makedirs(os.path.join(ws, "scripts"), exist_ok=True)
        if not os.path.isdir(TEMPLATE):
            log.warning("agent template folder %s is missing", TEMPLATE)
            return
        ledger_p = os.path.join(ws, ".omp", "shipped.json")
        try:
            ledger = json.load(open(ledger_p))
        except (OSError, ValueError):
            ledger = {}
        pairs = [(os.path.join(TEMPLATE, "SYSTEM.md"), os.path.join(ws, ".omp", "SYSTEM.md")),
                 (os.path.join(TEMPLATE, "NOTES.md"), os.path.join(ws, "NOTES.md"))]
        sk = os.path.join(TEMPLATE, "skills")
        for root, _, files in os.walk(sk):
            for fn in files:
                src = os.path.join(root, fn)
                pairs.append((src, os.path.join(ws, ".omp", "skills", os.path.relpath(src, sk))))
        sc = os.path.join(TEMPLATE, "scripts")                    # shipped Siril scripts (pyscript): the pipeline's ImageMM
        for root, _, files in os.walk(sc):
            for fn in files:
                if fn.endswith((".py", ".ssf")):
                    src = os.path.join(root, fn)
                    pairs.append((src, os.path.join(ws, "scripts", os.path.relpath(src, sc))))
        for src, dst in pairs:
            if not os.path.isfile(src):
                continue
            rel = os.path.relpath(dst, ws)
            new = _sha(src)
            if not os.path.exists(dst):
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copyfile(src, dst)
                ledger[rel] = new
            elif rel.endswith("NOTES.md"):
                continue                                          # the agent's own from the first start on
            elif _sha(dst) == ledger.get(rel) and ledger.get(rel) != new:
                shutil.copyfile(src, dst)                         # untouched since shipped: the new shipped version
                ledger[rel] = new
            elif rel not in ledger and _sha(dst) == new:
                ledger[rel] = new
        _write(ledger_p, json.dumps(ledger, indent=1))
        ref = os.path.join(TEMPLATE, "reference")
        if os.path.isdir(ref):
            shutil.rmtree(os.path.join(ws, "reference"), ignore_errors=True)
            shutil.copytree(ref, os.path.join(ws, "reference"))
        self._seeded = True

    def _models_yml(self, s: dict) -> str:
        fmt = settings_mod.thinking_format(s)
        responses = fmt == "openai-responses"
        compat = ["          stripImageInput: false"]
        if fmt and not responses:
            compat.append(f"          thinkingFormat: {_yaml(fmt)}")
        if fmt.startswith("qwen") and s["reasoning_effort"] != "off":
            compat.append("          qwenTemplateReasoningEffort: true")
        return "\n".join([
            "# Generated by AstroPhoto Studio from the Agent settings: edits are overwritten.",
            "providers:",
            "  studio:",
            f"    baseUrl: {_yaml(s['base_url'])}",
            f"    api: {'openai-responses' if responses else 'openai-completions'}",
            "    apiKey: STUDIO_LLM_API_KEY",
            "    models:",
            f"      - id: {_yaml(s['model'])}",
            f"        name: {_yaml(s['model'])}",
            f"        reasoning: {'false' if s['reasoning_effort'] == 'off' else 'true'}",
            f"        input: [{'text, image' if s.get('vision', True) else 'text'}]",
            f"        contextWindow: {int(s['context_window'])}",
            f"        maxTokens: {int(s['max_tokens'])}",
            "        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 }",
            "        compat:",
            *compat, ""])

    def _config_yml(self, s: dict) -> str:
        return "\n".join([
            "# Generated by AstroPhoto Studio.",
            "modelRoles:",
            f"  default: {_yaml('studio/' + s['model'])}",
            "tools:",
            "  xdev: false              # the studio's MCP tools are exposed to the model directly",
            "  approvalMode: yolo       # headless: nobody to approve a call (the container is the sandbox)",
            "  restrictedFolders:       # the studio's code: refused (headless) - the agent processes with Siril",
            *[f"    - {_yaml(d)}" for d in STUDIO_CODE],
            "autolearn:",
            "  enabled: false           # skills are the workspace's .omp/skills, written with write / edit",
            "mcp:",
            "  startupTimeoutMs: 0      # the studio's tools are there before the first turn",
            "bash:",
            "  patterns:",
            *[f"    - {{ match: {_yaml(m)}, approval: deny }}" for m in IDLE_COMMANDS],
            *[f"    - {{ match: {_yaml('*' + d + '*')}, approval: deny }}" for d in STUDIO_CODE], ""])

    def _task_md(self, t: dict) -> str:
        srv = self.srv
        lines = ["# This task", "",
                 f"- Task id: {t['id']}",
                 f"- Dataset: {t.get('folder') or '(none: the user will say what to work on)'}" + (f" - {t['object']}" if t.get("object") else ""),
                 f"- Your work folder for this task: {os.path.join(self.task_dir(t['id']), 'work')}",
                 f"- The image library (read-only): {srv.CONFIG['images']}",
                 f"- The output volume (writable): {srv.CONFIG['workdir']}",
                 f"- Your workspace (skills, notes, scripts): {self.workspace}",
                 f"- Siril command reference (every command's syntax and help, grep it): {os.path.join(self.workspace, 'reference', 'siril-commands-1.4.md')}",
                 f"- Vision: {'on - you see the images the tools return' if self.settings().get('vision', True) else 'off - judge with image_stats'}",
                 f"- Mode: {'UNATTENDED - nobody is watching; decide yourself and work through to finish_task' if t.get('unattended') else 'interactive - the user may be watching and can answer questions, but work on without waiting for them unless a decision is truly theirs'}",
                 "", "The user's goal:", "", (t.get("goal") or "(none given)"), ""]
        return "\n".join(lines)

    def write_omp_config(self, tid: str):
        s = self.settings()
        t = self.load(tid)
        d = self.task_dir(tid)
        port = int(self.srv.CONFIG.get("port") or 8000)
        _write(os.path.join(d, "omp", "models.yml"), self._models_yml(s))
        _write(os.path.join(d, "omp", "config.yml"), self._config_yml(s))
        mcp = {"mcpServers": {"studio": {"type": "http", "url": f"http://127.0.0.1:{port}/mcp/{tid}",
                                         "headers": {"Authorization": f"Bearer {t['token']}"}, "timeout": MCP_TIMEOUT_MS}}}
        _write(os.path.join(d, "omp", "mcp.json"), json.dumps(mcp, indent=1), 0o600)
        _write(os.path.join(d, "TASK.md"), self._task_md(t))

    def _argv(self, tid: str, s: dict) -> list[str]:
        d = self.task_dir(tid)
        return [omp_command(), "--mode", "rpc", "--no-ui", "--model", f"studio/{s['model']}", "--thinking", s["reasoning_effort"],
                "--session-dir", os.path.join(d, "sessions"), "--continue",
                "--system-prompt", os.path.join(self.workspace, ".omp", "SYSTEM.md"),
                "--append-system-prompt", os.path.join(d, "TASK.md"),
                "--tools", OMP_TOOLS, "--no-lsp", "--no-title",
                "--add-dir", os.path.join(d, "work"), "--add-dir", self.srv.CONFIG["images"]]

    def _env(self, tid: str, s: dict) -> dict:
        env = dict(os.environ)
        home = env.get("HOME") or os.path.expanduser("~")
        # the tools' identity: RC-Astro's licence is bound to the user name and HOME (the container's astrophoto user)
        env.update(HOME=home, USER=env.get("USER") or "astrophoto", LOGNAME=env.get("LOGNAME") or env.get("USER") or "astrophoto",
                   PI_CODING_AGENT_DIR=os.path.join(self.task_dir(tid), "omp"), STUDIO_LLM_API_KEY=s.get("api_key") or "none",
                   PI_NO_TITLE="1", NO_COLOR="1", OMP_MCP_TIMEOUT_MS=str(MCP_TIMEOUT_MS), STUDIO_TASK_ID=tid,
                   STUDIO_TASK_WORK=os.path.join(self.task_dir(tid), "work"))
        env.pop("LD_LIBRARY_PATH", None)
        return env

    # ------------------------------------------------------------------------------------------- processes
    def ensure_running(self, tid: str) -> OmpBridge:
        s = self.settings()
        if not s.get("enabled"):
            raise RuntimeError("the processing agent is switched off (Agent settings)")
        if not s.get("base_url") or not s.get("model"):
            raise RuntimeError("set the LLM endpoint and model in the Agent settings first")
        self.load(tid)
        with self.lock:
            b = self.bridges.get(tid)
            if b is not None:
                if not b.alive() and b.restart_timer is None:
                    b.start()
                return b
            live = [(k, v) for k, v in self.bridges.items()]
            if len(live) >= int(s.get("max_running") or 2):
                idle = sorted(((k, v) for k, v in live if not v.busy and not self._has_active_job(k)), key=lambda kv: kv[1].last_activity)
                if not idle:
                    raise RuntimeError(f"{len(live)} agents are working (the limit in the Agent settings): stop one first")
                self.stop(idle[0][0], state=None)
            if not self._seeded:
                self.seed_workspace()
            self.write_omp_config(tid)
            b = OmpBridge(tid, self._argv(tid, s), self._env(tid, s), self.workspace, lambda k, p, tid=tid: self._on_event(tid, k, p))
            self.bridges[tid] = b
            # a task that was starting / working when this server process began (a restart): its agent is told it was
            # interrupted, whichever path brings it back first (a viewer's chat, a message, the queue)
            resume = tid not in self._launched and self.load(tid).get("state") in ("starting", "working")
            self._launched.add(tid)
        b.start()
        if resume:
            self.update(tid, lambda t: t.update(resume_note=True))
            log.info("agent task %s was interrupted by a server restart: resuming it", tid)
            threading.Thread(target=self._kickoff, args=(tid,), daemon=True).start()
        return b

    def siril_session(self, tid: str, restart: bool = False, cwd: str | None = None):
        from .siril_session import SirilSession
        with self.lock:
            s = self.sirils.get(tid)
            if s is None:
                s = SirilSession(os.path.join(self.task_dir(tid), "work"), os.path.join(self.task_dir(tid), ".siril"))
                self.sirils[tid] = s
        if restart or not s.alive():
            s.start(cwd)
            log.info("agent task %s: Siril session started", tid)
        return s

    def close_siril(self, tid: str):
        with self.lock:
            s = self.sirils.pop(tid, None)
        if s is not None:
            s.close()
            log.info("agent task %s: Siril session closed", tid)

    def stop(self, tid: str, state: str | None = "stopped"):
        with self.lock:
            b = self.bridges.pop(tid, None)
        if b is not None:
            b.stop()
        self.close_siril(tid)
        if state:
            try:
                self.update(tid, lambda t: t.update(state=state))
            except KeyError:
                pass
        try:
            self.broadcast(tid, {"kind": "status", "status": {"running": False, "ready": False, "busy": False}})
            self.broadcast(tid, {"kind": "task", "task": self.public(tid)})
        except KeyError:
            pass

    def stop_all(self):
        for tid in list(self.bridges):
            self.stop(tid, state=None)
        for tid in list(self.sirils):
            self.close_siril(tid)

    def restart_all(self):
        """New settings: the running agents are stopped and come back (same sessions) with the new config when needed."""
        self._seeded = False
        for tid in list(self.bridges):
            busy = self.bridges[tid].busy
            self.stop(tid, state=None)
            if busy:
                try:
                    self.ensure_running(tid)
                    self.bridges[tid].note("warn", "The agent was restarted with the new settings; its turn was interrupted - tell it to continue.")
                except Exception:                                      # noqa: BLE001
                    pass

    def send(self, tid: str, text: str, images: list | None = None, mode: str = "auto", system: bool = False):
        if self.load(tid).get("state") == "queued":
            if system:
                return
            # not started yet: the guidance joins the task's goal, which the agent is handed when its turn comes
            self.update(tid, lambda t: t.update(goal=(t.get("goal") or "").rstrip() + "\n\nMore guidance from the user (while queued):\n" + text.strip()))
            self.broadcast(tid, {"kind": "task", "task": self.public(tid)})
            return
        b = self.ensure_running(tid)
        if not b.history_loaded.wait(120):
            raise RuntimeError(b.error or "the agent did not start")
        self.aborted.discard(tid)
        if not system:
            self.update(tid, lambda t: t.update(state="working", state_detail=None, nudges=0))
        b.prompt(text, images, mode)

    def abort(self, tid: str):
        """Interrupt the agent's current turn (the process keeps running; its queued jobs keep running)."""
        self.aborted.add(tid)
        b = self.bridges.get(tid)
        if b:
            b.abort()

    # ------------------------------------------------------------------------------------------- events
    def _on_event(self, tid: str, kind: str, payload: dict):
        if kind == "turn_end":
            try:
                t = self.load(tid)
                if t.get("state") not in ("done", "stopped", "cancelled", "queued"):
                    if t.get("unattended") and not self._has_active_job(tid, t) and tid not in self.aborted:
                        n = int(t.get("nudges") or 0)
                        if n < UNATTENDED_NUDGES:
                            self.update(tid, lambda t: t.update(nudges=n + 1))
                            threading.Thread(target=self._nudge, args=(tid,), daemon=True).start()
                        else:
                            self.update(tid, lambda t: t.update(state="waiting", state_detail="stopped without finishing: needs attention"))
                    else:
                        self.update(tid, lambda t: t.update(state="waiting"))
                self.broadcast(tid, {"kind": "task", "task": self.public(tid)})
            except KeyError:
                pass
            return
        if kind == "status":
            st = payload.get("status") or {}
            if st.get("busy"):
                try:
                    t = self.load(tid)
                    if t.get("state") in ("waiting", "starting", "error"):
                        self.update(tid, lambda t: t.update(state="working"))
                except KeyError:
                    pass
        self.broadcast(tid, {"kind": kind, **payload})

    def _nudge(self, tid: str):
        time.sleep(2)
        try:
            self.send(tid, "[studio] This task is unattended and not finished: nobody will answer questions. Make the decision yourself "
                           "and continue until the final image is saved (save_output final=true) and finish_task is called.", system=True)
        except Exception as e:                                         # noqa: BLE001
            log.warning("could not nudge agent %s: %s", tid, e)

    def cancel_jobs(self, tid: str) -> list[str]:
        """Cancel the jobs this task queued that are still waiting or running; returns their ids."""
        out = []
        for j in self.load(tid).get("jobs", []):
            job = self.srv.JOBS.get(j["id"])
            if job and job.get("state") in ("queued", "running", "paused"):
                try:
                    self.srv.cancel_job(j["id"])
                    out.append(j["id"])
                except Exception:                                      # noqa: BLE001
                    log.exception("cancelling job %s of agent task %s", j["id"], tid)
        return out

    def halt(self, tid: str, state: str = "stopped") -> list[str]:
        """Stop everything the task is doing now: the agent's turn and process (with the processes its tools started) and the jobs
        it queued.  The chat and the session stay; the agent resumes when the user writes or presses Resume."""
        self.aborted.add(tid)                                   # a tool call waiting on a job returns at once
        cancelled = self.cancel_jobs(tid)
        self.stop(tid, state=state)
        if cancelled:
            log.info("agent task %s %s; cancelled its jobs %s", tid, state, ", ".join(cancelled))
        return cancelled

    def cancel(self, tid: str):
        """Stop the task for good: its agent, and the jobs it queued."""
        self.halt(tid, state="cancelled")

    def subscribe(self, tid: str, loop, q) -> tuple:
        sub = (loop, q)
        with self.lock:
            self.subs.setdefault(tid, []).append(sub)
        return sub

    def unsubscribe(self, tid: str, sub):
        with self.lock:
            lst = self.subs.get(tid) or []
            if sub in lst:
                lst.remove(sub)
            if not lst:
                self.subs.pop(tid, None)
        b = self.bridges.get(tid)
        if b:
            b.last_activity = time.time()

    def broadcast(self, tid: str, ev: dict):
        for loop, q in list(self.subs.get(tid) or []):
            try:
                loop.call_soon_threadsafe(_put, q, ev)
            except RuntimeError:                                       # the loop is closed: the subscriber is gone
                pass

    def snapshot(self, tid: str) -> dict:
        b = self.bridges.get(tid)
        if b is not None and b.history_loaded.is_set():
            history = list(b.chat.entries)
        else:                                             # no agent running (stopped, done, idle): the chat from its session file
            from .omp import history_entries, session_messages
            history = history_entries(session_messages(os.path.join(self.task_dir(tid), "sessions")))
        return {"kind": "reset", "history": history, "status": b.status() if b else {"running": False}, "task": self.public(tid)}


def _put(q, ev):
    try:
        q.put_nowait(ev)
    except Exception:                                                  # noqa: BLE001  (full: the slow client reloads on reconnect)
        pass
