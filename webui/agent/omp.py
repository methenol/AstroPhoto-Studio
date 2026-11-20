"""One Oh My Pi process (``omp --mode rpc``) per agent task, and its event stream turned into a chat.

omp speaks newline-delimited JSON on stdio (docs/rpc.md of oh-my-pi): commands with an ``id`` are answered by a
``response`` frame, and the session streams events (``message_update`` deltas, ``tool_execution_*``, ``agent_end``...).
Protocol v2 is negotiated so large frames (a history with images) arrive in ``rpc_chunk`` pieces instead of being cut.

The bridge is supervised: an unexpected exit restarts the process (backing off up to a minute) and the session is
resumed (``--continue`` on the task's own session folder), a failed handshake restarts it, and a turn that is busy with
no output for ``STALL_S`` is checked (a lost end event is repaired, a hung process killed and restarted).

Ported from Astrocontroller's AgentBridge (src/agent/omp.ts) to Python threads.
"""
from __future__ import annotations

import base64
import json
import logging
import os
import re
import signal
import subprocess
import threading
import time
from typing import Callable

log = logging.getLogger("agent.omp")

RESTART_MIN_S = 2.0
RESTART_MAX_S = 60.0
COMMAND_TIMEOUT_S = 60.0
PROMPT_TIMEOUT_S = 120.0
HISTORY_TIMEOUT_S = 60.0
COMPACT_TIMEOUT_S = 900.0
STALL_S = 45 * 60.0                # longer than the longest MCP call (wait_s <= 30 min): a long tool call is not a hang
STALL_CHECK_S = 60.0
MAX_LINE = 80 * 1024 * 1024
HISTORY_LIMIT = 600
TOOL_RESULT_CHARS = 8000
TOOL_UPDATE_EMIT_S = 0.5
CAPTURE_RE = re.compile(r"\[capture:([A-Za-z0-9_.\-]+\.jpg)\]")
MCP_PREFIX = re.compile(r"^mcp_+studio_+")


def kill_group(proc: subprocess.Popen, sig: int):
    """Signal omp's whole process group (it was started in a session of its own): the tools' children die with it.  The group
    outlives omp itself when a child is still running, so it is signalled even after omp has exited."""
    try:
        os.killpg(proc.pid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def text_of(content, sep: str = "\n") -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    return sep.join(c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text" and isinstance(c.get("text"), str))


def thinking_of(content) -> str:
    if not isinstance(content, list):
        return ""
    return "\n".join(c.get("thinking", "") for c in content if isinstance(c, dict) and c.get("type") == "thinking" and isinstance(c.get("thinking"), str))


def image_count(content) -> int:
    return sum(1 for c in content if isinstance(c, dict) and c.get("type") == "image") if isinstance(content, list) else 0


def tool_calls(content) -> list[dict]:
    if not isinstance(content, list):
        return []
    return [{"id": c["id"], "name": str(c.get("name") or ""), "arguments": c.get("arguments")}
            for c in content if isinstance(c, dict) and c.get("type") == "toolCall" and isinstance(c.get("id"), str)]


def pretty_tool(name) -> str:
    return MCP_PREFIX.sub("", str(name or ""))


def captures(text: str) -> list[str]:
    return list(dict.fromkeys(CAPTURE_RE.findall(text or "")))


def error_text(e, fallback: str) -> str:
    if isinstance(e, str) and e:
        return e
    if isinstance(e, dict) and isinstance(e.get("message"), str) and e["message"]:
        return e["message"]
    return fallback


def history_entries(msgs: list) -> list[dict]:
    """omp messages (get_messages, or a session file's message entries) -> chat entries."""
    entries, tools = [], {}
    for i, m in enumerate(msgs):
        if not isinstance(m, dict):
            continue
        at = m.get("timestamp") if isinstance(m.get("timestamp"), (int, float)) else int(time.time() * 1000)
        if m.get("role") == "user" and not m.get("synthetic"):
            entries.append({"kind": "user", "id": f"h{i}", "text": text_of(m.get("content")), "images": image_count(m.get("content")), "at": at})
        elif m.get("role") == "assistant":
            txt, th = text_of(m.get("content"), ""), thinking_of(m.get("content"))
            if txt or th:
                entries.append({"kind": "assistant", "id": f"h{i}", "text": txt, "thinking": th, "at": at})
            for c in tool_calls(m.get("content")):
                e = {"kind": "tool", "id": c["id"], "name": pretty_tool(c["name"]), "args": c["arguments"], "status": "ok", "at": at}
                tools[c["id"]] = e
                entries.append(e)
        elif m.get("role") == "toolResult" and m.get("toolCallId"):
            e = tools.get(m["toolCallId"])
            if e:
                t = text_of(m.get("content"))
                e["status"] = "error" if m.get("isError") else "ok"
                e["result"] = t[:TOOL_RESULT_CHARS]
                e["captures"] = captures(t)
    for e in tools.values():                     # a call the session never answered (the agent was stopped mid-call)
        if "result" not in e:
            e["status"] = "error"
            e["result"] = "(interrupted)"
    return entries[-HISTORY_LIMIT:]


def session_messages(session_dir: str) -> list:
    """The current branch of the newest session file in ``session_dir`` (omp's JSONL: entries linked by parentId, the
    branch = the chain from the last entry back to the root), as messages - read without starting omp."""
    try:
        files = sorted((os.path.join(session_dir, f) for f in os.listdir(session_dir) if f.endswith(".jsonl")), key=os.path.getmtime)
    except OSError:
        return []
    if not files:
        return []
    by_id, last = {}, None
    with open(files[-1], encoding="utf-8", errors="replace") as f:
        for ln in f:
            try:
                d = json.loads(ln)
            except ValueError:
                continue
            if isinstance(d, dict) and d.get("id"):
                by_id[d["id"]] = d
                last = d["id"]
    chain, cur, seen = [], last, set()
    while cur and cur in by_id and cur not in seen:
        seen.add(cur)
        chain.append(by_id[cur])
        cur = by_id[cur].get("parentId")
    return [d["message"] for d in reversed(chain) if d.get("type") == "message" and isinstance(d.get("message"), dict)]


class ChunkAssembler:
    """Large frames arrive as rpc_chunk pieces: base64 of consecutive slices of the frame's UTF-8 bytes."""
    MAX_BYTES = 64 * 1024 * 1024

    def __init__(self):
        self.cur = None

    def push(self, f: dict) -> str | None:
        cid, idx, cnt, data, bl = f.get("chunkId"), f.get("index"), f.get("count"), f.get("data"), f.get("byteLength")
        if not isinstance(cid, str) or not isinstance(data, str) or not isinstance(idx, int) or not isinstance(cnt, int):
            return None
        if cnt < 1 or cnt > 4096 or idx < 0 or idx >= cnt:
            return None
        if self.cur is None or self.cur["id"] != cid or self.cur["count"] != cnt:
            self.cur = {"id": cid, "parts": [None] * cnt, "count": cnt, "have": 0, "bytes": bl}
        if self.cur["parts"][idx] is None:
            self.cur["have"] += 1
        self.cur["parts"][idx] = data
        if self.cur["have"] < cnt:
            return None
        raw = b"".join(base64.b64decode(p) for p in self.cur["parts"])
        want = self.cur["bytes"]
        self.cur = None
        if isinstance(want, int) and len(raw) != want:
            return None
        return raw.decode("utf-8", errors="replace")

    def reset(self):
        self.cur = None


class ChatLog:
    """The chat as the UI shows it: user, assistant, tool and notice entries, bounded, indexed by (kind, id)."""

    def __init__(self):
        self.entries: list[dict] = []
        self.by: dict[tuple[str, str], dict] = {}

    def reset(self, entries=()):
        self.entries = list(entries)[-HISTORY_LIMIT:]
        self.by = {(e["kind"], e["id"]): e for e in self.entries}

    def push(self, e: dict):
        self.entries.append(e)
        self.by[(e["kind"], e["id"])] = e
        while len(self.entries) > HISTORY_LIMIT:
            old = self.entries.pop(0)
            if self.by.get((old["kind"], old["id"])) is old:
                del self.by[(old["kind"], old["id"])]

    def remove(self, e: dict):
        if e in self.entries:
            self.entries.remove(e)
        if self.by.get((e["kind"], e["id"])) is e:
            del self.by[(e["kind"], e["id"])]

    def get(self, kind: str, id_: str) -> dict | None:
        return self.by.get((kind, id_))

    def settle(self, reason: str) -> list[dict]:
        out = []
        for e in self.entries:
            if e["kind"] == "assistant" and e.get("streaming"):
                e["streaming"] = False
                out.append(e)
            elif e["kind"] == "tool" and e.get("status") == "running":
                e["status"] = "error"
                e["result"] = (e.get("result") or "") + f"\n({reason})"
                e["ms"] = int((time.time() - e["at"] / 1000) * 1000)
                out.append(e)
        return out


class OmpBridge:
    """``OmpBridge(argv, env, cwd, on_event)``; ``on_event(kind, payload)`` with kind entry | delta | status | reset | turn_end."""

    def __init__(self, name: str, argv: list[str], env: dict, cwd: str, on_event: Callable[[str, dict], None]):
        self.name = name
        self.argv = argv
        self.env = env
        self.cwd = cwd
        self.on_event = on_event
        self.proc: subprocess.Popen | None = None
        self.lock = threading.RLock()
        self.wlock = threading.Lock()
        self.pending: dict[str, dict] = {}
        self.seq = 0
        self.nseq = 0
        self.chunks = ChunkAssembler()
        self.chat = ChatLog()
        self.stopping = False
        self.restart_delay = RESTART_MIN_S
        self.restart_timer: threading.Timer | None = None
        self.last_frame = 0.0
        self.think_start: dict[str, float] = {}
        self.tool_emit: dict[str, float] = {}
        self.busy = False
        self.ready = False
        self.model = ""
        self.thinking = ""
        self.error: str | None = None
        self.activity = {"kind": "idle", "since": time.time()}
        self.turn_started: float | None = None
        self.queue = {"steering": [], "followUp": []}
        self.todos: list = []
        self.context = None
        self.tps = None
        self.started_at = 0.0
        self.last_activity = time.time()
        self._watch: threading.Thread | None = None
        self.history_loaded = threading.Event()

    # ------------------------------------------------------------------------------------------- lifecycle
    def start(self):
        with self.lock:
            self.stopping = False
            if self.proc is None and self.restart_timer is None:
                self._spawn()
        if self._watch is None:
            self._watch = threading.Thread(target=self._watchdog, name=f"omp-watch-{self.name}", daemon=True)
            self._watch.start()

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def stop(self, wait: float = 3.0):
        """Stop the agent and everything it started: the running turn is aborted, stdin closed (omp's clean exit), then the whole
        process group - omp and the shells / siril / python processes its tools spawned (omp runs in a session of its own) - gets
        SIGTERM and, if anything is still alive, SIGKILL."""
        with self.lock:
            self.stopping = True
            if self.restart_timer:
                self.restart_timer.cancel()
                self.restart_timer = None
            proc = self.proc
        if proc is None:
            return
        if self.busy and self.ready:
            try:
                self.command("abort", timeout=5)
            except Exception:                                       # noqa: BLE001  (a hung process: the signals below)
                pass
        try:
            proc.stdin.close()
        except Exception:                                           # noqa: BLE001
            pass
        try:
            proc.wait(timeout=wait)
        except subprocess.TimeoutExpired:
            pass
        kill_group(proc, signal.SIGTERM)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        kill_group(proc, signal.SIGKILL)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            log.error("agent %s: process %s did not exit after SIGKILL", self.name, proc.pid)

    def _spawn(self):
        self.restart_timer = None
        if self.stopping:
            return
        log.info("agent %s: starting %s", self.name, " ".join(self.argv[:3]))
        try:
            proc = subprocess.Popen(self.argv, cwd=self.cwd, env=self.env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE, bufsize=0, start_new_session=True)
        except OSError as e:
            self.error = f"cannot start {self.argv[0]}: {e}"
            log.error("agent %s: %s", self.name, self.error)
            self.note("error", f"{self.error} - retrying in {self.restart_delay:.0f} s.")
            self._schedule_restart()
            self._emit_status()
            return
        self.proc = proc
        self.ready = False
        self.chunks.reset()
        self.last_frame = time.time()
        self.started_at = time.time()
        threading.Thread(target=self._read_stdout, args=(proc,), name=f"omp-out-{self.name}", daemon=True).start()
        threading.Thread(target=self._read_stderr, args=(proc,), name=f"omp-err-{self.name}", daemon=True).start()

    def _schedule_restart(self):
        if self.stopping:
            return
        t = threading.Timer(self.restart_delay, self._restart)
        t.daemon = True
        self.restart_timer = t
        self.restart_delay = min(self.restart_delay * 2, RESTART_MAX_S)
        t.start()

    def _restart(self):
        with self.lock:
            self._spawn()

    def _read_stderr(self, proc):
        tail = []
        for raw in iter(proc.stderr.readline, b""):
            ln = raw.decode("utf-8", errors="replace").rstrip()
            if ln:
                tail.append(ln)
                del tail[:-30]
                log.debug("omp %s: %s", self.name, ln)
        proc._stderr_tail = tail                                    # type: ignore[attr-defined]

    def _read_stdout(self, proc):
        buf = b""
        try:
            while True:
                chunk = proc.stdout.read1(1 << 16) if hasattr(proc.stdout, "read1") else os.read(proc.stdout.fileno(), 1 << 16)
                if not chunk:
                    break
                self.last_frame = time.time()
                buf += chunk
                while True:
                    nl = buf.find(b"\n")
                    if nl < 0:
                        break
                    line, buf = buf[:nl], buf[nl + 1:]
                    if line.strip():
                        self._line(line.decode("utf-8", errors="replace"))
                if len(buf) > MAX_LINE:
                    log.warning("agent %s: dropping %d bytes without a line end", self.name, len(buf))
                    buf = b""
        finally:
            proc.wait()
            kill_group(proc, signal.SIGTERM)                       # anything its tools left running dies with it
            self._exited(proc)

    def _exited(self, proc):
        with self.lock:
            if self.proc is not proc:
                return
            self.proc = None
            self.ready = False
            for p in list(self.pending.values()):
                p["error"] = "the agent process exited"
                p["event"].set()
            self.pending.clear()
            self.think_start.clear()
            self.tool_emit.clear()
            for e in self.chat.settle("the agent process ended"):
                self._emit("entry", {"entry": e})
            was_busy = self.busy
            self._set_busy(False)
            if self.stopping:
                self._emit_status()
                return
            tail = " | ".join((getattr(proc, "_stderr_tail", None) or [])[-3:])
            self.error = f"agent exited ({proc.returncode}){': ' + tail if tail else ''}"
            log.warning("agent %s: %s", self.name, self.error)
            self.note("error", f"The agent process exited - restarting. {tail}".strip())
            if was_busy:
                self.note("warn", "Its turn was interrupted: tell it to continue if it does not.")
            self._schedule_restart()
            self._emit_status()

    # ------------------------------------------------------------------------------------------- RPC
    def _send(self, obj: dict) -> bool:
        proc = self.proc
        if proc is None or proc.stdin is None:
            return False
        try:
            with self.wlock:
                proc.stdin.write((json.dumps(obj) + "\n").encode("utf-8"))
                proc.stdin.flush()
            return True
        except (BrokenPipeError, OSError, ValueError):
            return False

    def command(self, type_: str, extra: dict | None = None, timeout: float = COMMAND_TIMEOUT_S):
        with self.lock:
            self.seq += 1
            rid = f"as_{self.seq}"
            p = {"event": threading.Event(), "data": None, "error": None}
            self.pending[rid] = p
        if not self._send({"id": rid, "type": type_, **(extra or {})}):
            self.pending.pop(rid, None)
            raise RuntimeError(self.error or "the agent is not running")
        if not p["event"].wait(timeout):
            self.pending.pop(rid, None)
            raise TimeoutError(f"agent command {type_} timed out")
        if p["error"]:
            raise RuntimeError(p["error"])
        return p["data"]

    def _line(self, line: str):
        try:
            f = json.loads(line)
        except ValueError:
            log.debug("agent %s: non-JSON: %s", self.name, line[:200])
            return
        if not isinstance(f, dict):
            return
        try:
            self._frame(f)
        except Exception:                                           # noqa: BLE001  (one odd frame must never take the bridge down)
            log.exception("agent %s: cannot handle a %s frame", self.name, f.get("type"))

    # ------------------------------------------------------------------------------------------- frames
    def _frame(self, f: dict):
        t = f.get("type")
        if t == "rpc_chunk":
            j = self.chunks.push(f)
            if j is not None:
                self._line(j)
            return
        if t == "ready":
            threading.Thread(target=self._on_ready, args=(f, self.proc), daemon=True).start()
            return
        if t == "response":
            p = self.pending.pop(f.get("id") or "", None)
            if p:
                if f.get("success"):
                    p["data"] = f.get("data")
                else:
                    p["error"] = error_text(f.get("error"), "agent command failed")
                p["event"].set()
            elif not f.get("success"):
                self.note("error", error_text(f.get("error"), "agent error"))
            return
        if t == "extension_ui_request":
            self._answer_ui(f)
            return
        with self.lock:
            self.last_activity = time.time()
            if t == "agent_start":
                self.turn_started = time.time()
                self._set_busy(True)
            elif t == "queue_update":
                self.queue = {"steering": [s for s in f.get("steering") or [] if isinstance(s, str)],
                              "followUp": [s for s in f.get("followUp") or [] if isinstance(s, str)]}
                self._emit_status()
            elif t in ("auto_retry_end", "auto_compaction_end", "manual_compaction_end"):
                self._set_activity("thinking" if self.busy else "idle")
                threading.Thread(target=self.refresh_state, daemon=True).start()
            elif t == "tool_execution_update":
                self._tool_update(f)
            elif t == "prompt_result":
                e = f.get("error")
                if f.get("status") == "error" and e:
                    st = f" (HTTP {e.get('httpStatus')})" if isinstance(e, dict) and e.get("httpStatus") else ""
                    self.note("error", f"LLM error: {error_text(e, 'unknown')}{st}")
            elif t == "session_settled":
                self._set_busy(False)
                threading.Thread(target=self.refresh_state, daemon=True).start()
                self._emit("turn_end", {})
            elif t == "agent_end":
                if f.get("yielded") is not False:
                    self._set_busy(False)
                    self._emit("turn_end", {})
                threading.Thread(target=self.refresh_state, daemon=True).start()
            elif t == "message_start":
                m = f.get("message") or {}
                if m.get("role") == "assistant" and f.get("messageId"):
                    self._upsert_assistant(f["messageId"], "", "", True)
            elif t == "message_update":
                self._message_update(f)
            elif t == "message_end":
                self._message_end(f)
            elif t == "tool_execution_start":
                if f.get("toolCallId"):
                    name = pretty_tool(f.get("toolName"))
                    self._push({"kind": "tool", "id": f["toolCallId"], "name": name, "args": f.get("args"), "intent": f.get("intent"),
                                "status": "running", "at": int(time.time() * 1000)})
                    self._set_activity("tool", name)
            elif t == "tool_execution_end":
                self._tool_end(f)
            elif t == "auto_compaction_start":
                self.note("info", "Compacting the conversation context…")
                self._set_activity("compacting")
            elif t == "auto_retry_start":
                self._set_activity("retrying")
                self.note("warn", f"Retrying the LLM request ({f.get('attempt', '')}/{f.get('maxAttempts', '')}): {f.get('errorMessage', '')}")
            elif t == "extension_error":
                self.note("warn", f"extension error: {error_text(f.get('error'), 'unknown')}")
            elif t == "notice":
                msg = f.get("message")
                if isinstance(msg, str) and msg:
                    lvl = f.get("level")
                    self.note("error" if lvl == "error" else "warn" if lvl == "warn" else "info", msg)

    def _answer_ui(self, f: dict):
        """Extension dialogs (none are expected headless): answer with the default so nothing waits for a human."""
        method = f.get("method")
        if method in ("select", "confirm", "input", "editor"):
            self._send({"type": "extension_ui_response", "id": f.get("id"), "cancelled": True})

    def _tool_update(self, f: dict):
        e = self.chat.get("tool", f.get("toolCallId") or "")
        content = (f.get("partialResult") or {}).get("content")
        if not e or not isinstance(content, list):
            return
        e["result"] = text_of(content)[-TOOL_RESULT_CHARS:]
        last = self.tool_emit.get(e["id"], 0.0)
        if time.time() - last > TOOL_UPDATE_EMIT_S:
            self.tool_emit[e["id"]] = time.time()
            self._emit("entry", {"entry": e})

    def _tool_end(self, f: dict):
        tid = f.get("toolCallId")
        res = f.get("result") or {}
        txt = text_of(res.get("content"))
        phases = (res.get("details") or {}).get("phases")
        if isinstance(phases, list):
            self.todos = phases
            self._emit_status()
        if tid:
            self.tool_emit.pop(tid, None)
        if self.busy:
            self._set_activity("thinking")
        e = self.chat.get("tool", tid or "")
        if not e:
            return
        e["status"] = "error" if f.get("isError") else "ok"
        e["result"] = txt[:TOOL_RESULT_CHARS]
        e["captures"] = captures(txt)
        e["ms"] = int(time.time() * 1000) - e["at"]
        self._emit("entry", {"entry": e})

    def _message_update(self, f: dict):
        ev = f.get("assistantMessageEvent") or {}
        mid = f.get("messageId")
        if not mid or not isinstance(ev.get("delta"), str) or ev.get("type") not in ("text_delta", "thinking_delta"):
            return
        e = self.chat.get("assistant", mid) or self._upsert_assistant(mid, "", "", True)
        channel = "text" if ev["type"] == "text_delta" else "thinking"
        # where the delta starts in the message: the events reach the browser holding this same dict and are serialised later, so an "entry"
        # (the message's first event) or the snapshot of a newly opened chat can already contain deltas that follow it in the queue - the
        # browser skips what it has (it showed the first words of the thinking twice)
        at = len(e[channel])
        if ev["type"] == "text_delta":
            e["text"] += ev["delta"]
            self._end_thinking(e)
            self._set_activity("writing")
        else:
            e["thinking"] += ev["delta"]
            self.think_start.setdefault(e["id"], time.time())
            self._set_activity("thinking")
        self._emit("delta", {"id": mid, "channel": channel, "delta": ev["delta"], "at": at})

    def _message_end(self, f: dict):
        m = f.get("message") or {}
        mid = f.get("messageId")
        if m.get("role") == "assistant" and mid:
            e = self._upsert_assistant(mid, text_of(m.get("content"), ""), thinking_of(m.get("content")), False)
            self._end_thinking(e)
            if not e["text"] and not e["thinking"]:
                self.chat.remove(e)
                self._emit("remove", {"entry_kind": "assistant", "id": e["id"]})
            else:
                self._emit("entry", {"entry": e})
            if m.get("stopReason") == "error" and m.get("errorMessage"):
                self.note("error", f"LLM error: {m['errorMessage']}")
        elif m.get("role") == "user" and not m.get("synthetic"):
            self._push({"kind": "user", "id": mid or f"u{time.time_ns()}", "text": text_of(m.get("content")),
                        "images": image_count(m.get("content")), "at": int(time.time() * 1000)})

    def _on_ready(self, f: dict, proc):
        try:
            if 2 in (f.get("supportedProtocolVersions") or []):
                self.command("negotiate_protocol", {"protocolVersion": 2})
            try:
                self.command("set_event_filter", {"events": None, "messageUpdates": "delta"})
            except Exception:                                       # noqa: BLE001
                pass
            st = None
            try:
                st = self.command("get_state")
            except Exception:                                       # noqa: BLE001
                pass
            if self.proc is not proc:
                return
            mod = (st or {}).get("model") or {}
            self.model = f"{mod.get('provider')}/{mod.get('id')}" if mod.get("id") else self.model
            self.thinking = (st or {}).get("thinkingLevel") or self.thinking
            self.ready = True
            self.restart_delay = RESTART_MIN_S
            self.error = None
            self._load_history()
            self.history_loaded.set()
            self.refresh_state()
            log.info("agent %s ready (%s, thinking %s)", self.name, self.model, self.thinking)
            self._emit_status()
        except Exception as e:                                      # noqa: BLE001
            if self.proc is not proc or proc is None:
                return
            self.ready = False
            self.error = f"agent handshake failed: {e}"
            log.warning("agent %s: %s - restarting it", self.name, self.error)
            self._emit_status()
            try:
                kill_group(proc, signal.SIGKILL)
            except Exception:                                       # noqa: BLE001
                pass

    def _messages(self) -> list:
        msgs, cursor = [], None
        try:
            while True:
                r = self.command("get_messages_page", {"limit": 100, **({"cursor": cursor} if cursor else {})}, HISTORY_TIMEOUT_S) or {}
                msgs += r.get("messages") or []
                cursor = r.get("nextCursor")
                if not cursor:
                    return msgs
        except Exception:                                           # noqa: BLE001  (busy / stale / old omp): the one-shot command
            r = self.command("get_messages", {}, HISTORY_TIMEOUT_S) or {}
            return r.get("messages") or []

    def _load_history(self):
        try:
            msgs = self._messages()
        except Exception as e:                                      # noqa: BLE001
            log.warning("agent %s: history not loaded: %s", self.name, e)
            msgs = []
        entries = history_entries(msgs)
        with self.lock:
            notes = [e for e in self.chat.entries if e["kind"] == "notice"][-20:]
            self.chat.reset(entries + notes)
            self._emit("reset", {"history": self.chat.entries})

    # ------------------------------------------------------------------------------------------- chat
    def _upsert_assistant(self, id_: str, text: str, thinking: str, streaming: bool) -> dict:
        e = self.chat.get("assistant", id_)
        if e is None:
            e = {"kind": "assistant", "id": id_, "text": text, "thinking": thinking, "at": int(time.time() * 1000), "streaming": streaming}
            self._push(e)
            return e
        if not streaming or text:
            e["text"] = text or e["text"]
        if not streaming or thinking:
            e["thinking"] = thinking or e["thinking"]
        e["streaming"] = streaming
        return e

    def _push(self, e: dict):
        with self.lock:
            self.chat.push(e)
        self._emit("entry", {"entry": e})

    def note(self, level: str, text: str):
        self.nseq += 1
        self._push({"kind": "notice", "id": f"n{time.time_ns()}_{self.nseq}", "level": level, "text": text, "at": int(time.time() * 1000)})

    def _end_thinking(self, e: dict):
        t0 = self.think_start.pop(e["id"], None)
        if t0 is not None:
            e["thinkingMs"] = int((time.time() - t0) * 1000)

    # ------------------------------------------------------------------------------------------- status
    def _emit(self, kind: str, payload: dict):
        try:
            self.on_event(kind, payload)
        except Exception:                                           # noqa: BLE001
            log.exception("agent %s: event handler failed", self.name)

    def _emit_status(self):
        self._emit("status", {"status": self.status()})

    def _set_busy(self, b: bool):
        if self.busy == b:
            return
        self.busy = b
        if not b:
            self.activity = {"kind": "idle", "since": time.time()}
            self.turn_started = None
        elif self.activity["kind"] == "idle":
            self.activity = {"kind": "thinking", "since": time.time()}
        self._emit_status()

    def _set_activity(self, kind: str, tool: str | None = None):
        if self.activity.get("kind") == kind and self.activity.get("tool") == tool:
            return
        self.activity = {"kind": kind, "tool": tool, "since": time.time()}
        self._emit_status()

    def status(self) -> dict:
        return {"ready": self.ready, "running": self.alive(), "busy": self.busy, "model": self.model, "thinking": self.thinking,
                "error": self.error, "activity": self.activity, "turn_started": self.turn_started if self.busy else None,
                "queue": self.queue, "todos": self.todos, "context": self.context, "tokens_per_second": self.tps}

    def refresh_state(self):
        if not self.ready:
            return
        try:
            st = self.command("get_state", timeout=15) or {}
        except Exception:                                           # noqa: BLE001
            return
        cu = st.get("contextUsage")
        if isinstance(cu, dict) and all(isinstance(cu.get(k), (int, float)) for k in ("tokens", "contextWindow", "percent")):
            self.context = {"tokens": cu["tokens"], "window": cu["contextWindow"], "percent": cu["percent"]}
        q = st.get("queuedMessages")
        if isinstance(q, dict):
            self.queue = {"steering": [s for s in q.get("steering") or [] if isinstance(s, str)],
                          "followUp": [s for s in q.get("followUp") or [] if isinstance(s, str)]}
        if isinstance(st.get("todoPhases"), list):
            self.todos = st["todoPhases"]
        if isinstance(st.get("tokensPerSecond"), (int, float)):
            self.tps = st["tokensPerSecond"]
        if not st.get("isStreaming") and not self.busy and self.activity.get("kind") != "idle":
            self.activity = {"kind": "idle", "since": time.time()}
        self._emit_status()

    def _watchdog(self):
        while not self.stopping:
            time.sleep(STALL_CHECK_S)
            if not self.busy or not self.ready or self.proc is None:
                continue
            silent = time.time() - self.last_frame
            if silent < STALL_S:
                continue
            proc = self.proc
            try:
                st = self.command("get_state", timeout=20)
            except Exception:                                       # noqa: BLE001
                st = None
            if self.proc is not proc or not self.busy:
                continue
            if st is None:
                self.error = f"agent unresponsive: busy with no output for {silent / 60:.0f} min"
                self.note("error", f"{self.error} - restarting it.")
                try:
                    kill_group(proc, signal.SIGKILL)
                except Exception:                                   # noqa: BLE001
                    pass
            elif st.get("isStreaming") is False:
                self.note("warn", f"The agent's turn ended without an end event (no output for {silent / 60:.0f} min): marked idle.")
                with self.lock:
                    self._set_busy(False)
                self._emit("turn_end", {})
            else:
                self.last_frame = time.time()

    # ------------------------------------------------------------------------------------------- actions
    def prompt(self, text: str, images: list[dict] | None = None, mode: str = "auto"):
        if not self.ready:
            raise RuntimeError(self.error or "the agent is starting")
        imgs = [{"type": "image", "data": i["data"], "mimeType": i.get("mimeType") or "image/jpeg"} for i in (images or [])]
        extra: dict = {"message": text}
        if imgs:
            extra["images"] = imgs
        if self.busy:
            extra["streamingBehavior"] = "followUp" if mode == "followUp" else "steer"
        self.last_activity = time.time()
        self.command("prompt", extra, PROMPT_TIMEOUT_S)

    def abort(self):
        try:
            self.command("abort", timeout=8)
        except Exception:                                           # noqa: BLE001
            pass

    def compact(self):
        self.note("info", "Compacting the conversation context…")
        self._set_activity("compacting")
        try:
            self.command("compact", {}, COMPACT_TIMEOUT_S)
        finally:
            self._set_activity("thinking" if self.busy else "idle")
            self.refresh_state()

    def set_thinking(self, level: str):
        self.command("set_thinking_level", {"level": level})
        self.thinking = level
        self._emit_status()
