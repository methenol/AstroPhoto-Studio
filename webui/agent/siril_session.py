"""A live Siril CLI session the agent operates command by command (``siril-cli -p``, Siril's pipe mode).

Siril keeps its state between commands - the loaded image, the current folder, the open sequence, its settings - so the
agent works the way a person at the Siril prompt does: ``load`` an image, run a command, look at the result
(``siril`` tool with ``view=true``), adjust, run the next.  Each command is written to the command pipe; Siril answers on
the output pipe with ``status: starting <cmd>``, its ``log:`` lines, and ``status: success|error <cmd>``.

Every successful command is appended to ``<work>/scripts/siril-session.ssf`` (the session as a reproducible script) and
the full exchange to ``<work>/logs/siril-session.log``.  A command takes the server's job lock while it runs, so it never
competes with a queued job for memory, the GPU or the licences.  The session runs in its own process group and is killed
with everything it started when the task's agent stops.
"""
from __future__ import annotations

import os
import queue
import re
import shutil
import signal
import subprocess
import threading
import time

STATUS_RE = re.compile(r"^status:\s+(starting|success|error|exit)\s*(.*)$")
LOG_LINES_PER_COMMAND = 60


class SirilSession:
    def __init__(self, work_dir: str, session_dir: str):
        self.work_dir = work_dir
        self.dir = session_dir                       # the pipes and Siril's console output
        self.proc: subprocess.Popen | None = None
        self.fin = None
        self.lines: "queue.Queue[str | None]" = queue.Queue()
        self.lock = threading.Lock()                 # one command at a time
        self.started = 0.0
        self.last_used = 0.0
        self.commands = 0

    # ------------------------------------------------------------------------------------------- lifecycle
    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self, cwd: str | None = None):
        from sirilpipe import config
        self.close()
        os.makedirs(self.dir, exist_ok=True)
        cin, cout = os.path.join(self.dir, "siril_in"), os.path.join(self.dir, "siril_out")
        for p in (cin, cout):
            if os.path.exists(p):
                os.remove(p)
            os.mkfifo(p, 0o600)
        cwd = cwd or self.work_dir
        os.makedirs(cwd, exist_ok=True)
        console = open(os.path.join(self.dir, "console.log"), "a")
        self.proc = subprocess.Popen([config.siril_bin(), "-p", "-r", cin, "-w", cout, "-d", cwd], stdin=subprocess.DEVNULL,
                                     stdout=console, stderr=subprocess.STDOUT, env=config.siril_env(), start_new_session=True)
        console.close()
        self.lines = queue.Queue()
        out_ready = threading.Event()

        def reader(q=self.lines):
            try:
                with open(cout, "r", encoding="utf-8", errors="replace") as f:
                    out_ready.set()
                    for ln in f:
                        q.put(ln.rstrip("\n"))
            except OSError:
                pass
            finally:
                out_ready.set()
                q.put(None)
        threading.Thread(target=reader, daemon=True).start()
        if not out_ready.wait(60) or not self.alive():
            self.close()
            raise RuntimeError("siril-cli did not start in pipe mode (see console.log in the session folder)")
        self.fin = open(cin, "w", encoding="utf-8")
        self.started = self.last_used = time.time()
        self.commands = 0
        os.makedirs(os.path.join(self.work_dir, "scripts"), exist_ok=True)
        os.makedirs(os.path.join(self.work_dir, "logs"), exist_ok=True)
        with open(self._script_path(), "a") as f:
            f.write(f"# Siril session started {time.strftime('%Y-%m-%d %H:%M:%S')} in {cwd}\nrequires 1.4.0\ncd \"{cwd}\"\n")

    def close(self):
        proc, self.proc = self.proc, None
        try:
            if self.fin:
                self.fin.write("exit\n")
                self.fin.flush()
                self.fin.close()
        except (OSError, ValueError):
            pass
        self.fin = None
        if proc is None:
            return
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        # the whole process group: AppRun and the helpers Siril starts outlive siril-cli itself
        for sig in (signal.SIGTERM, signal.SIGKILL):
            if not _group_alive(proc.pid):
                break
            try:
                os.killpg(proc.pid, sig)
            except (ProcessLookupError, PermissionError):
                break
            t_end = time.time() + 4
            while time.time() < t_end and _group_alive(proc.pid):
                time.sleep(0.1)
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass

    def _script_path(self) -> str:
        return os.path.join(self.work_dir, "scripts", "siril-session.ssf")

    def _log(self, text: str):
        with open(os.path.join(self.work_dir, "logs", "siril-session.log"), "a") as f:
            f.write(text + "\n")

    # ------------------------------------------------------------------------------------------- commands
    def run(self, command: str, timeout: float, cancelled=lambda: False) -> dict:
        """Run one command; returns {command, status (success | error | timeout | exited | cancelled), log, seconds}."""
        command = command.strip()
        if not command or command.startswith("#"):
            return {"command": command, "status": "skipped", "log": []}
        if "\n" in command:
            raise ValueError("one command per entry")
        if not self.alive():
            raise RuntimeError("the Siril session is not running")
        t0 = time.time()
        self._log(f">>> {command}")
        self.fin.write(command + "\n")
        self.fin.flush()
        log, status, began = [], None, False
        name = command.split()[0]
        while True:
            left = timeout - (time.time() - t0)
            if left <= 0:
                status = "timeout"
                break
            if cancelled():
                status = "cancelled"
                break
            try:
                ln = self.lines.get(timeout=min(0.5, left))
            except queue.Empty:
                if not self.alive():
                    status = "exited"
                    break
                continue
            if ln is None:
                status = "exited"
                break
            self._log(ln)
            m = STATUS_RE.match(ln)
            if m:
                kind, what = m.group(1), m.group(2).strip()
                if kind == "starting":
                    began = True
                    continue
                if kind in ("success", "error") and (not what or what.split()[0] == name or began):
                    status = kind
                    break
                if kind == "exit":
                    status = "exited"
                    break
                continue
            log.append(ln[5:] if ln.startswith("log: ") else ln)
        self.last_used = time.time()
        self.commands += 1
        if status == "success" and name not in ("help", "pwd", "ls", "stat", "bg", "bgnoise", "dumpheader", "capabilities"):
            with open(self._script_path(), "a") as f:
                f.write(command + "\n")
        if len(log) > LOG_LINES_PER_COMMAND:
            keep = [ln for ln in log[:-LOG_LINES_PER_COMMAND // 2] if re.search(r"error|fail|warning|cannot|not found", ln, re.I)][-15:]
            log = log[:10] + [f"... {len(log) - 10 - LOG_LINES_PER_COMMAND // 2} lines ..."] + keep + log[-LOG_LINES_PER_COMMAND // 2:]
        return {"command": command, "status": status, "log": log, "seconds": round(time.time() - t0, 1)}

    def drain(self, seconds: float) -> list[str]:
        """Lines Siril writes while nothing is being run (a command that timed out keeps running)."""
        out, t_end = [], time.time() + seconds
        while time.time() < t_end:
            try:
                ln = self.lines.get(timeout=0.5)
            except queue.Empty:
                continue
            if ln is None:
                break
            self._log(ln)
            out.append(ln)
            if STATUS_RE.match(ln) and ("success" in ln or "error" in ln):
                break
        return out


def _group_alive(pgid: int) -> bool:
    """A live (non-zombie) process in the group: zombies are reaped by the container's init and count as gone."""
    try:
        for d in os.listdir("/proc"):
            if not d.isdigit():
                continue
            try:
                with open(f"/proc/{d}/stat") as f:
                    st = f.read().rsplit(")", 1)[1].split()
            except OSError:
                continue
            if int(st[2]) == pgid and st[0] != "Z":
                return True
    except OSError:
        pass
    return False


def remove_session_dir(path: str):
    shutil.rmtree(path, ignore_errors=True)
