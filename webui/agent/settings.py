"""The processing agent's settings: on / off, and the vision-capable LLM it talks to (any OpenAI-compatible endpoint).

Saved from the web UI in ``<workdir>/agent/settings.json`` (mode 600: it holds the API key).  The environment gives
the first values (``LLM_BASE_URL``, ``LLM_MODEL``, ``LLM_API_KEY``, ``REASONING_EFFORT``, ``LLM_CONTEXT_WINDOW``,
``LLM_MAX_TOKENS``, ``LLM_THINKING_FORMAT``, ``LLM_VISION``, ``AGENT_ENABLED``); once saved from the UI, the file wins.
``AGENT_ENABLED=false`` in the environment switches the agent off for good (an administrator's opt-out the UI cannot
override).  The API key never leaves the server: the UI gets whether one is set and its last four characters.
"""
from __future__ import annotations

import base64
import json
import os
import threading
import time
import urllib.error
import urllib.request

REASONING = ("off", "minimal", "low", "medium", "high", "xhigh")
# how a request asks the model to think (Oh My Pi's compat.thinkingFormat); "auto": Qwen-family models get "qwen" (vLLM's
# chat template takes enable_thinking + the effort), every other model Oh My Pi's own default for the endpoint
THINKING_FORMATS = ("auto", "default", "openai", "openai-responses", "qwen", "qwen-chat-template", "zai", "openrouter")

FIELDS: dict[str, tuple[str, object]] = {
    "enabled": ("AGENT_ENABLED", True),
    "base_url": ("LLM_BASE_URL", ""),
    "model": ("LLM_MODEL", ""),
    "api_key": ("LLM_API_KEY", ""),
    "reasoning_effort": ("REASONING_EFFORT", "medium"),
    "context_window": ("LLM_CONTEXT_WINDOW", 131072),
    "max_tokens": ("LLM_MAX_TOKENS", 16384),
    "thinking_format": ("LLM_THINKING_FORMAT", "auto"),
    "vision": ("LLM_VISION", True),
    "max_running": ("AGENT_MAX_RUNNING", 2),            # agent processes alive at once (each one is a task's chat)
    "max_working": ("AGENT_MAX_WORKING", 1),            # tasks working on their own at once; more wait in the agent queue
    "idle_minutes": ("AGENT_IDLE_MINUTES", 30),         # a task's agent with nothing to do and nobody watching stops after this
    "auto_wake": ("AGENT_AUTO_WAKE", True),             # a job the agent started ends -> the agent is told, even between turns
    "cleanup_intermediates": ("AGENT_CLEANUP", True),   # a finished task (done / stopped / cancelled / error): every image in its work folder removed (sirilpipe.cleanup)
}

_LOCK = threading.Lock()


def _env_bool(v: str) -> bool:
    return str(v).strip().lower() not in ("0", "false", "no", "off", "")


def _coerce(key: str, v):
    default = FIELDS[key][1]
    if isinstance(default, bool):
        return _env_bool(v) if isinstance(v, str) else bool(v)
    if isinstance(default, int):
        return int(float(v))
    return str(v).strip()


def env_disabled() -> bool:
    """AGENT_ENABLED=false in the environment: off, whatever the UI saved."""
    v = os.environ.get("AGENT_ENABLED")
    return v is not None and v.strip() != "" and not _env_bool(v)


def path(workdir: str) -> str:
    return os.path.join(workdir, "agent", "settings.json")


def defaults() -> dict:
    out = {}
    for k, (var, d) in FIELDS.items():
        v = os.environ.get(var)
        out[k] = _coerce(k, v) if v not in (None, "") else d
    return out


def load(workdir: str) -> dict:
    s = defaults()
    try:
        with open(path(workdir)) as f:
            saved = json.load(f)
        for k, v in saved.items():
            if k in FIELDS and v is not None:
                s[k] = _coerce(k, v)
    except (OSError, ValueError):
        pass
    if env_disabled():
        s["enabled"] = False
    return s


def validate(s: dict) -> dict:
    s = dict(s)
    if s["reasoning_effort"] not in REASONING:
        raise ValueError(f"reasoning_effort must be one of {', '.join(REASONING)}")
    if s["thinking_format"] not in THINKING_FORMATS:
        raise ValueError(f"thinking_format must be one of {', '.join(THINKING_FORMATS)}")
    if s["base_url"] and not s["base_url"].startswith(("http://", "https://")):
        raise ValueError("the base URL must start with http:// or https:// (e.g. http://host:8000/v1)")
    s["base_url"] = s["base_url"].rstrip("/")
    if not 1024 <= int(s["context_window"]) <= 10_000_000:
        raise ValueError("context_window must be between 1024 and 10,000,000 tokens")
    if not 256 <= int(s["max_tokens"]) <= 1_000_000:
        raise ValueError("max_tokens must be between 256 and 1,000,000")
    s["max_running"] = max(1, min(8, int(s["max_running"])))
    s["max_working"] = max(1, min(s["max_running"], int(s["max_working"])))
    s["idle_minutes"] = max(2, min(24 * 60, int(s["idle_minutes"])))
    return s


def save(workdir: str, changes: dict) -> dict:
    """Merge ``changes`` into the saved settings.  api_key: None / absent keeps it, "" clears it."""
    with _LOCK:
        cur = load(workdir)
        new = dict(cur)
        for k, v in (changes or {}).items():
            if k not in FIELDS:
                continue
            if k == "api_key" and v is None:
                continue
            new[k] = _coerce(k, v)
        new = validate(new)
        p = path(workdir)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        tmp = p + ".tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump({**new, "saved_at": time.time()}, f, indent=1)
        os.replace(tmp, p)
        return load(workdir)


def public(s: dict) -> dict:
    """The settings as the UI sees them: no API key."""
    out = {k: v for k, v in s.items() if k != "api_key"}
    key = s.get("api_key") or ""
    out["api_key_set"] = bool(key)
    out["api_key_hint"] = ("…" + key[-4:]) if len(key) >= 8 else ("set" if key else "")
    out["env_disabled"] = env_disabled()
    out["configured"] = bool(s.get("base_url") and s.get("model"))
    return out


def thinking_format(s: dict) -> str:
    f = s.get("thinking_format") or "auto"
    if f == "auto":
        return "qwen" if "qwen" in (s.get("model") or "").lower() else ""
    return "" if f == "default" else f


# ----------------------------------------------------------------------------------------------- connection test

# a 64 x 64 PNG: a red disc on black, to ask the model what it sees
def _probe_png() -> bytes:
    import cv2
    import numpy as np
    img = np.zeros((64, 64, 3), np.uint8)
    cv2.circle(img, (32, 32), 20, (0, 0, 255), -1)          # BGR: red
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes()


def _req(url: str, key: str, body: dict | None = None, timeout: float = 60.0) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json", "User-Agent": "AstroPhoto-Studio"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if body is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def test_connection(s: dict) -> dict:
    """Is the endpoint reachable, does it serve the model, can the model see?  Each step reported."""
    out: dict = {"base_url": s.get("base_url"), "model": s.get("model"), "steps": []}
    base, key, model = s.get("base_url") or "", s.get("api_key") or "", s.get("model") or ""
    if not base or not model:
        out["ok"] = False
        out["steps"].append({"step": "settings", "ok": False, "detail": "set the base URL and the model first"})
        return out
    try:
        t0 = time.time()
        r = _req(base + "/models", key, timeout=20)
        ids = [m.get("id") for m in r.get("data", []) if isinstance(m, dict)]
        found = model in ids
        out["models"] = ids[:50]
        out["steps"].append({"step": "list models", "ok": True, "detail": f"{len(ids)} model(s) in {time.time() - t0:.1f} s" + ("" if found else f"; {model!r} is not among them")})
    except urllib.error.HTTPError as e:
        out["steps"].append({"step": "list models", "ok": False, "detail": f"HTTP {e.code}: {e.read()[:300].decode(errors='replace')}"})
    except Exception as e:                                         # noqa: BLE001
        out["steps"].append({"step": "list models", "ok": False, "detail": f"{type(e).__name__}: {e}"})
        out["ok"] = False
        return out
    try:
        t0 = time.time()
        b64 = base64.b64encode(_probe_png()).decode()
        # max_completion_tokens, as the harness (Oh My Pi) sends it to an OpenAI-compatible endpoint: OpenAI's
        # reasoning models refuse max_tokens; the budget covers a reasoning model's hidden reasoning tokens too
        body = {"model": model, "max_completion_tokens": 4096, "messages": [{"role": "user", "content": [
            {"type": "text", "text": "What colour is the disc in this image? Answer with one word."},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}]}]}
        if thinking_format(s) == "qwen":
            body["chat_template_kwargs"] = {"enable_thinking": False}
        r = _req(base + "/chat/completions", key, body, timeout=120)
        msg = (r.get("choices") or [{}])[0].get("message") or {}
        text = (msg.get("content") or "").strip()
        sees = "red" in text.lower()
        out["vision_answer"] = text[:200]
        out["steps"].append({"step": "vision", "ok": sees, "detail": f"answered {text[:80]!r} in {time.time() - t0:.1f} s"
                             + ("" if sees else " (expected 'red': the model may not take images; set vision off)")})
    except urllib.error.HTTPError as e:
        out["steps"].append({"step": "vision", "ok": False, "detail": f"HTTP {e.code}: {e.read()[:300].decode(errors='replace')}"})
    except Exception as e:                                         # noqa: BLE001
        out["steps"].append({"step": "vision", "ok": False, "detail": f"{type(e).__name__}: {e}"})
    out["ok"] = all(st["ok"] for st in out["steps"])
    return out
