#!/usr/bin/env python3
"""A stand-in for ``omp --mode rpc``: NDJSON on stdin / stdout, enough of the protocol for the bridge's tests.

A prompt is answered with a short streamed assistant message (thinking + text deltas), one tool call, and agent_end.
FAKE_OMP_LOG (env): a file every received command is appended to, so tests can check what the bridge sent.
"""
import json
import os
import sys
import time

LOG = os.environ.get("FAKE_OMP_LOG")
history = []
SESSION = None
if "--session-dir" in sys.argv:                      # like omp: every message is appended to a session file (entries linked by parentId)
    d = sys.argv[sys.argv.index("--session-dir") + 1]
    os.makedirs(d, exist_ok=True)
    SESSION = os.path.join(d, "fake.jsonl")


class _History(list):
    def append(self, m):
        super().append(m)
        if SESSION:
            n = len(self)
            with open(SESSION, "a") as f:
                f.write(json.dumps({"type": "message", "id": f"e{n}", "parentId": f"e{n - 1}" if n > 1 else None, "message": m}) + "\n")


history = _History()


def out(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def respond(cmd, data=None, ok=True, error=None):
    r = {"type": "response", "command": cmd.get("type"), "success": ok}
    if cmd.get("id"):
        r["id"] = cmd["id"]
    if ok and data is not None:
        r["data"] = data
    if not ok:
        r["error"] = error or "failed"
    out(r)


def turn(cmd):
    text = cmd.get("message", "")
    n = len(history)
    user = {"role": "user", "content": [{"type": "text", "text": text}], "timestamp": int(time.time() * 1000)}
    history.append(user)
    out({"type": "agent_start"})
    out({"type": "message_start", "message": user, "messageId": f"u{n}"})
    out({"type": "message_end", "message": user, "messageId": f"u{n}"})
    mid = f"a{n}"
    out({"type": "message_start", "message": {"role": "assistant", "content": []}, "messageId": mid})
    for ev in ({"type": "thinking_delta", "delta": "Let me look. "}, {"type": "text_delta", "delta": "Inspecting "}, {"type": "text_delta", "delta": "the data."}):
        out({"type": "message_update", "messageId": mid, "assistantMessageEvent": ev})
    asst = {"role": "assistant", "content": [{"type": "thinking", "thinking": "Let me look. "}, {"type": "text", "text": "Inspecting the data."},
                                             {"type": "toolCall", "id": f"t{n}", "name": "mcp__studio_status", "arguments": {}}]}
    out({"type": "message_end", "message": asst, "messageId": mid})
    out({"type": "tool_execution_start", "toolCallId": f"t{n}", "toolName": "mcp__studio_status", "args": {}, "intent": "check the studio"})
    out({"type": "tool_execution_end", "toolCallId": f"t{n}", "result": {"content": [{"type": "text", "text": "ok [capture:123_x.jpg]"}]}, "isError": False})
    history.append(asst)
    history.append({"role": "toolResult", "toolCallId": f"t{n}", "content": [{"type": "text", "text": "ok [capture:123_x.jpg]"}]})
    out({"type": "agent_end", "messages": []})
    out({"type": "prompt_result", "id": cmd.get("id"), "agentInvoked": True, "status": "completed", "sessionSettled": True})


def main():
    out({"type": "ready", "protocolVersion": 1, "supportedProtocolVersions": [1, 2]})
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        cmd = json.loads(line)
        if LOG:
            with open(LOG, "a") as f:
                f.write(json.dumps(cmd) + "\n")
        t = cmd.get("type")
        if t == "abort" and os.environ.get("FAKE_OMP_HANG_ABORT"):
            continue                                       # a hung agent: never answers
        if t in ("negotiate_protocol", "set_event_filter", "abort", "set_thinking_level", "compact"):
            respond(cmd, {})
        elif t == "get_state":
            respond(cmd, {"isStreaming": False, "model": {"provider": "studio", "id": "fake"}, "thinkingLevel": "medium",
                          "contextUsage": {"tokens": 100, "contextWindow": 1000, "percent": 10}})
        elif t == "get_messages_page":
            respond(cmd, {"messages": history, "totalMessages": len(history)})
        elif t == "prompt" and cmd.get("message", "").startswith("SPAWN "):
            # a long tool call: a child process (like bash running siril) and a turn that does not end
            import subprocess
            child = subprocess.Popen(["sleep", "300"])
            with open(cmd["message"].split(" ", 1)[1], "w") as f:
                f.write(str(child.pid))
            respond(cmd, {})
            out({"type": "agent_start"})
            out({"type": "tool_execution_start", "toolCallId": "long", "toolName": "bash", "args": {"command": "siril-cli -s x.ssf"}})
        elif t == "prompt":
            respond(cmd, {})
            turn(cmd)
        else:
            respond(cmd, ok=False, error=f"unknown command {t}")


if __name__ == "__main__":
    main()
