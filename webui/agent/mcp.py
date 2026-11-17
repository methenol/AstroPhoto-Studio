"""A small, dependency-free MCP server (Streamable HTTP transport, stateless, JSON responses).

The agent (Oh My Pi) connects to ``POST /mcp/<task id>`` with the task's bearer token; every request is one JSON-RPC
message (or a batch) and is answered with ``application/json``.  Only what a tool server needs is implemented:
``initialize``, ``ping``, ``tools/list``, ``tools/call`` and the client notifications (answered 202).  No session id is
issued, so a restarted server is transparent to the client.

Tools register with :func:`tool`; their arguments are checked against the JSON schema they declare (types, enums,
ranges, required keys) before the function runs, so a model that sends a malformed call gets a readable error result
it can correct, never a server exception.
"""
from __future__ import annotations

import base64
import json
import logging
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable

log = logging.getLogger("agent.mcp")

PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
SERVER_NAME = "studio"


@dataclass
class Tool:
    name: str
    description: str
    schema: dict
    fn: Callable[..., Any]
    long: bool = False          # may block for minutes (documented in the description; the client timeout is generous)


@dataclass
class Result:
    """What a tool returns: text and image parts.  ``error`` marks a failed call (the model sees the text)."""
    texts: list[str] = field(default_factory=list)
    images: list[tuple[bytes, str]] = field(default_factory=list)    # (data, mime type)
    error: bool = False

    def content(self) -> list[dict]:
        parts: list[dict] = [{"type": "image", "data": base64.b64encode(d).decode("ascii"), "mimeType": m} for d, m in self.images]
        parts += [{"type": "text", "text": t} for t in self.texts if t]
        return parts or [{"type": "text", "text": "(no output)"}]


class ToolError(Exception):
    """A failure the model should read and act on (bad path, nothing to do, a tool that is not installed)."""


TOOLS: dict[str, Tool] = {}


def tool(name: str, description: str, properties: dict | None = None, required: tuple[str, ...] = (), long: bool = False):
    """Register ``fn(ctx, **args)`` as an MCP tool.  ``properties`` is a JSON-schema ``properties`` object."""
    schema = {"type": "object", "properties": properties or {}, "additionalProperties": False}
    if required:
        schema["required"] = list(required)

    def deco(fn):
        TOOLS[name] = Tool(name, description.strip(), schema, fn, long)
        return fn
    return deco


# ----------------------------------------------------------------------------------------------- argument checks

_TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "array": list, "object": dict}


def _check(value, sch: dict, path: str):
    """Validate (and lightly coerce) one value against a JSON-schema fragment; returns the value to use."""
    if value is None and sch.get("nullable"):
        return None
    t = sch.get("type")
    if isinstance(t, list):
        for one in t:
            try:
                return _check(value, {**sch, "type": one}, path)
            except ValueError:
                continue
        raise ValueError(f"{path}: expected one of {', '.join(t)}")
    if t == "integer" and isinstance(value, float) and value.is_integer():
        value = int(value)
    if t == "number" and isinstance(value, str):
        try:
            value = float(value)
        except ValueError:
            pass
    if t == "integer" and isinstance(value, str) and value.strip().lstrip("-").isdigit():
        value = int(value)
    if t == "boolean" and isinstance(value, str) and value.lower() in ("true", "false"):
        value = value.lower() == "true"
    if t in _TYPES:
        ok = isinstance(value, _TYPES[t]) and not (t in ("integer", "number") and isinstance(value, bool))
        if not ok:
            raise ValueError(f"{path}: expected {t}, got {type(value).__name__}")
    if "enum" in sch and value not in sch["enum"]:
        raise ValueError(f"{path}: must be one of {', '.join(map(str, sch['enum']))}")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in sch and value < sch["minimum"]:
            raise ValueError(f"{path}: must be >= {sch['minimum']}")
        if "maximum" in sch and value > sch["maximum"]:
            raise ValueError(f"{path}: must be <= {sch['maximum']}")
    if isinstance(value, str) and "maxLength" in sch and len(value) > sch["maxLength"]:
        raise ValueError(f"{path}: longer than {sch['maxLength']} characters")
    if isinstance(value, list):
        if "maxItems" in sch and len(value) > sch["maxItems"]:
            raise ValueError(f"{path}: at most {sch['maxItems']} items")
        if "minItems" in sch and len(value) < sch["minItems"]:
            raise ValueError(f"{path}: at least {sch['minItems']} items")
        if "items" in sch:
            value = [_check(v, sch["items"], f"{path}[{i}]") for i, v in enumerate(value)]
    if isinstance(value, dict) and "properties" in sch:
        value = validate(value, sch, path)
    return value


def validate(args: dict, schema: dict, path: str = "arguments") -> dict:
    if not isinstance(args, dict):
        raise ValueError(f"{path}: expected an object")
    props = schema.get("properties", {})
    out = {}
    for k in schema.get("required", []):
        if args.get(k) is None:
            raise ValueError(f"{path}: '{k}' is required")
    for k, v in args.items():
        if k not in props:
            if schema.get("additionalProperties", True) is False:
                raise ValueError(f"{path}: unknown argument '{k}' (allowed: {', '.join(props) or 'none'})")
            out[k] = v
            continue
        if v is None and k not in schema.get("required", []):
            continue
        out[k] = _check(v, props[k], f"{path}.{k}")
    return out


# ----------------------------------------------------------------------------------------------- JSON-RPC

def _error(id_, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": id_, "error": {"code": code, "message": message}}


def _result(id_, result: dict) -> dict:
    return {"jsonrpc": "2.0", "id": id_, "result": result}


def tool_list(enabled: Callable[[Tool], bool] | None = None) -> list[dict]:
    return [{"name": t.name, "description": t.description, "inputSchema": t.schema}
            for t in TOOLS.values() if enabled is None or enabled(t)]


def call_tool(ctx, name: str, args: dict, enabled: Callable[[Tool], bool] | None = None) -> dict:
    """Run one tool; every failure becomes an ``isError`` result the model can read."""
    t = TOOLS.get(name)
    if t is None or (enabled is not None and not enabled(t)):
        return {"content": [{"type": "text", "text": f"Error: unknown tool {name!r}"}], "isError": True}
    t0 = time.time()
    try:
        clean = validate(args or {}, t.schema)
    except ValueError as e:
        return {"content": [{"type": "text", "text": f"Error: invalid arguments: {e}"}], "isError": True}
    try:
        out = t.fn(ctx, **clean)
    except ToolError as e:
        log.info("tool %s refused: %s", name, e)
        return {"content": [{"type": "text", "text": f"Error: {e}"}], "isError": True}
    except Exception as e:                                         # noqa: BLE001  (a tool bug must reach the model, not kill the request)
        log.warning("tool %s failed: %s", name, traceback.format_exc())
        return {"content": [{"type": "text", "text": f"Error: {type(e).__name__}: {e}"}], "isError": True}
    if isinstance(out, Result):
        res = {"content": out.content()}
        if out.error:
            res["isError"] = True
    elif isinstance(out, str):
        res = {"content": [{"type": "text", "text": out}]}
    else:
        res = {"content": [{"type": "text", "text": json.dumps(out, indent=1, default=str)}]}
    log.debug("tool %s took %.1f s", name, time.time() - t0)
    return res


def handle(ctx, msg: dict, instructions: str = "", version: str = "1.0", enabled: Callable[[Tool], bool] | None = None) -> dict | None:
    """One JSON-RPC message -> its response (None for a notification)."""
    if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
        return _error(msg.get("id") if isinstance(msg, dict) else None, -32600, "Invalid Request")
    method, id_ = msg.get("method"), msg.get("id")
    if id_ is None:                                                 # notification (initialized, cancelled, ...)
        return None
    params = msg.get("params") or {}
    if method == "initialize":
        want = params.get("protocolVersion")
        ver = want if want in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0]
        return _result(id_, {"protocolVersion": ver, "capabilities": {"tools": {"listChanged": False}},
                             "serverInfo": {"name": SERVER_NAME, "version": version}, "instructions": instructions})
    if method == "ping":
        return _result(id_, {})
    if method == "tools/list":
        return _result(id_, {"tools": tool_list(enabled)})
    if method == "tools/call":
        return _result(id_, call_tool(ctx, str(params.get("name") or ""), params.get("arguments") or {}, enabled))
    if method in ("resources/list", "resources/templates/list"):
        return _result(id_, {"resources": [], "resourceTemplates": []} if "templates" in method else {"resources": []})
    if method == "prompts/list":
        return _result(id_, {"prompts": []})
    return _error(id_, -32601, f"Method not found: {method}")
