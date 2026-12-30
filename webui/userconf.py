"""The user's own pipeline defaults and named settings profiles.

One JSON file in the work folder (``settings.json``: it survives a rebuild of the container and is the same in every
browser).  The defaults are kept as the settings that differ from the stock ones, so an update of the pipeline still
reaches everything the user left alone; a profile keeps every setting it was saved with.

``params`` = finishing settings (post.DEFAULTS / EXTRA_DEFAULTS), ``stack_params`` = integration & options
(server.STACK_DEFAULTS), ``export`` = quality / upscale / tiff.  What belongs to one picture or dataset is never part
of either: ``PER_DATASET``."""
from __future__ import annotations

import json
import os
import threading
import time

GROUPS = ("params", "stack_params", "export")
PER_DATASET = {"params": ("rotation", "sii_stack"), "stack_params": ("roi_target", "mosaic", "sii_folders"), "export": ()}
EXPORT_STOCK = {"quality": 95, "upscale": 1.0, "tiff": True}
NAME_MAX = 60
_LOCK = threading.RLock()


class SettingsError(ValueError):
    pass


def _path(workdir: str) -> str:
    return os.path.join(workdir, "settings.json")


def load(workdir: str) -> dict:
    """{"defaults": {group: changed settings}, "profiles": {name: {group: settings, "updated": time}}}.  An unreadable
    file is moved aside (settings.json.bad), never overwritten."""
    empty = {"defaults": {}, "profiles": {}}
    with _LOCK:
        try:
            with open(_path(workdir), encoding="utf-8") as f:
                d = json.load(f)
            if not isinstance(d, dict):
                raise ValueError("not an object")
        except FileNotFoundError:
            return empty
        except ValueError as e:
            os.replace(_path(workdir), _path(workdir) + ".bad")
            print(f"settings.json is not readable ({e}): moved to settings.json.bad, stock defaults in use", flush=True)
            return empty
    return {k: d.get(k) if isinstance(d.get(k), dict) else {} for k in empty}


def _save(workdir: str, d: dict) -> None:
    os.makedirs(workdir, exist_ok=True)
    tmp = _path(workdir) + ".part"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1, ensure_ascii=False)
    os.replace(tmp, _path(workdir))


def _value(key: str, v, stock, spec: dict | None):
    """``v`` as a value of the setting ``key``: its type from the stock value, its range / choices from PARAM_SPEC."""
    if isinstance(stock, bool):
        if isinstance(v, bool):
            return v
    elif isinstance(stock, (int, float)):
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and abs(v) != float("inf"):
            if spec and spec.get("type") == "range" and not spec["min"] - 1e-9 <= v <= spec["max"] + 1e-9:
                raise SettingsError(f"{key} = {v}: outside {spec['min']} - {spec['max']}")
            return int(v) if isinstance(stock, int) and float(v).is_integer() else v
    elif isinstance(stock, str):
        if isinstance(v, str):
            if spec and spec.get("options") and v not in spec["options"]:
                raise SettingsError(f"{key} = {v!r}: not one of {', '.join(map(str, spec['options']))}")
            return v
    elif v is None or isinstance(v, (bool, int, float, str)):       # a stock value of None: "decided by the tool"
        return v
    raise SettingsError(f"{key} = {v!r}: expected a value like {stock!r}")


def clean(body: dict, stock: dict, spec: list[dict]) -> dict:
    """The known settings of ``body`` {group: {...}}, checked; the per-dataset ones and names this version does not
    know are left out."""
    by_key = {p["key"]: p for p in spec}
    out = {}
    for g in GROUPS:
        vals = body.get(g) or {}
        if not isinstance(vals, dict):
            raise SettingsError(f"{g}: expected an object")
        out[g] = {k: _value(k, v, stock[g][k], by_key.get(k) if g == "params" else None)
                  for k, v in vals.items() if k in stock[g] and k not in PER_DATASET[g]}
    return out


def _same(a, b) -> bool:
    if isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
        return a == b and type(a) is type(b)
    return abs(a - b) < 1e-9


def user_defaults(workdir: str, stock: dict) -> dict:
    """{group: the settings the user changed}, only those this version still has."""
    d = load(workdir)["defaults"]
    return {g: {k: v for k, v in (d.get(g) or {}).items() if k in stock[g]} for g in GROUPS}


def set_defaults(workdir: str, settings: dict | None, stock: dict) -> None:
    """The cleaned ``settings`` become the defaults (kept: what differs from stock); None restores the stock ones."""
    with _LOCK:
        d = load(workdir)
        d["defaults"] = {} if settings is None else {
            g: {k: v for k, v in settings[g].items() if not _same(v, stock[g][k])} for g in GROUPS}
        _save(workdir, d)


def profile_name(name) -> str:
    n = " ".join(str(name or "").split())
    if not n or len(n) > NAME_MAX:
        raise SettingsError(f"a profile needs a name of 1 to {NAME_MAX} characters")
    return n


def save_profile(workdir: str, name: str, settings: dict, overwrite: bool) -> bool:
    """False (nothing written) when the profile exists and ``overwrite`` is off."""
    with _LOCK:
        d = load(workdir)
        if name in d["profiles"] and not overwrite:
            return False
        d["profiles"][name] = {**settings, "updated": time.time()}
        _save(workdir, d)
        return True


def delete_profile(workdir: str, name: str) -> bool:
    with _LOCK:
        d = load(workdir)
        if d["profiles"].pop(name, None) is None:
            return False
        _save(workdir, d)
        return True
