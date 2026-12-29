"""How much of the Ha line a one-shot-colour sensor records in green and blue, from Siril's own SPCC curves.

A dual-band OSC picture has OIII in G and B, and also the Ha that the green and blue filters of the Bayer mosaic let
through.  Palettes that give the two lines different colours need it out.  The share depends on the sensor and the filter.

SPCC scales the channels so that the white reference W comes out equal in R, G and B.  A line at wavelength l is then recorded in
channel c as q_c(l) F(l) / sum(W q_c F), q_c the sensor's curve for that colour and F the filter; the leak is that number for
green (blue) over the same for red.  The gains SPCC applied are not needed (they hold the arbitrary scale the channels had before).
"""
from __future__ import annotations

import functools
import glob
import json
import os

import numpy as np

HA_NM = 656.28
GRID = np.arange(350.0, 1000.0, 0.1)


def database_dir() -> str:
    return os.path.join(os.environ.get("HOME") or os.path.expanduser("~"), ".local", "share", "siril-spcc-database")


@functools.lru_cache(maxsize=8)
def _curves(folder: str, key: str) -> dict[str, dict[str, np.ndarray]]:
    """{name: {channel's first letter ('' without one): curve on GRID}} of one folder of the SPCC database."""
    out: dict[str, dict[str, np.ndarray]] = {}
    for f in sorted(glob.glob(os.path.join(folder, "*.json"))):
        try:
            with open(f, encoding="utf-8") as fh:
                entries = json.load(fh)
        except (OSError, ValueError):
            continue
        for e in entries if isinstance(entries, list) else [entries]:
            try:
                wl, v = np.asarray(e["wavelength"]["value"], float), np.asarray(e["values"]["value"], float)
                unit = str(e["wavelength"].get("units") or "nm").lower()
                wl = wl / 10.0 if unit.startswith("ang") or wl.max() > 3000 else wl
                o = np.argsort(wl)
                out.setdefault(str(e[key]), {})[str(e.get("channel") or "")[:1].upper()] = \
                    np.interp(GRID, wl[o], v[o] / float(e["values"].get("range") or 1.0), left=0.0, right=0.0)
            except (KeyError, TypeError, ValueError):
                continue
    return out


def _system(spcc_args: list[str], database: str | None = None) -> dict:
    """The recording system of the arguments Siril's ``spcc`` ran with, on GRID: {"q": the sensor's curve per colour, "f": the filter, "white": what
    the white reference records in each colour, "sensor", "filter", "white_ref"}; ``ValueError`` (with the reason) when the database lacks a curve."""
    a = {k.lstrip("-"): v for k, _, v in (str(x).partition("=") for x in spcc_args)}
    db = database or database_dir()
    sensor, white = a.get("oscsensor"), a.get("whiteref") or "Average Spiral Galaxy"
    q = _curves(os.path.join(db, "osc_sensors"), "model").get(sensor or "")
    if not q or not {"R", "G", "B"} <= set(q):
        raise ValueError(f"no curves of the sensor {sensor!r} in the SPCC database")
    w = _curves(os.path.join(db, "wb_refs"), "name").get(white)
    if not w:
        raise ValueError(f"no spectrum of the white reference {white!r} in the SPCC database")
    if "narrowband" in a:
        f = np.zeros_like(GRID)
        for c in "rgb":
            f[np.abs(GRID - float(a[f"{c}wl"])) <= float(a[f"{c}bw"]) / 2] = 1.0
        name = "narrowband " + ", ".join(f"{float(a[f'{c}wl']):g}/{float(a[f'{c}bw']):g} nm" for c in "rg")
    else:
        name = a.get("oscfilter") or ""
        fl = _curves(os.path.join(db, "osc_filters"), "name").get(name)
        if not fl:
            raise ValueError(f"no curve of the filter {name!r} in the SPCC database")
        f = next(iter(fl.values()))
    photons = next(iter(w.values())) * GRID                       # (the references are energy per wavelength; a sensor counts photons)
    return {"q": q, "f": f, "white": {c: float((photons * q[c] * f).sum()) for c in "RGB"}, "sensor": sensor, "filter": name, "white_ref": white}


def response(spcc_args: list[str], lines: dict[float, float], database: str | None = None) -> np.ndarray:
    """What R, G and B record of an emission feature of unit flux, ``lines`` = {nm: its share of the flux}, in units in which the white reference
    records 1 in every channel (as SPCC leaves the channels).  Two filters' numbers compare once their stars are on one scale."""
    s = _system(spcc_args, database)
    out = np.zeros(3)
    for nm, share in lines.items():
        i = int(np.argmin(np.abs(GRID - nm)))
        out += [share * float(s["q"][c][i] * s["f"][i]) / s["white"][c] if s["white"][c] > 0 else 0.0 for c in "RGB"]
    return out


def continuum(spcc_args: list[str], kelvin: float, database: str | None = None) -> np.ndarray:
    """What R, G and B record of a black body's light, over what they record of the white reference (which is 1 in every channel)."""
    s = _system(spcc_args, database)
    photons = GRID ** -4.0 / np.expm1(1.4388e7 / (GRID * kelvin))
    return np.array([float((photons * s["q"][c] * s["f"]).sum()) / s["white"][c] if s["white"][c] > 0 else 0.0 for c in "RGB"])


def predict(spcc_args: list[str], database: str | None = None) -> dict:
    """{"g", "b": the leak into green and blue as a fraction of red, "sensor", "filter", "white_ref"} for the arguments Siril's ``spcc`` ran
    with; ``ValueError`` (with the reason) when the database lacks a curve."""
    r, g, b = response(spcc_args, {HA_NM: 1.0}, database)
    s = _system(spcc_args, database)
    if r <= 0:
        raise ValueError(f"the filter {s['filter']!r} passes no Ha")
    return {"g": round(g / r, 4), "b": round(b / r, 4), **{k: s[k] for k in ("sensor", "filter", "white_ref")}}


def of_restore(restore_meta: dict | None) -> dict:
    """``predict`` for a session's restore (its ``restore_meta.json``); {"why"} when it cannot be told."""
    s = (restore_meta or {}).get("spcc") or {}
    if not s.get("args"):
        return {"why": "the colours were not calibrated by SPCC"}
    try:
        return predict(s["args"])
    except (ValueError, KeyError) as e:
        return {"why": str(e)}


def remove(img: np.ndarray, leak: dict, sky: np.ndarray) -> np.ndarray:
    """The linear (3, H, W) image without the leak: G - g (R - sky_R), B - b (R - sky_R); the sky keeps its level."""
    out = np.array(img, np.float32)
    ha = out[0] - np.float32(sky[0])
    out[1] -= np.float32(leak["g"]) * ha
    out[2] -= np.float32(leak["b"]) * ha
    return out
