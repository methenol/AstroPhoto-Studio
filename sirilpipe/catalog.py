"""Deep-sky object positions by name, offline: the target of a dataset ("M 76", "C 20", "Sh2-157", "LBN 749", "Crab Nebula")
-> its catalogue RA / Dec.

The database is AstroController's merged object catalogue (``data/catalog``: ``objects.tsv.gz`` = its ``catalog/objects.tsv``,
80 758 objects; ``sources.json`` lists every source with its citation - OpenNGC (Mattia Verga, CC-BY-SA 4.0: NGC, IC,
Messier, Caldwell), Sharpless, LBN, LDN, Barnard, Green's SNRs, the planetary-nebula catalogues, ...; ``nicknames.csv``: popular
names the catalogues do not carry).  Names are matched as AstroController matches them (its ``normalizeName``: "M76",
"m 76", "Messier 76" -> "m76"; "NGC 0650" -> "ngc650"; "Sh 2-157", "SH2-157", "Sharpless 157" -> "sh2-157"; "Caldwell 20" -> "c20").
The headers cannot give the target's position: a mount's RA / DEC (Seestar ``OBJCTRA``) is where it pointed after the goto,
i.e. the very offset a target-centred crop removes.
"""
from __future__ import annotations

import csv
import gzip
import os
import re
import threading
import unicodedata

CATALOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "catalog")

# AstroController src/astro/designations.ts: catalogue prefixes in the form the keys use; each applies only before a number
_PREFIX_SYNONYMS = (
    (re.compile(r"^messier\s*(?=\d)"), "m"),
    (re.compile(r"^caldwell\s*(?=\d)"), "c"),
    (re.compile(r"^(?:sharpless|sh)\s*2?\s*-\s*(?=\d)|^sh2\s*-?\s*(?=\d)|^sh\s*2\s+(?=\d)"), "sh2-"),
    (re.compile(r"^(?:collinder|cl)\s*(?=\d)"), "cr"),
    (re.compile(r"^melotte\s*(?=\d)"), "mel"),
    (re.compile(r"^trumpler\s*(?=\d)"), "tr"),
    (re.compile(r"^barnard\s*(?=\d)"), "b"),
    (re.compile(r"^van\s*den\s*bergh\s*(?=\d)"), "vdb"),
    (re.compile(r"^cederblad\s*(?=\d)"), "ced"),
    (re.compile(r"^hickson\s*(?:compact\s*group\s*)?(?=\d)"), "hcg"),
    (re.compile(r"^(?:abell|aco)\s*s\s*(?=\d)"), "acos"),
    (re.compile(r"^(?:abell\s*cluster|aco)\s*(?=\d)"), "aco"),
    (re.compile(r"^markarian\s*(?=\d)"), "mrk"),
    (re.compile(r"^vorontsov-?\s*velyaminov\s*(?=\d)"), "vv"),
    (re.compile(r"^vdb\s*-?\s*ha?\s*(?=\d)"), "vdbh"),
    (re.compile(r"^(?:leda)\s*(?=\d)"), "pgc"),
    (re.compile(r"^minkowski\s*(?=\d+\s*-\s*\d)"), "m "),
)
_NUMBERED = re.compile(r"^(m|ngc|ic|c|b|sh2-|ldn|lbn|vdb|vdbh|mel|cr|tr|pgc|ugc|ugca|abell|aco|acos|arp|rcw|ced|hcg|gum|hr|hd|hip|pal|"
                       r"stock|king|berkeley|czernik|dolidze|ddo|kdg|kk|kkh|kkr|kks|mrk|vv|vcc|fcc|agc|dg|cg|rk|bernes|ou|kn|stdr|pa)"
                       r"\s*0*(\d+)\s*([a-z]?)$")


def normalize_name(s: str) -> str:
    """The lookup key of a designation or name (AstroController's ``normalizeName``, without its star-name rules)."""
    t = unicodedata.normalize("NFKD", str(s))
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = re.sub(r"\s+", " ", re.sub(r"['’]", "", t).strip().lower())
    for rx, to in _PREFIX_SYNONYMS:
        if rx.search(t):
            t = rx.sub(to, t, count=1)
            break
    m = _NUMBERED.match(t)
    if m:
        return f"{m.group(1)}{m.group(2)}{m.group(3)}"
    return re.sub(r"[^a-z0-9+-]+", " ", t).strip()


_lock = threading.Lock()
_index: dict[str, dict] | None = None


def _load() -> dict[str, dict]:
    """key -> {"id", "ra" (deg), "dec" (deg), "type", "name"}; the first object to claim a key keeps it (AstroController's rule)."""
    index: dict[str, dict] = {}
    path = os.path.join(CATALOG_DIR, "objects.tsv.gz")
    if not os.path.exists(path):
        return index
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            c = line.rstrip("\n").split("\t")
            if len(c) < 13 or not c[0] or not c[2] or not c[3]:
                continue
            try:
                ra_h, dec = float(c[2]), float(c[3])
            except ValueError:
                continue
            if not (0 <= ra_h < 24 and abs(dec) <= 90):
                continue
            names = [n for n in c[11].split("|") if n]
            obj = {"id": c[0], "ra": ra_h * 15.0, "dec": dec, "type": c[1], "name": names[0] if names else ""}
            for key in map(normalize_name, [c[0], *names, *(a for a in c[12].split("|") if a)]):
                if key and key not in index:
                    index[key] = obj
    nick = os.path.join(CATALOG_DIR, "nicknames.csv")
    if os.path.exists(nick):
        with open(nick, encoding="utf-8") as f:
            for row in csv.reader((ln for ln in f if ln.strip() and not ln.startswith("#")), delimiter=";"):
                if len(row) >= 2:
                    key, target = normalize_name(row[0]), index.get(normalize_name(row[1]))
                    if key and target is not None and key not in index:
                        index[key] = target
    return index


def find(name: str) -> dict | None:
    """The catalogue object called ``name`` (any of its designations or common names), or None."""
    global _index
    if not name or not str(name).strip():
        return None
    with _lock:
        if _index is None:
            _index = _load()
    return _index.get(normalize_name(name))


_COORDS = re.compile(r"^\s*([+-]?\d+(?:\.\d+)?)\s*[, ]\s*([+-]?\d+(?:\.\d+)?)\s*$")


def resolve(target: str) -> dict | None:
    """``target`` as a sky position: "ra,dec" in degrees, or an object name.  {"ra", "dec", "id", "name", "source"} or None."""
    m = _COORDS.match(str(target or ""))
    if m:
        ra, dec = float(m.group(1)), float(m.group(2))
        if 0 <= ra < 360 and abs(dec) <= 90:
            return {"ra": ra, "dec": dec, "id": None, "name": None, "source": "coordinates"}
        return None
    obj = find(target)
    if obj is None:
        return None
    return {"ra": obj["ra"], "dec": obj["dec"], "id": obj["id"], "name": obj["name"] or None, "source": "catalog"}
