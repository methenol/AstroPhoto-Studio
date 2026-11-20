"""Looking a target up, and what it should look like (public services, no keys).

SIMBAD (CDS, Harvard mirror), Wikipedia, the NASA image library and survey images from CDS hips2fits (DSS2 colour,
Pan-STARRS, DESI Legacy Surveys, 2MASS, Mellinger, H-alpha surveys; NASA SkyView DSS2 red as a fallback).  A survey
image can be cut on the plate solution of one of the agent's own images: the same centre, scale, rotation and size,
so the two can be compared star for star.  Every source is best effort; what does not answer is named.

Ported from Astrocontroller's research tools (src/mcp/tools/research.ts) to Python.
"""
from __future__ import annotations

import io
import json
import math
import re
import urllib.error
import urllib.parse
import urllib.request

import numpy as np

TIMEOUT = 25
UA = {"User-Agent": "AstroPhoto-Studio/2 (astrophotography processing agent; object lookup)"}
SIMBAD_TAP = ("https://simbad.cds.unistra.fr/simbad/sim-tap/sync", "https://simbad.harvard.edu/simbad/sim-tap/sync")
WIKI_REST = "https://en.wikipedia.org/api/rest_v1/page/summary/"
WIKI_API = "https://en.wikipedia.org/w/api.php"
NASA_IMAGES = "https://images-api.nasa.gov/search"
HIPS2FITS = "https://alasky.cds.unistra.fr/hips-image-services/hips2fits"
SKYVIEW = "https://skyview.gsfc.nasa.gov/current/cgi/runquery.pl"
MAX_BYTES = 30 * 1024 * 1024
IMAGE_MAX_PX = 1600

# name -> (HiPS id, what it is good for)
SURVEYS = {
    "dss2_color": ("CDS/P/DSS2/color", "DSS2 colour (photographic plates, 1 arcsec/px, the whole sky): star field, extent and rough colour of nebulae"),
    "panstarrs": ("CDS/P/PanSTARRS/DR1/color-i-r-g", "Pan-STARRS DR1 colour (north of -30 deg, deep, 0.25 arcsec/px): faint structure, galaxies"),
    "decals": ("CDS/P/DESI-Legacy-Surveys/DR10/color", "DESI Legacy Surveys DR10 colour (deep, parts of the sky): galaxy detail and colour"),
    "sdss": ("CDS/P/SDSS9/color", "SDSS DR9 colour (parts of the northern sky): galaxies"),
    "2mass": ("CDS/P/2MASS/color", "2MASS J/H/K infrared colour: dust-hidden stars, star density"),
    "mellinger": ("CDS/P/Mellinger/color", "Mellinger Milky Way colour mosaic (36 arcsec/px): very wide fields"),
    "dss2_red": ("CDS/P/DSS2/red", "DSS2 red plate (monochrome): star positions, H-alpha-bright nebulae"),
    "dss2_blue": ("CDS/P/DSS2/blue", "DSS2 blue plate (monochrome): reflection nebulae, blue stars"),
    "nsns_ha": ("simg.de/P/NSNS/DR0_2/halpha", "Northern Sky Narrowband Survey DR0.2 H-alpha (simg.de, northern sky): faint emission nebulae"),
    "nsns_oiii": ("simg.de/P/NSNS/DR0_2/oiii", "Northern Sky Narrowband Survey DR0.2 [OIII] (simg.de): oxygen emission"),
    "finkbeiner_ha": ("CDS/P/Finkbeiner", "Finkbeiner full-sky H-alpha (6 arcmin): where the faint emission is, wide fields"),
}


def _get(url: str, timeout: float = TIMEOUT, data: bytes | None = None) -> bytes:
    req = urllib.request.Request(url, headers=UA, data=data)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        n = int(r.headers.get("content-length") or 0)
        if n > MAX_BYTES:
            raise RuntimeError("response too large")
        body = r.read(MAX_BYTES + 1)
        if len(body) > MAX_BYTES:
            raise RuntimeError("response too large")
        return body


def _json(url: str, timeout: float = TIMEOUT):
    return json.loads(_get(url, timeout).decode("utf-8"))


def _q(params: dict) -> str:
    return urllib.parse.urlencode({k: str(v) for k, v in params.items()})


def _err(e: Exception) -> str:
    if isinstance(e, urllib.error.HTTPError):
        return f"HTTP {e.code}"
    return f"{type(e).__name__}: {str(e)[:160]}"


# ----------------------------------------------------------------------------------------------- SIMBAD

def simbad_query(ident: str) -> str:
    lit = ident.replace("'", "''")
    return ("SELECT TOP 1 b.main_id, b.otype_txt, b.ra, b.dec, b.galdim_majaxis, b.galdim_minaxis, b.galdim_angle, b.morph_type, "
            "b.sp_type, b.rvz_redshift, b.rvz_radvel, b.plx_value, f.B, f.V, d.dist, d.unit "
            "FROM basic b JOIN ident i ON i.oidref = b.oid LEFT JOIN allfluxes f ON f.oidref = b.oid "
            f"LEFT JOIN mesDistance d ON d.oidref = b.oid WHERE i.id = '{lit}'")


def _id_variants(name: str) -> list[str]:
    """SIMBAD identifiers are spaced ("M  42", "NGC  7000"): try the name as given and normalised."""
    n = name.strip()
    out = [n]
    m = re.match(r"^(M|NGC|IC|Sh\s*2|SH2|LBN|LDN|C|Mel|Cr|Abell|Arp|UGC|PGC)\s*-?\s*(\d+)\s*$", n, re.IGNORECASE)
    if m:
        cat, num = m.group(1).upper().replace(" ", ""), m.group(2)
        cat = {"SH2": "Sh2", "MEL": "Mel", "CR": "Cr", "ABELL": "Abell", "ARP": "Arp"}.get(cat, cat)
        if cat == "M":
            out += [f"M {num}", f"M  {num}"]
        elif cat == "Sh2":
            out += [f"Sh 2-{num}", f"SH 2-{num}"]
        elif cat == "C":
            pass                                     # Caldwell: SIMBAD has no C designations
        else:
            out += [f"{cat} {num}", f"{cat}  {num}", f"{cat}   {num}"]
    return list(dict.fromkeys(out))


def simbad(name: str) -> dict | None:
    errors = []
    for tap in SIMBAD_TAP:
        try:
            for ident in _id_variants(name):
                r = _json(f"{tap}?{_q({'request': 'doQuery', 'lang': 'adql', 'format': 'json', 'query': simbad_query(ident)})}", 15)
                rows = r.get("data") or []
                if not rows:
                    continue
                rec = {m["name"]: v for m, v in zip(r["metadata"], rows[0]) if v not in (None, "")}
                dist, unit = rec.pop("dist", None), rec.pop("unit", None)
                if dist is not None:
                    rec["distance"] = f"{dist} {str(unit or '').strip()}".strip()
                return rec
            return None
        except Exception as e:                       # noqa: BLE001  one mirror down: the next
            errors.append(f"{tap.split('/')[2]}: {_err(e)}")
    raise RuntimeError("; ".join(errors))


def simbad_cone(ra: float, dec: float, radius_deg: float, limit: int = 60) -> list[dict]:
    """Named non-stellar objects (and bright stars) within a cone, largest first."""
    q = ("SELECT TOP {n} main_id, otype_txt, ra, dec, galdim_majaxis, V FROM basic LEFT JOIN allfluxes ON oidref = oid "
         "WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra}, {dec}, {r})) = 1 "
         "AND (galdim_majaxis > 0.5 OR (V < 6)) ORDER BY galdim_majaxis DESC").format(n=int(limit), ra=ra, dec=dec, r=radius_deg)
    for tap in SIMBAD_TAP:
        try:
            r = _json(f"{tap}?{_q({'request': 'doQuery', 'lang': 'adql', 'format': 'json', 'query': q})}", 20)
            return [{m["name"]: v for m, v in zip(r["metadata"], row)} for row in r.get("data") or []]
        except Exception:                            # noqa: BLE001
            continue
    return []


# ----------------------------------------------------------------------------------------------- Wikipedia / NASA

ASTRO_WORDS = re.compile(r"galax|nebula|cluster|star|supernova|remnant|constellation|quasar|comet|planet|asterism|messier|ngc", re.I)


def wikipedia(names: list[str]) -> dict | None:
    def ok(s):
        return s.get("type") == "standard" and ASTRO_WORDS.search(f"{s.get('description', '')} {s.get('extract', '')}")
    for n in names:
        try:
            s = _json(WIKI_REST + urllib.parse.quote(n.replace(" ", "_")))
            if ok(s):
                return s
        except Exception:                            # noqa: BLE001
            pass
    hits = _json(f"{WIKI_API}?{_q({'action': 'query', 'list': 'search', 'srsearch': names[0] + ' astronomy', 'srlimit': 4, 'format': 'json'})}")
    for h in hits.get("query", {}).get("search", []):
        try:
            s = _json(WIKI_REST + urllib.parse.quote(h["title"].replace(" ", "_")))
            if ok(s):
                return s
        except Exception:                            # noqa: BLE001
            pass
    return None


WIKI_WIDTHS = (1280, 960, 500)                         # https://w.wiki/GHai: the thumbnail sizes Wikimedia serves


def wiki_thumb(src: str, width: int = WIKI_WIDTHS[0]) -> str:
    return re.sub(r"/\d+px-([^/?]+)(\?.*)?$", rf"/{width}px-\1", src) if "/thumb/" in src else src


def nasa_images(query: str, limit: int = 6) -> list[dict]:
    r = _json(f"{NASA_IMAGES}?{_q({'q': query, 'media_type': 'image'})}")
    out = []
    for it in r.get("collection", {}).get("items", []):
        d = (it.get("data") or [{}])[0]
        links = it.get("links") or []
        if not d or not links:
            continue
        out.append({"title": d.get("title", ""), "center": d.get("center"), "date": (d.get("date_created") or "")[:10],
                    "nasa_id": d.get("nasa_id", ""), "description": re.sub(r"<[^>]+>", "", d.get("description") or "")[:300],
                    "href": re.sub(r"~(thumb|small)\.jpg$", "~medium.jpg", links[0]["href"])})
        if len(out) >= limit:
            break
    return out


def lookup(name: str) -> dict:
    """object_info: SIMBAD, Wikipedia and NASA image hits; each section says when its source did not answer."""
    out: dict = {"query": name}
    try:
        out["simbad"] = simbad(name) or f"no SIMBAD identifier matched {name}"
    except Exception as e:                           # noqa: BLE001
        out["simbad"] = f"unreachable ({e})"
    names = [name]
    if isinstance(out["simbad"], dict) and out["simbad"].get("main_id"):
        names.append(str(out["simbad"]["main_id"]).replace("  ", " "))
    try:
        w = wikipedia(names)
        out["wikipedia"] = ({"title": w.get("title"), "description": w.get("description"), "extract": w.get("extract"),
                             "url": (w.get("content_urls") or {}).get("desktop", {}).get("page"),
                             "lead_image": "yes (reference_image source=wikipedia)" if w.get("originalimage") else "none"}
                            if w else "no astronomy article found")
    except Exception as e:                           # noqa: BLE001
        out["wikipedia"] = f"unreachable ({_err(e)})"
    try:
        out["nasa_images"] = [{"index": i, **{k: v for k, v in n.items() if k != "href"}} for i, n in enumerate(nasa_images(name))]
    except Exception as e:                           # noqa: BLE001
        out["nasa_images"] = f"unreachable ({_err(e)})"
    return out


def resolve(name: str) -> tuple[float, float, dict | None]:
    """(ra, dec) in degrees from SIMBAD."""
    rec = simbad(name)
    if not rec or rec.get("ra") is None:
        raise RuntimeError(f"SIMBAD does not know {name!r}; give ra/dec instead")
    return float(rec["ra"]), float(rec["dec"]), rec


# ----------------------------------------------------------------------------------------------- images

def decode(data: bytes, normalise: bool = False) -> np.ndarray:
    """JPEG / PNG / FITS bytes -> (3, H, W) float32 [0, 1] display image (top-down)."""
    import cv2
    if data[:6] == b"SIMPLE":
        from astropy.io import fits
        a = np.asarray(fits.getdata(io.BytesIO(data)), np.float32)
        a = np.nan_to_num(a)
        if a.ndim == 3 and a.shape[0] in (1, 3):
            pass
        elif a.ndim == 2:
            a = a[None]
        a = a[:, ::-1, :]                             # FITS rows bottom-up
        lo, hi = np.percentile(a, 1), np.percentile(a, 99.8)
        a = np.clip((a - lo) / max(hi - lo, 1e-9), 0, 1)
        a = np.arcsinh(a * 10) / math.asinh(10)
        return np.repeat(a, 3, 0) if a.shape[0] == 1 else a
    arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if arr is None:
        raise RuntimeError("the reference is not an image")
    a = np.moveaxis(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0, -1, 0)
    if normalise:
        lo, hi = np.percentile(a, 2), np.percentile(a, 99.9)
        a = np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)
    return a


# DSS2 colour as CDS builds it: R = the red plate, B = the blue plate, G = their mean
SKYVIEW_BANDS = {"dss2_color": ("DSS2 Red", "DSS2 Blue"), "dss2_red": ("DSS2 Red",), "dss2_blue": ("DSS2 Blue",),
                 "2mass": ("2MASS-K", "2MASS-H", "2MASS-J")}


def _scaled_wcs(wcs_header: dict, width: int, height: int, max_side: int) -> tuple[dict, int, int]:
    """The WCS cards for the image reduced to max_side (TAN, no SIP): same sky, coarser pixels."""
    s = min(1.0, max_side / max(width, height))
    w, h = max(16, int(round(width * s))), max(16, int(round(height * s)))
    d = {k: v for k, v in wcs_header.items() if not k.startswith(("A_", "B_", "AP_", "BP_"))}
    if s < 1.0:
        for k in ("CRPIX1", "CRPIX2"):
            if k in d:
                d[k] = (float(d[k]) - 0.5) * s + 0.5
        for k in ("CD1_1", "CD1_2", "CD2_1", "CD2_2"):
            if k in d:
                d[k] = float(d[k]) / s
        if "CDELT1" in d:
            d["CDELT1"], d["CDELT2"] = float(d["CDELT1"]) / s, float(d.get("CDELT2", d["CDELT1"])) / s
    if "CTYPE1" in d:
        d["CTYPE1"], d["CTYPE2"] = "RA---TAN", "DEC--TAN"
    d.update(NAXIS=2, NAXIS1=w, NAXIS2=h)
    return d, w, h


def survey_on_wcs(wcs_header: dict, width: int, height: int, survey: str, max_side: int = IMAGE_MAX_PX) -> bytes:
    """A survey cut on an image's own plate solution (rescaled to max_side): same framing, pixel for pixel, displayed top-down like
    view_image shows the FITS.  CDS hips2fits first; when it does not answer, the DSS / 2MASS bands from NASA SkyView reprojected here."""
    d, w, h = _scaled_wcs(wcs_header, width, height, max_side)
    hips = SURVEYS[survey][0]
    url = HIPS2FITS + "?" + _q({"hips": hips, "wcs": json.dumps(d), "format": "jpg"})
    try:
        return _get(url, 60)
    except Exception as e:                                         # noqa: BLE001  (CDS was down for days at a time)
        if survey in ("nsns_ha", "nsns_oiii"):
            return _nsns_direct(wcs_header, width, height, survey, max_side)
        if survey not in SKYVIEW_BANDS:
            raise RuntimeError(f"CDS hips2fits did not answer ({_err(e)}) and {survey} has no other source: try dss2_color or nsns_ha") from None
        return _skyview_on_wcs(d, w, h, SKYVIEW_BANDS[survey])


def _nsns_direct(wcs_header: dict, width: int, height: int, survey: str, max_side: int) -> bytes:
    """One NSNS map read from the survey's own HiPS server (simg.de) and reprojected onto the image's plate solution - the
    route the pipeline's gradient model takes when CDS is down (sirilpipe.skyref.fetch_direct), for the band asked for only."""
    import cv2
    from astropy.wcs import WCS
    from reproject import reproject_interp
    from reproject.hips import hips_as_dask_array
    from sirilpipe import skyref
    d, w, h = _scaled_wcs(wcs_header, width, height, max_side)
    out_wcs = WCS(d)
    step = float(np.sqrt(abs(np.linalg.det(out_wcs.pixel_scale_matrix))))         # degrees per output pixel
    service = skyref.HIPS_SERVICE["halpha" if survey == "nsns_ha" else "oiii"]
    level = skyref.HIPS_ORDER_MAX
    while level > 0 and math.degrees(math.sqrt(4 * math.pi / (12 * 4 ** (level - 1 + 9)))) <= step:
        level -= 1                                     # the coarsest tiles whose pixels still resolve the output grid
    arr, hw = hips_as_dask_array(service, level=level)
    yy, xx = np.mgrid[0:h:max(1, h // 16), 0:w:max(1, w // 16)]
    xs, ys = np.r_[xx.ravel(), 0, w - 1, 0, w - 1], np.r_[yy.ravel(), 0, 0, h - 1, h - 1]
    px, py = hw.world_to_pixel(out_wcs.pixel_to_world(xs, ys))
    T = int(arr.chunksize[0])
    y0, y1 = int(np.floor(np.nanmin(py))) // T * T, -(-(int(np.ceil(np.nanmax(py))) + 2) // T) * T
    x0, x1 = int(np.floor(np.nanmin(px))) // T * T, -(-(int(np.ceil(np.nanmax(px))) + 2) // T) * T
    y0, x0 = max(y0, 0), max(x0, 0)
    cut = np.asarray(arr[y0:y1, x0:x1].compute(), np.float32)
    band, _ = reproject_interp((cut, hw[y0:y0 + cut.shape[0], x0:x0 + cut.shape[1]]), out_wcs, shape_out=(h, w), order="bilinear")
    g = (_band_stretch(np.asarray(band, np.float32))[::-1] * 255 + 0.5).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(g, cv2.COLOR_GRAY2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return buf.tobytes()


def _skyview_get(url: str, want: str, attempts: int = 3, pause: float = 15.0) -> bytes:
    """A SkyView answer of the kind wanted (FITS / image); SkyView answers an HTML page when it is overloaded ("Too Many
    Processes") or the request is wrong: retried after a pause, then reported as SkyView's own message."""
    import time
    last = ""
    for i in range(attempts):
        data = _get(url, 120)
        ok = data[:6] == b"SIMPLE" if want == "fits" else data[:3] == b"\xff\xd8\xff" or data[:8] == b"\x89PNG\r\n\x1a\n"
        if ok:
            return data
        text = re.sub(r"<[^>]+>", " ", data[:2000].decode("utf-8", errors="replace"))
        last = re.sub(r"\s+", " ", text).strip()[:240]
        if i < attempts - 1:
            time.sleep(pause)
    raise RuntimeError(f"NASA SkyView did not deliver ({last or 'empty answer'})")


def _skyview_fits(ra: float, dec: float, size_deg: float, pixels: int, survey: str):
    from astropy.io import fits
    url = f"{SKYVIEW}?" + _q({"Position": f"{ra:.6f},{dec:.6f}", "Survey": survey, "Pixels": f"{pixels},{pixels}", "Size": f"{size_deg:.5f}",
                                "Projection": "Tan", "Coordinates": "J2000", "Return": "FITS"})
    data = _skyview_get(url, "fits")
    with fits.open(io.BytesIO(data)) as hdul:
        return np.asarray(hdul[0].data, np.float32), hdul[0].header.copy()


def _band_stretch(a: np.ndarray) -> np.ndarray:
    v = a[np.isfinite(a)]
    if v.size == 0:
        return np.zeros_like(a)
    lo, hi = np.percentile(v, 5), np.percentile(v, 99.9)
    x = np.clip((np.nan_to_num(a, nan=lo) - lo) / max(hi - lo, 1e-6), 0, 1)
    return np.arcsinh(x * 20) / math.asinh(20)


def _skyview_on_wcs(d: dict, w: int, h: int, bands: tuple[str, ...]) -> bytes:
    """SkyView FITS of each band round the field's centre, reprojected onto the image's own grid, composed (R, G, B = bands)."""
    import cv2
    from astropy.wcs import WCS
    from reproject import reproject_interp
    tw = WCS(d)
    c = tw.pixel_to_world_values(w / 2 - 0.5, h / 2 - 0.5)
    scale = float(np.sqrt(abs(np.linalg.det(tw.pixel_scale_matrix))))
    size = float(np.hypot(w, h) * scale * 1.05)                 # the diagonal: covers any rotation
    pix = int(min(1300, max(300, np.hypot(w, h))))
    planes = []
    for b in bands:                     # one request at a time: SkyView refuses parallel requests when it is busy
        a, hdr = _skyview_fits(float(c[0]), float(c[1]), size, pix, b)
        r, _ = reproject_interp((a, WCS(hdr)), tw, shape_out=(h, w), order="bilinear")
        planes.append(_band_stretch(np.asarray(r, np.float32))[::-1])   # FITS rows bottom-up -> display
    if len(planes) == 2:
        planes = [planes[0], (planes[0] + planes[1]) / 2, planes[1]]
    rgb = np.stack(planes if len(planes) == 3 else planes * 3, -1)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor((rgb * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return buf.tobytes()


def survey_at(ra: float, dec: float, fov_deg: float, survey: str, rotation_deg: float = 0.0, aspect: float = 1.5,
              max_side: int = IMAGE_MAX_PX) -> bytes:
    """A survey cut centred on ra/dec, fov_deg across the long side, north up (rotation_deg turns it)."""
    w = max_side
    h = max(16, int(round(max_side / max(aspect, 0.2))))
    hips = SURVEYS[survey][0]
    url = HIPS2FITS + "?" + _q({"hips": hips, "ra": ra, "dec": dec, "fov": fov_deg, "width": w, "height": h, "projection": "TAN",
                                "rotation_angle": rotation_deg, "format": "jpg"})
    try:
        return _get(url, 60)
    except Exception as e:                                         # noqa: BLE001
        if survey not in SKYVIEW_BANDS:
            raise RuntimeError(f"CDS hips2fits did not answer ({_err(e)}) and {survey} has no SkyView fallback: try dss2_color") from None
        sc = fov_deg / w
        rot = math.radians(rotation_deg)
        d = {"CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CRVAL1": ra, "CRVAL2": dec, "CRPIX1": w / 2 + 0.5, "CRPIX2": h / 2 + 0.5,
             "CD1_1": -sc * math.cos(rot), "CD1_2": sc * math.sin(rot), "CD2_1": sc * math.sin(rot), "CD2_2": sc * math.cos(rot),
             "NAXIS": 2, "NAXIS1": w, "NAXIS2": h}
        return _skyview_on_wcs(d, w, h, SKYVIEW_BANDS[survey])


def skyview(ra: float, dec: float, fov_deg: float, max_side: int = 1280) -> bytes:
    return _skyview_get(f"{SKYVIEW}?{_q({'Position': f'{ra:.5f},{dec:.5f}', 'Survey': 'DSS2 Red', 'Pixels': f'{max_side},{max_side}', 'Size': f'{fov_deg:.4f}', 'Return': 'JPEG', 'Scaling': 'Log'})}", "image")


def wikipedia_image(name: str) -> tuple[bytes, str]:
    w = wikipedia([name])
    if not w:
        raise RuntimeError(f"no Wikipedia astronomy article found for {name}")
    if not w.get("originalimage"):
        raise RuntimeError(f"the Wikipedia article {w.get('title')!r} has no lead image")
    data = None
    for width in WIKI_WIDTHS:                           # Wikimedia serves only its standard thumbnail widths (HTTP 400 otherwise)
        try:
            data = _get(wiki_thumb(w["originalimage"]["source"], width))
            break
        except Exception:                               # noqa: BLE001  (an original narrower than the width, or a refused size)
            continue
    if data is None:
        data = _get((w.get("thumbnail") or {}).get("source") or w["originalimage"]["source"])
    page = (w.get("content_urls") or {}).get("desktop", {}).get("page", "")
    return data, f"{w.get('title')}: lead image of the Wikipedia article {page} (the file page on Wikimedia Commons names the instrument and credit)"


def nasa_image(query: str, index: int = 0) -> tuple[bytes, str]:
    hits = nasa_images(query, index + 1)
    if index >= len(hits):
        raise RuntimeError(f"the NASA image library has {len(hits)} hit(s) for {query!r}")
    n = hits[index]
    return _get(n["href"]), f"{n['title']} ({n.get('center') or 'NASA'}, {n['date']}, {n['nasa_id']}) https://images.nasa.gov/details/{urllib.parse.quote(n['nasa_id'])}\n{n['description']}"
