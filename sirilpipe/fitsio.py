"""Tiny FITS helpers shared by the stack/post modules.

Convention for every image the pipeline keeps (stack.fits, linear.fits, starless.fits, ...):
float32, shape ``(3, H, W)`` (planes R, G, B), rows in Siril's order (the order in which Siril
itself wrote them: row 0 of the array is the first row stored in the file, Siril's bottom-up
convention; ROWORDER is kept in the header), values in [0, 1] for linear data.  Keeping the
file's own row order means Siril can load what we write (and the WCS written by ``platesolve``
stays valid) without any flipping on our side.
"""
from __future__ import annotations

import os
import tempfile

import numpy as np
from astropy.io import fits

# Keys that describe the storage of the array, not the image; astropy regenerates them.
_STRUCTURAL = ("SIMPLE", "BITPIX", "NAXIS", "NAXIS1", "NAXIS2", "NAXIS3", "EXTEND", "BZERO", "BSCALE",
               "BLANK", "PCOUNT", "GCOUNT")


def read_fits(path: str) -> tuple[np.ndarray, fits.Header]:
    """Read the primary HDU as float32 (any dimensionality) with its header."""
    with fits.open(path, memmap=False) as hdul:
        hdu = hdul[0] if hdul[0].data is not None else next(h for h in hdul if h.data is not None)
        return np.asarray(hdu.data, dtype=np.float32), hdu.header.copy()


def read_rgb(path: str) -> tuple[np.ndarray, fits.Header]:
    """Read an image as ``(3, H, W)`` float32 plus header.  A mono image is replicated to 3 planes
    (so callers can treat every pipeline image alike); use ``read_fits`` to keep it mono."""
    data, header = read_fits(path)
    if data.ndim == 2:
        data = np.repeat(data[None], 3, axis=0)
    elif data.ndim == 3 and data.shape[0] != 3 and data.shape[-1] == 3:
        data = np.moveaxis(data, -1, 0)           # (H, W, 3) written by other tools
    if data.ndim != 3 or data.shape[0] != 3:
        raise ValueError(f"{path}: expected a (3, H, W) or (H, W) image, got {data.shape}")
    return np.ascontiguousarray(data), header


def write_rgb(path: str, arr: np.ndarray, header: fits.Header | dict | None = None) -> None:
    """Write ``arr`` (``(3, H, W)`` or ``(H, W)``) as float32 FITS, atomically.

    Why atomic: the web UI polls for these files (step ticks come from file existence), so a
    half-written stack must never be visible under its final name."""
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[-1] == 3 and arr.shape[0] != 3:
        arr = np.moveaxis(arr, -1, 0)
    hdr = fits.Header()
    if header is not None:
        for card in (header.cards if isinstance(header, fits.Header) else []):
            if card.keyword in _STRUCTURAL or card.keyword in ("COMMENT", "HISTORY", ""):
                if card.keyword in ("COMMENT", "HISTORY"):
                    hdr.add_history(str(card.value)) if card.keyword == "HISTORY" else hdr.add_comment(str(card.value))
                continue
            try:
                hdr[card.keyword] = (card.value, card.comment)
            except Exception:
                continue
        if isinstance(header, dict):
            for k, v in header.items():
                hdr[k] = v
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    fd, tmp = tempfile.mkstemp(suffix=".fits", dir=os.path.dirname(os.path.abspath(path)) or ".")
    os.close(fd)
    try:
        fits.PrimaryHDU(arr, header=hdr).writeto(tmp, overwrite=True)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def update_header(path: str, **cards) -> None:
    """Set header cards in place (no data rewrite)."""
    with fits.open(path, mode="update") as hdul:
        for k, v in cards.items():
            hdul[0].header[k] = v


def header_dict(header: fits.Header, keys: tuple[str, ...] | None = None) -> dict:
    """The scalar cards of a header as a plain dict (JSON-safe)."""
    out = {}
    for k in header:
        if k in ("COMMENT", "HISTORY", "") or (keys and k not in keys):
            continue
        v = header[k]
        if isinstance(v, (str, int, float, bool)):
            out[k] = v
    return out


_WCS_KEYS = ("CTYPE1", "CTYPE2", "CUNIT1", "CUNIT2", "CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2", "CDELT1", "CDELT2",
             "CD1_1", "CD1_2", "CD2_1", "CD2_2", "PC1_1", "PC1_2", "PC2_1", "PC2_2", "LONPOLE", "LATPOLE", "EQUINOX",
             "PLTSOLVD", "OBJCTRA", "OBJCTDEC")
_WCS_PREFIX = ("A_", "B_", "AP_", "BP_")


def strip_wcs(header: fits.Header) -> fits.Header:
    """A copy of ``header`` without any plate solution (RA/DEC pointing cards stay).  Registration and cropping
    change the geometry, so a WCS inherited from a sub (ASIAIR writes one) would be wrong."""
    h = header.copy()
    for k in list(h.keys()):
        if k in _WCS_KEYS or k.startswith(_WCS_PREFIX):
            del h[k]
    return h


QUARTER_TURNS = (0, 90, 180, 270)


def _quarter_turn_map(k: int, w: int, h: int, bottom_up: bool):
    """The pixel map of a picture turned clockwise (as displayed) by ``k`` quarter turns, in 1-based FITS pixel coordinates (x = column,
    y = row of the array): ``(x, y) -> (x', y')``, and the turned array's width and height.  A bottom-up file (Siril's order) is displayed
    with its last row on top, a top-down one with its first row on top; the turn is clockwise on the screen either way."""
    def one(x, y, w, h):
        c, r = x - 1.0, (h - y) if bottom_up else (y - 1.0)       # display column / row (row 0 on top)
        c2, r2 = (h - 1.0) - r, c                                  # clockwise: the top row becomes the right-hand column
        return c2 + 1.0, ((w - r2) if bottom_up else (r2 + 1.0))  # the turned display is h wide, w tall

    def f(x, y):
        ww, hh = w, h
        for _ in range(k):
            x, y = one(x, y, ww, hh)
            ww, hh = hh, ww
        return x, y
    return f, ((h, w) if k % 2 else (w, h))


def _turn_sip(header: fits.Header, prefix: tuple[str, str], A: np.ndarray, ainv: np.ndarray) -> dict:
    """SIP polynomials (``A_``/``B_`` or ``AP_``/``BP_``) under the pixel map u' = A u (A a signed permutation): f'(u') = A f(A^-1 u'), exact."""
    p1, p2 = prefix
    order = int(header.get(f"{p1}ORDER", 0) or 0)
    if not order:
        return {}
    coef = [{}, {}]
    for j, pre in enumerate(prefix):
        for p in range(order + 1):
            for q in range(order + 1 - p):
                c = header.get(f"{pre}{p}_{q}")
                if c:
                    coef[j][(p, q)] = float(c)
    # u_k = sum_l ainv[k, l] u'_l: one nonzero per row (a signed permutation)
    src = [int(np.flatnonzero(ainv[r])[0]) for r in range(2)]
    sgn = [float(ainv[r, src[r]]) for r in range(2)]
    out = [{}, {}]
    for j in range(2):
        g = {}
        for (p, q), c in coef[j].items():                         # u1^p u2^q = s1^p s2^q u'_{src1}^p u'_{src2}^q
            e = [0, 0]
            e[src[0]] += p
            e[src[1]] += q
            key = (e[0], e[1])
            g[key] = g.get(key, 0.0) + c * sgn[0] ** p * sgn[1] ** q
        for i in range(2):
            if A[i, j]:
                for key, c in g.items():
                    out[i][key] = out[i].get(key, 0.0) + A[i, j] * c
    cards = {}
    for i, pre in enumerate(prefix):
        cards[f"{pre}ORDER"] = order
        for p in range(order + 1):
            for q in range(order + 1 - p):
                cards[f"{pre}{p}_{q}"] = float(out[i].get((p, q), 0.0))
    return cards


def rotate_quarter(data: np.ndarray, header: fits.Header, degrees_cw: int) -> tuple[np.ndarray, fits.Header]:
    """A FITS image turned clockwise as displayed by 0 / 90 / 180 / 270 degrees: the pixels transposed exactly (nothing resampled) in the
    file's own row order, and the plate solution carried over exactly - CRPIX moved, the PC (or CD) matrix and the SIP distortion
    polynomials (A/B, AP/BP) turned with the pixel axes - so every pixel keeps its sky position.  ``data``: (H, W) or (C, H, W)."""
    if int(degrees_cw) % 360 not in QUARTER_TURNS:
        raise ValueError(f"a quarter turn is 0, 90, 180 or 270 degrees, not {degrees_cw!r}")
    k = int(degrees_cw) % 360 // 90
    hdr = header.copy()
    if not k:
        return data, hdr
    bottom_up = str(header.get("ROWORDER", "BOTTOM-UP")).strip().upper() != "TOP-DOWN"
    h, w = data.shape[-2:]
    # the array: to display order, turn clockwise, back to the file's order
    a = data[..., ::-1, :] if bottom_up else data
    a = np.rot90(a, k=-k, axes=(-2, -1))
    a = np.ascontiguousarray(a[..., ::-1, :] if bottom_up else a)
    f, _ = _quarter_turn_map(k, w, h, bottom_up)
    o = np.array(f(0.0, 0.0))
    A = np.round(np.array([np.array(f(1.0, 0.0)) - o, np.array(f(0.0, 1.0)) - o]).T)     # columns: images of the unit vectors
    b = o
    ainv = A.T                                                    # a signed permutation's inverse is its transpose
    if "CRPIX1" in hdr and "CRPIX2" in hdr:
        cp = A @ np.array([float(hdr["CRPIX1"]), float(hdr["CRPIX2"])]) + b
        hdr["CRPIX1"], hdr["CRPIX2"] = float(cp[0]), float(cp[1])
        for pre in ("CD", "PC"):
            if any(f"{pre}{i}_{j}" in hdr for i in (1, 2) for j in (1, 2)):
                ident = 1.0 if pre == "PC" else 0.0
                m = np.array([[float(hdr.get(f"{pre}{i}_{j}", ident if i == j else 0.0)) for j in (1, 2)] for i in (1, 2)]) @ ainv
                for i in (1, 2):
                    for j in (1, 2):
                        hdr[f"{pre}{i}_{j}"] = float(m[i - 1, j - 1])
                break
        else:                                                      # CDELT (+ CROTA2) only: write the turned matrix as PC
            th = np.radians(float(hdr.get("CROTA2", 0.0) or 0.0))
            pc = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
            if "CDELT1" in hdr and "CDELT2" in hdr:
                c1, c2 = float(hdr["CDELT1"]), float(hdr["CDELT2"])
                pc = np.array([[pc[0, 0], pc[0, 1] * c2 / c1], [pc[1, 0] * c1 / c2, pc[1, 1]]])   # CROTA convention (Calabretta & Greisen 2002)
            m = pc @ ainv
            for i in (1, 2):
                for j in (1, 2):
                    hdr[f"PC{i}_{j}"] = float(m[i - 1, j - 1])
            for kk in ("CROTA1", "CROTA2"):
                if kk in hdr:
                    del hdr[kk]
        for prefix in (("A_", "B_"), ("AP_", "BP_")):
            for key, v in _turn_sip(header, prefix, A, ainv).items():
                hdr[key] = v
    return a, hdr
