"""The picture's orientation in quarter turns: the finishing setting ``rotation`` (export.rotation / export.orient), the exact FITS turn
with its plate solution (fitsio.rotate_quarter), the web UI's before view, the job validation and the agent's rotate_image / save_output."""
from __future__ import annotations

import json
import os
import sys
import warnings

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from astropy.io import fits  # noqa: E402

from sirilpipe import export, fitsio, post  # noqa: E402


def _sip_header(w: int, h: int, roworder: str | None = "BOTTOM-UP") -> fits.Header:
    """A plate solution like Siril's: TAN-SIP, PC + CDELT, third-order forward and inverse polynomials."""
    hd = fits.Header()
    hd["NAXIS"], hd["NAXIS1"], hd["NAXIS2"] = 2, w, h
    hd.update({"CTYPE1": "RA---TAN-SIP", "CTYPE2": "DEC--TAN-SIP", "CUNIT1": "deg", "CUNIT2": "deg", "EQUINOX": 2000.0,
               "CRPIX1": w / 2 + 0.5, "CRPIX2": h / 2 + 0.5, "CRVAL1": 148.85, "CRVAL2": 69.06, "LONPOLE": 180.0,
               "CDELT1": -6.2e-4, "CDELT2": 6.2e-4, "PC1_1": 0.99998, "PC1_2": -0.00696, "PC2_1": 0.00681, "PC2_2": 0.99998})
    rng = np.random.default_rng(7)
    for pre in ("A_", "B_", "AP_", "BP_"):
        hd[pre + "ORDER"] = 3
        for p in range(4):
            for q in range(4 - p):
                hd[f"{pre}{p}_{q}"] = 0.0 if p + q < 2 else float(rng.normal(0, 1e-7 if p + q == 2 else 1e-10))
    if roworder:
        hd["ROWORDER"] = roworder
    return hd


# ----------------------------------------------------------------------------------------------- the setting

@pytest.mark.parametrize("v,want", [(None, 0), ("", 0), ("none", 0), (0, 0), (90, 90), ("180", 180), (270.0, 270), (-90, 270), (360, 0)])
def test_rotation_values(v, want):
    assert export.rotation(v) == want


@pytest.mark.parametrize("v", [45, "ninety", 90.5, [90]])
def test_rotation_refuses_anything_but_quarter_turns(v):
    with pytest.raises(ValueError, match="rotation must be one of"):
        export.rotation(v)


def test_orient_is_clockwise_as_seen_and_exact():
    img = np.zeros((2, 3, 3), np.float32)
    img[0, 0] = 1.0                                                    # the top-left pixel
    r = export.orient(img, 90)
    assert r.shape == (3, 2, 3) and r[0, -1, 0] == 1.0                 # -> top-right
    assert export.orient(img, 180)[-1, -1, 0] == 1.0                   # -> bottom-right
    assert export.orient(img, 270)[-1, 0, 0] == 1.0                    # -> bottom-left
    assert export.orient(img, 0) is img
    rng = np.random.default_rng(0)
    a = rng.random((5, 7, 3)).astype(np.float32)
    assert np.array_equal(export.orient(export.orient(a, 90), 270), a)   # nothing resampled: a full turn is the identity


def test_rotation_is_a_finishing_setting_shown_in_the_viewer():
    assert post.EXTRA_DEFAULTS["rotation"] == 0 and "rotation" in post.EXTRA_KEYS and "rotation" not in post.DEFAULTS
    spec = next(s for s in post.PARAM_SPEC if s["key"] == "rotation")
    assert spec["host"] == "viewer" and spec["options"] == [0, 90, 180, 270]


# ----------------------------------------------------------------------------------------------- FITS: pixels and plate solution

@pytest.mark.parametrize("roworder", ["BOTTOM-UP", "TOP-DOWN", None])
@pytest.mark.parametrize("deg", [90, 180, 270])
def test_rotate_quarter_turns_the_display_and_keeps_every_pixel_on_its_sky_position(deg, roworder):
    from astropy.wcs import WCS
    w, h = 64, 40
    rng = np.random.default_rng(1)
    data = rng.random((3, h, w)).astype(np.float32)
    hd = _sip_header(w, h, roworder)
    bu = export.bottom_up(hd)
    out, h2 = fitsio.rotate_quarter(data, hd, deg)
    assert out.shape == ((3, w, h) if deg != 180 else (3, h, w))
    # the turned file, displayed, is the original display turned clockwise
    assert np.array_equal(export.display_image(out, bu), export.orient(export.display_image(data, bu), deg))
    # every pixel's sky position is unchanged (forward and inverse SIP)
    f, _ = fitsio._quarter_turn_map(deg // 90, w, h, bu)
    xs, ys = rng.uniform(1, w, 40), rng.uniform(1, h, 40)
    x2, y2 = f(xs, ys)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        w0, w1 = WCS(hd, naxis=2), WCS(h2, naxis=2)
    s0, s1 = w0.all_pix2world(xs, ys, 1), w1.all_pix2world(x2, y2, 1)
    err = np.hypot((s0[0] - s1[0]) * np.cos(np.radians(s0[1])), s0[1] - s1[1]) * 3600
    assert err.max() < 1e-6                                            # arcsec
    px = w1.all_world2pix(s0[0], s0[1], 1)
    assert np.hypot(px[0] - x2, px[1] - y2).max() < 1e-5
    # the pixel map matches the array
    for x, y in ((1, 1), (w, 1), (1, h), (17, 23)):
        xx, yy = f(x, y)
        assert np.array_equal(data[:, y - 1, x - 1], out[:, int(round(yy)) - 1, int(round(xx)) - 1])


def test_rotate_quarter_mono_cdelt_crota_and_identity():
    from astropy.wcs import WCS
    w, h = 30, 20
    d = np.arange(w * h, dtype=np.float32).reshape(h, w)
    hd = fits.Header({"CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CRPIX1": 10.0, "CRPIX2": 7.0, "CRVAL1": 10.0, "CRVAL2": 20.0,
                      "CDELT1": -1e-3, "CDELT2": 1e-3, "CROTA2": 12.0})
    out, h2 = fitsio.rotate_quarter(d, hd, 90)
    assert out.shape == (w, h) and "CROTA2" not in h2 and "PC1_1" in h2
    f, _ = fitsio._quarter_turn_map(1, w, h, True)
    xs, ys = np.array([1.0, 5.5, 30.0]), np.array([1.0, 12.0, 20.0])
    x2, y2 = f(xs, ys)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a, b = WCS(hd).all_pix2world(xs, ys, 1), WCS(h2).all_pix2world(x2, y2, 1)
    assert np.allclose(a, b, atol=1e-10)
    same, h0 = fitsio.rotate_quarter(d, hd, 0)
    assert same is d and h0["CRPIX1"] == 10.0
    with pytest.raises(ValueError):
        fitsio.rotate_quarter(d, hd, 45)


# ----------------------------------------------------------------------------------------------- web UI / server

def test_before_view_is_oriented_like_the_processed_view(tmp_path):
    """The raw stack's view flips a bottom-up FITS like every display of it (it did not: the split view was upside down) and takes the rotation."""
    import io
    from PIL import Image
    from webui import server
    h, w = 40, 60
    a = np.full((3, h, w), 0.05, np.float32)
    a[:, :10, :10] = 1.0                                               # stored first = the bottom rows: the bottom-left corner as displayed
    fits.PrimaryHDU(a).writeto(tmp_path / "stack.fits")

    class S:
        dir = str(tmp_path)

    def corners(rot):
        im = np.asarray(Image.open(io.BytesIO(server._raw_stack_jpeg(S, 400, rot))).convert("L"), np.float32)
        hh, ww = im.shape
        return im.shape, {"tl": im[:5, :5].mean(), "tr": im[:5, -5:].mean(), "bl": im[-5:, :5].mean(), "br": im[-5:, -5:].mean()}
    shape, c = corners(0)
    assert shape == (h, w) and max(c, key=c.get) == "bl"
    shape, c = corners(90)
    assert shape == (w, h) and max(c, key=c.get) == "tl"              # clockwise: bottom-left -> top-left
    assert max(corners(180)[1], key=corners(180)[1].get) == "tr"
    assert max(corners(270)[1], key=corners(270)[1].get) == "br"


def test_job_refuses_a_rotation_that_is_not_a_quarter_turn():
    from fastapi.testclient import TestClient
    from webui import server
    r = TestClient(server.app).post("/api/jobs", json={"kind": "export", "folder": "/nowhere", "params": {"rotation": 45}})
    assert r.status_code == 400 and "rotation" in r.json()["detail"]


def test_index_has_the_rotation_control():
    html = open(os.path.join(ROOT, "webui", "static", "index.html"), encoding="utf-8").read()
    for v in ("0", "90", "180", "270"):
        assert f'data-rotation="{v}"' in html
    js = open(os.path.join(ROOT, "webui", "static", "app.js"), encoding="utf-8").read()
    assert "function setRotation" in js and "syncRotationUI()" in js


# ----------------------------------------------------------------------------------------------- the agent

@pytest.fixture()
def agent(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from webui import server
    from webui.agent import routes
    monkeypatch.setitem(server.CONFIG, "workdir", str(tmp_path / "out"))
    m = routes.manager()
    m.stop_all()
    m._cache.clear()
    tid = "a0a000000001"
    d = m.task_dir(tid)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "task.json"), "w") as f:
        json.dump({"id": tid, "token": "tok", "folder": None, "outputs": [], "jobs": [], "state": "waiting"}, f)
    c = TestClient(server.app)

    def call(name, args):
        r = c.post(f"/mcp/{tid}", json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": args}},
                   headers={"Authorization": "Bearer tok"}).json()["result"]
        r["text"] = "\n".join(x["text"] for x in r.get("content", []) if x.get("type") == "text")     # the images come first
        return r
    yield {"call": call, "m": m, "tid": tid}
    m.stop_all()


def test_rotate_image_tool_turns_records_and_cancels(agent, tmp_path):
    from astropy.wcs import WCS
    w, h = 48, 32
    rng = np.random.default_rng(5)
    data = (0.1 + 0.2 * rng.random((3, h, w))).astype(np.float32)
    data[:, :6, :6] = 0.9
    src = tmp_path / "final.fit"
    fits.PrimaryHDU(data, header=_sip_header(w, h)).writeto(src)
    r = agent["call"]("rotate_image", {"path": str(src), "rotation": 90})
    assert not r.get("isError"), r
    turned = [p for p in r["text"].split() if p.endswith("_rot90.fit")][0]
    with fits.open(turned) as hd:
        a, hdr = hd[0].data, hd[0].header
    assert a.shape == (3, w, h) and hdr["ROTCW"] == 90 and hdr["CTYPE1"] == "RA---TAN-SIP"
    assert np.array_equal(a, fitsio.rotate_quarter(data, _sip_header(w, h), 90)[0])
    # 0 cancels: back to the picture as shot, pixels and solution
    r = agent["call"]("rotate_image", {"path": turned, "rotation": 0})
    assert not r.get("isError"), r
    back = turned.replace("_rot90.fit", "_rot0.fit")
    with fits.open(back) as hd:
        b, hb = hd[0].data, hd[0].header
    assert np.array_equal(b, data) and hb["ROTCW"] == 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert np.allclose(WCS(hb, naxis=2).all_pix2world([[3.0, 4.0]], 1), WCS(_sip_header(w, h), naxis=2).all_pix2world([[3.0, 4.0]], 1), atol=1e-12)
    # absolute: 90 on a file already at 90 turns nothing
    r = agent["call"]("rotate_image", {"path": turned, "rotation": 90, "output": str(tmp_path / "out" / "again.fit")})
    assert "already in that orientation" in r["text"]
    # refused: not a quarter turn, a CFA mosaic, a non-FITS file
    assert agent["call"]("rotate_image", {"path": str(src), "rotation": 45}).get("isError")
    cfa = tmp_path / "cfa.fit"
    fits.PrimaryHDU(data[0], header=fits.Header({"BAYERPAT": "RGGB"})).writeto(cfa)
    assert "CFA" in agent["call"]("rotate_image", {"path": str(cfa), "rotation": 90})["text"]
    png = tmp_path / "x.png"
    from PIL import Image
    Image.fromarray(np.zeros((4, 4, 3), np.uint8)).save(png)
    assert "save_output" in agent["call"]("rotate_image", {"path": str(png), "rotation": 90})["text"]


def test_save_output_rotation(agent, tmp_path):
    import tifffile
    from PIL import Image
    img = np.full((60, 80, 3), 0.3, np.float32)
    img[:10, :10] = 0.9                                                # top-left as displayed
    p = tmp_path / "pic.tif"
    tifffile.imwrite(p, (img * 65535).astype(np.uint16), photometric="rgb")
    r = agent["call"]("save_output", {"path": str(p), "name": "turned", "rotation": 90})
    assert not r.get("isError"), r
    out = agent["m"].load(agent["tid"])["outputs"][-1]
    assert out["rotation"] == 90
    j = np.asarray(Image.open(out["jpg"]).convert("L"), np.float32)
    assert j.shape == (80, 60) and j[:8, -8:].mean() > j[:8, :8].mean() + 50     # top-left -> top-right
    assert tifffile.imread(out["tif"]).shape == (80, 60, 3)
    r = agent["call"]("save_output", {"path": str(p), "name": "as shot"})
    assert np.asarray(Image.open(agent["m"].load(agent["tid"])["outputs"][-1]["jpg"])).shape[:2] == (60, 80)
    # a FITS turned by rotate_image knows its orientation: rotation=0 delivers it as shot
    d = np.moveaxis(img, -1, 0)[:, ::-1].copy()                        # bottom-up storage of the same picture
    f = tmp_path / "pic.fit"
    fits.PrimaryHDU(d).writeto(f)
    r = agent["call"]("rotate_image", {"path": str(f), "rotation": 270})
    rot = [w for w in r["text"].split() if w.endswith("_rot270.fit")][0]       # default output: the task's work folder
    agent["call"]("save_output", {"path": rot, "name": "reset", "rotation": 0, "tiff": False})
    o = agent["m"].load(agent["tid"])["outputs"][-1]
    j = np.asarray(Image.open(o["jpg"]).convert("L"), np.float32)
    assert o["rotation"] == 0 and j.shape == (60, 80) and j[:8, :8].mean() > j[:8, -8:].mean() + 50
