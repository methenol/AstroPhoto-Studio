"""The mosaic assembly's bookkeeping and the region-of-interest crop (no Siril: the Siril script itself is covered by the docker tests)."""
from __future__ import annotations

import json
import os
import threading

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from sirilpipe import fitsio, mosaic, stackpost, workflow
from sirilpipe.session import Session


def header(ra, dec, w=1000, h=600, scale=2 / 3600):
    wcs = WCS(naxis=2)
    wcs.wcs.crval, wcs.wcs.crpix, wcs.wcs.ctype = [ra, dec], [w / 2 + 0.5, h / 2 + 0.5], ["RA---TAN", "DEC--TAN"]
    wcs.wcs.cd = [[-scale, 0], [0, scale]]
    hdr = wcs.to_header(relax=True)
    hdr["NAXIS1"], hdr["NAXIS2"] = w, h
    return hdr


MANIFEST = {"project_id": "ngc7000-mosaic", "target": "NGC 7000", "execution": "panels", "overlap": 0.25,
            "footprint": {"ra_deg": 150.0, "dec_deg": 0.0, "width_arcmin": 60.0, "height_arcmin": 18.0},
            "panels": [{"id": "P1", "ra_deg": 149.77, "dec_deg": 0.0, "folders": ["/a"]}, {"id": "P2", "ra_deg": 150.23, "dec_deg": 0.0, "folders": ["/b"]}]}


def test_roi_box_is_centred_even_and_keeps_the_percentage():
    assert stackpost.roi_box(4000, 2000, 25) == (1500, 750, 1000, 500)
    x, y, w, h = stackpost.roi_box(3841, 2161, 33)
    assert w % 2 == 0 and h % 2 == 0 and abs(x - (3841 - w) / 2) <= 1 and abs(y - (2161 - h) / 2) <= 1


def test_roi_box_never_goes_below_the_minimum_side():
    assert stackpost.roi_box(1000, 600, 1)[2:] == (256, 256)
    assert stackpost.roi_box(200, 100, 50)[2:] == (200, 100)
    with pytest.raises(ValueError):
        stackpost.roi_box(100, 100, 0)


def session_with_linear(tmp_path, meta=None):
    s = Session.__new__(Session)
    s.dir = str(tmp_path)
    s.process = str(tmp_path / "process")
    s.cancel_flag, s.pause_flag = threading.Event(), threading.Event()
    arr = np.arange(3 * 400 * 1000, dtype=np.float32).reshape(3, 400, 1000) / 1.2e6
    fitsio.write_rgb(s._p("linear.fits"), arr, header(150.0, 10.0, 1000, 400))
    (tmp_path / "stack_meta.json").write_text(json.dumps(meta or {"crop": [0, 0, 1000, 400]}))
    return s, arr


def test_roi_crops_the_restored_image_around_the_centre_and_moves_the_solution(tmp_path):
    s, arr = session_with_linear(tmp_path)
    (tmp_path / "starless.fits").write_text("stale")
    info = s._apply_roi({"roi_crop_percent": 50})
    out, hdr = fitsio.read_rgb(s._p("linear.fits"))
    x, y, w, h = info["box"]
    assert (w, h) == (500, 256) and (x, y) == (250, 72)
    assert np.array_equal(out, arr[:, y:y + h, x:x + w])
    # the sky position at the centre of the frame is the same before and after the crop
    assert WCS(hdr, naxis=2).wcs_pix2world([[500 - x, 200 - y]], 0)[0] == pytest.approx(WCS(header(150.0, 10.0, 1000, 400), naxis=2).wcs_pix2world([[500, 200]], 0)[0], abs=1e-9)
    assert not (tmp_path / "starless.fits").exists()
    assert s.meta["roi"]["percent"] == 50 and s.meta["crop"] == [0, 0, 1000, 400]      # the stack's own box is unchanged


def test_roi_off_leaves_the_image_alone_and_forgets_an_earlier_crop(tmp_path):
    s, arr = session_with_linear(tmp_path, {"roi": {"percent": 50}})
    for off in ({}, {"roi_crop_percent": 0}, {"roi_crop_percent": 100}, {"roi_crop_percent": "x"}):
        assert s._apply_roi(off) is None
    assert np.array_equal(fitsio.read_rgb(s._p("linear.fits"))[0], arr) and "roi" not in s.meta


def test_manifest_is_checked():
    assert mosaic.normalise_manifest(MANIFEST)["execution"] == "panels"
    for bad in ({**MANIFEST, "project_id": ""}, {**MANIFEST, "panels": []}, {**MANIFEST, "execution": "x"}, {**MANIFEST, "footprint": {"ra_deg": 1}},
                {**MANIFEST, "panels": [MANIFEST["panels"][0], MANIFEST["panels"][0]]}, {**MANIFEST, "execution": "native"}):
        with pytest.raises(ValueError):
            mosaic.normalise_manifest(bad)


def test_finishing_params_drop_what_a_mosaic_cannot_use():
    sp = mosaic.finishing_params({"deconv_method": "imagemm", "deconv_stars_method": "bxt", "roi_crop_percent": 20, "mosaic": {}, "hypertune": True})
    assert sp == {"deconv_method": "auto", "deconv_stars_method": "bxt"}
    assert mosaic.panel_stack_params({"scale": 2.0, "autofinish": True})["scale"] == 1.0


def solved(*centres):
    return {k: (WCS(header(ra, dec), naxis=2), (600, 1000)) for k, (ra, dec) in centres}


def test_coverage_of_a_complete_footprint():
    m = mosaic.normalise_manifest(MANIFEST)
    cov = mosaic.measure_coverage(m, solved(("P1", (149.77, 0.0)), ("P2", (150.23, 0.0))))
    assert cov == {"percent": 100.0, "revisit": []}


def test_a_hole_names_the_panel_to_shoot_again():
    m = mosaic.normalise_manifest(MANIFEST)
    cov = mosaic.measure_coverage(m, solved(("P1", (149.77, 0.0))))
    assert cov["percent"] < 70 and cov["revisit"] == ["P2"]


def test_canvas_estimate_matches_the_projection():
    m = mosaic.normalise_manifest(MANIFEST)
    est = mosaic.canvas_estimate(m, solved(("P1", (149.77, 0.0)), ("P2", (150.23, 0.0))))
    assert abs(est["height"] - 600) <= 2 and abs(est["width"] - (1000 + 0.46 / (2 / 3600))) <= 2 and est["gigabytes"] > 0


def test_panels_script_has_the_recipe_and_uses_the_local_catalogue():
    text = workflow.mosaic_panels_script("/w", "panel", 60, 4, ['set "core.catalogue_gaia_astro=/c"'])
    assert "seqplatesolve panel -catalog=localgaia\n" in text and "seqapplyreg panel -framing=max" in text and "-force" not in text
    assert all(f in text for f in ("rej n 3 3", "-maximize", "-overlap_norm", "-feather=60", "-norm=addscale"))


class FakePanel:
    """A panel's Session: counts the stacks it is asked for."""
    runs = 0
    fail = False

    def __init__(self, folders, work):
        self.dir = work

    def _p(self, *n):
        return os.path.join(self.dir, *n)

    @property
    def meta(self):
        return json.load(open(self._p("stack_meta.json"))) if os.path.exists(self._p("stack_meta.json")) else {}

    def run_analysis(self, *a):
        pass

    def run_stack(self, sp, prog):
        if FakePanel.fail:
            raise RuntimeError("only 2 usable frames\nmore")
        FakePanel.runs += 1
        hdr = header(149.77, 0.0)
        del hdr["NAXIS1"], hdr["NAXIS2"]
        fits.PrimaryHDU(np.zeros((3, 600, 1000), np.float32), hdr).writeto(self._p("stack.fits"), overwrite=True)
        json.dump({"total_exposure": 1500.0, "exptime": 30.0, "n_frames": 50, "n_total": 60, "plate_solve": {"ok": True}}, open(self._p("stack_meta.json"), "w"))

    def plate_solve(self, prog):
        pass


@pytest.fixture
def panel_dir(tmp_path):
    FakePanel.runs, FakePanel.fail = 0, False
    subs = tmp_path / "subs"
    subs.mkdir()
    (subs / "a_0001.fits").write_bytes(b"x" * 10)
    host = Session.__new__(Session)
    host.dir = str(tmp_path / "s")
    return host, {"id": "P1", "ra_deg": 149.77, "dec_deg": 0.0, "folders": [str(subs)]}, subs


def test_panel_is_reused_until_its_subs_change(panel_dir):
    host, panel, subs = panel_dir
    rep, sol, stack, _ = mosaic.stack_panel(host, panel, {}, None, "P1", FakePanel)
    assert rep["accepted_sec"] == 1500.0 and rep["input_sec"] == 1800.0 and rep["solved"] and not rep["reused"] and sol
    assert rep["offset_arcmin"] == pytest.approx(0.0, abs=0.01) and os.path.exists(stack)
    rep2, *_ = mosaic.stack_panel(host, panel, {}, None, "P1", FakePanel)
    assert rep2["reused"] and FakePanel.runs == 1
    (subs / "a_0002.fits").write_bytes(b"y" * 10)                       # a new night's subs
    rep3, *_ = mosaic.stack_panel(host, panel, {}, None, "P1", FakePanel)
    assert not rep3["reused"] and FakePanel.runs == 2


def test_a_failed_panel_is_a_hole_not_a_failed_mosaic(panel_dir):
    host, panel, _ = panel_dir
    FakePanel.fail = True
    rep, sol, stack, meta = mosaic.stack_panel(host, panel, {}, None, "P1", FakePanel)
    assert rep["status"] == "failed" and rep["error"] == "only 2 usable frames" and sol is None and stack is None and meta is None


# --------------------------------------------------------------------------- the ROI centred on the plate-solved target

def test_catalogue_names_resolve_as_astrocontroller_matches_them():
    from sirilpipe import catalog
    assert catalog.normalize_name("Messier 76") == catalog.normalize_name("M 76") == "m76"
    assert catalog.normalize_name("NGC 0650") == "ngc650"
    assert {catalog.normalize_name(n) for n in ("Sh2-157", "SH2-157", "Sh 2-157", "Sharpless 2-157")} == {"sh2-157"}
    assert catalog.resolve("M 76")["id"] == "NGC 650" and catalog.resolve("C 20")["id"] == "NGC 7000"
    assert catalog.resolve("B 33")["name"] == "Horsehead Nebula" and catalog.resolve("Crab Nebula")["id"] == "NGC 1952"
    assert catalog.resolve("83.633,22.014") == {"ra": 83.633, "dec": 22.014, "id": None, "name": None, "source": "coordinates"}
    assert catalog.resolve("C 20 P1") is None and catalog.resolve("") is None and catalog.resolve("400,0") is None


def test_roi_box_at_centres_on_the_point_and_shrinks_or_clamps_at_the_edges():
    box, fit = stackpost.roi_box_at(1000, 600, 30, 400.0, 250.0)
    x, y, w, h = box
    assert fit == "centred" and (w, h) == stackpost.roi_box(1000, 600, 30)[2:]
    assert abs(x + (w - 1) / 2 - 400) <= 0.5 and abs(y + (h - 1) / 2 - 250) <= 0.5
    (x, y, w, h), fit = stackpost.roi_box_at(1000, 600, 90, 300.0, 300.0)       # 900 wide centred on x = 300 would leave the frame: the width shrinks
    assert fit == "reduced" and x >= 0 and y >= 0 and x + w <= 1000 and y + h <= 600 and abs(x + (w - 1) / 2 - 300) <= 0.5
    (x, y, w, h), fit = stackpost.roi_box_at(1000, 600, 30, 20.0, 300.0)         # too near the edge for a 256 px centred box
    assert fit == "clamped" and x == 0 and (w, h) == stackpost.roi_box(1000, 600, 30)[2:]
    with pytest.raises(ValueError):
        stackpost.roi_box_at(1000, 600, 30, 1200.0, 300.0)


def target_session(tmp_path, obj="M 76", dx=-60, dy=110, solved=True):
    """linear.fits whose plate solution puts ``obj`` (dx, dy) px from the frame's centre, like a goto that landed off."""
    from sirilpipe import catalog
    pos = catalog.resolve(obj)
    s = Session.__new__(Session)
    s.dir, s.process = str(tmp_path), str(tmp_path / "process")
    s.cancel_flag, s.pause_flag = threading.Event(), threading.Event()
    W, H, scale = 1200, 2000, 2.25 / 3600
    hdr = header(pos["ra"], pos["dec"], W, H, scale)
    hdr["CRPIX1"], hdr["CRPIX2"] = (W - 1) / 2 + dx + 1, (H - 1) / 2 + dy + 1         # the target sits at the reference pixel
    if not solved:
        hdr = fitsio.strip_wcs(hdr)
    arr = np.random.default_rng(0).random((3, H, W), dtype=np.float32)
    fitsio.write_rgb(s._p("linear.fits"), arr, hdr)
    (tmp_path / "stack_meta.json").write_text(json.dumps({"object": obj}))
    return s, arr, pos


def test_roi_is_centred_on_the_plate_solved_target(tmp_path):
    s, arr, pos = target_session(tmp_path)
    info = s._apply_roi({"roi_crop_percent": 20})
    x, y, w, h = info["box"]
    c = info["center"]
    assert c["on"] == "target" and c["fit"] == "centred" and c["catalog_id"] == "NGC 650"
    assert c["offset_px"] == [pytest.approx(-60, abs=0.01), pytest.approx(110, abs=0.01)]
    out, hdr = fitsio.read_rgb(s._p("linear.fits"))
    assert np.array_equal(out, arr[:, y:y + h, x:x + w])
    tx, ty = WCS(hdr, naxis=2).wcs_world2pix(pos["ra"], pos["dec"], 0)               # the target, in the cropped image
    assert abs(float(tx) - (w - 1) / 2) <= 0.5 and abs(float(ty) - (h - 1) / 2) <= 0.5


def test_roi_given_as_a_sky_size_does_not_depend_on_the_trimmed_frame(tmp_path):
    """The stack is trimmed by its coverage: a share of the sensor's frame is not a share of it (C 65, 2026-12-25)."""
    s, _, _ = target_session(tmp_path)                                                   # 1200 x 2000 px at 2.25"/px: 45' across
    info = s._apply_roi({"roi_crop_arcmin": 15, "roi_crop_percent": 80})
    assert min(info["box"][2:]) == pytest.approx(15 * 60 / 2.25, abs=2) and info["arcmin"] == 15
    assert info["center"]["on"] == "target" and info["center"]["fit"] == "centred"
    assert info["percent"] == pytest.approx(100 / 3, abs=0.1)


def test_roi_sky_size_near_an_edge_keeps_its_size(tmp_path):
    s, _, _ = target_session(tmp_path, dx=-400)                                          # 200 px from the left edge
    info = s._apply_roi({"roi_crop_arcmin": 22.5})
    assert info["center"]["fit"] == "shifted" and info["box"][0] == 0 and info["box"][2] == pytest.approx(600, abs=2)


def test_roi_sky_size_wider_than_the_image_keeps_the_whole_image(tmp_path):
    s, arr, _ = target_session(tmp_path)
    assert s._apply_roi({"roi_crop_arcmin": 90})["box"] == [0, 0, 1200, 2000]
    assert np.array_equal(fitsio.read_rgb(s._p("linear.fits"))[0], arr)


def test_roi_sky_size_without_a_solution_uses_the_nominal_scale_then_the_percentage(tmp_path):
    for name, scale, want in (("a", 2.25, 400), ("b", None, 600)):
        (tmp_path / name).mkdir()
        s, _, _ = target_session(tmp_path / name, solved=False)
        (tmp_path / name / "stack_meta.json").write_text(json.dumps({"object": "M 76", "pixel_scale": scale}))
        assert s._apply_roi({"roi_crop_arcmin": 15, "roi_crop_percent": 50})["box"][2] == pytest.approx(want, abs=2)


def test_roi_frame_mode_keeps_the_frame_centre(tmp_path):
    s, _, _ = target_session(tmp_path)
    s._apply_roi({"roi_crop_percent": 20, "roi_center": "frame"})
    assert s.meta["roi"]["center"]["on"] == "frame" and s.meta["roi"]["box"][:2] == list(stackpost.roi_box(1200, 2000, 20)[:2])


def test_roi_falls_back_to_the_frame_centre_with_the_reason(tmp_path):
    (tmp_path / "a").mkdir()
    s, _, _ = target_session(tmp_path / "a", solved=False)
    info = s._apply_roi({"roi_crop_percent": 20})
    assert info["center"]["on"] == "frame" and "plate solution" in info["center"]["reason"]
    assert info["box"] == list(stackpost.roi_box(1200, 2000, 20))
    (tmp_path / "b").mkdir()
    s, _, _ = target_session(tmp_path / "b")
    info = s._apply_roi({"roi_crop_percent": 20, "roi_target": "Not An Object 9"})
    assert info["center"]["on"] == "frame" and "not in the object catalogue" in info["center"]["reason"]
    (tmp_path / "c").mkdir()
    s, _, _ = target_session(tmp_path / "c")
    info = s._apply_roi({"roi_crop_percent": 20, "roi_target": "M 1"})                  # far outside this field
    assert info["center"]["on"] == "frame" and "outside" in info["center"]["reason"]
