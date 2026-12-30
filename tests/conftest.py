"""Shared fixtures: real FITS headers of the three rigs (tests/fixtures/*.json) served through a patched
``astropy.io.fits.getheader`` so the dataset/calibration code runs on empty files with the right names."""
from __future__ import annotations

import json
import os

import pytest
from astropy.io import fits

FIX = os.path.join(os.path.dirname(__file__), "fixtures")

# No test may start the installed rc-astro: even its local query (``rc-astro --json``) rewrites the licence file under $HOME for the computer it runs on.
# With the container's home as HOME that took the licence away from the live app (2026-12-29).  Tests that need one put a stand-in here themselves.
os.environ["RCASTRO_BIN"] = os.path.join(os.sep, "nonexistent", "rc-astro")


def load(name: str) -> dict:
    with open(os.path.join(FIX, name), encoding="utf-8") as f:
        return json.load(f)


def make_header(cards: dict) -> fits.Header:
    h = fits.Header()
    for k, v in cards.items():
        h[k] = v
    return h


@pytest.fixture(scope="session", autouse=True)
def _never_the_real_work_folder(tmp_path_factory):
    """The server's work folder is a temporary one for the whole run.  A test's own folder is put back when the test ends, and a job thread that finished
    just after that saved the tests' job list over the user's output/jobs.json (2026-12-23)."""
    try:
        from webui import server
    except Exception:                                             # noqa: BLE001  (tests that need no server run without its packages)
        yield
        return
    real = server.CONFIG["workdir"]
    server.CONFIG["workdir"] = str(tmp_path_factory.mktemp("workdir"))
    yield
    assert server.CONFIG["workdir"] != real                       # not put back: the worker thread lives until the process ends


@pytest.fixture()
def fake_headers(monkeypatch):
    """Register {basename: cards} and patch ``fits.getheader`` (used by dataset.py and calibration.py)."""
    table: dict[str, dict] = {}
    real = fits.getheader

    def getheader(path, *a, **kw):
        base = os.path.basename(str(path))
        if base in table:
            return make_header(table[base])
        return real(path, *a, **kw)
    monkeypatch.setattr(fits, "getheader", getheader)
    return table


def touch(path: str) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "wb").close()
    return path


def pytest_configure(config):
    config.addinivalue_line("markers", "docker: integration test that needs siril-cli and the NAS data (run inside the image)")


@pytest.fixture(autouse=True)
def _no_local_catalogue(request, monkeypatch):
    """Plate solving in the unit tests sees no local Gaia astrometric catalogue (whatever the machine has installed), unless a test says otherwise.  The
    integration tests in the image use the installed one, as the application does: without it they depend on VizieR, which times out."""
    if request.node.get_closest_marker("docker"):
        return
    from sirilpipe import tools
    monkeypatch.setattr(tools.GaiaAstrometric, "ensure", lambda self, progress=None, checkpoint=None: False)
