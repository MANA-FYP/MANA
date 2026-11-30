import pytest


@pytest.fixture(autouse=True)
def _frames_are_flat_colour(request, monkeypatch):
    """The server tests send a plain colour as the camera frame, with stand-in models: to the
    texture check (demo.depth.texture) that is a covered lens. It is switched off for them; the
    tests whose name says "texture" run with it on."""
    if "texture" in request.node.name:
        return
    try:
        from demo import depth as dz
    except ImportError:  # a test run without the demo's dependencies
        return
    monkeypatch.setattr(dz, "NO_TEXTURE", -1.0)
