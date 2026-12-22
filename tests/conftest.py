"""Functional tests only. Anything that needs the OP-1 field skips cleanly when it is not connected, and leaves it as it was:
the takes land in a home of the test's own, and the sound and the tempo the bridge last knew are put back. No test turns a
knob on a sound of yours: the way back is the saved preset, and what you have turned and not saved would be lost with it. The
tests that need a knob ask for a spare slot."""
import functools
import os
import shutil
import time

import pytest

from op_bridge import device, server as srv, session
from op_bridge.device import Field, find_audio_input, find_midi_output, tempo_cc_value

YOURS = session.HOME        # the home of whoever runs the tests, before a test puts its own in place


def field_present() -> bool:
    return find_midi_output() is not None and find_audio_input() is not None


_PRESENT = field_present()


def needs_field(test):
    """Marks a test that plays the connected Field: it runs in field_home, and is skipped without a Field. `pytest -m field`
    runs these alone, `-m "not field"` all the others, which may run side by side."""
    for mark in (pytest.mark.usefixtures("field_home"), pytest.mark.skipif(not _PRESENT, reason="OP-1 field not connected over USB in normal mode"), pytest.mark.field):
        test = mark(test)
    return test


@pytest.fixture(autouse=True)
def _no_field_unless_asked(request, monkeypatch):
    """Every other test finds no Field, connected or not: it means the same on every computer, and nothing sounds."""
    if request.node.get_closest_marker("field") is None:
        for module in (device, srv):
            monkeypatch.setattr(module, "find_midi_output", lambda hint=None: None)
            monkeypatch.setattr(module, "find_audio_input", lambda hint=None: None)


@pytest.fixture(autouse=True)
def _not_your_home(tmp_path_factory, monkeypatch):
    """No test finds your files, or a key of yours, by forgetting to say whose home it means."""
    if session.HOME == YOURS:
        d = str(tmp_path_factory.mktemp("nobodys-home"))
        for module in (session, srv):
            monkeypatch.setattr(module, "HOME", d)


@functools.cache
def _tempo_at_first() -> float | None:
    """The tempo the Field had before the first of these tests, None when it does not tell. Each test puts it back, so asking once will do."""
    with Field() as f:
        return f.ask()["tempo_bpm"]


@pytest.fixture
def field_home(tmp_path, monkeypatch):
    """A home of the test's own for playing the connected Field. It knows from yours which MIDI channel the Field listens on
    and what the bridge last set it to, except the tempo, which the Field tells, and that is put back after the test, as far as
    the test changed it."""
    d = tmp_path / "field-home"
    d.mkdir()
    if os.path.exists(os.path.join(YOURS, "device-state.json")):
        shutil.copy2(os.path.join(YOURS, "device-state.json"), d)
    monkeypatch.setattr(session, "HOME", YOURS)
    try:
        yours = session.Config.load()
    except ValueError:              # damaged settings: the Field's channel is then taken to be 1
        yours = session.Config()
    monkeypatch.setenv("OP_BRIDGE_HOME", str(d))
    for module in (session, srv):
        monkeypatch.setattr(module, "HOME", str(d))
    monkeypatch.setattr(srv, "CATALOG", str(d / "engine-catalog.json"))
    cfg = session.Config(midi_channel=yours.midi_channel, latency_ms=yours.latency_ms)
    cfg.save()
    if _tempo_at_first():
        session.update_state(tempo_bpm=_tempo_at_first())
    before = session.read_state()
    yield str(d)
    after = session.read_state()
    changed = {k: before[k] for k in ("mode", "synth_slot", "drum_slot", "tempo_bpm") if before.get(k) and after.get(k) != before[k]}
    if changed:
        with Field(channel=cfg.midi_channel - 1) as f:
            for kind, select in (("synth", f.select_synth_slot), ("drum", f.select_drum_slot)):
                if f"{kind}_slot" in changed:
                    select(int(changed[f"{kind}_slot"])); time.sleep(0.1)
            if before.get("mode"):
                f.set_mode(before["mode"])
            if "tempo_bpm" in changed:
                f.cc("tempo", tempo_cc_value(changed["tempo_bpm"]))


@pytest.fixture
def spare_slot(field_home):
    """A synth slot whose sound the tests may change, with the newest file the bridge has of it. Its saved preset is brought back
    afterwards, which takes firmware 1.7.6; edits that were not saved are gone then, so whoever runs the tests names the slot."""
    slot = os.environ.get("OP_BRIDGE_SPARE_SLOT")
    if not slot:
        pytest.skip("turns the knobs of a sound and then brings its saved preset back, which loses unsaved edits: name a synth slot the tests may change in OP_BRIDGE_SPARE_SLOT")
    if os.path.isdir(os.path.join(YOURS, "field-backup")):
        os.symlink(os.path.join(YOURS, "field-backup"), os.path.join(field_home, "field-backup"))
    yield int(slot)
    srv.select_sound("synth", int(slot))
    srv.revert_sound()


@pytest.fixture(scope="session")
def home(tmp_path_factory):
    """Point OP_BRIDGE_HOME at a temp dir so tests never touch the real config or sessions."""
    d = tmp_path_factory.mktemp("op-bridge-home")
    os.environ["OP_BRIDGE_HOME"] = str(d)
    import importlib
    from op_bridge import session
    importlib.reload(session)
    return str(d)
