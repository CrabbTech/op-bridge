"""Functional tests only. Anything that needs the OP-1 field skips cleanly when it is not connected, and leaves it as it was:
the takes land in a home of the test's own, and the sound and the tempo the bridge last knew are put back. No test turns a
knob on a sound of yours, except in a slot you have named for it, whose sound is put back as it was."""
import functools
import os
import shutil
import time

import pytest

from op_bridge import device, library as LB, mtp, server as srv, session
from op_bridge.device import Field, find_audio_input, find_midi_output, tempo_cc_value

YOURS = session.HOME        # the home of whoever runs the tests, before a test puts its own in place


def field_present() -> bool:
    return find_midi_output() is not None and find_audio_input() is not None


def needs_field(test):
    """Marks a test that plays the connected Field: it runs in field_home, and is skipped without a Field. `pytest -m field`
    runs these alone, `-m "not field"` all the others, which may run side by side and leave the computer's MIDI and audio alone
    (but for one, which opens a MIDI port of its own)."""
    return pytest.mark.usefixtures("field_home")(pytest.mark.field(test))


@pytest.fixture(autouse=True)
def _no_field_unless_asked(request, monkeypatch):
    """Every other test finds no Field, connected or not: it means the same on every computer, and nothing sounds."""
    if request.node.get_closest_marker("field") is None:
        for module in (device, srv):
            monkeypatch.setattr(module, "find_midi_output", lambda hint=None: None)
            monkeypatch.setattr(module, "find_audio_input", lambda hint=None: None)
        monkeypatch.setattr(device, "find_midi_input", lambda hint=None: None)
        monkeypatch.setattr(mtp.UsbPipe, "find", lambda: None)
        monkeypatch.setattr(mtp, "mode", lambda: None)
        monkeypatch.setattr(mtp.UsbPipe, "possible", False)


@pytest.fixture(autouse=True)
def _a_server_that_has_not_ended(monkeypatch):
    """A test may let the server run to its end, after which it begins nothing new. The next test has it as good as new."""
    monkeypatch.setattr(srv.JOBS, "over", False)
    monkeypatch.setattr(srv, "_leave_by", None)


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


@pytest.fixture(scope="session")
def _every_sound_as_it_was(tmp_path_factory):
    """Reads all sixteen slots before the first test on the connected Field and after the last. A knob a test has turned on a sound
    of yours is not seen or heard for a long time."""
    if not field_present():
        yield
        return

    def slots():
        with pytest.MonkeyPatch.context() as patch:
            home = str(tmp_path_factory.mktemp("slots"))
            for module in (session, srv):
                patch.setattr(module, "HOME", home)
            known = srv._read_slots(session.Config(), None, list(LB.places()), fetch=False)
            return {place: (card["name"], card["head"]) for place in LB.places() if (card := LB.card_in(known, place)[0])}
    before = slots()
    yield
    after = slots()
    assert after == before, f"these are not as they were: {[place for place in LB.places() if after.get(place) != before.get(place)]}"


@pytest.fixture
def field_home(tmp_path, monkeypatch, _every_sound_as_it_was):
    """A home of the test's own for playing the connected Field. It knows from yours which MIDI channel the Field listens on
    and what the bridge last set it to, except the tempo, which the Field tells, and that is put back after the test, as far as
    the test changed it. A server of yours finds the Field busy meanwhile."""
    try:
        yours_too = session._locked(os.path.join(YOURS, ".device.lock"), time.monotonic() + 5.0)
    except TimeoutError:
        pytest.fail("an op-bridge server is using the Field: end its job, or the chat it belongs to, first")
    if not field_present():
        pytest.skip("OP-1 field not connected over USB in normal mode")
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
    if yours_too:
        yours_too.close()


@pytest.fixture
def spare_slot(field_home):
    """A synth slot the tests may put other sounds into and turn the knobs of. The sound it held comes back afterwards, with every
    knob as it stood. Whoever runs the tests names the slot all the same."""
    slot = os.environ.get("OP_BRIDGE_SPARE_SLOT")
    if not slot:
        pytest.skip("puts other sounds into a slot and brings back what was there: name a synth slot the tests may use in OP_BRIDGE_SPARE_SLOT")
    place = f"synth {int(slot)}"
    held = LB.card_in(srv._read_slots(srv._cfg(), None, [place]), place)[0]["id"]
    yield int(slot)
    assert srv.load_sounds({place: held}, wait=True)["loaded"][place].get("now") == held, f"{place} did not get {held} back: its file is in the library of this test"


@pytest.fixture(scope="session")
def home(tmp_path_factory):
    """Point OP_BRIDGE_HOME at a temp dir so tests never touch the real config or sessions."""
    d = tmp_path_factory.mktemp("op-bridge-home")
    os.environ["OP_BRIDGE_HOME"] = str(d)
    import importlib
    from op_bridge import session
    importlib.reload(session)
    return str(d)
