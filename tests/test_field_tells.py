"""What the Field says about itself: its firmware, which it answers when asked the way TE's updater page asks, and its tempo, read
off the MIDI clock it sends. On the software Field, which answers as the real one did, and on the real one where it is attached."""
import re
import time

import mido
import pytest

from op_bridge import server as srv, session
from op_bridge.device import IDENTITY_REQUEST, Field, clock_bpm, note_spans, te_answer, te_greeting
from tests.conftest import needs_field
from tests.virtual_field import VirtualField, connect


@pytest.fixture
def home(tmp_path, monkeypatch):
    d = tmp_path / "home"; d.mkdir()
    monkeypatch.setattr(session, "HOME", str(d)); monkeypatch.setattr(srv, "HOME", str(d))
    return str(d)


@pytest.mark.parametrize("bpm", [40, 80, 97.3, 180])
def test_the_status_reads_firmware_and_tempo_off_the_field(home, monkeypatch, bpm):
    f = connect(monkeypatch, srv, VirtualField(firmware="1.7.3", clock_bpm=bpm))
    srv.set_device_state(tempo_bpm=123, synth_slot=4)
    began = f.timer.now
    st = srv.get_status()
    assert st["field"]["firmware"] == "1.7.3" and f.timer.now - began < 2.5
    assert st["field_state"]["tempo_bpm"] == pytest.approx(bpm, abs=0.2) and st["field_state"]["source"] == "field" and st["field_state"]["synth_slot"] == 4
    assert "read off the Field's own clock" in st["field_state_note"]
    assert [tuple(m.data) for m in f.sent("sysex")] == [IDENTITY_REQUEST, te_greeting(2)] and len(f.log) == 2, "two questions, and nothing that plays or sets anything"


def test_a_field_that_sends_no_clock_keeps_the_tempo_it_was_set_to(home, monkeypatch):
    f = connect(monkeypatch, srv, VirtualField())
    srv.set_tempo(90)
    began = f.timer.now
    st = srv.get_status()
    assert st["field"]["firmware"] == "1.7.3" and st["field_state"]["tempo_bpm"] == 90.0 and "clock" not in st["field_state_note"]
    assert any("sends no MIDI clock" in n and "beat match" in n for n in st["notes_for_human"]), "the human can change that"
    assert f.timer.now - began < 1.3, "it does not wait long for a clock that does not come"
    f.firmware = None
    assert srv.get_status()["field"]["firmware"] is None, "an older one does not answer"


def test_the_status_comes_without_the_field_too(home, monkeypatch):
    f = connect(monkeypatch, srv, VirtualField(clock_bpm=80), real_time=True)
    job = srv.play({"tempo": 120, "tail_seconds": 3, "notes": [{"start": 0, "duration": 1, "pitch": 60}]}, wait=False)
    time.sleep(0.3)
    began = time.perf_counter()
    st = srv.get_status()
    assert time.perf_counter() - began < 0.5 and st["field"]["firmware"] is None and st["jobs_running"], "a take is not disturbed by questions"
    srv.cancel_job(job["job_id"])
    f.midi_in_name = None
    assert srv.get_status()["session"] and not srv._device_lock.locked() and srv.play({"tempo": 120, "tail_seconds": 0.1, "notes": [{"start": 0, "duration": 1, "pitch": 60}]})["analysis"]["notes_heard"] == 1
    assert f.ask() == {"firmware": None, "tempo_bpm": None}


def test_a_seed_keeps_the_tempo_the_field_ran_at(home, monkeypatch):
    keys = [(0.5 + i * 0.75, mido.Message(kind, note=n, velocity=127)) for i, n in enumerate((60, 64, 67)) for kind in ("note_on",)]
    keys += [(at + 0.5, mido.Message("note_off", note=m.note)) for at, m in keys]
    connect(monkeypatch, srv, VirtualField(clock_bpm=80, player=sorted(keys, key=lambda k: k[0])))
    assert srv.capture_seed(wait_seconds=5, silence_seconds=1.5, wait=True)["field_tempo_bpm"] == pytest.approx(80, abs=0.5)


def test_answers_that_are_none_are_passed_over():
    assert te_answer((0x00, 0x20, 0x76, 2, 0x40, 0x20, 1, 1, 2)) is None, "the status says the device does not know the question"
    assert te_answer(te_greeting(2)) is None and te_answer((0x7E, 2, 6, 2)) is None and te_answer((0x00, 0x20, 0x76, 2, 0x40, 0x20, 1, 1, 0)) == {}
    assert clock_bpm([]) is None and clock_bpm([0.1 * i for i in range(9)]) is None and note_spans([]) == []


@needs_field
def test_listening_can_be_ended_at_any_moment():
    """With mido's own port this hung for good in five of six processes: a tick of the clock came in just as it closed."""
    for i in range(12):
        with Field().ear() as ear:
            ear.wait()
            time.sleep(0.02 + 0.003 * i)
            busy = time.perf_counter() + 0.004
            while time.perf_counter() < busy:
                pass
        assert all(at > 0 for at, _ in ear.heard())


@needs_field
def test_the_real_field_tells_both():
    srv.set_tempo(97)
    st = srv.get_status()
    print(st["field"], st["field_state"].get("tempo_bpm"), st["field_state_note"])
    assert re.match(r"\d+\.\d+", st["field"]["firmware"] or "")
    if "own clock" not in st["field_state_note"]:
        pytest.skip("this Field sends no MIDI clock (sync mode beat match, clock out on)")
    assert st["field_state"]["tempo_bpm"] == pytest.approx(97, abs=0.3)
