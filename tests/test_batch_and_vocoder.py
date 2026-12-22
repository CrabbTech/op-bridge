"""A soundcheck of several slots and the upgraded vocoder tool on the connected Field."""
import os
import time

import pytest

from op_bridge import server as srv
from op_bridge.session import read_state
from tests.conftest import needs_field


@needs_field
def test_a_soundcheck_of_two_slots_is_a_job_and_ends_on_the_sound_that_was_loaded():
    srv.select_sound("synth", 2)
    out = srv.soundcheck(["synth 1", "synth 3"])
    assert out["status"] == "running" and out["job_id"]
    t0 = time.time()
    while time.time() - t0 < 90:
        st = srv.job_status(out["job_id"])
        if st["status"] != "running":
            break
        time.sleep(1.0)
    assert st["status"] == "done", st
    checked = st["result"]["checked"]
    print(checked)
    assert list(checked) == ["synth 1", "synth 3"] and read_state()["synth_slot"] == 2
    heard = [told for told in checked.values() if "hint" not in told]
    assert len(heard) >= 1, checked                      # a slot may be a silent sound, but not both
    for told in heard:
        assert told["measured"] and srv.measure_take(told["recording"])["peak_db"] > -60


@needs_field
def test_vocoder_lines_are_placed_and_chords_held():
    """Runs the upgraded tool on the loaded sound; skips when nothing vocoded comes back (input not on usb audio,
    input off, or no vocoder preset loaded), so it never fails on a setup the human has not made."""
    out = srv.speak_through_vocoder(lines=[{"beat": 0, "text": "one two"}, {"beat": 2, "text": "three four"}], chords=[["C3", "G3", "C4"], ["C3", "G3", "C4"], ["A2", "E3", "A3"]],
                                    beats_per_chord=1.0, tempo=120.0, min_beats=4.0, hold_chords=True, record=True, name="voc-lines-test", wait=True)
    assert out["spoken"] is True
    assert [l["beat"] for l in out["lines"]] == [0.0, 2.0]
    assert out["chord_beats"][0] == [0.0, 2.0], out["chord_beats"]      # two identical chords held as one
    assert sum(d for _, d in out["chord_beats"]) >= 4.0
    assert os.path.exists(out["speech_wav"]) and out["take_id"]
    a = out["analysis"]
    if (a.get("main_mix") or {}).get("peak_db", a.get("peak_db", -120)) < -50:
        pytest.skip("nothing came back from the Field: the vocoder path is not set up (input usb audio, input on, vocoder preset)")
    print(out.get("intelligibility"), a)
    assert "intelligibility" in out


@needs_field
def test_stream_to_tape_streams_and_reports_alignment():
    """start='now' needs no armed tape: the Mac's audio is streamed into the USB input and whatever the Field
    returns is kept. Skips when the input is off or not on usb audio (nothing comes back)."""
    out = srv.stream_to_tape(text="testing the input path, one two three", start="now", record=True, name="input-test", wait=True)
    assert out["streamed"] is True and out["take_id"] and os.path.exists(out["wav"]) and out["count_in_seconds"] == 0
    a = out["analysis"]
    if "hint" in a:                 # the tool noticed by itself: nothing came back, or only the end of an earlier sound
        pytest.skip(a["hint"])
    print(a)
    assert a["alignment"]["stoi"] is not None and abs(a["alignment"]["lag_ms"]) < 400, a["alignment"]
