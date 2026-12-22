"""Plays real notes on the connected OP-1 field and checks the recording."""
import os

import pytest

from op_bridge import server as srv
from tests.conftest import needs_field


@pytest.fixture(scope="session")
def quick():
    """Holds the synth slot with the quickest attack once a test has looked for it: a pad that swells in has no onset to time."""
    return {}


@pytest.fixture
def quick_slot(quick, field_home):
    if not quick:
        heard = {slot: srv.audition(["C4"], 0.5, kind="synth", slot=slot) for slot in range(1, 9)}
        attack = {slot: a["attack_to_peak_ms"] for slot, a in heard.items() if a["heard"] and (a["notes_heard"]["C4"] or 0) >= 8}
        assert attack, "none of the eight synth slots plays a C4 at its own pitch"
        quick["slot"] = min(attack, key=attack.get)
    return quick["slot"]


@needs_field
def test_phrase_is_heard_in_time(quick_slot):
    srv.select_sound("synth", quick_slot)
    out = srv.play({"tempo": 120, "tail_seconds": 1.0, "notes": [
        {"start": 0, "duration": 0.9, "pitch": "C4", "velocity": 100}, {"start": 1, "duration": 0.9, "pitch": "E4", "velocity": 90},
        {"start": 2, "duration": 0.9, "pitch": "G4", "velocity": 80}, {"start": 3, "duration": 0.9, "pitch": "C5", "velocity": 110}]}, name="phrase")
    a = out["analysis"]
    print(a)
    assert a["notes_heard"] >= 3, a
    offsets = [n["onset_offset_ms"] for n in a["notes"] if n["onset_offset_ms"] is not None]
    assert offsets and all(abs(o) < 40 for o in offsets), offsets
    assert os.path.getsize(out["wav"]) > 100000


@needs_field
def test_the_pedal_in_a_score_holds_a_note(quick_slot):
    """The pedal is the one control a score can move that is back where it was when the score ends."""
    srv.select_sound("synth", quick_slot)

    def tail(sustain):
        """Level a second and a half after a quarter-second note, in dB below its peak."""
        out = srv.play({"tempo": 120, "tail_seconds": 0.5, "length_beats": 4, "sustain": sustain, "notes": [{"start": 0, "duration": 0.5, "pitch": "C4", "velocity": 100}]}, name="pedal")
        m = srv.measure_take(out["take_id"], start_s=0.5 + 1.5, end_s=0.5 + 1.8)
        return out["analysis"]["peak_db"] - m["rms_db"]
    free, held = tail([]), tail([{"start": 0, "end": 4}])
    print(f"1.5 s after the note: {free:.1f} dB down without the pedal, {held:.1f} dB down with it")
    assert held < free - 6


@needs_field
def test_cc_automation_moves_the_sound(spare_slot):
    srv.select_sound("synth", spare_slot)
    out = srv.play({"tempo": 120, "notes": [{"start": 0, "duration": 4, "pitch": "A3", "velocity": 100}],
                    "cc": [{"param": "engine1", "points": [[0, 0], [2, 127], [4, 0]]}], "tail_seconds": 0.5}, name="automation")
    c = out["analysis"]["spectral_centroid_hz"]
    print(c, out["analysis"]["peak_db"])
    assert c["max"] is not None and c["min"] is not None and c["max"] - c["min"] > 50, c
