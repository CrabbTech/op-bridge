"""What the tools that play and listen report and keep, on a Field made of software (virtual_field.py): the real tool
functions, the real player and analysis, and real audio, without the device."""
import os
import shutil
import subprocess
import time

import numpy as np
import pytest
import soundfile as sf

from mcp.server.mcpserver import AcceptedElicitation
from mcp.server.mcpserver.exceptions import ToolError

from op_bridge import analysis as an, kits as KT, player as PL, server as srv, session, speech as SP
from op_bridge.device import cc_value_to_tempo
from op_bridge.notes import midi_to_name
from op_bridge.score import Score, compile_events, played_notes
from tests.test_preset_authoring import field_file
from tests.virtual_field import VirtualField, connect

BEAT = {"tempo": 170, "steps_per_bar": 8, "patterns": {"A": {"BD": "x...x...", "SN": "..x...x."}}}


@pytest.fixture
def home(tmp_path, monkeypatch):
    d = tmp_path / "home"
    d.mkdir()
    monkeypatch.setenv("OP_BRIDGE_HOME", str(d))
    monkeypatch.setattr(session, "HOME", str(d))
    monkeypatch.setattr(srv, "HOME", str(d))
    monkeypatch.setattr(srv, "CATALOG", str(d / "engine-catalog.json"))
    return str(d)


def _line(pitches, step=0.5, length=0.45):
    return [{"start": i * step, "duration": length, "pitch": p} for i, p in enumerate(pitches)]


# --------------------------------------------------------------------------- grading

def test_swung_and_loosened_notes_are_judged_where_they_were_played(home, monkeypatch):
    connect(monkeypatch, srv, VirtualField())
    out = srv.play({"tempo": 120, "swing": 1.0, "humanize_ms": 12, "seed": 4, "tail_seconds": 0.3, "notes": _line([60, 64, 67, 72, 60, 64])})
    a = out["analysis"]
    assert a["notes_checked"] == a["notes_heard"] == 6 and a["live_usb_channels"] == [3, 4]
    assert all(abs(n["onset_offset_ms"]) < 12 for n in a["notes"]), a["notes"]      # 125 ms off if judged against the written beats
    late = [n["beat"] - i / 2 for i, n in enumerate(a["notes"])]
    assert all(abs(d) < 0.1 for d in late[::2]) and all(0.15 < d < 0.35 for d in late[1::2]), "full swing: off-beats a quarter of a beat later"


def test_a_drum_hit_that_does_not_sound_is_reported(home, monkeypatch):
    connect(monkeypatch, srv, VirtualField(dead_keys={55}))
    a = srv.play_drums(BEAT, kit_slot=2)["analysis"]
    assert a["hits_checked"] == 4 and a["hits_heard"] == 2
    assert [(n["key"], n["heard"]) for n in a["notes"]] == [("F2 (MIDI 53)", True), ("G2 (MIDI 55)", False)] * 2
    assert a["timing_ms"]["max_abs"] < 12 and "which drum" in a["hits_note"]
    connect(monkeypatch, srv, VirtualField(dead_keys={60}))
    beat = {"tempo": 120, "steps_per_bar": 16, "patterns": {"A": {"BD": "x...x...x...x...", "SN": "....x.......x...", "CH": "x.x.x.x.x.x.x.x."}}}
    a = srv.play_drums(beat, kit_slot=2)["analysis"]
    alone = {0.5, 1.5, 2.5, 3.5}
    assert {n["beat"] for n in a["notes"] if not n["heard"]} == alone, "a hat struck with a kick is hidden by it; one alone, 250 ms after it, is missed"


@pytest.mark.parametrize("dead, phrase, tempo", [
    (61, [60, 61, 62, 63], 100), (61, [60, 61, 62, 63], 180), (62, [60, 62, 64, 65], 140), (50, [48, 50, 52, 53], 140), (40, [36, 40, 43, 48], 120)])
def test_a_key_that_fails_in_a_fast_run_is_missed(home, monkeypatch, dead, phrase, tempo):
    connect(monkeypatch, srv, VirtualField(dead_keys={dead}))
    a = srv.play({"tempo": tempo, "tail_seconds": 0.3, "notes": _line(phrase * 2, 0.25, 0.24)})["analysis"]
    assert [n["pitch"] for n in a["notes"] if not n["heard"]] == [midi_to_name(dead)] * 2, a["notes"]


def test_a_drum_that_fails_in_a_fast_run_is_not_covered_by_its_neighbours(home, monkeypatch):
    """62 ms from hit to hit: a window of 80 ms around a silent one reaches the hit before and the hit after."""
    connect(monkeypatch, srv, VirtualField(dead_keys={55}))
    heard = srv.play_drums({"tempo": 120, "steps_per_bar": 32, "patterns": {"A": {"CH": "x." * 16, "SN": ".x" * 16}}}, kit_slot=1)["analysis"]
    assert heard["hits_checked"] == 32 and 15 <= heard["hits_heard"] <= 18, heard


def test_a_key_that_fails_beside_a_held_neighbour_is_missed(home, monkeypatch):
    connect(monkeypatch, srv, VirtualField(dead_keys={38}))
    held = [{"start": 0, "duration": 4, "pitch": 36}, *_line([38, 43, 38, 43], 1.0, 0.5)]
    a = srv.play({"tempo": 120, "tail_seconds": 0.3, "notes": held})["analysis"]
    assert [(n["pitch"], n["heard"]) for n in a["notes"]] == [("D2", False), ("C2", True), ("G2", True), ("D2", False), ("G2", True)]


def test_a_soft_note_under_a_louder_neighbour_is_left_open(home, monkeypatch):
    """Two tones a semitone apart, one much louder: whether the softer one sounds cannot be told from the wobble of the other."""
    chord = {"tempo": 120, "tail_seconds": 0.3, "notes": [{"start": 0, "duration": 2, "pitch": p, "velocity": v} for p, v in (("B3", 100), ("C4", 64), ("E4", 100), ("G4", 100))]}
    connect(monkeypatch, srv, VirtualField())
    a = srv.play(chord)["analysis"]
    assert (a["notes_checked"], a["notes_heard"], a["notes_covered"]["count"]) == (3, 3, 1) and "cannot be told" in a["notes_covered"]["note"]
    assert {n["pitch"]: (n["heard"], n["prominence_db"] is None) for n in a["notes"]} == {"B3": (True, False), "C4": (None, True), "E4": (True, False), "G4": (True, False)}
    even = srv.play({**chord, "notes": [{**n, "velocity": 100} for n in chord["notes"]]})["analysis"]
    assert even["notes_heard"] == even["notes_checked"] == 4 and "notes_covered" not in even, "as loud as its neighbour, it is heard"
    long = srv.play({**chord, "notes": [{**n, "start": i, "duration": 0.9} for i in range(17) for n in chord["notes"]]})["analysis"]
    assert (long["notes_checked"], long["notes_heard"], long["notes_covered"]["count"], long["not_heard"]) == (51, 51, 17, []), "nor is it listed as a miss"
    connect(monkeypatch, srv, VirtualField(dead_keys={60}))
    a = srv.play(chord)["analysis"]
    assert [n["pitch"] for n in a["notes"] if n["heard"] is False] == ["C4"] and a["notes_checked"] == 4, "nothing at all at its pitch is a miss"
    connect(monkeypatch, srv, VirtualField(track=1, takes={1: (59, 2.0)}))
    out = srv.audition(["C4", "F4"], 1.0)
    assert out["notes_heard"]["C4"] is None and out["notes_heard"]["F4"] > 8 and srv.list_takes()[-1]["notes_heard"] == 1


def test_short_low_notes_are_heard(home, monkeypatch):
    connect(monkeypatch, srv, VirtualField())
    a = srv.play({"tempo": 100, "tail_seconds": 0.3, "notes": _line([28, 31, 33, 26, 29, 36, 40], 0.5, 0.45)})["analysis"]
    assert a["notes_heard"] == a["notes_checked"] == 7, a["notes"]


@pytest.mark.parametrize("bend_range", [0, 2, 13, 24])
def test_a_bent_note_is_looked_for_where_the_bend_takes_it(home, monkeypatch, bend_range):
    """How far a full bend goes is part of the preset and cannot be read, so the take says which notes were bent."""
    notes = [{"start": 0, "duration": 1, "pitch": "C4"}, {"start": 2, "duration": 1.8, "pitch": "E4"}, {"start": 2, "duration": 1.8, "pitch": "B4"},
             {"start": 5, "duration": 1, "pitch": "G4"}, {"start": 7, "duration": 1.5, "pitch": "C5"}]
    score = {"tempo": 120, "notes": notes, "bends": [{"points": [[1.95, 0], [2.25, 8191], [3.85, 8191], [3.99, 0], [6.9, 0], [7.2, -4096], [8.6, -4096], [8.8, 0]]}]}
    connect(monkeypatch, srv, VirtualField(bend_range=bend_range))
    rows = srv.play(score)["analysis"]["notes"]
    assert {n["pitch"]: (n["heard"], n.get("bent", False)) for n in rows} == {"C4": (True, False), "E4": (True, True), "B4": (True, True), "G4": (True, False), "C5": (True, True)}, rows
    connect(monkeypatch, srv, VirtualField(dead_keys={64, 71, 72}, bend_range=bend_range))
    assert {n["pitch"] for n in srv.play(score)["analysis"]["notes"] if n["heard"]} == {"C4", "G4"}, "nothing sounds in the bend's reach either"


@pytest.mark.parametrize("bend_range", [2, 7, 12, 24])
def test_a_note_that_glides_from_start_to_end_is_heard(home, monkeypatch, bend_range):
    for way in (8191, -8192):
        dive = {"tempo": 120, "notes": [{"start": 0, "duration": 1, "pitch": 48}, {"start": 3, "duration": 4, "pitch": 60}], "bends": [{"points": [[3, 0], [7, way]]}]}
        for dead, heard in ((set(), [True, True]), ({60}, [True, False])):
            connect(monkeypatch, srv, VirtualField(dead_keys=dead, bend_range=bend_range))
            assert [n["heard"] for n in srv.play(dive)["analysis"]["notes"]] == heard, (way, dead)


def test_an_overdub_is_judged_on_its_own_track(home, monkeypatch):
    chord = {"tempo": 120, "tail_seconds": 0.3, "notes": _line([60, 64, 67, 72], 0.5, 0.45)}
    f = connect(monkeypatch, srv, VirtualField(track=2, takes={1: (43, 2.0)}))
    for out in (srv.play(chord), srv.record_to_tape(chord), srv.record_to_tape(chord, ready=AcceptedElicitation(data=srv.TapeReady(track="T2", ready=True)))):
        a = out["analysis"]
        assert a["live_usb_channels"] == [5, 6] and a["notes_heard"] == 4 and list(a["tape_played_along"]["peak_db"]) == ["track1"]
        assert a["tape_played_along"]["peak_db"]["track1"] > a["peak_db"], "the earlier take is the louder one"
        x, sr = sf.read(out["wav"], always_2d=True)
        assert an.note_prominence(x[int(0.55 * sr): int(0.75 * sr), 0], sr, [43])[43] < an.HEARD_DB, "the file holds the new part, not the backing"
    f.track, f.takes = 3, {1: (43, 2.0), 2: (60, 1.0)}
    named = srv.record_to_tape({**chord, "notes": _line([60, 60], 1, 0.9)}, ready=AcceptedElicitation(data=srv.TapeReady(track="T3", ready=True)))
    assert named["analysis"]["live_usb_channels"] == [7, 8], "the track the human named wins over one that happens to hold the same note"


def test_a_part_of_an_arrangement_is_looked_for_on_the_track_it_names(home, monkeypatch):
    lead = {"type": "part", "sound": {"kind": "synth", "slot": 2}, "track": 3, "clips": {"A": {"score": {"length_beats": 4, "notes": _line([60, 60], 1, 0.9)}}}}
    song = lambda **more: {"tempo": 120, "nodes": {"A": {"type": "section", "bars": 1}, "lead": {**lead, **more}}, "order": ["A"]}
    connect(monkeypatch, srv, VirtualField(track=3, takes={1: (43, 2.0), 2: (60, 1.0)}))
    out = srv.play_arrangement_part(song(), "lead", to_tape=True)
    assert out["analysis"]["live_usb_channels"] == [7, 8] and out["analysis"]["notes_heard"] == 2 and srv.get_take(out["take_id"])["tape_track"] == 3
    out = srv.play_arrangement_part(song(track=1), "lead", to_tape=True, ready=AcceptedElicitation(data=srv.TapeReady(track="T3", ready=True)))
    assert out["analysis"]["live_usb_channels"] == [7, 8] and srv.get_take(out["take_id"])["tape_track"] == 3, "the human's answer wins over the document"
    connect(monkeypatch, srv, VirtualField(track=1))
    out = srv.play_arrangement_part(song(), "lead")
    assert out["analysis"]["live_usb_channels"] == [3, 4] and srv.get_take(out["take_id"])["tape_track"] is None, "a rehearsal sounds on the selected track, whichever that is"
    for wrong in (0, 5, "T9"):
        with pytest.raises((ToolError, ValueError), match="tape tracks are 1 to 4"):
            srv.play_arrangement_part(song(track=wrong), "lead", to_tape=True)


def test_a_part_that_stays_silent_is_not_judged_on_another_track(home, monkeypatch):
    """The commonest way an overdub fails: nothing sounds, but the tape plays the earlier takes."""
    part = {"tempo": 120, "tail_seconds": 0.3, "notes": _line([60, 64, 67, 72])}
    ready = AcceptedElicitation(data=srv.TapeReady(track="T2", ready=True))
    for takes, sounded in (({1: (43, 0.5), 3: (64, 0.3)}, ["track1", "track3"]), ({1: (60, 0.5)}, ["track1"])):
        connect(monkeypatch, srv, VirtualField(silent=True, track=2, takes=takes))
        out = srv.record_to_tape(part, ready=ready)
        a = out["analysis"]
        assert a["silent"] and "track 2" in a["hint"] and sorted(a["tape_played_along"]["peak_db"]) == sounded and "notes_heard" not in a and "spectrogram" not in out
        assert out["tape_track"] == 2 and np.abs(sf.read(out["wav"])[0]).max() < 1e-5, "an earlier take is not kept as this one"
    connect(monkeypatch, srv, VirtualField(silent=True, track=2))
    assert srv.record_to_tape(part, ready=ready)["analysis"] == {"silent": True, "hint": PL.SILENT}


def test_a_held_bass_in_harmony_with_the_part_does_not_pass_for_it(home, monkeypatch):
    """Every note of a C major arpeggio is a harmonic of a held C2, so the pitches alone fit the bass track as well; the starts do not."""
    arpeggio = {"tempo": 120, "tail_seconds": 0.3, "notes": _line([48, 55, 60, 64, 67, 72, 67, 64])}
    for level in (2.0, 0.5):
        connect(monkeypatch, srv, VirtualField(track=2, takes={1: (36, level)}))
        a = srv.record_to_tape(arpeggio)["analysis"]
        assert a["live_usb_channels"] == [5, 6] and a["notes_heard"] == 8 and all(n["onset_offset_ms"] is not None for n in a["notes"])


def test_a_long_part_is_judged_to_its_end_and_lists_the_misses(home, monkeypatch):
    connect(monkeypatch, srv, VirtualField(dead_keys={61}))
    pitches = [60 + 2 * (i % 6) for i in range(79)] + [61]
    a = srv.play({"tempo": 120, "tail_seconds": 0.3, "notes": _line(pitches)}, wait=True)["analysis"]
    assert a["notes_checked"] == 80 and a["notes_heard"] == 79 and len(a["notes"]) == 64
    assert [n["pitch"] for n in a["not_heard"]] == ["C#4"] and "first 64 of 80" in a["notes_listed"]


def test_a_sound_panned_hard_to_one_side_is_heard(home, monkeypatch):
    connect(monkeypatch, srv, VirtualField(pan=(0.0, 1.0)))
    out = srv.play({"tempo": 120, "tail_seconds": 0.2, "notes": _line([60, 64])})
    assert out["analysis"]["live_usb_channels"] == [3, 4] and out["analysis"]["notes_heard"] == 2
    x, _ = sf.read(out["wav"], always_2d=True)
    assert np.abs(x[:, 0]).max() < 1e-5 and np.abs(x[:, 1]).max() > 0.1


def test_the_score_and_its_events_agree_on_what_was_played():
    score = Score(tempo=100, swing=0.5, humanize_ms=15, humanize_velocity=9, seed=3, notes=_line([60, 60, 62, 64, 64, 60], 0.5, 0.7))
    events = compile_events(score)
    ons = [(e.t, e.a) for e in events if e.kind == "note_on"]
    assert [(s, m) for s, _, m in played_notes(events)] == sorted(ons) and len(ons) == 6


# --------------------------------------------------------------------------- what is kept

def test_a_take_keeps_the_main_mix_beside_the_track(home, monkeypatch):
    connect(monkeypatch, srv, VirtualField())
    out = srv.play({"tempo": 120, "tail_seconds": 0.2, "notes": _line([60, 64])}, name="both")
    track, _ = sf.read(out["wav"], always_2d=True)
    mix, _ = sf.read(out["mix_wav"], always_2d=True)
    assert out["main_mix_id"] == out["take_id"] + "-mix" and np.allclose(mix, 1.5 * track, atol=1e-3)
    assert srv.measure_take(out["main_mix_id"])["peak_db"] > srv.measure_take(out["take_id"])["peak_db"] + 3
    kept = srv.get_take(out["take_id"])
    assert kept["wav"] == out["wav"] and kept["mix_wav"] == out["mix_wav"] and kept["analysis"]["main_mix"]["peak_db"] == out["analysis"]["main_mix"]["peak_db"]
    assert [t["id"] for t in srv.list_takes()] == [out["take_id"]], "the mix is a second file of the take, not a take of its own"


def test_a_silent_take_says_so_and_is_still_listed(home, monkeypatch):
    connect(monkeypatch, srv, VirtualField(silent=True))
    out = srv.play({"tempo": 120, "tail_seconds": 0.1, "notes": _line([60])})
    assert out["analysis"] == {"silent": True, "hint": PL.SILENT} and "spectrogram" not in out
    assert srv.audition(["C4"], 0.2) == {"heard": False, "hint": PL.SILENT}
    assert srv.soundcheck(["synth 1", "drum 1"], wait=True)["checked"] == {place: {"hint": PL.SILENT} for place in ("synth 1", "drum 1")}
    assert [(t["id"], t["notes_heard"]) for t in srv.list_takes()] == [(out["take_id"], None)]


def test_cancelling_a_take_releases_the_notes(home, monkeypatch):
    f = connect(monkeypatch, srv, VirtualField(), real_time=True)
    job = srv.play({"tempo": 60, "tail_seconds": 0, "notes": [{"start": 0, "duration": 30, "pitch": 60}]}, wait=False)
    time.sleep(0.8)
    srv.cancel_job(job["job_id"])
    for _ in range(40):
        if srv.job_status(job["job_id"])["status"] == "cancelled":
            break
        time.sleep(0.05)
    assert srv.job_status(job["job_id"])["status"] == "cancelled"
    assert f.sent("note_off")[-1].note == 60


def test_the_pedal_and_the_bend_are_let_go(home, monkeypatch):
    f = connect(monkeypatch, srv, VirtualField(), real_time=True)
    held = {"tempo": 60, "tail_seconds": 0, "notes": [{"start": 0, "duration": 8, "pitch": 60}], "sustain": [{"start": 0, "end": 8}],
            "bends": [{"points": [[0, 3000], [8, 3000]]}]}
    job = srv.play(held, wait=False)
    time.sleep(0.8)
    srv.cancel_job(job["job_id"])
    assert srv.job_status(job["job_id"])["status"] == "cancelled"
    assert f.sent("note_off")[-1].note == 60 and f.ccs()[-1] == (64, 0) and [m.pitch for m in f.sent("pitchwheel")][-2:] == [3000, 0]
    connect(monkeypatch, srv, f)
    f.log.clear()
    srv.play({**held, "tempo": 170, "notes": _line([60]), "sustain": [], "bends": [{"points": [[0, 0], [1, 2000]]}]}, record=False)
    assert f.sent("pitchwheel")[-1].pitch == 0, "a bend that ends off the centre does not detune the next take"
    f.log.clear()
    srv.panic()
    assert {(m.control, m.channel) for m in f.sent("control_change")} == {(n, ch) for n in (64, 123) for ch in range(16)} and len(f.sent("pitchwheel")) == 16


# --------------------------------------------------------------------------- auditions and soundchecks

def test_an_audition_names_keys_as_the_kit_does(home, monkeypatch):
    f = connect(monkeypatch, srv, VirtualField())
    KT.save_kit_map(home, 3, KT.KitMap(slot=3, keys={70: KT.KitKey(midi=70, field_name="A#3", label="snare", source="human", confidence=1.0)}, roles={"SN": 70}))
    out = srv.audition(["SN"], 0.2, kind="drum", slot=3)
    assert [m.note for m in f.sent("note_on")] == [70] and srv.get_take(out["id"])["pitches"] == ["A#3 (MIDI 70)"]
    assert out["heard"] and out["notes_heard"] is None and srv.list_takes()[-1]["notes_heard"] is None, "a drum has no pitch to look for"
    kick = srv.audition(["F2"], 0.4, kind="drum", slot=1)
    assert f.sent("note_on")[-1].note == 53 and kick["brightness_hz"]["median"] < 300, "the silence after a short kick is not counted as brightness"
    synth = srv.audition(["F2"], 0.2, kind="synth", slot=1)
    assert f.sent("note_on")[-1].note == 41 and list(synth["notes_heard"]) == ["F2"], "a synth uses standard names"
    for half in ({"kind": "drum"}, {"slot": 2}):
        with pytest.raises(ToolError, match="kind and slot"):
            srv.audition(["C4"], 0.2, **half)


def test_one_slot_that_fails_does_not_lose_the_others(home, monkeypatch):
    f = connect(monkeypatch, srv, VirtualField())
    f.fail_on_program = 1
    checked = srv.soundcheck(["synth 1", "synth 2", "drum 1"], wait=True)["checked"]
    assert list(checked) == ["synth 1", "synth 2", "drum 1"] and "recording" in checked["synth 1"] and "roles" in checked["drum 1"]
    assert "the port is gone" in str(checked["synth 2"]) and "recording" not in checked["synth 2"]


def test_a_soundcheck_of_several_slots_is_a_job_and_ends_on_the_sound_that_was_loaded(home, monkeypatch):
    f = connect(monkeypatch, srv, VirtualField())
    srv.select_sound("synth", 5)
    job = srv.soundcheck(["synth 1", "drum 2"])
    assert job["status"] == "running" and job["kind"] == "soundcheck"
    for _ in range(600):
        if srv.job_status(job["job_id"])["status"] != "running":
            break
        time.sleep(0.05)
    done = srv.job_status(job["job_id"])
    assert done["status"] == "done" and ["recording" in told for told in done["result"]["checked"].values()] == [True, True]
    assert [m.program for m in f.sent("program_change")] == [4, 0, 9, 4] and session.read_state()["synth_slot"] == 5


def test_a_soundcheck_goes_with_its_sound_to_another_slot(home, monkeypatch):
    """The human moves sounds around between soundchecks; a copy of the disk shows where each is by now."""
    connect(monkeypatch, srv, VirtualField())
    field_file(home, "2026-10-01-100000-disk/synth/user/1", "dna", "murk", knobs=[1] * 8)
    assert srv.soundcheck(["synth 1"])["checked"]["synth 1"]["sound"] == "murk (dna)"
    measured = srv.sounds("synth", 1)["measured"]
    field_file(home, "2030-01-01-100000-disk/synth/user/1", "dna", "felt", knobs=[2] * 8)
    field_file(home, "2030-01-01-100000-disk/synth/user/3", "dna", "3", knobs=[1] * 8)          # the same file, which the Field calls by its slot
    here, there = srv.sounds("synth", 1), srv.sounds("synth", 3)
    assert there["sound"] == "murk" and there["measured"] == measured and here["sound"] == "felt" and "measured" not in here
    here, there = (srv.audition(["C4"], 1.0, kind="synth", slot=slot) for slot in (1, 3))
    assert there["slot_holds"] == "still murk, known by one note" and "slot_holds" not in here, "what was measured of another sound is not said of this one"


def test_a_soundcheck_from_before_the_first_copy_of_the_disk_is_found_again(home, monkeypatch):
    connect(monkeypatch, srv, VirtualField())
    srv.soundcheck(["synth 3"]); srv.describe_sound("synth", 3, "airy")
    field_file(home, "2030-01-01-100000-disk/synth/user/3", "dimension", "glass pad")
    again = srv.soundcheck(["synth 3"])["checked"]["synth 3"]
    assert again["sound"] == "glass pad (dimension)" and "heard before" in again["slot_holds"] and srv.sounds()["slots"]["synth 3"]["human"] == "airy"


# --------------------------------------------------------------------------- the tape, the endless sequencer, the input

def test_recording_to_tape_sets_no_tempo_and_stops_the_tape(home, monkeypatch):
    f = connect(monkeypatch, srv, VirtualField())
    srv.set_device_state(mode="drum")
    out = srv.record_to_tape({"tempo": 170, "tail_seconds": 0.1, "notes": [{"start": 0, "duration": 0.2, "pitch": 53}, {"start": 1, "duration": 0.2, "pitch": 60}]})
    assert out["recorded"] and out["analysis"]["hits_heard"] == 2, "in drum mode a part is judged by its hits, not by pitches a drum has not got"
    assert 80 not in [n for n, _ in f.ccs()] and f.ccs()[-1] == (104, 127)
    assert str(srv.view_spectrogram(out["take_id"]).path) == out["wav"][:-4] + ".png", "a tape take has a picture like any other"
    f.log.clear()
    srv.play({"tempo": 170, "tail_seconds": 0.1, "notes": _line([60])})
    assert [cc_value_to_tempo(v) for n, v in f.ccs() if n == 80] == [170.0] and 104 not in [n for n, _ in f.ccs()]


def test_the_tempo_is_set_to_the_nearest_the_field_has(home, monkeypatch):
    connect(monkeypatch, srv, VirtualField())
    assert srv.set_tempo(87.5)["bpm_set"] == 88.0 and session.read_state()["tempo_bpm"] == 88.0


def test_streaming_starts_at_once_and_converts_the_rate(home, monkeypatch):
    f = connect(monkeypatch, srv, VirtualField())
    rng = np.random.default_rng(1)
    level = np.repeat(rng.uniform(0, 0.4, 15), 4800)
    wav = os.path.join(home, "voice-48k.wav")
    sf.write(wav, (level * np.sin(2 * np.pi * 300 * np.arange(len(level)) / 48000)).astype(np.float32), 48000)
    out = srv.stream_to_tape(wav_path=wav, start="now")
    assert out["start"] == "now" and 105 not in [n for n, _ in f.ccs()] and f.ccs()[-1] == (104, 127)
    fit = out["analysis"]["alignment"]
    assert fit["envelope_match"] > 0.85 and abs(fit["lag_ms"] - 200) <= 20, "at the speed it was made, 200 ms after it left"
    f.track, f.takes = 4, {1: (48, 2.0), 2: (60, 1.0)}
    dub = srv.stream_to_tape(wav_path=wav)["analysis"]
    assert dub["live_usb_channels"] == [9, 10] and abs(dub["alignment"]["lag_ms"] - 200) <= 20, "beside louder takes on the tape"
    assert "hint" not in dub
    f.input_on = False
    lost = srv.stream_to_tape(wav_path=wav)["analysis"]
    assert lost["live_usb_channels"] and "does not follow what was sent" in lost["hint"] and "usb audio" in lost["hint"], "the tape sounded, the stream did not"


@pytest.mark.skipif(shutil.which("say") is None, reason="macOS speech is not available here")
def test_vocoder_words_land_on_their_beats(home, monkeypatch):
    f = connect(monkeypatch, srv, VirtualField())
    out = srv.speak_through_vocoder(lines=[{"beat": 0, "text": "one two three"}, {"beat": 3, "text": "four"}], tempo=120)
    assert abs(out["on_beat_error_ms"]) <= 20 and out["intelligibility"]["envelope_match"] > 0.9 and "hint" not in out, out
    assert out["intelligibility"]["stoi"] > 0.3 and srv.get_take(out["take_id"])["kind"] == "vocoder"
    f.input_on = False
    lost = srv.speak_through_vocoder("one two three", tempo=120)
    assert lost["spoken"] and "on_beat_error_ms" not in lost and "words are not in what came back" in lost["hint"]


@pytest.mark.skipif(shutil.which("say") is None, reason="macOS speech is not available here")
def test_words_are_spoken_once_and_laid_on_their_beats(home, monkeypatch):
    """The words are spoken before the human is asked to arm the tape, to know their length, and the tool plays the same ones."""
    f = connect(monkeypatch, srv, VirtualField())
    runs = []
    monkeypatch.setattr(SP.subprocess, "run", lambda *a, _run=SP.subprocess.run, **k: runs.append(a) or _run(*a, **k))
    lines, words = [{"beat": 0, "text": "one two"}, {"seconds": 1.5, "text": "three"}], dict(chords=[["C3", "G3"], ["C3", "G3"], ["A2"]], beats_per_chord=1, tempo=120)
    SP.speak.cache_clear()
    assert srv._tape_for_words(False, None, None, lines, words["chords"], 1, 120, None, None, False, None, None, 1, None) is None and runs == [], "no form, no speech"
    ready = srv._ready_words(srv._cfg(), None, None, lines, words["chords"], 1, 120, None, None, False, None)
    out = srv.speak_through_vocoder(lines=lines, **words)
    assert len(runs) == 2, "two lines, each spoken once"
    x, sr = sf.read(out["speech_wav"], dtype="float32")
    assert sr == SP.RATE and np.array_equal(x, ready["speech"]) and np.abs(x[int(1.55 * sr):]).max() > 0.02
    assert [ln["beat"] for ln in out["lines"]] == [0.0, 3.0] and out["chord_beats"][0] == [0.0, 2.0] and out["chords"][:2] == [["C3", "G3"], ["A2"]], "a chord that repeats is held"
    end = max(ln["start_s"] + ln["seconds"] for ln in out["lines"]) + 0.4
    assert abs(sum(lasts for _, lasts in out["chord_beats"]) - end * 2) < 0.05, "the chords last as long as the words and a little more"
    f.log.clear()
    with pytest.raises(ToolError, match="starts before beat 0"):
        srv.speak_through_vocoder(lines=[{"beat": -1, "text": "early"}])
    assert f.log == []


@pytest.mark.skipif(shutil.which("say") is None, reason="macOS speech is not available here")
def test_every_voice_is_listed_and_one_that_is_not_there_is_refused(home, monkeypatch):
    f = connect(monkeypatch, srv, VirtualField())
    listed = subprocess.run(["say", "-v", "?"], capture_output=True, text=True).stdout.splitlines()
    voices, british = srv.list_voices(), srv.list_voices("en_GB")
    assert len(voices) == len([line for line in listed if "#" in line]) and 0 < len(british) < len(srv.list_voices("en")) < len(voices)
    assert {v["language"] for v in british} == {"en_GB"} and srv.list_voices("en-gb") == british
    with pytest.raises(ToolError, match="no voice called 'Samanta'"):
        srv.speak_through_vocoder("hi", voice="Samanta")
    assert f.log == [] and srv.speak_through_vocoder("hi", voice=british[0]["name"].lower())["lines"][0]["voice"] == british[0]["name"].lower()


def test_a_sweep_is_remembered_by_its_last_value_and_written_once(home, monkeypatch):
    connect(monkeypatch, srv, VirtualField())
    writes = []
    monkeypatch.setattr(session, "write_json", lambda path, data, _w=session.write_json: writes.append(path) or _w(path, data))
    srv.play({"tempo": 120, "tail_seconds": 0.1, "notes": _line([60]), "cc": [{"param": "tempo", "points": [[0, 20], [1, 90]]}]})
    assert writes.count(session.state_path()) <= 2, "not one file write for each of the sweep's messages"
    assert session.read_state()["tempo_bpm"] == cc_value_to_tempo(90)


def test_two_takes_never_play_at_once(home, monkeypatch):
    connect(monkeypatch, srv, VirtualField(), real_time=True)
    job = srv.play({"tempo": 120, "tail_seconds": 6, "notes": _line([60, 64])}, wait=False)
    time.sleep(0.3)
    with pytest.raises(ToolError, match="busy") as refused:         # after a wait of three seconds for it to finish
        srv.set_parameters({"engine1": 5})
    assert job["job_id"] in str(refused.value)
    srv.cancel_job(job["job_id"])
