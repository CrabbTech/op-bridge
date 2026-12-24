"""The sequencers: what the bridge plays into one, what it catches, and the score it makes of that, on the software Field and, where
one is switched on, on the real Field; and the guide, the human steps and the catalogue."""
import json

import mido
import pytest
from mcp.server.mcpserver.exceptions import ToolError

from op_bridge import sequencers as SQ, server as srv, session
from op_bridge.device import tempo_cc_value
from op_bridge.score import Score, max_polyphony, validate
from op_bridge.session import Config
from tests.conftest import needs_field
from tests.virtual_field import VirtualField, arpeggio, connect, loop, preset

SEVEN = ("arpeggio", "endless", "finger", "hold", "pattern", "sketch", "tombola")
UP = ["C4", "E4", "G4"]


@pytest.fixture
def home(tmp_path, monkeypatch):
    d = tmp_path / "home"; d.mkdir()
    for module in (session, srv):
        monkeypatch.setattr(module, "HOME", str(d))
    return str(d)


# --------------------------------------------------------------------------- playing into one

def test_what_a_sequencer_makes_of_a_chord_comes_back_as_a_score(home, monkeypatch):
    f = connect(monkeypatch, srv, VirtualField(sequencer=arpeggio(0.125), clock_bpm=120))
    out = srv.run_sequencer([UP, ["A3", "C4", "E4"]], beats=2, tempo=120, velocity=77)
    notes = out["score"]["notes"]
    assert [n["pitch"] for n in notes] == (UP * 3)[:8] + (["A3", "C4", "E4"] * 3)[:8] and {n["velocity"] for n in notes} == {77}
    assert all(n["start"] == pytest.approx(i / 4, abs=0.03) and n["duration"] == pytest.approx(0.2, abs=0.01) for i, n in enumerate(notes))
    assert out["score"]["tempo"] == 120 and out["caught"]["notes"] == 16 and out["take_id"] in out["caught"]["next"]
    a = out["analysis"]
    assert a["notes_heard"] == a["notes_checked"] == 16 and a["played_by_the_field"]["notes"] == 16, "the take is judged by the notes that came back"
    assert srv.list_takes()["takes"][-1]["kind"] == "sequencer"
    f.sequencer = None                                      # the human switches it off
    again = srv.play(out["score"])["analysis"]
    assert again["notes_heard"] == 16 and "played_by_the_field" not in again, "the score plays the same notes without it"


def test_a_sequencer_that_runs_by_itself_is_only_listened_to(home, monkeypatch):
    bar = [(0.0, 0.36, 67, 127), (0.36, 0.14, 69, 127), (2.86, 0.14, 59, 127), (3.0, 0.36, 60, 127)]
    f = connect(monkeypatch, srv, VirtualField(sequencer=loop(bar, bpm=80), clock_bpm=80))
    srv.set_tempo(80)
    out = srv.run_sequencer(beats=8)
    notes = out["score"]["notes"]
    assert not f.sent("note_on") and notes[0]["start"] == 0.0 and 7 <= len(notes) <= 9, "nothing is played, and beat 0 is the first note"
    cut = srv.score_from_take(out["take_id"], beats=4)["score"]
    assert sorted(n["pitch"] for n in cut["notes"]) == ["A4", "B3", "C4", "G4"] and cut["length_beats"] == 4, "four beats are one round of the loop"


def test_with_no_sequencer_on_nothing_is_caught_and_the_reply_says_what_to_do(home, monkeypatch):
    connect(monkeypatch, srv, VirtualField())
    out = srv.run_sequencer([UP], beats=1)
    assert out["played"] and "score" not in out and "caught" not in out and "sequencer browser" in out["hint"] + srv.human_steps("select_sequencer")
    assert "no sequencer was on" in out["hint"] and "HOLD lights up" in srv.run_sequencer(beats=1)["hint"]
    with pytest.raises(ToolError, match="no sequencer was on"):
        srv.score_from_take(out["take_id"])
    nine = srv.run_sequencer([["C3", "E3", "G3", "B3", "D4", "F4", "A4", "C5", "E5"]])
    assert nine["played"] is False and any("simultaneous" in p for p in nine["problems"])
    for wrong, words in (({"chords": [[]]}, "at least one note"), ({"chords": [UP], "beats": 1, "gap_beats": 1}, "shorter")):
        with pytest.raises(ToolError, match=words):
            srv.run_sequencer(**wrong)


def test_a_part_for_the_tape_and_a_plain_play_catch_a_sequencer_too(home, monkeypatch):
    connect(monkeypatch, srv, VirtualField(sequencer=arpeggio(0.125), clock_bpm=120))
    held = {"tempo": 120, "tail_seconds": 0.3, "notes": [{"start": 0, "duration": 2, "pitch": p} for p in UP]}
    for out in (srv.play(held), srv.record_to_tape(held)):
        assert out["caught"]["notes"] == 8 and len(srv.score_from_take(out["take_id"])["score"]["notes"]) == 8


def test_a_running_sequencer_spoils_single_notes_and_the_tools_say_so(home, monkeypatch):
    f = connect(monkeypatch, srv, VirtualField({"synth 1": preset("fm", "big bottom"), "drum 1": preset("drum", "cherry")}, sequencer=arpeggio(0.1)))
    srv._read_slots(srv._cfg(), None, ["synth 1", "drum 1"])
    assert "sequencer key" in srv.audition(["C4"], seconds=0.5)["warning"]
    known, places = srv.sounds()["library"], ["synth 1", "drum 1"]
    assert srv.soundcheck(["synth 1"], wait=True)["checked"] == {"synth 1": {"hint": srv.SEQUENCER_ON}}
    assert srv.soundcheck(places, wait=True)["checked"] == {place: {"hint": srv.SEQUENCER_ON} for place in places}
    assert srv.sounds()["library"] == known and "measured" not in srv.sounds("synth 1") and "kit" not in srv.sounds("drum 1"), "nothing is learned from what the sequencer played"
    f.sequencer = None
    assert "warning" not in srv.audition(["C4"], seconds=0.5)
    checked = srv.soundcheck(places, wait=True)["checked"]
    assert "measured" in checked["synth 1"] and "roles" in checked["drum 1"]


def test_a_sequencer_that_answers_one_strike_only_is_noticed_by_audition(home, monkeypatch):
    connect(monkeypatch, srv, VirtualField(sequencer=lambda held, now: [(on, off, n - 24, v) for on, off, n, v in held]))
    assert "sequencer key" in srv.audition(["C4"], seconds=0.5)["warning"]


def test_a_key_somebody_touches_does_not_hide_the_score(home, monkeypatch):
    """A key pressed on the Field comes back like a sequencer's notes do, but tells nothing about the score."""
    touched = [(2.0, mido.Message("note_on", note=30, velocity=90)), (2.1, mido.Message("note_off", note=30))]
    line = {"tempo": 120, "notes": [{"start": i, "duration": 0.9, "pitch": p} for i, p in enumerate(["C4", "E4", "G4", "C5", "E5", "G5", "C6", "E6"])]}
    for dead in ({64, 67}, {60, 64, 67, 72, 76, 79, 84, 88}):
        connect(monkeypatch, srv, VirtualField(dead_keys=dead, player=touched))
        out = srv.play(line)
        a = out["analysis"]
        assert (a["notes_checked"], a["notes_heard"]) == (8, 8 - len(dead)) and len([n for n in a["notes"] if n["heard"] is False]) == len(dead)
        assert out["caught"]["notes"] == a["played_by_the_field"]["notes"] == 1 and "the score's own notes" in a["played_by_the_field"]["note"]


def test_a_sequencer_left_on_is_judged_by_its_notes_and_the_score_is_counted_too(home, monkeypatch):
    connect(monkeypatch, srv, VirtualField(sequencer=arpeggio(0.125), clock_bpm=120))
    a = srv.play({"tempo": 120, "notes": [{"start": 0, "duration": 4, "pitch": p} for p in UP]})["analysis"]
    assert a["notes_heard"] == a["notes_checked"] == a["played_by_the_field"]["heard"] == 16 and "of whose 3 notes 3 were heard" in a["played_by_the_field"]["note"]


@pytest.mark.parametrize("chords", [None, [UP]])
def test_without_a_tempo_the_field_keeps_its_own(home, monkeypatch, chords):
    srv.set_device_state(tempo_bpm=90)                      # what the bridge knew last; somebody has turned it since
    eighths = [(b / 2, 0.4, 60 + b, 100) for b in range(8)]
    f = connect(monkeypatch, srv, VirtualField(sequencer=loop(eighths, bpm=137), clock_bpm=137))
    out = srv.run_sequencer(chords, beats=4)
    assert not f.ccs() and not f.sent("clock") and out["score"]["tempo"] == 137 and srv.get_status()["field_state"]["tempo_bpm"] == 137
    starts = [n["start"] for n in out["score"]["notes"] if n["start"] < 3.9]
    assert len(starts) == 8 and all((s - starts[0]) % 0.5 == pytest.approx(0, abs=0.03) or (s - starts[0]) % 0.5 == pytest.approx(0.5, abs=0.03) for s in starts), "beats are the Field's"


def test_a_field_that_does_not_tell_its_tempo_is_set_to_the_last_one_known_only_to_play_chords(home, monkeypatch):
    srv.set_device_state(tempo_bpm=90)
    f = connect(monkeypatch, srv, VirtualField(sequencer=arpeggio(1 / 6)))
    srv.run_sequencer(beats=4)
    assert not f.ccs() and not f.sent("clock"), "who only listens sets nothing"
    assert srv.run_sequencer([UP], beats=4)["score"]["tempo"] == 90 and [value for cc, value in f.ccs() if cc == 80] == [tempo_cc_value(90)] and f.sent("clock")


def test_what_a_sequencer_plays_while_the_recorder_closes_is_not_in_the_take(home, monkeypatch):
    sixteenths = [(b / 4, 0.2, 48 + b, 100) for b in range(16)]
    connect(monkeypatch, srv, VirtualField(sequencer=loop(sixteenths, bpm=120), clock_bpm=120, closing=0.4))
    out = srv.play({"tempo": 120, "tail_seconds": 0, "notes": [{"start": 0, "duration": 4, "pitch": "C2"}]})
    notes = srv.score_from_take(out["take_id"])["score"]["notes"]
    assert len(notes) == out["caught"]["notes"] == out["analysis"]["notes_checked"] <= 17 and all(n["start"] < 4 and n["duration"] > 0.1 for n in notes)


# --------------------------------------------------------------------------- a score from what was caught

def test_a_caught_run_is_cut_straightened_and_moved(home, monkeypatch):
    late = [(0.06, 0.2, 60, 90), (0.52, 0.2, 64, 40), (0.47, 0.2, 64, 80), (1.0, 5.0, 67, 90), (3.9, 0.2, 72, 90)]
    connect(monkeypatch, srv, VirtualField(sequencer=lambda held, now: [(held[0][0] + b / 2, held[0][0] + (b + n) / 2, p, v) for b, n, p, v in late] if held else []))
    take = srv.run_sequencer([["C4"]], beats=4, tempo=120)["take_id"]
    got = srv.score_from_take(take, beats=2, grid=0.5, transpose=-12)["score"]
    assert [(n["start"], n["pitch"], n["velocity"]) for n in got["notes"]] == [(0.0, "C3", 90), (0.5, "E3", 80), (1.0, "G3", 90)], "of two equal notes on a step the stronger stays"
    assert got["notes"][-1]["duration"] == 1.0 and got["length_beats"] == 2, "none lasts beyond the cut"
    assert [n["pitch"] for n in srv.score_from_take(take, start_beat=3, beats=1)["score"]["notes"]] == ["C5"]
    assert srv.score_from_take(take, start_beat=3, beats=1)["score"]["notes"][0]["start"] == pytest.approx(0.9, abs=0.03), "beat 3 is the cut's beat 0"
    assert srv.score_from_take(take)["all_notes"] == 5
    with pytest.raises(ToolError, match="no note begins there"):
        srv.score_from_take(take, start_beat=50)
    with pytest.raises(ToolError, match="no take or seed"):
        srv.score_from_take("take-nope")


def test_a_seed_somebody_played_becomes_a_score_at_the_fields_tempo(home, monkeypatch):
    keys = [m for i, n in enumerate((60, 63, 67)) for m in ((1.0 + i * 0.75, mido.Message("note_on", note=n, velocity=90)), (1.4 + i * 0.75, mido.Message("note_off", note=n)))]
    connect(monkeypatch, srv, VirtualField(clock_bpm=80, player=keys))
    seed = srv.capture_seed(wait_seconds=4, silence_seconds=1.0, wait=True)
    out = srv.score_from_take(seed["id"], grid=0.25)
    assert out["played_by"] == "the player" and out["score"]["tempo"] == pytest.approx(80, abs=0.2)
    assert [(n["start"], n["pitch"]) for n in out["score"]["notes"]] == [(0.0, "C4"), (1.0, "D#4"), (2.0, "G4")]


def test_a_seed_without_a_key_press_says_so(home, monkeypatch):
    connect(monkeypatch, srv, VirtualField(player=[(1.0, mido.Message("control_change", control=1, value=5))]))
    seed = srv.capture_seed(wait_seconds=4, silence_seconds=1.0, wait=True)
    with pytest.raises(ToolError, match="no key was pressed"):
        srv.score_from_take(seed["id"])


def test_drums_come_back_as_key_numbers(home, monkeypatch):
    connect(monkeypatch, srv, VirtualField(sequencer=arpeggio(0.25), clock_bpm=120))
    srv.select_sound("drum", 1)
    out = srv.run_sequencer([["BD", "SN"]], beats=2, tempo=120)
    assert [n["pitch"] for n in out["score"]["notes"]] == [53, 55, 53, 55] and out["analysis"]["hits_heard"] == 4


@needs_field
def test_a_sequencer_switched_on_by_hand_is_caught_on_the_real_field():
    out = srv.run_sequencer([UP], beats=4)
    if "score" not in out and "caught" not in out:
        pytest.skip("no sequencer is switched on: " + out["hint"])
    print(out["caught"], [(n["start"], n["pitch"]) for n in out.get("score", {}).get("notes", [])][:16])
    assert out["caught"]["notes"] >= 1 and out["analysis"]["played_by_the_field"]["notes"] == out["caught"]["notes"]


# --------------------------------------------------------------------------- guide, steps and catalogue

def test_guide_covers_every_sequencer_and_the_human_only_steps():
    g = SQ.SEQUENCER_GUIDE.lower()
    for name in SEVEN:
        assert name in g, name
    words = len(SQ.SEQUENCER_GUIDE.split())
    assert 500 <= words <= 900, words
    # the human-only gestures with the pointer to human_steps, the two tools, and what does not work
    for phrase in ("human_steps", "enable_sequencer", "run_sequencer", "score_from_take", "never stored", "sync mode", "beat match", "song position", "record_to_tape", "capture_seed", "played_by_the_field"):
        assert phrase in g, phrase
    assert "recipes" in g and "hold lit" in g


def test_human_steps_give_exact_key_presses():
    required = {"select_sequencer", "enable_sequencer", "disable_sequencer", "sequencer_parameters", "arpeggio_setup",
                "endless_setup", "finger_setup", "hold_setup", "pattern_setup", "sketch_setup", "tombola_setup", "sync_mode"}
    assert required <= set(SQ.HUMAN_STEPS)
    for k, v in SQ.HUMAN_STEPS.items():
        assert isinstance(v, str) and len(v) > 60, k
        assert "%" not in v, f"{k}: human_steps in server.py formats entries with %d, a stray % would break it"
    assert "shift" in SQ.HUMAN_STEPS["select_sequencer"] and "sequencer key" in SQ.HUMAN_STEPS["select_sequencer"]
    assert "blue encoder" in SQ.HUMAN_STEPS["select_sequencer"] and "tap the blue encoder" in SQ.HUMAN_STEPS["enable_sequencer"]
    assert "toggles" in SQ.HUMAN_STEPS["disable_sequencer"]
    assert "orange" in SQ.HUMAN_STEPS["hold_setup"] and "clear" in SQ.HUMAN_STEPS["hold_setup"]
    assert "ochre" in SQ.HUMAN_STEPS["sync_mode"] and "beat match for the bridge" in SQ.HUMAN_STEPS["sync_mode"]
    assert "hold shift and play them" in SQ.HUMAN_STEPS["endless_setup"] and "never stored" in SQ.HUMAN_STEPS["endless_setup"], "the bridge cannot enter steps"
    # every setup entry names the sequencer in capitals as the browser shows it and all four encoder colours
    for name in SEVEN:
        step = SQ.HUMAN_STEPS[f"{name}_setup"]
        assert name.upper() in step
        for colour in ("blue", "ochre", "gray", "orange"):
            assert colour in step.lower(), (name, colour)


def test_catalog_is_structured_and_serialisable():
    cat = SQ.sequencer_catalog()
    assert [s["name"] for s in cat] == list(SEVEN)
    for s in cat:
        assert list(s["encoders"]) == ["blue", "ochre", "gray", "orange"], s["name"]
        assert all(s["encoders"].values()), s["name"]
        assert s["shift"] is None or list(s["shift"]) == ["blue", "ochre", "gray", "orange"]
        assert s["drives_by"] and s["midi_evidence"] and s["manual_page"] in range(47, 52)
        assert s["midi_driveable"] == {"pattern": "runs by itself", "sketch": "sound only"}.get(s["name"], "verified"), s["name"]
        assert "2026-12-22" in s["midi_evidence"], "each was tried on the real Field"
    by = {s["name"]: s for s in cat}
    assert by["hold"]["shift"] is None and by["hold"]["encoders"]["blue"] == "break point"
    assert by["arpeggio"]["encoders"] == {"blue": "note value", "ochre": "trigger mode", "gray": "trigger pattern", "orange": "hold"}
    assert by["arpeggio"]["shift"]["orange"] == "swing" and by["endless"]["shift"]["ochre"] is None
    assert by["tombola"]["encoders"]["ochre"].startswith("heaviness") and by["tombola"]["shift"]["blue"] == "manual mode"
    assert by["sketch"]["shift"]["orange"] == "hold" and by["pattern"]["shift"]["ochre"] == "offset notes"
    json.dumps(cat)
    # copies: a caller cannot corrupt the module data
    cat[0]["encoders"]["blue"] = "x"
    assert SQ.sequencer_catalog()[0]["encoders"]["blue"] == "note value"


def test_held_chords_score_is_a_valid_score_for_record_to_tape():
    s = SQ.held_chords_score([UP, ["A3", "C4", "E4"]], beats=4, tempo=96, gap_beats=0.5)
    assert isinstance(s, Score) and s.tempo == 96 and s.send_clock
    assert [n.start for n in s.notes] == [0, 0, 0, 4, 4, 4] and all(n.duration == 3.5 for n in s.notes), "let go half a beat before the next"
    assert max_polyphony(s) == 3 and validate(s, Config()) == [] and s.end_beat() == 8
    for bad in ({"chords": []}, {"chords": [[]]}, {"chords": [[60]], "beats": 0}):
        with pytest.raises(ValueError):
            SQ.held_chords_score(**bad)
