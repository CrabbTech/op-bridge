"""What the bridge takes in from the Field: somebody playing it (capture_seed) and its whole tape (backup_tape), on the
software Field, whose player and tape do what the test says."""
import os
import time

import mido
import pytest
import soundfile as sf

from op_bridge import server as srv, session
from tests.virtual_field import VirtualField, connect

M = mido.Message


@pytest.fixture
def home(tmp_path, monkeypatch):
    d = tmp_path / "home"
    d.mkdir()
    monkeypatch.setenv("OP_BRIDGE_HOME", str(d))
    monkeypatch.setattr(session, "HOME", str(d))
    monkeypatch.setattr(srv, "HOME", str(d))
    return str(d)


def _press(at, note, seconds, channel=0):
    return [(at, M("note_on", note=note, velocity=90, channel=channel)), (at + seconds, M("note_off", note=note, channel=channel))]


def _plays(*messages):
    return VirtualField(player=sorted((m for group in messages for m in group), key=lambda m: m[0]))


def test_what_somebody_plays_becomes_notes_chords_and_knob_moves(home, monkeypatch):
    chords = [[60, 64, 67], [57, 60, 64], [65, 69, 72], [67, 71, 74]] * 2
    playing = [_press(1.0 + i * 0.5, n, 0.4) for i, chord in enumerate(chords) for n in chord]
    connect(monkeypatch, srv, _plays(*playing, [(2.2, M("control_change", control=46, value=70))]))
    seed = srv.capture_seed(wait=True)
    assert seed["captured"] and seed["note_count"] == 24 and seed["progression"] == ["C", "Am", "F", "G"] * 2
    assert all(n["duration"] == pytest.approx(0.4, abs=0.02) for n in seed["notes"]) and [k["value"] for k in seed["knob_moves"]] == [70]
    assert seed["key_guesses"][0]["key"] == "C major" and seed["tempo_guess"]["bpm"] == pytest.approx(120, abs=2)
    kept = srv.get_take(seed["id"])                 # a seed is read like a take
    assert kept["notes"] == seed["notes"] and sf.info(seed["wav"]).duration > 4 and srv.list_takes(kind="seed")["total"] == 1


def test_seeds_are_listed_as_a_kind_of_take_and_read_like_one(home):
    """What list_seeds and get_seed did, now that list_takes and get_take do it: no device is needed to read what was kept."""
    from mcp.server.mcpserver.exceptions import ToolError
    d = os.path.join(session.session_dir(session.Config.load().current_session), "seeds")
    guesses = [{"key": "C major"}, {"key": "A minor"}, {"key": "G major"}]
    for n in range(3):
        path = os.path.join(d, f"seed-{n}.json")
        session.write_json(path, {"id": f"seed-{n}", "captured": True, "progression": ["C", "F"], "key_guesses": guesses, "tempo_guess": {"bpm": 96 + n}, "notes": []})
        os.utime(path, (1_000 + n, 1_000 + n))
    listed = srv.list_takes(kind="seed", limit=2)
    assert listed["total"] == 3 and [s["id"] for s in listed["takes"]] == ["seed-1", "seed-2"], "the newest two, the older of them first"
    assert listed["takes"][-1] == {"id": "seed-2", "kind": "seed", "progression": ["C", "F"], "key_guesses": guesses[:2], "tempo_guess": {"bpm": 98}}
    assert srv.list_takes() == {"takes": [], "total": 0}, "a seed is not counted among the takes"
    assert srv.get_take("seed-1")["tempo_guess"] == {"bpm": 97}
    with pytest.raises(ToolError, match="no take or seed 'seed-9'"):
        srv.get_take("seed-9")


@pytest.mark.parametrize("chords, key", [([[60, 64, 67], [57, 60, 64], [65, 69, 72], [67, 71, 74]], "C major"), ([[57, 60, 64], [65, 69, 72], [60, 64, 67], [67, 71, 74]], "A minor"),
                                         ([[62, 65, 69], [67, 71, 74], [60, 64, 67]], "C major"), ([[62, 65, 69], [64, 67, 71], [60, 64, 67], [62, 65, 69]], "D dorian")])
def test_a_progression_is_in_the_key_it_starts_or_ends_on(home, monkeypatch, chords, key):
    connect(monkeypatch, srv, _plays(*[_press(1.0 + i, n, 0.9) for i, chord in enumerate(chords) for n in chord]))
    assert srv.capture_seed(wait=True)["key_guesses"][0]["key"] == key


def test_a_key_struck_again_and_two_channels_keep_their_notes_apart(home, monkeypatch):
    """The Field sends no release when a key is struck again while the arpeggiator holds it, and with its global MIDI channel
    off each mode has a channel of its own."""
    again = [(1.0, M("note_on", note=60, velocity=90)), (1.5, M("note_on", note=60, velocity=80)), (2.0, M("note_off", note=60))]
    connect(monkeypatch, srv, _plays(again, _press(3.0, 62, 1.0), _press(3.5, 62, 1.0, channel=1)))
    notes = srv.capture_seed(wait=True)["notes"]
    assert [(n["pitch"], round(n["duration"], 1), n["velocity"]) for n in notes] == [(60, 0.5, 90), (60, 0.5, 80), (62, 1.0, 90), (62, 1.0, 90)]


def test_listening_that_hears_nothing_says_why_and_keeps_nothing(home, monkeypatch):
    connect(monkeypatch, srv, VirtualField())
    out = srv.capture_seed(wait_seconds=3, wait=True)
    assert out == {"captured": False, "reason": "nothing played within 3 s"} and srv.list_takes(kind="seed") == {"takes": [], "total": 0}
    job = srv.capture_seed(wait_seconds=1e9, wait=False)["job_id"]
    srv.cancel_job(job)
    for _ in range(200):
        if srv.job_status(job)["status"] not in ("running", "cancelling"):
            break
        time.sleep(0.02)
    assert srv.job_status(job)["status"] == "done" and srv.job_status(job)["result"] == {"captured": False, "reason": "cancelled before anything was played"}


def test_a_tape_backup_ends_with_the_tape_and_splits_into_its_tracks(home, monkeypatch):
    field = connect(monkeypatch, srv, VirtualField(takes={1: (48, 0.3), 3: (60, 0.2)}, tape_seconds=7.0))
    out = srv.backup_tape("mine", wait=True)
    assert 10 < out["seconds"] < 13, "seven seconds of tape, and the four of silence that end it"
    assert out["heard_audio"] and out["channels"] == 10 and set(out["stems"]) == {"main", "track1", "track3"}, "an empty track has no file"
    stem, sr = sf.read(out["stems"]["track3"])
    assert stem.shape[1] == 2 and abs(stem[: 7 * sr]).max() > 0.02 and abs(stem[8 * sr:]).max() == 0
    assert os.path.dirname(out["path"]) == os.path.join(home, "sessions", "default", "backups")
    sent = [name for name in ("tape_start", "tape_play", "tape_stop") if (srv.CC[name], 127) in field.ccs()]
    assert sent == ["tape_start", "tape_play", "tape_stop"] and field.ccs()[-1] == (srv.CC["tape_stop"], 127)
    field.log.clear()
    assert srv.backup_tape("start", seconds=2.0, wait=True)["seconds"] == pytest.approx(3.0, abs=0.4), "or after the seconds asked for"
