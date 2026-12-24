"""Recording to tape without anybody at the Field, which takes firmware 1.7.6: on the software Field, whose tape behaves as the
real one was measured (virtual_field._Tape), and on the real one when its tape may be recorded on."""
import os
import shutil
import time

import numpy as np
import pytest
import soundfile as sf
from mcp import Client
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ElicitResult
from scipy.signal import correlate

from op_bridge import analysis as an, server as srv, session
from op_bridge.device import CC, Field
from op_bridge.score import Score
from op_bridge.session import Config, Constraints, read_state
from tests.conftest import needs_field
from tests.virtual_field import LATENCY, SR, VirtualField, connect

LINE = {"tempo": 80, "tail_seconds": 0.4, "notes": [{"start": i, "duration": 0.8, "pitch": p} for i, p in enumerate(["C3", "G3", "A#3", "C4"])]}
BEAT = {"tempo": 80, "patterns": {"A": {"BD": "x.......x.......", "SN": "....x.......x..."}}}
RECORD, PLAY, STOP, START, NEXT = (CC[k] for k in ("tape_record", "tape_play", "tape_stop", "tape_start", "tape_next_bar"))


@pytest.fixture
def home(tmp_path, monkeypatch):
    d = tmp_path / "home"; d.mkdir()
    monkeypatch.setenv("OP_BRIDGE_HOME", str(d))
    for module in (session, srv):
        monkeypatch.setattr(module, "HOME", str(d))
    return str(d)


def _field(monkeypatch, **kw):
    return connect(monkeypatch, srv, VirtualField(**{"firmware": "1.7.6", "clock_bpm": 80, **kw}))


def _transport(f):
    return [n for n, _ in f.ccs() if n in (RECORD, PLAY, STOP, START, NEXT)]


def _wav(home, silence=0.0):
    """A voice of 1.2 s, in a file that is silent for so many seconds before it."""
    level = np.repeat(np.random.default_rng(1).uniform(0.05, 0.4, 12), SR // 10)
    path = os.path.join(home, f"voice-{silence:g}.wav")
    sf.write(path, np.concatenate([np.zeros(int(silence * SR)), level * np.sin(2 * np.pi * 300 * np.arange(len(level)) / SR)]).astype(np.float32), SR)
    return path


def _lies_at(clip, wav):
    """Where on the tape a clip has the first sample of a file, in seconds."""
    _, _, place, there = clip
    sent = sf.read(wav, always_2d=True)[0][:, 0]
    return place + float(np.argmax(np.abs(correlate(there[:, 0], sent, mode="valid", method="fft")))) / SR


def _when_sent(monkeypatch, f, is_it, nth, do):
    """Do something as soon as the bridge has sent the nth message of a kind."""
    send, sent = f.send, []

    def watched(msg):
        send(msg)
        if is_it(msg):
            sent.append(msg)
            if len(sent) == nth:
                do()
    monkeypatch.setattr(f, "send", watched)


def _cancel():
    srv.JOBS.cancel(srv.JOBS.running()[0].id)


def _ended(started):
    """What job_status says of a job once it has ended."""
    while (done := srv.job_status(started["job_id"]))["status"] in ("running", "cancelling"):
        time.sleep(0.01)
    return done


def _begins(clip, near):
    """Where on the tape, in seconds, a recorded clip has the onset next to `near`."""
    _, _, place, audio = clip
    late = an.onset_offset_ms(np.concatenate([np.zeros(SR // 5), audio.mean(axis=1)]), SR, SR // 5 + int((near - place) * SR), 60, 60)
    return near + late / 1000


# --------------------------------------------------------------------------- a part

def test_a_part_goes_onto_the_tape_with_nobody_at_the_field(home, monkeypatch):
    f = _field(monkeypatch)
    out = srv.record_to_tape(LINE, bar=3)
    assert out["recorded"] and out["tape_track"] == 1 and out["bar"] == 3 and "armed_by_hand" not in out and "tempo_changed" not in out
    look, bar_3 = [STOP, START], [STOP, START, NEXT, NEXT]
    assert _transport(f) == look + [*bar_3, PLAY, STOP] + [*bar_3, RECORD, STOP] + [*bar_3, PLAY, STOP], "which track, is it free there, the recording, is it there"
    assert out["on_tape"]["found"] and out["on_tape"]["match"] > 0.95 and out["on_tape"]["late_ms"] == pytest.approx(-4, abs=1) and "track_not_seen" not in out
    assert out["analysis"]["notes_heard"] == 4 and not f.sent("clock") and CC["tempo"] not in [n for n, _ in f.ccs()]
    assert _begins(f.tape.clips[0], 6.0) == pytest.approx(6.0 + LATENCY, abs=0.003), "beat 0 is where bar 3 begins, two bars of three seconds in"
    assert {k: srv.get_take(out["take_id"])[k] for k in ("kind", "tape_track", "bar")} == {"kind": "tape", "tape_track": 1, "bar": 3}


def test_parts_recorded_one_after_another_lie_on_the_same_beats(home, monkeypatch):
    """The Field says at once that its tape runs, but the tape waits for the next tick of the clock, up to 31 ms."""
    f = _field(monkeypatch)
    for track in (1, 2, 3, 4):
        f.track = track
        out = srv.record_to_tape(LINE, track=track)
        assert out["on_tape"]["found"] and out["analysis"]["notes_heard"] == 4, "also while the earlier parts play along"
        assert ("tape_played_along" in out["analysis"]) == (track > 1)
    starts = [[_begins(clip, beat * 0.75 + LATENCY) for beat in range(4)] for clip in f.tape.clips]
    assert [clip[1] for clip in f.tape.clips] == [1, 2, 3, 4] and np.ptp(starts, axis=0).max() < 0.0015


def test_another_track_than_the_parts_is_noticed_before_anything_is_recorded(home, monkeypatch):
    f = _field(monkeypatch, track=2)
    assert srv.get_status()["field"]["tape_track"] == 2, "told by the noise on its channels, with nothing playing"
    out = srv.record_to_tape(LINE, track=3)
    assert not out["recorded"] and "track 2 is selected" in out["hint"] and "press tape, then T3" in out["hint"] and _transport(f) == [] and not f.sent("note_on")
    assert srv.record_to_tape(LINE)["tape_track"] == 2, "without a track it goes to the selected one"


def test_a_tape_that_runs_does_not_hide_that_another_track_is_selected(home, monkeypatch):
    """Which track is selected only shows while the tape stands, so the bridge stops it and looks again."""
    f = _field(monkeypatch, track=1, takes={2: (43, 0.5)})
    assert srv.get_status()["field"]["tape_track"] is None
    f.takes = {}                                        # the older takes of the software Field do not stop with its tape
    monkeypatch.setattr(srv, "_reel", lambda cfg: srv.Reel())
    with pytest.raises(ToolError, match="track 1 is selected, and this is for track 3.*Nothing was recorded"):
        srv.record_to_tape(LINE, track=3)
    assert not f.tape.clips and RECORD not in _transport(f)


def test_what_usb_audio_in_stereo_hides_is_said(home, monkeypatch):
    """All tracks come back on one pair then, so what plays there may be an overdub's backing as well as an earlier take in its way."""
    f = _field(monkeypatch, stereo=True)
    with pytest.raises(ToolError, match="nothing tells which track is selected.*10 channels.*Nothing was recorded"):
        srv.record_to_tape(LINE, track=3)
    out = srv.record_to_tape(LINE)
    assert out["recorded"] and out["tape_track"] is None and out["on_tape"]["found"], "for whatever is selected it goes ahead, and nothing played there before"
    assert "USB audio is set to stereo" in out["track_not_seen"] and "10 channels" in out["track_not_seen"] == srv.get_take(out["take_id"])["track_not_seen"]
    f.tape.records = False                              # what is on the tape would answer for a take that never got there
    for again in (srv.record_to_tape({**LINE, "notes": [{"start": 0.5, "duration": 0.4, "pitch": "E4", "velocity": 30}]}), srv.stream_to_tape(wav_path=_wav(home))):
        assert again["on_tape"]["found"] is None and "something already played there, and USB audio in stereo" in again["on_tape"]["hint"] and "track_not_seen" in again


def test_a_part_is_not_added_to_an_earlier_take_unless_somebody_wants_that(home, monkeypatch):
    f = _field(monkeypatch)
    srv.record_to_tape(LINE, bar=2)
    with pytest.raises(ToolError, match=r"track 1 already plays something where the part begins \(bar 2\).*Nothing was recorded.*layer=true"):
        srv.record_to_tape(LINE, bar=2)
    with pytest.raises(ToolError, match="already plays something"):
        srv.record_to_tape({**LINE, "tempo": 100}, bar=2)
    assert f.clock_bpm == read_state()["tempo_bpm"] == 80, "the takes on the tape are in the bars of that tempo"
    assert len(f.tape.clips) == 1 and srv.record_to_tape(LINE, bar=5)["on_tape"]["found"], "farther along the tape is free"
    out = srv.record_to_tape(LINE, bar=2, layer=True)
    assert len(f.tape.clips) == 3 and out["on_tape"]["found"] is None and "does not tell" in out["on_tape"]["hint"], "what was there before would be found as well"


@pytest.mark.parametrize("tool", ["record_to_tape", "stream_to_tape"])
@pytest.mark.parametrize("control, nth", [(STOP, 1), (PLAY, 1), (START, 3)], ids=["while it sees which track is selected", "while it listens", "while it winds for the take"])
def test_a_cancel_before_anything_is_recorded_leaves_nothing(home, monkeypatch, tool, control, nth):
    f = _field(monkeypatch)
    _when_sent(monkeypatch, f, lambda m: m.type == "control_change" and m.control == control, nth, _cancel)
    part = {"score": {**LINE, "tempo": 100}} if tool == "record_to_tape" else {"wav_path": _wav(home)}
    done = _ended(getattr(srv, tool)(**part, bar=3, wait=False))
    assert (done["status"], done["error"]) == ("cancelled", "cancelled. Nothing was recorded")
    assert RECORD not in _transport(f) and not f.tape.clips and not f.sent("note_on") and f.clock_bpm == read_state()["tempo_bpm"] == 80
    if control == PLAY:
        play, stop = [at for at, m in f.log if m.type == "control_change" and m.control in (PLAY, STOP)][2:4]
        assert stop - play < 0.5, "it does not listen to the end first"


@pytest.mark.parametrize("firmware, said", [
    ("1.7.6", "Up to 3 s of the part are on the tape from bar 1 on: have the human undo that (human_steps tape_undo) before you record there again. The Field was at 80 BPM and is at 100 now"),
    ("1.7.3", "The human had set the tape to record, so what was played up to here may be on it: have them look before they undo anything (human_steps tape_undo)")])
def test_what_an_interrupted_recording_leaves_on_the_tape_is_said(home, monkeypatch, firmware, said):
    def unplugged():
        raise OSError("the port is gone")
    long = {"tempo": 100, "notes": [{"start": i, "duration": 0.8, "pitch": "C3"} for i in range(40)]}
    f = _field(monkeypatch, firmware=firmware)
    _when_sent(monkeypatch, f, lambda m: m.type == "note_on", 5, _cancel)          # the human has heard enough
    done = _ended(srv.record_to_tape(long, wait=False))
    assert (done["status"], done["error"]) == ("cancelled", f"cancelled. {said}") and _transport(f)[-1] == STOP
    assert not f.tape or len(f.tape.clips) == 1 and f.tape.began is None, "and it stands still"
    f = _field(monkeypatch, firmware=firmware)
    _when_sent(monkeypatch, f, lambda m: m.type == "note_on", 5, unplugged)
    with pytest.raises(ToolError) as e:
        srv.record_to_tape(long, wait=True)
    assert str(e.value) == f"RuntimeError: the port is gone. {said}", "an error leaves as much"


def test_a_recording_the_human_started_is_guarded_from_the_first_sound_on(home, monkeypatch):
    f = _field(monkeypatch, firmware="1.7.3")
    _when_sent(monkeypatch, f, lambda m: m.type == "clock", 1, _cancel)
    done = _ended(srv.record_to_tape({**LINE, "notes": [{"start": 8, "duration": 1, "pitch": "C3"}]}, wait=False))
    assert done["error"] == "cancelled. Nothing was recorded" and not f.sent("note_on"), "an armed tape waits for the first note"
    streams = f.duplex_recorder
    monkeypatch.setattr(f, "duplex_recorder", lambda *a, **kw: _cancel() or streams(*a, **kw))
    done = _ended(srv.stream_to_tape(wav_path=_wav(home), start="now", wait=False))
    assert done["status"] == "cancelled" and "may be on it: have them look before they undo" in done["error"]


def test_a_tape_that_does_not_start_leaves_open_whether_it_recorded(home, monkeypatch):
    """An undo would take off the last good take if it did not."""
    f = _field(monkeypatch)
    srv.record_to_tape(LINE)
    told = f.tape.told
    monkeypatch.setattr(f.tape, "told", lambda cc, now: told(cc, now) if cc != RECORD else None)
    for call in (lambda: srv.record_to_tape({**LINE, "tempo": 100}, bar=9), lambda: srv.stream_to_tape(wav_path=_wav(home), bar=9)):
        with pytest.raises(ToolError, match="the tape did not start.*Nobody knows whether something was recorded: have the human look at the tape before they undo anything$"):
            call()
    assert len(f.tape.clips) == 1 and f.clock_bpm == 80


def test_a_recording_is_reported_also_when_the_tape_cannot_be_played_back(home, monkeypatch):
    """Whoever believes that it failed records it a second time, on top of the first."""
    f = _field(monkeypatch)
    monkeypatch.setattr(srv.T, "check_take", lambda *a: (_ for _ in ()).throw(RuntimeError("the tape did not start")))
    out = srv.record_to_tape(LINE)
    assert out["recorded"] and out["on_tape"]["found"] is None and "The part was recorded" in out["on_tape"]["hint"] and len(f.tape.clips) == 1 and srv.list_takes()["total"] == 1


def test_a_field_that_is_busy_is_not_taken_for_an_old_one(home, monkeypatch):
    f = _field(monkeypatch)
    assert srv._device_lock.acquire()
    try:
        with pytest.raises(ToolError, match="the Field is busy"):
            srv.record_to_tape(LINE)
    finally:
        srv._device_lock.release()
    assert _transport(f) == [] and not f.sent("note_on"), "it was not played without being recorded"


def test_a_take_that_did_not_get_onto_the_tape_is_reported(home, monkeypatch):
    f = _field(monkeypatch, tape_records=False)
    out = srv.record_to_tape(LINE)
    assert out["recorded"] and not out["on_tape"]["found"] and "not what was heard" in out["on_tape"]["hint"] and f.tape.began is None


def test_the_tape_is_listened_to_where_the_part_begins(home, monkeypatch):
    f = _field(monkeypatch)
    late = {**LINE, "notes": [{**n, "start": n["start"] + 9} for n in LINE["notes"]]}
    out = srv.record_to_tape(late, bar=2)
    assert out["on_tape"]["found"] and _transport(f).count(NEXT) == 3 + 1 + 3, "two bars of rest are skipped, before and after"
    slow = {"tempo": 44, "tail_seconds": 0.4, "notes": [{"start": 3, "duration": 0.9, "pitch": "C3"}]}
    assert srv.record_to_tape(slow)["on_tape"]["found"], "also when the part begins four seconds into its bar"
    with pytest.raises(ToolError, match="already plays something"):
        srv.record_to_tape(slow)


def test_a_part_is_not_called_missing_when_the_tape_cannot_tell(home, monkeypatch):
    """Whoever reads that it is missing records it a second time, on top of the first."""
    _field(monkeypatch)
    hit = {"tempo": 80, "tail_seconds": 0.4, "notes": [{"start": 0, "duration": 0.2, "pitch": "C3"}]}
    assert srv.record_to_tape(hit)["on_tape"]["found"], "one hit on the first beat, which the tape plays 4 ms early"
    for bar, part in ((5, {**hit, "tail_seconds": 0}), (9, {**hit, "notes": [], "length_beats": 4})):
        out = srv.record_to_tape(part, bar=bar)["on_tape"]
        assert out["found"] is None and "silent" in out["hint"] and "shorter than a quarter of a second" in out["hint"]


def test_the_tapes_bars_follow_the_scores_tempo(home, monkeypatch):
    f = _field(monkeypatch)
    out = srv.record_to_tape({**LINE, "tempo": 97.4}, bar=2)
    assert "was at 80 BPM and is at 97 now" in out["tempo_changed"] and out["on_tape"]["found"] and srv.get_take(out["take_id"])["score"]["tempo"] == 97, "MIDI reaches whole BPM only"
    assert _begins(f.tape.clips[0], 240 / 97) == pytest.approx(240 / 97 + LATENCY, abs=0.003)
    f.clock_bpm = 97.3                                  # the human has turned the encoder a little
    with pytest.raises(ToolError, match="already plays something.*The Field was at 97.3 BPM and is at 97 now"):
        srv.record_to_tape({**LINE, "tempo": 120}, bar=3)


def test_a_tempo_next_to_the_fields_gives_way_to_it(home, monkeypatch):
    """A score made of a caught take carries the tempo as it was measured, and the bars of the tape are the Field's."""
    f = _field(monkeypatch)
    far = {**LINE, "tempo": 80.29, "notes": [*LINE["notes"], {"start": 40, "duration": 0.8, "pitch": "C3"}]}
    out = srv.record_to_tape(far, wait=True)
    assert "tempo_changed" not in out and srv.get_take(out["take_id"])["score"]["tempo"] == 80
    assert _begins(f.tape.clips[0], 30.0) == pytest.approx(30.0 + LATENCY, abs=0.003)


def test_a_part_that_does_not_fit_on_the_tape_is_refused(home, monkeypatch):
    f = _field(monkeypatch)
    out = srv.record_to_tape(LINE, bar=120)
    assert not out["recorded"] and "the tape at 360 s" in out["problems"][0] and _transport(f) == []
    Config(mode="guided", constraints=Constraints(allow_tempo_change=False)).save()
    out = srv.record_to_tape({**LINE, "tempo": 100, "send_clock": False})
    assert not out["recorded"] and "write it at 80, or ask them to change it" in out["problems"][0] and _transport(f) == [], "it would not follow the bars of the tape"


@pytest.mark.parametrize("why, kw, guided", [("1.7.3", {"firmware": "1.7.3"}, None), ("sends no MIDI clock", {"clock_bpm": None}, None), ("transport is reserved", {}, {"allow_transport": False})])
def test_where_the_bridge_cannot_record_the_human_arms_the_tape(home, monkeypatch, why, kw, guided):
    f = _field(monkeypatch, **kw)
    if guided:
        Config(mode="guided", constraints=Constraints(**guided)).save()
    out = srv.record_to_tape({**LINE, "send_clock": False}, bar=4)
    assert out["recorded"] and why in out["armed_by_hand"] and "not at bar 4" in out["armed_by_hand"] and "on_tape" not in out
    assert _transport(f) == [STOP] and CC["tempo"] not in [n for n, _ in f.ccs()], "nothing that would cancel the arm"


# --------------------------------------------------------------------------- the other tools that record

def test_drums_and_parts_of_an_arrangement_go_the_same_way(home, monkeypatch):
    f = _field(monkeypatch)
    out = srv.play_drums(BEAT, kit_slot=2, to_tape=True, bar=2)
    assert out["to_tape"] and out["on_tape"]["found"] and out["analysis"]["hits_heard"] == 4 and out["bar"] == 2 and "not_loaded" not in out
    song = {"tempo": 80, "nodes": {"A": {"type": "section", "bars": 1}, "keys": {"type": "part", "track": 2, "sound": {"kind": "synth", "slot": 3},
            "clips": {"A": {"chords": [{"notes": ["C3", "E3"], "beats": 4}]}}}}, "order": ["A"]}
    assert "for track 2" in srv.play_arrangement_part(song, "keys", to_tape=True)["hint"]
    f.track = 2
    out = srv.play_arrangement_part(song, "keys", to_tape=True, bar=2)
    assert out["on_tape"]["found"] and out["tape_track"] == 2 and [n for n in f.sent("program_change")][-1].program == 2, "its sound is loaded first"


def test_audio_from_the_mac_is_recorded_from_a_bar_on(home, monkeypatch):
    f, wav = _field(monkeypatch), _wav(home)
    out = srv.stream_to_tape(wav_path=wav, bar=2)
    assert out["on_tape"]["found"] and out["tape_track"] == 1 and "started_by_hand" not in out and "hint" not in out["analysis"]
    assert out["starts_on_tape_at_s"] == 3.0 == pytest.approx(_lies_at(f.tape.clips[0], wav), abs=0.001), "its first sample is on the bar"
    assert out["input"]["delay_ms"] == pytest.approx(200, abs=2) and out["analysis"]["live_usb_channels"] == [1, 2], "the track itself is silent meanwhile"
    with pytest.raises(ToolError, match="already plays something"):
        srv.stream_to_tape(wav_path=wav, bar=2)
    assert "the tape at 360 s" in srv.stream_to_tape(wav_path=wav, bar=200)["problems"][0]
    late = srv.stream_to_tape(wav_path=wav, bar=5, tempo=120)
    assert late["starts_on_tape_at_s"] == 12.0, "the bars are those of the Field's tempo, whatever is asked for"
    stem = _wav(home, silence=7.0)
    assert srv.stream_to_tape(wav_path=stem, bar=7, wait=True)["on_tape"]["found"], "a voice cut out of a song comes in late"
    with pytest.raises(ToolError, match=r"already plays something where the part begins \(bar 9\)"):
        srv.stream_to_tape(wav_path=stem, bar=7, wait=True)
    old = _field(monkeypatch, firmware="1.7.3")
    assert "1.7.3" in srv.stream_to_tape(wav_path=wav)["started_by_hand"] and _transport(old) == [STOP]


def test_the_stems_of_a_song_lie_together_on_the_tape_in_stereo(home, monkeypatch):
    """Four passes, and yet one song: each begins on the same bar to the millisecond, with its own left and right side."""
    f, rng = _field(monkeypatch), np.random.default_rng(2)
    f.clock_bpm = 109.0
    for track in (1, 2):
        stem = os.path.join(home, f"stem-{track}.wav")
        t = np.arange(3 * SR) / SR
        level = np.repeat(rng.uniform(0.05, 0.4, (30, 2)), SR // 10, axis=0)
        sf.write(stem, (level * np.stack([np.sin(2 * np.pi * 220 * track * t), np.sin(2 * np.pi * 330 * track * t)], axis=1)).astype(np.float32), SR)
        f.track = track
        out = srv.stream_to_tape(wav_path=stem, bar=2, track=track)
        made, on, place, clip = f.tape.clips[-1]
        assert out["on_tape"]["found"] and on == track and _lies_at(f.tape.clips[-1], stem) == pytest.approx(240 / 109, abs=0.001)
        sent, first = sf.read(stem)[0], round((240 / 109 - place) * SR)
        for side in (0, 1):
            there = clip[first - 60: first + len(sent) + 60]
            fit = [max(np.abs(correlate(there[:, side], sent[:, other], mode="valid", method="fft"))) / np.sqrt((sent[:, other] ** 2).sum() * (there[:, side] ** 2).sum()) for other in (0, 1)]
            assert fit[side] > 0.99 and fit[1 - side] < 0.3, "left is left and right is right"


def test_nothing_is_recorded_when_the_field_does_not_hear_the_mac(home, monkeypatch):
    """A minute of silence on the tape would be found out only by listening."""
    f = _field(monkeypatch, input_on=False)
    with pytest.raises(ToolError, match="does not hear the Mac: its input is off, or not on usb audio. Nothing was recorded"):
        srv.stream_to_tape(wav_path=_wav(home), bar=2)
    assert not f.tape.clips and RECORD not in _transport(f) and _transport(f)[-1] == STOP


@pytest.mark.skipif(shutil.which("say") is None, reason="macOS speech is not available here")
def test_words_are_spoken_onto_the_tape(home, monkeypatch):
    f, words = _field(monkeypatch), {"lines": [{"beat": 10, "text": "hello there"}], "tempo": 80, "to_tape": True, "bar": 2}
    out = srv.speak_through_vocoder(**words)
    assert out["spoken"] and out["on_tape"]["found"] and out["on_tape"]["match"] > 0.95 and len(f.tape.clips) == 1
    with pytest.raises(ToolError, match=r"already plays something where the part begins \(bar 4\)"):
        srv.speak_through_vocoder(**words)              # the chords are held from the first beat on, and silent until the words


@pytest.mark.anyio
async def test_the_form_asks_for_the_track_and_only_when_another_is_selected(home, monkeypatch):
    f, asked = _field(monkeypatch, track=1), []

    async def answer(context, params):
        asked.append(params.message)
        f.track = 2                                     # the human selects it and confirms
        return ElicitResult(action="accept", content={"ready": True})
    async with Client(srv._server, elicitation_callback=answer) as c:
        out = (await c.call_tool("record_to_tape", {"score": LINE, "track": 1})).structured_content
        assert out["recorded"] and asked == []
        out = (await c.call_tool("record_to_tape", {"score": LINE, "track": 2})).structured_content
        assert out["recorded"] and out["tape_track"] == 2 and len(asked) == 1 and "press tape, then T2" in asked[0] and "arm" not in asked[0]


@pytest.mark.anyio
async def test_nobody_is_asked_for_a_take_that_cannot_go_ahead(home, monkeypatch):
    asked, wav = [], _wav(home)
    _field(monkeypatch, track=1)

    async def answer(context, params):
        asked.append(params.message)
        return ElicitResult(action="accept", content={"ready": True})
    async with Client(srv._server, elicitation_callback=answer) as c:
        for tool, args in (("record_to_tape", {"score": LINE, "track": 2}), ("stream_to_tape", {"wav_path": wav})):
            assert "the tape at 360 s" in (await c.call_tool(tool, {**args, "bar": 200})).structured_content["problems"][0]
        assert srv._device_lock.acquire()
        busy = await c.call_tool("stream_to_tape", {"wav_path": wav})
        srv._device_lock.release()
        assert busy.is_error and "the Field is busy" in busy.content[0].text
        Config(mode="guided", constraints=Constraints(allow_tempo_change=False)).save()
        out = (await c.call_tool("play_drums", {"pattern": {**BEAT, "tempo": 100}, "to_tape": True, "track": 2})).structured_content
        assert "write it at 80, or ask them to change it" in out["problems"][0] and asked == []


# --------------------------------------------------------------------------- the real tape

@needs_field
@pytest.mark.skipif(not os.environ.get("OP_BRIDGE_SPARE_TAPE"), reason="records on the loaded tape: load one that may be recorded on and set OP_BRIDGE_SPARE_TAPE=1")
def test_two_takes_on_the_real_tape_lie_on_the_same_beats():
    """The same hits twice, the second time an eighth later, on one track: on the tape they have to be an eighth apart."""
    if srv._reel(Config.load()).by_hand:
        pytest.skip(srv._reel(Config.load()).by_hand)
    hits = [{"start": beat, "duration": 0.1, "pitch": 57} for beat in range(4)]

    def beat(cells, bar, **kw):
        return srv.play_drums({"tempo": 120, "steps_per_bar": 8, "kit_map": {"X": 57}, "patterns": {"A": {"X": cells}}}, kit_slot=4, to_tape=True, bar=bar, wait=True, **kw)
    for bar in range(100, 170, 2):                          # what earlier runs have left there is not recorded over
        try:
            first = beat("x.x.x.x.", bar)
            break
        except ToolError as e:
            assert "already plays something" in str(e), e
    assert first["on_tape"]["match"] > 0.8, first
    with pytest.raises(ToolError, match="already plays something.*layer=true"):
        beat(".x.x.x.x", bar)
    assert beat(".x.x.x.x", bar, layer=True)["on_tape"]["found"] is None
    spb = Score(tempo=120, notes=hits).spb
    with Field(channel=Config.load().midi_channel - 1) as f:
        f.wind(bar)
        with f.ear() as ear, f.recorder() as rec:
            began = f.roll(ear)
            at = rec.mark("tape") + int((began - srv.time.perf_counter()) * rec.samplerate)
            srv.time.sleep(2.2)
            f.cc("tape_stop", 127)
        r = rec.stop()
    late = [an.onset_offset_ms(r.mono, r.samplerate, at + int(k * spb / 2 * r.samplerate), 60, 60) for k in range(8)]
    print("ms from the eighths:", late)
    assert None not in late and abs(np.mean(late[::2]) - np.mean(late[1::2])) < 2.0
