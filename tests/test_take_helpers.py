"""One way to keep a take, one way to find a session's audio, one CC 80 inverse: the helpers the playing and reading tools
share, checked on real files against a stand-in Field whose takes carry real audio. No test opens the device."""
import contextlib
import os

import numpy as np
import pytest
import soundfile as sf

from mcp.server.mcpserver.exceptions import ToolError

from op_bridge import server as srv, session, speech as SP
from op_bridge.device import Recording, cc_value_to_tempo, tempo_cc_value
from op_bridge.player import TakeResult
from op_bridge.session import Config, session_dir

SR = 44100
SCORE = {"tempo": 100, "notes": [{"start": 0, "duration": 1, "pitch": "D4"}]}
BEAT = {"tempo": 100, "kit_map": {"BD": 53, "SN": 55}, "patterns": {"A": {"BD": "x.......x.......", "SN": "....x.......x..."}}}
ARRANGEMENT = {"tempo": 120, "beats_per_bar": 4,
               "nodes": {"A": {"type": "section", "bars": 1},
                         "keys": {"type": "part", "sound": {"kind": "synth", "slot": 2}, "track": 2, "clips": {"A": {"chords": [{"notes": ["C3", "E3", "G3"], "beats": 4}]}}},
                         "drums": {"type": "part", "sound": {"kind": "drum", "slot": 1}, "track": 1,
                                   "clips": {"A": {"pattern": {"kit_map": {"BD": 53, "CH": 60}, "patterns": {"a": {"BD": "x.......", "CH": "x.x.x.x."}}, "steps_per_bar": 8}}}}},
               "order": ["A"]}


@pytest.fixture
def home(tmp_path, monkeypatch):
    d = tmp_path / "home"
    d.mkdir()
    monkeypatch.setenv("OP_BRIDGE_HOME", str(d))
    monkeypatch.setattr(session, "HOME", str(d))
    monkeypatch.setattr(srv, "HOME", str(d))
    return str(d)


def _tone(path, seconds=1.0, channels=2):
    t = np.arange(int(seconds * SR)) / SR
    x = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    sf.write(path, np.stack([x] * channels, axis=1), SR, subtype="FLOAT")
    return str(path)


class _SentLog:
    """Stands in for the connected Field: remembers what the bridge would send and opens no device."""
    def __init__(self):
        self.sent = []

    def __getattr__(self, name):
        return lambda *a, **k: self.sent.append((name, *a))


@pytest.fixture
def field_with_audio(monkeypatch):
    """A stand-in Field whose every take is one second of a 220 Hz tone on USB channels 1-2 of ten, so saving, the
    spectrogram and the analysis run on real audio; speech is a tone too, so the vocoder needs no `say`."""
    log = _SentLog()
    monkeypatch.setattr(srv, "_field", lambda cfg: contextlib.nullcontext(log))
    t = np.arange(SR) / SR
    audio = np.zeros((SR, 10), np.float32)
    audio[:, 0] = audio[:, 1] = 0.3 * np.sin(2 * np.pi * 220 * t)

    def play(field, score, **kw):
        rec = Recording(audio=audio.copy(), samplerate=SR, marks=[("beat0", 2205)])
        return TakeResult(rec, 2205, len(score.notes), 1.0,
                          analysis={"notes_heard": 1, "peak_db": -10.5, "notes": [{"pitch": "D4", "heard": True}]})
    monkeypatch.setattr(srv, "play_score", play)

    monkeypatch.setattr(SP, "speak", lambda text, voice=None, rate=None: (8000 * audio[: SR // 2, 0]).astype(np.int16))
    return log


def test_every_playing_tool_keeps_a_take_the_same_way(home, field_with_audio):
    results = {"play": srv.play(SCORE, name="keep-play", wait=True),
               "play_drums": srv.play_drums(BEAT, name="keep-drums", wait=True),
               "play_arrangement_part": srv.play_arrangement_part(ARRANGEMENT, "keys", name="keep-arr", wait=True),
               "speak_through_vocoder": srv.speak_through_vocoder("hello there", name="keep-voc", wait=True)}
    d = session_dir(Config.load().current_session)
    for tool, out in results.items():
        tid = out["take_id"]
        assert tid.startswith("keep-"), (tool, out)
        wav, png, record = (os.path.join(d, "takes", tid + ext) for ext in (".wav", ".png", ".json"))
        assert out["wav"] == wav and os.path.isfile(wav) and os.path.isfile(png), tool
        assert out["spectrogram"] == f'view_spectrogram("{tid}")' and out["analysis"]["peak_db"] == -10.5, tool
        j = session.read_json(record)
        assert j["id"] == tid and j["wav"] == wav and "score" in j and j["analysis"]["peak_db"] == -10.5 and j["kind"], tool
        x, sr = sf.read(wav, always_2d=True)
        assert x.shape == (SR, 2) and sr == SR, "the live pair only"
        assert srv.get_take(tid) == j and srv.measure_take(tid)["seconds"] == 1.0 and srv.view_spectrogram(tid).path.name == tid + ".png", tool
    assert session.read_json(os.path.join(d, "takes", results["play_drums"]["take_id"] + ".json"))["pattern"] == BEAT
    assert "notes" in results["play"]["analysis"] and "notes" not in results["play_arrangement_part"]["analysis"] and "notes" not in results["speak_through_vocoder"]["analysis"]
    arr = session.read_json(os.path.join(d, "takes", results["play_arrangement_part"]["take_id"] + ".json"))
    assert arr["part"] == "keys" and arr["kind"] == "take" and arr["tape_track"] is None
    voc = session.read_json(os.path.join(d, "takes", results["speak_through_vocoder"]["take_id"] + ".json"))
    assert voc["text"] == "hello there" and voc["kind"] == "vocoder" and os.path.isfile(voc["speech_wav"])
    assert {t["id"] for t in srv.list_takes()["takes"]} == {out["take_id"] for out in results.values()}
    assert not hasattr(srv, "_session_wav"), "one lookup for a session's audio"


def test_any_audio_of_the_session_is_reachable_by_id(home, monkeypatch):
    d = session_dir(Config.load().current_session)
    stem = _tone(os.path.join(d, "backups", "tape-20261015-120000-track1.wav"))
    cut = _tone(os.path.join(d, "samples", "bell.wav"))
    moved = _tone(os.path.join(home, "moved.wav"))
    session.write_json(os.path.join(d, "takes", "take-moved.json"), {"id": "take-moved", "kind": "take", "score": {}, "analysis": {}, "wav": moved})
    cfg = Config.load()
    assert srv._take_wav(cfg, "tape-20261015-120000-track1") == stem and srv._take_wav(cfg, "bell") == cut == srv._take_wav(cfg, "bell.wav")
    assert srv._take_wav(cfg, "take-moved") == moved, "a record's own wav field wins"
    assert srv.measure_take("tape-20261015-120000-track1")["wav"] == stem, "a backed-up stem, from measure_take"
    assert os.listdir(os.path.join(d, "backups")) == ["tape-20261015-120000-track1.wav"], "measuring leaves no file beside it"
    for id in ("bell", "bell.wav", cut, "tape-20261015-120000-track1"):
        assert srv.view_spectrogram(id).data[:4] == b"\x89PNG" and srv.view_spectrogram(id, log_frequency=True).data, id
    heard = []
    monkeypatch.setattr(srv.LI, "listen", lambda home_, source, report_dir, **kw: heard.append(source) or {"model_invoked": False})
    out = srv.listen_to_take("tape-20261015-120000-track1", seconds=1)
    assert srv.cancel_job(out["job_id"])["status"] == "done" and heard == [stem], "a backed-up stem, from listen_to_take"
    assert srv.hear_take("bell", seconds=0.5)[0].mime_type == "audio/mpeg" and srv.hear_take("bell", seconds=0.5, format="wav")[0].mime_type == "audio/wav"
    assert srv.sample_from_take("tape-20261015-120000-track1", 0.0, 0.5)["source"] == stem
    assert srv.sample_from_take(cut, 0.0, 0.5)["source"] == cut, "a path still works for sample_from_take"
    with pytest.raises(ToolError, match="no WAV for 'nope'"):
        srv.measure_take("nope")
    with pytest.raises(ToolError, match="not a take id"):
        srv.measure_take("../config")
    with pytest.raises(ToolError, match="no WAV at"):
        srv.sample_from_take(os.path.join(d, "takes", "missing.wav"), 0.0, 0.5)


def test_a_wav_anywhere_on_this_computer_is_read_by_its_path(home, tmp_path):
    """The only client is the program that started the server on this Mac, so a file outside the bridge's home is as good as one in it."""
    outside = _tone(tmp_path / "outside.wav")
    assert srv.sample_from_take(outside, 0.0, 0.5)["source"] == outside
    assert srv.author_sampler_preset(outside, "free")["sound"] == "free"
    with pytest.raises(ToolError, match="FileNotFoundError"):
        srv.author_sampler_preset(str(tmp_path / "missing.wav"), "x")
    # a take streamed from a file elsewhere keeps that file's path in its record
    d = session_dir(Config.load().current_session)
    inside = _tone(os.path.join(d, "takes", "take-in.wav"))
    session.write_json(os.path.join(d, "takes", "take-in.json"), {"id": "take-in", "kind": "input", "score": {}, "analysis": {}, "wav": inside, "speech_wav": outside})
    session.write_json(os.path.join(d, "takes", "take-out.json"), {"id": "take-out", "kind": "take", "score": {}, "analysis": {}, "wav": outside})
    assert srv.measure_take("take-out")["wav"] == outside and srv.speech_intelligibility("take-in")["speech_wav"] == outside


def test_the_cc80_inverse_is_one_function():
    reachable = [cc_value_to_tempo(v) for v in range(128)]
    for bpm in np.arange(40.0, 180.01, 0.1):
        got = cc_value_to_tempo(tempo_cc_value(float(bpm)))
        assert abs(got - bpm) <= min(abs(r - bpm) for r in reachable) + 1e-9, f"{bpm:.1f} BPM became {got}, and the Field has a nearer tempo"
    for v in range(128):
        assert cc_value_to_tempo(v) == int(cc_value_to_tempo(v)), v
    assert cc_value_to_tempo(tempo_cc_value(97.5)) == 98 and cc_value_to_tempo(200) == 180.0 and cc_value_to_tempo(-3) == 40.0
