"""measure_take, the log-frequency spectrogram and STOI on synthetic and spoken audio, without the device."""
import base64
import io
import os
import shutil

import numpy as np
import pytest
import soundfile as sf
from PIL import Image

from op_bridge import analysis as an
from op_bridge import server as srv
from op_bridge import session
from op_bridge.session import Config, session_dir, write_json


@pytest.fixture
def home(tmp_path, monkeypatch):
    d = tmp_path / "home"; d.mkdir()
    monkeypatch.setenv("OP_BRIDGE_HOME", str(d))
    monkeypatch.setattr(session, "HOME", str(d))
    monkeypatch.setattr(srv, "HOME", str(d))
    return str(d)


def _vibrato_tone(seconds=4.0, sr=44100, hz=220.0, rate=5.5, depth_cents=30.0, amp=0.3):
    t = np.arange(int(seconds * sr)) / sr
    inst = hz * 2 ** (depth_cents / 1200 * np.sin(2 * np.pi * rate * t))
    ph = 2 * np.pi * np.cumsum(inst) / sr
    x = sum((1.0 / k) * np.sin(k * ph) for k in range(1, 8))
    return (amp * x / np.abs(x).max()).astype(np.float32), sr


def _take(home, tid, x, sr, extra=None):
    d = session_dir(Config.load().current_session)
    wav = os.path.join(d, "takes", tid + ".wav")
    sf.write(wav, np.stack([x, x], axis=1), sr, subtype="FLOAT")
    write_json(os.path.join(d, "takes", tid + ".json"), {"id": tid, "score": {}, "analysis": {}, "wav": wav, "kind": "take", **(extra or {})})
    return wav


def test_measure_take_reads_pitch_bands_and_vibrato_and_writes_nothing(home):
    x, sr = _vibrato_tone()
    takes = os.path.dirname(_take(home, "vib", x, sr))
    m = srv.measure_take("vib")
    assert m["pitch"]["note"] == "A3" and abs(m["pitch"]["f0_hz"] - 220) < 3 and m["pitch"]["voiced_fraction"] > 0.9
    assert 5.0 <= m["pitch"]["vibrato"]["rate_hz"] <= 6.0 and 40 <= m["pitch"]["vibrato"]["depth_cents"] <= 80
    b = m["bands_dbfs"]
    assert b["bass"] > b["mid"] > b["air"] and abs(b["bass"] - m["rms_db"]) < 3   # the fundamental carries the level
    assert m["harmonics_db_rel_h1"][0] == 0.0 and m["harmonics_db_rel_h1"][1] < 0
    assert m["seconds"] == 4.0
    w = srv.measure_take("vib", start_s=1.0, end_s=2.0)
    assert w["window"] == [1.0, 2.0] and w["seconds"] == 1.0
    assert _picture(srv.view_spectrogram("vib", log_frequency=True)).size == (1200, 400), "drawn from the audio"
    assert _picture(srv.view_spectrogram("vib")).size == (1200, 400), "also without a picture saved with the take"
    assert sorted(os.listdir(takes)) == ["vib.json", "vib.wav"], "tools marked read-only leave no files behind"


def _picture(image) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(image.to_image_content().data)))


def _line(notes, seconds, sr=44100, pause=0.0, rate=0.0, depth_cents=0.0, partials=8):
    """A line of notes with the phase running on from one to the next."""
    hz = np.concatenate([np.full(int(seconds * sr), 440.0 * 2 ** ((n - 69) / 12)) for n in notes])
    hz = hz * 2 ** (depth_cents / 1200 * np.sin(2 * np.pi * rate * np.arange(len(hz)) / sr))
    ph = 2 * np.pi * np.cumsum(hz) / sr
    x = 0.2 * sum(np.sin(h * ph) / h for h in range(1, partials + 1))
    parts = np.split(x, len(notes))
    return np.concatenate([np.concatenate([p, np.zeros(int(pause * sr))]) for p in parts]).astype(np.float32), sr


@pytest.mark.parametrize("partials", [1, 8])
@pytest.mark.parametrize("note, name", [(28, "E1"), (33, "A1"), (38, "D2"), (45, "A2"), (57, "A3"), (76, "E5"), (90, "F#6")])
def test_measure_take_reads_the_pitch_of_low_and_high_notes(home, note, name, partials):
    x, sr = _line([note], 1.0, partials=partials)
    _take(home, "note", x, sr)
    p = srv.measure_take("note")["pitch"]
    assert p["note"] == name and abs(p["cents_off"]) <= 3 and p["voiced_fraction"] > 0.9, p


def test_vibrato_is_read_from_one_note(home):
    x, sr = _line([57, 60, 62], 1.0, pause=0.4, rate=5.5, depth_cents=30)
    _take(home, "notes", x, sr)
    v = srv.measure_take("notes")["pitch"]["vibrato"]
    assert 5.2 <= v["rate_hz"] <= 5.8 and 0.9 <= v["seconds"] <= 1.1, ("the pauses do not count", v)
    x, sr = _line([57, 60, 59, 62, 57, 60, 59, 62], 0.5)
    _take(home, "melody", x, sr)
    assert srv.measure_take("melody")["pitch"]["vibrato"]["rate_hz"] is None, "a melody without vibrato has none"
    x, sr = _line([57], 3.0, rate=1.5, depth_cents=150)
    _take(home, "wobble", x, sr)
    v = srv.measure_take("wobble")["pitch"]["vibrato"]
    assert 1.4 <= v["rate_hz"] <= 1.6 and 250 <= v["depth_cents"] <= 320, ("a deep slow wobble is one note", v)


def test_band_levels_sum_to_the_signal_level():
    sr = 44100; t = np.arange(2 * sr) / sr
    x = (0.3 * np.sin(2 * np.pi * 100 * t) + 0.1 * np.sin(2 * np.pi * 3000 * t)).astype(np.float64)
    b = an.band_levels(x, sr)
    total = 10 * np.log10(sum(10 ** (v / 10) for v in b.values()))
    assert abs(total - an.rms_db(x)) < 0.5, (total, an.rms_db(x))
    assert abs(b["bass"] - 20 * np.log10(0.3 / np.sqrt(2))) < 1.0 and abs(b["presence"] - 20 * np.log10(0.1 / np.sqrt(2))) < 1.0


@pytest.mark.skipif(shutil.which("say") is None, reason="macOS say not available")
def test_stoi_of_speech_against_itself_and_against_noise(home, tmp_path):
    from op_bridge import speech as SP
    ref = str(tmp_path / "ref.wav")
    SP.synthesize("the quick brown fox jumps over the lazy dog, twice for good measure", ref, rate=170)
    x, sr = sf.read(ref, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    late = np.concatenate([np.zeros(int(0.25 * sr), np.float32), x * 0.5]).astype(np.float32)    # the same speech, quieter, 250 ms late
    _take(home, "spoken", late, sr, {"speech_wav": ref, "kind": "vocoder"})
    r = srv.speech_intelligibility("spoken")
    assert r["stoi"] > 0.95 and abs(r["lag_ms"] - 250) <= 20, r
    noise = (np.random.default_rng(1).standard_normal(len(x)) * 0.1).astype(np.float32)
    _take(home, "noise", noise, sr, {"speech_wav": ref})
    n = srv.speech_intelligibility("noise")
    assert n["stoi"] < 0.5 and n["stoi"] < r["stoi"] - 0.4, (n, r)   # STOI floors around 0.3-0.45 for unrelated signals
