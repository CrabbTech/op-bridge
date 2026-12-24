"""Audio routing and subprocess lifetime tests; no device, GPU or model download."""
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time

import numpy as np
import pytest
import soundfile as sf

from op_bridge import listener as L
from op_bridge.jobs import Cancelled


def write_audio(path, channels=2, seconds=3):
    sr = 48000
    t = np.arange(seconds * sr) / sr
    audio = np.zeros((len(t), channels), dtype=np.float32)
    audio[:, :min(2, channels)] = (.2 * np.sin(2*np.pi*440*t))[:, None]
    if channels == 10:
        audio[:, 8:10] = (.7 * np.sin(2*np.pi*1200*t))[:, None]
    sf.write(path, audio, sr, subtype="FLOAT")
    return audio


def test_multichannel_excerpt_routes_main_mix_and_preserves_source(tmp_path):
    source, dest = tmp_path / "source.wav", tmp_path / "excerpt.wav"
    write_audio(source, channels=10)
    original = hashlib.sha256(source.read_bytes()).hexdigest()
    evidence = L.prepare_excerpt(source, dest, .5, 1.5)
    audio, sr = sf.read(dest)
    assert sr == 16000 and len(audio) == 24000 and audio.ndim == 1
    assert evidence["channels"] == [1, 2] and evidence["start_s"] == .5 and evidence["end_s"] == 2
    spectrum = np.abs(np.fft.rfft(audio))
    assert np.fft.rfftfreq(len(audio), 1/sr)[spectrum.argmax()] == 440
    explicit = L.prepare_excerpt(source, dest, 1, 1, [9, 10])
    assert explicit["measured"]["rms_dbfs"] > evidence["measured"]["rms_dbfs"] + 10
    assert hashlib.sha256(source.read_bytes()).hexdigest() == original


def test_antiphase_is_not_misreported_as_silence(tmp_path):
    source, dest = tmp_path / "source.wav", tmp_path / "excerpt.wav"
    audio = write_audio(source)
    audio[:, 1] *= -1
    sf.write(source, audio, 48000, subtype="FLOAT")
    result = L.prepare_excerpt(source, dest, 0, 2)
    assert not result["silent"] and "cancellation" in result["notes"][0]
    assert np.max(np.abs(sf.read(dest)[0])) > .19


@pytest.mark.parametrize("channels,start", [([0], 0), ([11], 0), ([1, 1], 0), ([], 0), (None, 3), (None, 2.5)])
def test_bad_channel_or_short_window_is_rejected(tmp_path, channels, start):
    source = tmp_path / "source.wav"
    write_audio(source, channels=10)
    with pytest.raises(ValueError):
        L.prepare_excerpt(source, tmp_path / "excerpt.wav", start, 1, channels)


def run_script(tmp_path, body, request="What sounds?", cancel=None, seconds=5, progress=lambda _: None):
    """Run a stand-in for the child process that asks the model, the way listen() runs the real one."""
    script = tmp_path / "child.py"
    script.write_text("import json,os,sys,time\nfrom pathlib import Path\n" + body)
    return L.run_process([sys.executable, str(script)], {"question": request}, tmp_path, tmp_path / "log", cancel,
                         time.monotonic() + seconds, progress, dict(os.environ))


READS = "r=json.load(sys.stdin)\n"


def protocol_result():
    return {"type": "result", "observations": "A repeated percussive pulse.", "model_id": "a-model"}


def test_protocol_progress_and_result(tmp_path):
    stages = []
    result = run_script(tmp_path, READS + "print(json.dumps({'type':'progress','message':'testing'}),flush=True)\nprint(" + repr(json.dumps(protocol_result())) + ",flush=True)\n",
                        progress=stages.append)
    assert stages == ["testing"] and result == {"observations": "A repeated percussive pulse.", "model_id": "a-model"}


@pytest.mark.parametrize("output", ["not json", "[]", json.dumps({"type": "error", "message": "no"}), "",
                                   json.dumps(protocol_result()) + "\n" + json.dumps(protocol_result()), "x" * 70000])
def test_bad_protocol_is_not_trusted(tmp_path, output):
    with pytest.raises(RuntimeError):
        run_script(tmp_path, READS + "print(" + repr(output) + ",flush=True)\n")


@pytest.mark.parametrize("question", ["What sounds?", "x" * 300_000], ids=["inside the pipe's buffer", "larger than it"])
def test_a_child_that_dies_before_reading_reports_its_own_words(tmp_path, question):
    with pytest.raises(RuntimeError, match="exit 1.*the key is missing"):
        run_script(tmp_path, "sys.exit('the key is missing')\n", request=question)


@pytest.mark.parametrize("cancelled", [False, True])
def test_timeout_and_cancellation_reap_the_process(tmp_path, cancelled):
    event = threading.Event()
    timer = threading.Timer(.3, event.set) if cancelled else None
    if timer: timer.start()
    try:
        with pytest.raises(Cancelled if cancelled else RuntimeError):
            run_script(tmp_path, READS + "Path('child.pid').write_text(str(os.getpid()))\ntime.sleep(30)\n", cancel=event, seconds=5 if cancelled else .4)
    finally:
        if timer: timer.join()
    pid = int((tmp_path / "child.pid").read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_nothing_is_prepared_without_a_key(tmp_path):
    source = tmp_path / "source.wav"
    write_audio(source)
    with pytest.raises(RuntimeError):
        L.listen(tmp_path, source, tmp_path / "reviews", seconds=1)
    assert not (tmp_path / "reviews").exists()


def test_server_tool_resolves_take_and_runs_as_job(tmp_path, monkeypatch):
    from op_bridge import server as srv, session
    monkeypatch.setattr(session, "HOME", str(tmp_path))
    monkeypatch.setattr(srv, "HOME", str(tmp_path))
    cfg = session.Config.load()
    take = Path(session.session_dir(cfg.current_session)) / "takes/test.wav"
    write_audio(take)
    seen = []
    def listen(home, source, report_dir, **kwargs):
        seen.append((home, source, report_dir, kwargs))
        return {"model_invoked": False, "observations": "test"}
    monkeypatch.setattr(L, "listen", listen)
    out = srv.listen_to_take("test", seconds=1)
    job = srv.JOBS.get(out["job_id"])
    deadline = time.monotonic()+2
    while not job.done and time.monotonic() < deadline: time.sleep(.01)
    assert job.status == "done" and seen[0][1] == str(take)
    assert seen[0][3]["cancel"] is job.cancel
    assert "16 kHz mono" in srv.get_guide("listening")
