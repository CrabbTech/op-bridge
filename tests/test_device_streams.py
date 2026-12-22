"""The audio stream count that guards PortAudio re-initialisation, exercised with stand-in streams: no test opens a device.

A job thread opens a stream while a tool call (get_status, find_audio_input) asks for a device re-scan. The re-scan tears
PortAudio down, so it must never run while a stream is opening or open, the count must be held from before the stream
exists until it is closed, and both must survive threads."""
import threading

import numpy as np
import pytest
import soundfile as sf

from op_bridge import device as D


class _Stream:
    """Stands in for sounddevice's InputStream and Stream: delivers one block on start and remembers what happened."""
    log: list = []

    def __init__(self, **kw):
        self.kw = kw
        self.time = 0.0
        _Stream.log.append(("open", D.refresh_audio_devices()))    # a re-scan asked for mid-open must be skipped

    def start(self):
        cb, ch = self.kw["callback"], self.kw["channels"]
        if isinstance(ch, tuple):   # duplex: input and output channel counts
            cb(np.zeros((256, ch[0]), np.float32), np.zeros((256, ch[1]), np.float32), 256, None, None)
        else:
            cb(np.zeros((256, ch), np.float32), 256, None, None)
        _Stream.log.append("start")

    def stop(self):
        _Stream.log.append("stop")

    def close(self):
        _Stream.log.append("close")


@pytest.fixture
def portaudio(monkeypatch):
    """sounddevice without CoreAudio: stand-in streams, and a re-scan that only records the count it saw when it ran."""
    _Stream.log = []
    scans: list = []
    monkeypatch.setattr(D.sd, "InputStream", _Stream)
    monkeypatch.setattr(D.sd, "Stream", _Stream)
    monkeypatch.setattr(D.sd, "_terminate", lambda: scans.append(("terminate", D.open_stream_count())))
    monkeypatch.setattr(D.sd, "_initialize", lambda: scans.append("initialize"))
    monkeypatch.setattr(D, "find_audio_input", lambda hint=D.DEFAULT_NAME: None)
    assert D.open_stream_count() == 0
    return scans


def test_a_recorder_is_counted_from_before_the_open_until_it_is_closed(portaudio):
    rec = D.Recorder(device=0, channels=2).start()
    assert _Stream.log == [("open", False), "start"], "the count was already held while the stream was being created"
    assert D.open_stream_count() == 1
    assert D.refresh_audio_devices() is False and portaudio == [], "no re-scan under a live stream"
    r = rec.stop()
    assert r.audio.shape == (256, 2) and D.open_stream_count() == 0
    assert rec.stop().audio.shape == (256, 2) and _Stream.log.count("close") == 1, "a second stop only returns the audio"
    assert D.refresh_audio_devices() is True and portaudio == [("terminate", 0), "initialize"]


def test_a_failed_open_gives_the_count_back_and_the_retry_is_counted(portaudio, monkeypatch):
    attempts: list[int] = []

    class Stale(_Stream):
        def __init__(self, **kw):
            attempts.append(D.open_stream_count())
            if len(attempts) == 1:
                raise D.sd.PortAudioError("stale device list")
            super().__init__(**kw)
    monkeypatch.setattr(D.sd, "InputStream", Stale)
    monkeypatch.setattr(D, "find_audio_input", lambda hint=D.DEFAULT_NAME: {"index": 7, "name": "OP-1", "inputs": 2, "samplerate": 44100})
    rec = D.Recorder(device=0, channels=2).start()
    assert attempts == [1, 1] and rec.device == 7, "both attempts ran counted, the second on the re-found device"
    assert portaudio == [("terminate", 0), "initialize"], "the re-scan between them ran once the failed open gave its count back"
    rec.stop()
    assert D.open_stream_count() == 0
    # with no device to retry on, the error reaches the caller and nothing stays counted
    attempts.clear()
    monkeypatch.setattr(D, "find_audio_input", lambda hint=D.DEFAULT_NAME: None)
    with pytest.raises(D.sd.PortAudioError):
        D.Recorder(device=0, channels=2).start()
    assert attempts == [1] and D.open_stream_count() == 0


def test_a_stream_that_will_not_start_is_closed_and_uncounted(portaudio, monkeypatch, tmp_path):
    class Dead(_Stream):
        def start(self):
            raise D.sd.PortAudioError("device gone")
    monkeypatch.setattr(D.sd, "InputStream", Dead)
    monkeypatch.setattr(D.sd, "Stream", Dead)
    with pytest.raises(D.sd.PortAudioError):
        D.Recorder(device=0, channels=2).start()
    with pytest.raises(D.sd.PortAudioError):
        D.StreamRecorder(device=0, channels=2, path=str(tmp_path / "x.wav")).start()
    with pytest.raises(D.sd.PortAudioError):
        D.DuplexRecorder(device=0, channels=2, playback=np.zeros((100, 2), np.float32)).start()
    assert D.open_stream_count() == 0 and _Stream.log.count("close") == 3


def test_the_long_capture_and_duplex_recorders_count_the_same_way(portaudio, tmp_path):
    path = str(tmp_path / "long.wav")
    rec = D.StreamRecorder(device=0, channels=2, path=path, samplerate=44100).start()
    assert D.open_stream_count() == 1 and D.refresh_audio_devices() is False
    assert rec.stop() == (path, 256) and rec.stop() == (path, 256), "a second stop only returns the path and frames"
    assert D.open_stream_count() == 0 and _Stream.log.count("close") == 1 and sf.info(path).frames == 256
    dup = D.DuplexRecorder(device=0, channels=2, playback=np.zeros((1000, 2), np.float32)).start()
    assert D.open_stream_count() == 1 and _Stream.log[-2:] == [("open", False), "start"]
    assert dup.stop().audio.shape == (256, 2) and dup.stop().audio.shape == (256, 2)
    assert D.open_stream_count() == 0 and _Stream.log.count("close") == 2
    assert portaudio == [], "no re-scan ran at any point: a stream was always counted when one was asked for"


def test_a_re_scan_that_fails_says_so(portaudio, monkeypatch):
    def broken():
        raise D.sd.PortAudioError("no CoreAudio")
    monkeypatch.setattr(D.sd, "_initialize", broken)
    assert D.refresh_audio_devices() is False


def test_the_device_query_re_scans_only_at_a_count_of_zero(portaudio, monkeypatch):
    monkeypatch.setattr(D.sd, "query_devices", lambda: [{"name": "OP-1 (Field)", "max_input_channels": 10, "max_output_channels": 2, "default_samplerate": 44100.0}])
    assert D.audio_devices()[0]["inputs"] == 10 and portaudio == [("terminate", 0), "initialize"]
    rec = D.Recorder(device=0, channels=2).start()
    assert D.audio_devices()[0]["name"] == "OP-1 (Field)" and len(portaudio) == 2, "the query still answers, without a re-scan under the live stream"
    rec.stop()
    assert D.audio_devices() and len(portaudio) == 4


def test_the_count_and_the_re_scan_are_safe_across_threads(portaudio):
    stop = threading.Event()

    def opener():
        for _ in range(400):
            D._open_counted(lambda: None)
            D._count_stream(-1)

    def scanner():
        while not stop.is_set():
            D.refresh_audio_devices()
    openers = [threading.Thread(target=opener) for _ in range(4)]
    scanners = [threading.Thread(target=scanner) for _ in range(2)]
    for t in scanners + openers:
        t.start()
    for t in openers:
        t.join()
    stop.set()
    for t in scanners:
        t.join()
    assert D.open_stream_count() == 0
    counts = [count for e in portaudio if isinstance(e, tuple) for _, count in [e]]
    assert counts and all(c == 0 for c in counts), "every re-scan ran at a count of zero"
