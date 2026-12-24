"""Low-level access to the OP-1 field over USB MIDI and USB audio.

Everything here talks to the real device. The functional tests open the same ports this
module opens; only the stream count that guards PortAudio re-initialisation is checked with
stand-in streams (tests/test_device_streams.py).
"""
from __future__ import annotations

import collections
import contextlib
import ctypes
import functools
import subprocess
import sys
import threading
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any

import mido
import numpy as np
import rtmidi
import sounddevice as sd

from . import analysis as an, mtp
from .session import read_state, update_state

DEFAULT_NAME = "OP-1"


# --------------------------------------------------------------------------- discovery

_midi_lock = threading.Lock()
_midi_client = False            # whether this process is a client of the Mac's MIDI server, which it stays until it ends

# It becomes a client by CoreMIDI's own call, where a refusal is a number, says so, and stays one until its input closes.
_USHER = """import ctypes, sys
midi, cf = (ctypes.CDLL(f"/System/Library/Frameworks/{name}.framework/{name}") for name in ("CoreMIDI", "CoreFoundation"))
cf.CFStringCreateWithCString.restype = ctypes.c_void_p
cf.CFStringCreateWithCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]
midi.MIDIClientCreate.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
if midi.MIDIClientCreate(cf.CFStringCreateWithCString(None, b"op-bridge usher", 0x08000100), None, None, ctypes.byref(ctypes.c_uint32(0))) == 0:
    print("in", flush=True)
    sys.stdin.read()
"""


def meet_midi_server() -> None:
    """Make this process a client of the Mac's MIDI server, which every way to a MIDI port needs first.

    That server ends five seconds after its last client has left. A process that asks to be one in the last 0.17 s of these is
    refused, and refused for good. RtMidi answers a refusal by ending the process, which Python cannot prevent: 25 test programs
    died of it on 2026-12-21 and 22, and a bridge could, at its first MIDI call. So a small process goes first, and one that is
    refused is followed by another, for which the server starts anew. While it is in, the server stays, and this process gets in too.
    Asked at the worst moment, 16 of 16 bridges died without it and none of 16 with it. It takes a tenth of a second, once."""
    global _midi_client
    with _midi_lock:
        if _midi_client or sys.platform != "darwin":
            return
        for _ in range(5):
            usher = subprocess.Popen([sys.executable, "-c", _USHER], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            try:
                if usher.stdout.readline():
                    asked = threading.Event()
                    threading.Thread(target=_listen_for_ports, args=(asked,), name="op-bridge-ports", daemon=True).start()
                    _midi_client = asked.wait(10.0)
                    return
            finally:
                usher.stdin.close()
                usher.wait()
        raise RuntimeError("the Mac's MIDI service refused the bridge five times; try again in a moment")


def _listen_for_ports(asked: threading.Event) -> None:
    """Be the first thread of this process to ask for MIDI, and then listen for ever. macOS tells that a port has come or gone to that
    thread alone, and every call of a tool runs on another: a Field switched on after the first call was never seen (2026-12-22)."""
    rtmidi.MidiOut()                            # the client it makes outlives it
    asked.set()
    listen = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation").CFRunLoopRun
    while True:
        listen()                                # comes back only when there is nothing to listen to
        time.sleep(1.0)


def midi_output_names() -> list[str]:
    meet_midi_server()
    return [name for name in mido.get_output_names() if name]       # one that goes just now has none any more


def midi_input_names() -> list[str]:
    meet_midi_server()
    return [name for name in mido.get_input_names() if name]


def find_midi_output(hint: str = DEFAULT_NAME) -> str | None:
    for name in midi_output_names():
        if hint.lower() in name.lower():
            return name
    return None


def find_midi_input(hint: str = DEFAULT_NAME) -> str | None:
    for name in midi_input_names():
        if hint.lower() in name.lower():
            return name
    return None


# PortAudio keeps one device list per initialisation. After the Field re-enumerates (file mode, USB mode change, replug)
# stream opening fails until PortAudio is re-initialised, but re-initialising it under a live stream tears that stream
# down. So every stream is counted from before it is opened until it is closed, and the refresh runs only at a count of
# zero. A job thread opens streams while tool calls (get_status, find_audio_input) ask for a refresh, hence the lock.
_streams_lock = threading.RLock()
_open_streams = 0          # streams opening or open; read and written only under _streams_lock


def _count_stream(delta: int) -> None:
    global _open_streams
    with _streams_lock:
        _open_streams = max(0, _open_streams + delta)


def open_stream_count() -> int:
    """How many streams are opening or open right now."""
    with _streams_lock:
        return _open_streams


def _open_counted(make):
    """Open a stream with `make()` while it is already counted, so no refresh can run between the stream coming into
    being and its count; a failed open gives the count back."""
    _count_stream(+1)
    try:
        return make()
    except BaseException:
        _count_stream(-1)
        raise


def _close_counted(stream) -> None:
    """Stop and close a counted stream; its count goes back only once it is closed, so a refresh never runs under it."""
    try:
        stream.stop()
    finally:
        try:
            stream.close()
        finally:
            _count_stream(-1)


def refresh_audio_devices() -> bool:
    """Re-scan CoreAudio. Needed after the Field re-enumerates (file mode, USB mode change, replug);
    PortAudio otherwise keeps a stale device list and stream opening fails with an internal error.
    Returns whether the list is fresh: False when any stream is opening or open (re-initialising PortAudio would tear it
    down, so the re-scan is skipped) and when PortAudio would not start again."""
    with _streams_lock:
        if _open_streams:
            return False
        try:
            sd._terminate()
        except Exception:
            pass            # not initialised: the call below is what matters
        try:
            sd._initialize()
        except Exception:
            return False
        return True


def audio_devices() -> list[dict]:
    with _streams_lock:     # no refresh from another thread between the re-scan and the query
        refresh_audio_devices()
        try:
            devices = list(sd.query_devices())
        except sd.PortAudioError:       # it would not start again just now
            devices = []
    out = []
    for i, d in enumerate(devices):
        out.append(
            {
                "index": i,
                "name": d["name"],
                "inputs": d["max_input_channels"],
                "outputs": d["max_output_channels"],
                "samplerate": d["default_samplerate"],
            }
        )
    return out


def find_audio_input(hint: str = DEFAULT_NAME) -> dict | None:
    for d in audio_devices():
        if hint.lower() in d["name"].lower() and d["inputs"] > 0:
            return d
    return None


# --------------------------------------------------------------------------- the USB channels

MAIN_MIX = (1, 2)           # the pair the main mix is on in 10-channel mode (1-based, like every channel number here)


def usb_layout(channels: int) -> dict[str, tuple[int, int]]:
    """Which USB input channels carry what, by the Field's usb audio mode (1-based pairs)."""
    if channels >= 10:
        return {"main": MAIN_MIX, "track1": (3, 4), "track2": (5, 6), "track3": (7, 8), "track4": (9, 10)}
    if channels >= 8:
        return {"track1": (1, 2), "track2": (3, 4), "track3": (5, 6), "track4": (7, 8)}
    return {"main": MAIN_MIX}


def sounding_tracks(audio: np.ndarray) -> dict[str, tuple[int, int]]:
    """The tape tracks that carry sound and the channel pair each is on, loudest first. More than one means the tape played
    along: earlier takes come back on their own tracks' pairs, beside what is played now on the selected track's."""
    pairs = {name: pair for name, pair in usb_layout(audio.shape[1]).items() if name != "main"} if audio.size else {}
    levels = {name: an.rms_db(audio[:, a - 1: b]) for name, (a, b) in pairs.items()}
    return {name: pairs[name] for name in sorted(levels, key=levels.__getitem__, reverse=True) if levels[name] > an.SILENCE_DB}


def detect_live_pair(audio: np.ndarray) -> tuple[int, int] | None:
    """The stereo pair that carries the live sound: the loudest one, its two channels taken together, so a sound panned hard
    to one side counts in full. In 10-channel mode a track pair with signal wins over the main mix, which is not dry.
    None when nothing came back."""
    if audio.size == 0:
        return None
    levels = {i: an.rms_db(audio[:, i: i + 2]) for i in range(0, audio.shape[1] - 1, 2)}

    def loudest(firsts) -> tuple[int, int] | None:
        best = max(firsts, key=levels.__getitem__, default=None)
        return None if best is None or levels[best] <= an.SILENCE_DB else (best + 1, best + 2)
    tracks = [i for i in levels if i >= 2] if audio.shape[1] >= 10 else []
    return loudest(tracks) or loudest(levels)


# --------------------------------------------------------------------------- recorder

@dataclass
class Recording:
    audio: np.ndarray  # frames x channels, float32 in [-1, 1]
    samplerate: int
    marks: list[tuple[str, int]] = field(default_factory=list)  # (label, sample index)

    @property
    def seconds(self) -> float:
        return len(self.audio) / self.samplerate

    @functools.cached_property
    def live_pair(self) -> tuple[int, int] | None:
        """The channels that carried the live sound, None when nothing came back: the loudest pair (detect_live_pair), until
        a caller that knows better sets it, before `mono` is first read."""
        return detect_live_pair(self.audio)

    def pair(self, channels: tuple[int, int] | None = None) -> np.ndarray:
        """The stereo sound of a channel pair: the live one unless another is named, the first two when nothing sounded."""
        a, b = channels or self.live_pair or MAIN_MIX
        return self.audio[:, a - 1: b]

    @functools.cached_property
    def mono(self) -> np.ndarray:
        """The live pair as one channel, for the analysis."""
        return self.pair().mean(axis=1)

    def save(self, path: str, channels: tuple[int, int] | None = None) -> str:
        """Write a channel pair (default: the live one) as a float WAV and return the path."""
        import soundfile as sf
        sf.write(path, self.pair(channels), self.samplerate, subtype="FLOAT")
        return path

    def mark_sample(self, label: str) -> int | None:
        for name, idx in self.marks:
            if name == label:
                return idx
        return None


class Watch:
    """The cancel flag of something that is played or recorded, which also looks twice a second whether the Field is still there and
    heard, and raises when it is not. MIDI does not tell: what is sent to nobody is taken without a word."""
    def __init__(self, cancel=None, stream: "_CountedStream | None" = None):
        self.cancel, self.stream, self.next = cancel, stream, 0.0
        self.tells = not mtp.gone()             # on this computer, and with this Field, USB says when it is gone

    def is_set(self) -> bool:
        if (now := time.perf_counter()) >= self.next:
            self.next = now + 0.5
            if self.tells and mtp.gone():
                raise RuntimeError(GONE)
            if self.stream:
                self.stream.still_heard()
        return self.cancel is not None and self.cancel.is_set()


GONE = "the Field is gone: its cable came out, it was switched off, or it shows its files. If it is still on, a note may go on sounding and its tape may go on recording: ask the human to press stop on it, and to plug it in again"


class _CountedStream:
    """What the recorders share: one PortAudio input stream, counted from before it is opened until it is closed."""
    device: int
    _stream = None
    _heard_at: float | None = None      # when the last block came
    _tells = False                      # USB said that the Field is there when the stream was opened, so it will say when it is gone

    def still_heard(self) -> None:
        """Raises when no more sound comes in."""
        if self._heard_at is not None and time.perf_counter() - self._heard_at > 2.0:
            raise RuntimeError("no more sound comes from the Field, though it is there: try again, and if that does not help, ask the human to pull its cable and plug it in again")

    def _make_stream(self):
        return sd.InputStream(device=self.device, channels=self.channels, samplerate=self.samplerate, blocksize=self.blocksize, dtype="float32", callback=self._callback)

    def _open_stream(self) -> None:
        """Open the stream. Devices are numbered as they come and go, so the number may stand for another one by now, like the Mac's own
        microphone: then, and when it will not open, the Field is looked up again by name."""
        def make():                     # counted by now, so nothing changes the numbers any more
            if DEFAULT_NAME.lower() not in sd.query_devices(self.device)["name"].lower():
                raise sd.PortAudioError("another device has the Field's number")
            return self._make_stream()
        self._tells = not mtp.gone()
        try:
            self._stream = _open_counted(make)
        except sd.PortAudioError:
            refresh_audio_devices()
            dev = find_audio_input()
            if dev is None:
                raise
            self.device = dev["index"]
            self._stream = _open_counted(self._make_stream)

    def _start_stream(self) -> None:
        try:
            self._stream.start()
        except BaseException:
            self._close_stream()
            raise

    def _close_stream(self) -> None:
        """Close the stream on the first call (its count goes back once it is closed); later calls do nothing."""
        stream, self._stream = self._stream, None
        if stream is not None:
            _close_counted(stream)
            self._stayed()

    def _stayed(self) -> None:
        """Raises when the Field went away while it was recorded: nothing of that is to be used. When a device goes, macOS hands the
        recording over to another, the Mac's own microphone. Both times the cable was pulled on 2026-12-22 the stream broke off 22 ms
        later, before anything came of it, but nobody promises that."""
        if self._tells and mtp.gone():
            raise RuntimeError(GONE)


class Recorder(_CountedStream):
    """Records all channels of an input device into memory.

    While recording, `now()` returns the stream clock and `mark(label)` stores the
    sample index that corresponds to this instant, so MIDI events sent by the caller
    can be lined up with the audio to within one block.
    """

    def __init__(self, device: int, channels: int, samplerate: int = 44100, blocksize: int = 256):
        self.device = device
        self.channels = channels
        self.samplerate = samplerate
        self.blocksize = blocksize
        self._blocks: list[np.ndarray] = []
        self._lock = threading.Lock()
        self._t0_adc: float | None = None
        self._t0_perf: float | None = None
        self._use_perf = False
        self.marks: list[tuple[str, int]] = []

    def _callback(self, indata, frames, time_info, status):
        # over- and underruns (status) are not acted on: a take with a gap is still worth keeping
        self._heard_at = time.perf_counter()
        with self._lock:
            if self._t0_adc is None:            # the first block sets the clock origin
                adc = float(time_info.inputBufferAdcTime) if time_info is not None else 0.0
                self._t0_perf = time.perf_counter()
                self._use_perf = adc <= 0
                self._t0_adc = adc if adc > 0 else self._t0_perf
            self._blocks.append(indata.copy())

    def start(self) -> "Recorder":
        self._open_stream()
        self._start_stream()
        # wait for the first block so the clock origin exists
        deadline = time.perf_counter() + 2.0
        while time.perf_counter() < deadline:
            with self._lock:
                if self._t0_adc is not None:
                    return self
            time.sleep(0.002)
        self.stop()
        raise RuntimeError("the audio stream never delivered a block; is the OP-1 field in normal mode?")

    def now(self) -> float:
        if self._use_perf or self._stream is None:
            return time.perf_counter()
        return float(self._stream.time)

    def sample_at(self, t: float) -> int:
        assert self._t0_adc is not None
        return int(round((t - self._t0_adc) * self.samplerate))

    def since(self, first: int) -> np.ndarray:
        """What has been recorded so far from sample `first` on, every channel, while the recording goes on."""
        with self._lock:
            blocks, before = list(self._blocks), 0
        for i, block in enumerate(blocks):
            if before + len(block) > first:
                return np.concatenate(blocks[i:], axis=0)[max(0, first - before):]
            before += len(block)
        return np.zeros((0, self.channels), np.float32)

    def mark(self, label: str) -> int:
        idx = self.sample_at(self.now())
        self.marks.append((label, idx))
        return idx

    def stop(self) -> Recording:
        """Close the stream and return what was recorded. Safe to call more than once: the stream is closed on the first
        call (so a `finally: rec.stop()` after a failure never leaves the input running), later calls just return the audio."""
        self._close_stream()
        with self._lock:
            audio = np.concatenate(self._blocks, axis=0) if self._blocks else np.zeros((0, self.channels), np.float32)
        return Recording(audio=audio, samplerate=self.samplerate, marks=list(self.marks))

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()


# --------------------------------------------------------------------------- the field

# Named parameters -> CC numbers, from TE's firmware 1.7 MIDI reference; tape_record from the notes on firmware 1.7.6.
CC = {
    "engine1": 46, "engine2": 47, "engine3": 48, "engine4": 49,
    "attack": 50, "decay": 51, "sustain": 52, "release": 53,
    "fx1": 54, "fx2": 55, "fx3": 56, "fx4": 57,
    "lfo1": 58, "lfo2": 59, "lfo3": 60, "lfo4": 61,
    "randomize": 62, "reset": 63, "sustain_pedal": 64,
    "master_fx1": 70, "master_fx2": 71, "master_fx3": 72, "master_fx4": 73,
    "master1": 74, "master2": 75, "master3": 76, "master4": 77,
    "tape_rec_level": 78, "octave": 79, "tempo": 80, "metronome": 81,
    "tape_prev_bar": 82, "tape_next_bar": 83, "tape_start": 84, "tape_end": 85,
    "tape_loop_in": 86, "tape_loop_out": 87, "tape_loop_toggle": 88,
    "eq_low": 90, "eq_mid": 91, "eq_high": 92,
    "mode": 93, "slot_select": 102, "tape_stop": 104, "tape_play": 105, "tape_record": 107,
    "all_notes_off": 123,
    "mixer_volume": 7, "mixer_mute": 9, "mixer_pan": 10,
    "midi_lfo1": 1, "midi_lfo2": 2, "midi_lfo3": 3, "midi_lfo4": 4,
}


MODE_VALUES = {"synth": 0, "drum": 127}         # what CC 93 is sent as
KNOBS = {CC[name]: name for name in ("engine1", "engine2", "engine3", "engine4", "attack", "decay", "sustain", "release", "fx1", "fx2", "fx3", "fx4", "lfo1", "lfo2", "lfo3", "lfo4")}   # of the loaded sound


def cc_number(param: int | str) -> int:
    """The CC number of a parameter: a name from CC ("engine1"), a number, or a number sent as text ("107", as remote
    clients often do). ValueError for anything else."""
    if isinstance(param, str):
        text = param.strip()
        if text in CC:
            return CC[text]
        if not text.isdigit():
            raise ValueError(f"unknown parameter {param!r}; known: {sorted(CC)}, or a CC number 0 to 127")
        param = int(text)
    if isinstance(param, bool) or not 0 <= param <= 127:
        raise ValueError(f"{param!r} is not a CC number (0 to 127)")
    return param


def tempo_cc_value(bpm: float) -> int:
    """The CC 80 value whose tempo is nearest to the one asked for, the faster one of two that are equally near."""
    return min(reversed(range(128)), key=lambda v: abs(cc_value_to_tempo(v) - bpm))


def cc_value_to_tempo(v: int) -> float:
    """The BPM a CC 80 value sets, from TE's table: 0-5 -> 40-50 BPM, 6-120 -> 52-166, 121-127 -> 168-180."""
    v = max(0, min(127, int(v)))
    if v <= 5:
        return 40.0 + v * 2.0
    if v <= 120:
        return 52.0 + (v - 6) * (166 - 52) / (120 - 6)
    return 168.0 + (v - 121) * 2.0


class Ear:
    """What the Field sends over MIDI while this is open: the keys somebody plays, the notes a running sequencer makes, its
    clock, the start and stop of its tape, its answers. A thread empties the port, so every message has the moment it came in.

    mido's own input port will not do. It closes with a callback still set, and when a message has just come in, closing waits
    for the callback, and the callback for the interpreter lock that closing holds: the whole process hangs, for good. A Field
    that sends its clock offers that chance up to 72 times a second: 5 of 6 test processes hung within nine closes, and none
    in 84 of this one (2026-12-22)."""

    DELAY = 0.5         # for this long an opened port delivers nothing; then what waited in it, from before, comes all at once

    def __init__(self, port: str):
        meet_midi_server()
        self._in = rtmidi.MidiIn(queue_size_limit=4096)
        names = self._in.get_ports()
        if port not in names:
            raise RuntimeError(f"the MIDI input {port!r} is gone; is the Field still connected, and in normal mode?")
        self._in.ignore_types(sysex=False, timing=False, active_sense=True)
        self._in.open_port(names.index(port))
        self._ready = time.perf_counter() + self.DELAY
        self._new: collections.deque[tuple[float, mido.Message]] = collections.deque()
        self._closing = threading.Event()
        self._thread = threading.Thread(target=self._empty, name="op-bridge-ear", daemon=True)
        self._thread.start()

    def _empty(self) -> None:
        while not self._closing.is_set():
            got = self._in.get_message()
            if got is None:
                time.sleep(0.001)
                continue
            now = time.perf_counter()
            if now >= self._ready:
                with contextlib.suppress(ValueError):       # not a whole message
                    self._new.append((now, mido.Message.from_bytes(got[0])))

    def wait(self) -> None:
        """Until the port delivers."""
        time.sleep(max(0.0, self._ready - time.perf_counter()))

    def heard(self) -> Iterator[tuple[float, mido.Message]]:
        """What came in since the last call, oldest first, each with its perf_counter time."""
        while self._new:
            yield self._new.popleft()

    def close(self) -> None:
        self._closing.set()
        self._thread.join()
        self._in.close_port()

    def __enter__(self) -> "Ear":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# What the Field says about itself. TE's updater page finds a device with MIDI's universal inquiry and then greets it in TE's
# own SysEx format; both questions only read. The answer is text, "product:OP-1;os_version:1.7.3;...".
IDENTITY_REQUEST = (0x7E, 0x7F, 0x06, 0x01)
TE = (0x00, 0x20, 0x76)                         # Teenage Engineering's manufacturer number
GREET = 1


def te_greeting(device: int) -> tuple[int, ...]:
    """The data of the greeting for a device by the number in its identity: 0x40 marks a question, 0x20 that it carries a number of its own (1)."""
    return (*TE, device, 0x40, 0x40 | 0x20, 1, GREET)


def te_file_mode(device: int) -> tuple[int, ...]:
    """The data of the message that opens MTP, as shift + COM and T4 do: TE's command 4 with 1, 2. Field Kit's button does the same."""
    return (*TE, device, 0x40, 0x40 | 0x20, 5, 4, 0, 1, 2)


def te_answer(data: tuple[int, ...]) -> dict[str, str] | None:
    """What a device answered to the greeting, None when the message is something else. The text comes in groups of seven bytes
    behind one that holds their top bits."""
    if len(data) < 9 or data[:3] != TE or data[4] != 0x40 or data[5] & 0x40 or data[7] != GREET or data[8] != 0:
        return None
    text = bytearray()
    for i in range(9, len(data), 8):
        text += bytes(b | (0x80 if data[i] >> k & 1 else 0) for k, b in enumerate(data[i + 1: i + 8]))
    return dict(item.split(":", 1) for item in text.rstrip(b"\0").decode("utf-8", "replace").split(";") if ":" in item)


def clock_bpm(ticks: list[float], digits: int = 1) -> float | None:
    """The tempo of a MIDI clock, 24 ticks a beat, from the moments they came in; None for less than half a beat."""
    return round(60.0 / (24 * float(np.polyfit(np.arange(len(ticks)), ticks, 1)[0])), digits) if len(ticks) > 12 else None


def note_spans(heard: Iterable[tuple[float, mido.Message]]) -> list[tuple[float, float | None, int, int]]:
    """The notes in what the Field sent, as (on, off, MIDI note, velocity) in the order they began. off is None for one that
    was still on at the end."""
    spans: list[list] = []
    sounding: dict[tuple[int, int], int] = {}
    for at, m in heard:
        if m.type not in ("note_on", "note_off"):
            continue
        key = (m.channel, m.note)
        if key in sounding:                 # let go, or struck again without a release in between
            spans[sounding.pop(key)][1] = at
        if m.type == "note_on" and m.velocity:
            sounding[key] = len(spans)
            spans.append([at, None, m.note, m.velocity])
    return [tuple(s) for s in spans]


class Field:
    """One connected OP-1 field: a MIDI output, an optional MIDI input and its USB audio input."""

    def __init__(self, midi_out: str | None = None, midi_in: str | None = None, audio: dict | None = None, channel: int = 0):
        self.midi_out_name = midi_out or find_midi_output()
        self.midi_in_name = midi_in or find_midi_input()
        self.audio = audio or find_audio_input()
        self.channel = channel  # mido channels are 0-based; this is MIDI channel 1
        self._out: mido.ports.BaseOutput | None = None
        self._open_notes: set[tuple[int, int]] = set()   # (channel, note) started by this connection and not yet released
        self._held: set[tuple[str, int]] = set()         # ("pedal", "bend" or "tape", channel) it left down, away from the centre or running
        self.begun: set[tuple[str, int, int]] = set()    # all that it ever set going: ("note", channel, note), or one of the above with 0
        self._state: dict = {}                           # what messages have set on the Field and the state file does not say yet
        self._told: dict | None = None                   # what the state file said, read once: a lane of a score turns a knob many times between notes
        self._state_held = False
        self.armed = False                               # the human has armed the tape: the first note starts a recording
        self.recording_since: float | None = None        # since when what it plays goes onto the tape (perf_counter), None before that

    # ---- lifecycle
    @property
    def connected(self) -> bool:
        return self.midi_out_name is not None

    def open(self) -> "Field":
        if self.midi_out_name is None:
            raise RuntimeError("no OP-1 field MIDI output found; connect it over USB-C and leave it in normal mode")
        meet_midi_server()
        self._out = mido.open_output(self.midi_out_name)
        return self

    def release(self) -> None:
        """Let go of what this connection holds, and only that: its notes, the sustain pedal, which would keep them sounding,
        and the pitch bend, which would detune whatever is played next."""
        for ch, note in sorted(self._open_notes):
            self.note_off(note, ch)
        for what, ch in sorted(self._held):
            if what == "pedal":
                self.cc("sustain_pedal", 0, ch)
            elif what == "bend":
                self.pitch_bend(0, ch)

    def end(self, begun: set[tuple[str, int, int]]) -> None:
        """End what another connection had set going when the Field was unplugged. It may have ended some of it, but nobody knows what
        still reached the Field; ending a thing twice does no harm."""
        if any(what == "tape" for what, _, _ in begun):
            self.cc("tape_stop", 127)
        self._open_notes |= {(ch, note) for what, ch, note in begun if what == "note"}
        self._held |= {(what, ch) for what, ch, _ in begun if what in ("pedal", "bend")}
        self.release()

    def let_go(self) -> None:
        """End what this connection has begun, for a thread that will not come to it any more: a tape it has set going too. Whoever
        still plays on it finds it closed."""
        for what, ch in sorted(self._held):
            if what == "tape":
                self.cc("tape_stop", 127, ch)
        self.release()
        self._out = None

    def close(self) -> None:
        if self._out is not None:
            try:
                self.release()
            finally:
                self._out.close()
                self._out = None
        self.hold_state(False)

    def __enter__(self):
        return self.open()

    def __exit__(self, *exc):
        self.close()

    # ---- what the Field says
    def ear(self) -> Ear:
        """Listen to what the Field sends over MIDI."""
        if self.midi_in_name is None:
            raise RuntimeError("no OP-1 field MIDI input found; connect it over USB-C and leave it in normal mode")
        return Ear(self.midi_in_name)

    def ask(self) -> dict[str, Any]:
        """The Field's `firmware`, and its `tempo_bpm` read off the MIDI clock it sends: None when it sends none, which is the case
        unless it is the one that keeps the time (sync mode beat match) and clock out is on. It says nothing else, not even
        which sound is loaded. Takes about a second."""
        told: dict[str, Any] = {"firmware": None, "tempo_bpm": None}
        if self.midi_in_name is None:
            return told
        ticks: list[float] = []
        with self.ear() as ear:
            ear.wait()
            begin = time.perf_counter()
            self.send(mido.Message("sysex", data=IDENTITY_REQUEST))
            while time.perf_counter() - begin < (1.7 if ticks else 0.3) and not (told["firmware"] and len(ticks) > 24):    # 24 ticks at 40 BPM: 1.5 s
                for at, m in ear.heard():
                    if m.type == "clock":
                        ticks.append(at)
                    elif m.type == "sysex" and m.data[0] == 0x7E and m.data[2:7] == (0x06, 0x02, *TE):
                        self.send(mido.Message("sysex", data=te_greeting(m.data[1])))
                    elif m.type == "sysex":
                        told["firmware"] = (te_answer(tuple(m.data)) or {}).get("os_version", told["firmware"])
                time.sleep(0.005)
        bpm = clock_bpm(ticks)
        if bpm and abs(bpm - round(bpm)) <= 0.2:        # a second of clock tells the tempo to 0.2 BPM: then the whole number is meant
            bpm = float(round(bpm))
        return {**told, "tempo_bpm": bpm}

    def show_files(self) -> None:
        """Open the Field's file mode (mtp.py). MIDI and audio are gone about a second later, until the file session is closed."""
        self.send(mido.Message("sysex", data=te_file_mode(2)))

    # ---- the tape
    def tape_runs(self) -> bool | None:
        """Whether the tape is running, told in silence: then the pairs of all tracks carry a trace of noise. None in stereo mode,
        where the tracks have no pairs of their own."""
        return None if self.audio and self.audio["inputs"] < 8 else len(self._lit_pairs()) > 1

    def _lit_pairs(self) -> list[int]:
        """The tracks whose pairs are not digital zero."""
        with self.recorder() as rec:
            time.sleep(0.15)
        audio = rec.stop().audio
        return [int(name[-1]) for name, (a, b) in usb_layout(audio.shape[1]).items() if name != "main" and audio[:, a - 1: b].any()]

    def selected_track(self) -> int | None:
        """The selected tape track, told in silence: the live sound's pair carries a trace of noise (-126 dB) while nothing plays,
        and the pairs of the other tracks are digital zero while the tape stands still. None when that does not tell: the tape
        runs, or USB audio is in stereo."""
        lit = self._lit_pairs()
        return lit[0] if len(lit) == 1 else None

    def wind(self, bar: int = 1) -> None:
        """Stop the tape, which also ends a recording, and put it at a bar of the song's tempo; bar 1 is its start. Such a bar is
        within 1 ms of where a take that runs through has it."""
        self.cc("tape_stop", 127)
        time.sleep(0.15)
        self.cc("tape_start", 127)
        time.sleep(0.06)
        for _ in range(bar - 1):
            self.cc("tape_next_bar", 127)
            time.sleep(0.02)                    # at 1 ms apart some are lost
        time.sleep(0.2)

    def roll(self, ear: Ear, record: bool = False) -> float:
        """Set the tape going, and recording on the selected track if asked, which takes firmware 1.7.6. Returns the moment
        (perf_counter) it began to run: it says start at once but waits for the next tick of its own clock. Takes timed from
        that tick lay within 1 ms of each other on the tape, timed from the word up to 17 ms apart (2026-12-22)."""
        ear.wait()
        for _ in ear.heard():
            pass                                # what it said before
        asked, begun = time.perf_counter(), False
        self.cc("tape_record" if record else "tape_play", 127)
        while time.perf_counter() - asked < 8.0:        # long enough for a count-in, should the human have that on
            for at, m in ear.heard():
                begun = begun or m.type in ("start", "continue")
                if begun and m.type == "clock":
                    if record:
                        self.recording_since = at
                    return at
            time.sleep(0.0003)
        raise RuntimeError("the tape did not start: the Field sent no start message with a clock after it. The bridge needs the sync mode beat match with clock out on, and for a recording firmware 1.7.6"
                           + (". Nobody knows whether something was recorded: have the human look at the tape before they undo anything" if record else ""))

    # ---- what the messages set
    def _hold(self, what: str, channel: int, held: bool) -> None:
        (self._held.add if held else self._held.discard)((what, channel))
        if held:
            self.begun.add((what, channel, 0))

    def _note_turned(self, knob: str, value: int) -> None:
        """What a message turned on the loaded sound. It stays turned when another sound is loaded, and only a visit to the Field's
        files shows it, so until then this is the trace of it. A roll of the dice changes everything, a reset brings everything back,
        and the octave is no part of the sound."""
        told = self._told = self._told or read_state()
        mode = self._state.get("mode") or told.get("mode")
        slot = self._state.get(f"{mode}_slot") or told.get(f"{mode}_slot")
        if not slot:
            return
        place = f"{mode} {slot}"
        turned = self._state.setdefault("turned", {}).setdefault(place, dict((told.get("turned") or {}).get(place, {})))
        if knob in ("randomize", "reset"):
            turned.clear()
            turned.update({"randomized": True} if knob == "randomize" else {})
        else:
            turned[knob] = value
        self._note_state()

    def _note_state(self, **fields) -> None:
        self._state.update(fields)
        if not self._state_held:
            self._write_state()

    def hold_state(self, held: bool) -> None:
        """hold_state(True) before sending events in time: what they set is remembered but not written, so no file write
        falls between two notes. hold_state(False) writes it."""
        self._state_held = held
        if not held:
            self._write_state()

    def _write_state(self) -> None:
        if not self._state:
            return
        fields, self._state, self._told = self._state, {}, None
        try:
            update_state(**fields, source="bridge")
        except OSError as e:        # the music goes on; get_status will show an older state
            print(f"op-bridge: could not save what the Field was set to: {e}", file=sys.stderr)

    # ---- messages
    def send(self, msg: mido.Message) -> None:
        assert self._out is not None, "Field is not open"
        self._out.send(msg)

    def note_on(self, note: int, velocity: int = 100, channel: int | None = None) -> None:
        ch = self.channel if channel is None else channel
        self.send(mido.Message("note_on", note=note, velocity=velocity, channel=ch))
        self._open_notes.add((ch, note))
        self.begun.add(("note", ch, note))
        if self.armed:
            self.armed, self.recording_since = False, time.perf_counter()

    def note_off(self, note: int, channel: int | None = None) -> None:
        ch = self.channel if channel is None else channel
        self.send(mido.Message("note_off", note=note, velocity=0, channel=ch))
        self._open_notes.discard((ch, note))

    def cc(self, control: int | str, value: int, channel: int | None = None) -> None:
        control = cc_number(control)
        ch = self.channel if channel is None else channel
        self.send(mido.Message("control_change", control=control, value=int(value), channel=ch))
        if control == CC["sustain_pedal"]:
            self._hold("pedal", ch, value > 0)
        elif control in (CC["tape_play"], CC["tape_record"], CC["tape_stop"]):
            self._hold("tape", ch, control != CC["tape_stop"])
        elif control in KNOBS or control in (CC["randomize"], CC["reset"]):
            self._note_turned(KNOBS.get(control) or ("randomize" if control == CC["randomize"] else "reset"), int(value))
        elif control == CC["tempo"]:
            self._note_state(tempo_bpm=cc_value_to_tempo(int(value)))
        elif control == CC["mode"] and value in MODE_VALUES.values():
            self._note_state(mode=next(m for m, v in MODE_VALUES.items() if v == value))
        elif control == CC["slot_select"] and value >= 64 and ch < 8:       # the channel is the slot, in the mode the Field is in
            self._note_state(**{f"{self._state.get('mode') or read_state().get('mode') or 'synth'}_slot": ch + 1})

    def program_change(self, program: int, channel: int | None = None) -> None:
        self.send(mido.Message("program_change", program=program, channel=self.channel if channel is None else channel))
        if 0 <= program <= 7:
            self._note_state(mode="synth", synth_slot=program + 1)
        elif 8 <= program <= 15:
            self._note_state(mode="drum", drum_slot=program - 7)

    def pitch_bend(self, value: int, channel: int | None = None) -> None:
        # mido: -8192 .. 8191
        ch = self.channel if channel is None else channel
        self.send(mido.Message("pitchwheel", pitch=int(value), channel=ch))
        self._hold("bend", ch, value != 0)

    def select_synth_slot(self, slot: int) -> None:
        """slot 1-8 -> program change 0-7"""
        self.program_change(slot - 1)

    def select_drum_slot(self, slot: int) -> None:
        """slot 1-8 -> program change 8-15"""
        self.program_change(8 + slot - 1)

    def set_mode(self, mode: str) -> None:
        self.cc("mode", MODE_VALUES[mode])

    def all_notes_off(self) -> None:
        """Every channel: all notes off, the sustain pedal up and the pitch bend back to the centre, whoever set them."""
        for ch in range(16):
            self.cc("all_notes_off", 0, ch)
            self.cc("sustain_pedal", 0, ch)
            self.pitch_bend(0, ch)
        self._open_notes.clear()

    def clock(self) -> None:
        self.send(mido.Message("clock"))

    # ---- recording
    def duplex_recorder(self, playback: np.ndarray, gain: float = 1.0, blocksize: int = 256) -> "DuplexRecorder":
        """Record the Field while playing `playback` (mono or frames x 2, at the device rate) into its USB input."""
        if self.audio is None:
            raise RuntimeError("no OP-1 field audio input found")
        return DuplexRecorder(device=self.audio["index"], channels=self.audio["inputs"], playback=playback, samplerate=int(self.audio["samplerate"]), blocksize=blocksize, gain=gain)

    def recorder(self, channels: int | None = None, samplerate: int | None = None, blocksize: int = 256) -> Recorder:
        if self.audio is None:
            raise RuntimeError("no OP-1 field audio input found")
        return Recorder(
            device=self.audio["index"],
            channels=channels or self.audio["inputs"],
            samplerate=int(samplerate or self.audio["samplerate"]),
            blocksize=blocksize,
        )

    def stream_recorder(self, path: str) -> "StreamRecorder":
        """A recorder of every USB channel that writes straight to `path`."""
        if self.audio is None:
            raise RuntimeError("no OP-1 field audio input found")
        return StreamRecorder(self.audio["index"], self.audio["inputs"], path, int(self.audio["samplerate"]))


# --------------------------------------------------------------------------- long captures

class StreamRecorder(_CountedStream):
    """Records an input device straight to a WAV file, for captures too long to hold in memory."""

    def __init__(self, device: int, channels: int, path: str, samplerate: int = 44100, blocksize: int = 1024):
        import queue
        self.device, self.channels, self.path, self.samplerate, self.blocksize = device, channels, path, samplerate, blocksize
        self._q: "queue.Queue[np.ndarray | None]" = queue.Queue()
        self._writer: threading.Thread | None = None
        self.frames = 0
        self.marks: list[tuple[str, int]] = []
        self.peak_history: list[float] = []  # peak per block, for silence detection
        self._lock = threading.Lock()

    def _callback(self, indata, frames, time_info, status):
        self._heard_at = time.perf_counter()
        self._q.put(indata.copy())
        with self._lock:
            self.frames += frames
            self.peak_history.append(float(np.abs(indata).max()))

    def _write_loop(self):
        import soundfile as sf
        with sf.SoundFile(self.path, mode="w", samplerate=self.samplerate, channels=self.channels, subtype="FLOAT") as f:
            while True:
                block = self._q.get()
                if block is None:
                    break
                f.write(block)

    def start(self) -> "StreamRecorder":
        self._open_stream()
        # the writer (which creates the file) starts only once the stream exists, so a failed open leaves no thread behind
        self._writer = threading.Thread(target=self._write_loop, daemon=True)
        self._writer.start()
        self._heard_at = time.perf_counter()        # a stream may also open and never deliver
        try:
            self._start_stream()
        except BaseException:
            self._q.put(None)
            raise
        return self

    def mark(self, label: str) -> int:
        with self._lock:
            idx = self.frames
        self.marks.append((label, idx))
        return idx

    def recent_peak(self, seconds: float) -> float:
        n = max(1, int(seconds * self.samplerate / self.blocksize))
        with self._lock:
            hist = self.peak_history[-n:]
        return max(hist) if hist else 0.0

    def stop(self) -> tuple[str, int]:
        """Close the stream, finish the file and return its path and frame count; a second call only returns them."""
        if self._stream is not None:
            try:
                self._close_stream()
            finally:
                self._q.put(None)
                if self._writer is not None:
                    self._writer.join(timeout=30)
        return self.path, self.frames


class DuplexRecorder(Recorder):
    """Records the Field's USB input while playing audio into its USB output through one full-duplex stream.
    Two separate streams on the same device stall each other on macOS; one stream does both and keeps
    the playback and the recording sample-aligned: frame 0 of both is the same. `playback` begins there, and `cue` adds more
    while the stream runs. Audio is mono or frames x 2."""

    def __init__(self, device: int, channels: int, playback: np.ndarray, samplerate: int = 44100, blocksize: int = 256, gain: float = 1.0):
        super().__init__(device, channels, samplerate, blocksize)
        self.gain = gain
        self.sent = 0           # frames it has played so far
        self._cues: list[tuple[int, np.ndarray]] = []
        self.cue(playback, 0)

    def cue(self, audio: np.ndarray, at: int) -> None:
        """Play `audio` from frame `at` of the stream on, over whatever else is cued there. What lies before the frame the stream
        has reached is not heard."""
        pb = np.asarray(audio, dtype=np.float32)
        pb = pb[:, None] if pb.ndim == 1 else pb
        pb = np.repeat(pb, 2, axis=1) if pb.shape[1] == 1 else pb[:, :2]
        self._cues = [*self._cues, (int(at), np.clip(pb * self.gain, -1.0, 1.0))]       # a new list: the stream reads the old one meanwhile

    def played(self, first: int, last: int) -> np.ndarray:
        """What is cued for the frames from `first` to `last`, left and right."""
        out = np.zeros((last - first, 2), np.float32)
        for at, audio in self._cues:
            a, b = max(first, at), min(last, at + len(audio))
            if b > a:
                out[a - first: b - first] += audio[a - at: b - at]
        return out

    def _make_stream(self):
        return sd.Stream(device=(self.device, self.device), channels=(self.channels, 2), samplerate=self.samplerate, blocksize=self.blocksize, dtype="float32", callback=self._duplex_callback)

    def _duplex_callback(self, indata, outdata, frames, time_info, status):
        self._callback(indata, frames, time_info, status)
        outdata[:] = self.played(self.sent, self.sent + frames)
        self.sent += frames
