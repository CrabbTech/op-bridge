"""A Field made of software, for the tools that play and listen: it takes the bridge's own MIDI messages and its recorder
returns the sound they make, 8 ms late, on the selected tape track of the ten USB channels with a louder main mix beside it.
Synth slots play harmonic tones, or a Patch where a test puts one, drum keys play one-shots, and earlier takes can sound on
other tracks. Its slots hold preset files, which it shows over USB in its file mode. Nothing here opens a MIDI port, an audio or
a USB device, and unless a test asks for real time, waiting takes none: the bridge's clock is a number that its own sleeps move on."""
import contextlib
import copy
import math
import random
import struct
import time
from dataclasses import dataclass, field as made_by

import mido
import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve

from op_bridge import device, library as LB, mtp, player, presets as P, seed, soundcheck, tape
from op_bridge.device import CC, GREET, IDENTITY_REQUEST, KNOBS, TE, DuplexRecorder, Ear, Field, Recorder, Recording, cc_value_to_tempo, note_spans, te_file_mode
from op_bridge.sampler import SAMPLER_SPAN_FRAMES

SR = 44100
LATENCY = 0.008
INPUT_LATENCY = 0.2         # the Mac's audio comes back later than the Field's own sound, as measured on the real one
VOCODER_LATENCY = 0.13      # with this the vocoder tool reports the +6 to +9 ms it measured on the real one
TAPE_EARLY = 0.004          # what is on the tape sounds this much earlier, against the clock, than it did while it was recorded


class Clock:
    """Stands in for the time module: sleep returns at once with the clock moved on, and looking at it takes 20 microseconds."""
    def __init__(self):
        self.now = 1000.0

    def __getattr__(self, name):
        return getattr(time, name)

    def sleep(self, seconds):
        self.now += max(0.0, seconds)

    def perf_counter(self):
        self.now += 2e-5
        return self.now

    monotonic = perf_counter


def tone(midi: int, seconds: float, release: float = 0.08, bends=()) -> np.ndarray:
    """A held note: eight harmonics, a 3 ms attack, and a release after `seconds` that ends in silence, not in a click.
    `bends` are (seconds, semitones) from which the pitch is another one."""
    t = np.arange(int((seconds + 5 * release) * SR)) / SR
    env = np.minimum(1.0, t / 0.003) * np.where(t < seconds, 1.0, np.exp(-(t - seconds) / release))
    hz = 440.0 * 2 ** ((midi - 69) / 12)
    turns = hz * t
    if bends:
        semitones = np.array([0.0, *(s for _, s in bends)])[np.searchsorted([at for at, _ in bends], t, side="right")]
        turns = np.cumsum(hz * 2 ** (semitones / 12)) / SR
    return _faded(0.25 * env * sum(np.sin(2 * np.pi * h * turns) / h for h in range(1, 9) if hz * h < 18000))


def _faded(x: np.ndarray) -> np.ndarray:
    """The sound with its last 100 ms, or its last third, drawn down to nothing."""
    n = min(len(x) // 3, SR // 10)
    x[-n:] *= np.cos(np.linspace(0, np.pi / 2, n)) ** 2
    return x.astype(np.float32)


def drum(midi: int) -> np.ndarray:
    """A one-shot, a different one for every key: a falling low tone on the lowest two keys, else a burst of noise."""
    t = np.arange(int(0.25 * SR)) / SR
    if midi <= 54:
        return _faded(0.8 * np.sin(2 * np.pi * (50 * t + 60 * 0.03 * (1 - np.exp(-t / 0.03)))) * np.exp(-t / 0.08))
    noise = np.random.default_rng(midi).standard_normal(len(t))
    return _faded(0.25 * np.concatenate([[0.0], np.diff(noise)]) * np.exp(-t / (0.02 + 0.004 * (midi - 55))))


def bell(midi: int) -> np.ndarray:
    """A key of another kit: a short tone in the middle of the spectrum, higher from key to key."""
    t = np.arange(int(0.25 * SR)) / SR
    return _faded(0.4 * np.sin(2 * np.pi * 500 * 2 ** ((midi - 53) / 16) * t) * np.exp(-t / 0.06))


@dataclass
class _Strike:
    """One start of a patch's envelope: when the key went down, when it was let go, when another note took the voice away, and
    the keys it sounds one after another, each from its moment on."""
    on: float
    velocity: int
    keys: list[tuple[float, int]]
    begins: float                       # the pitch the voice had, where a glide begins
    off: float = math.inf
    cut: float = math.inf


@dataclass(frozen=True)
class Patch:
    """A sound in a synth slot of the software Field. Times are in seconds. It comes 2 to 14 ms after the key, as on the real one,
    where one take was 2 to 7 ms late and another 4 to 15; its tremolo and vibrato run on from note to note, so no two are alike."""
    level: float = 0.2                  # the RMS of its loudest key, struck at 127
    attack: float = 0.003               # straight up to the full level
    decay: float = 0.0                  # then towards `sustain`, 63 % of the way in this time; 0 for one that stays up
    sustain: float = 1.0                # what is left of the level in the end, while the key is held
    release: float = 0.03               # after the key: 60 dB down in seven times this
    reverb: tuple[float, float] = (0.0, 0.0)        # how loud beside the dry sound, and the seconds in which it falls by 60 dB
    echo: tuple[float, float] = (0.0, 0.0)          # the seconds between repeats, and what each has left of the one before
    tremolo: tuple[float, float] = (0.0, 0.0)       # times a second, and how many dB it goes down
    vibrato: tuple[float, float] = (0.0, 0.0)       # times a second, and cents to either side
    width: float = 0.0                  # 0: left and right are the same; 1: they have nothing in common
    velocity: float = 10.0              # dB between a key struck at 40 and one at 127
    dull: float = 1.0                   # harmonic h has the level h ** -dull ...
    opens: float = 0.0                  # ... and struck at 40 it is duller by this
    register: tuple[int, float] = (60, 0.0)         # the key where it is loudest, and the dB it loses with every octave away from it
    lowest: int = 0                     # the keys below are silent
    octave: int = 0                     # where it sounds beside the key
    mode: str = "poly"                  # mono: the last key pressed has the one voice, and strikes anew; legato: only when no other is held
    glide: float = 0.0                  # how long the one voice takes from pitch to pitch

    def gain_db(self, key: float, velocity: int) -> float:
        """What a key and its velocity take off the full level."""
        return -240.0 if key < self.lowest else -self.register[1] * abs(key - self.register[0]) / 12 - self.softer(velocity) * self.velocity

    @staticmethod
    def softer(velocity: int) -> float:
        """0 for a key struck at 127, 1 for one struck at 40."""
        return math.log(127 / velocity) / math.log(127 / 40)

    def envelope(self, t: np.ndarray, held: float) -> np.ndarray:
        """Its level `t` seconds after a key went down that is held for `held`, 1 where it is full."""
        def down(t):
            fallen = np.exp(-np.maximum(0.0, t - self.attack) / self.decay) if self.decay else 1.0
            return np.minimum(1.0, t / self.attack) * (self.sustain + (1 - self.sustain) * fallen)
        return np.where(t < held, down(t), down(min(held, 1e6)) * np.exp(-np.maximum(0.0, t - held) / self.release))

    def strikes(self, notes: list[tuple[float, float, int, int]]) -> list[_Strike]:
        """What its voices make of the keys, given as (on, off, note, velocity)."""
        if self.mode == "poly":
            return [_Strike(on, v, [(on, n)], n, off) for on, off, n, v in notes]
        out: list[_Strike] = []
        had = None                                              # the key that has the voice
        for at in sorted({t for note in notes for t in note[:2]}):
            has = max((n for n in notes if n[0] <= at < n[1]), key=lambda n: n[0], default=None)
            if has is had:
                continue
            if has is None:
                out[-1].off = at
            elif had and self.mode == "legato":
                out[-1].keys.append((at, has[2]))
            else:
                if out:
                    out[-1].cut = at
                out.append(_Strike(at, has[3], [(at, has[2])], self.pitch(out[-1], np.array([at]))[0] if out else has[2]))
            had = has
        return out

    def pitch(self, strike: _Strike, at: np.ndarray) -> np.ndarray:
        """The key, or the point between two keys, that a strike sounds at some moments."""
        pitch = np.full(len(at), float(strike.begins))
        for i, (since, key) in enumerate(strike.keys):
            was = strike.begins if i == 0 else self.pitch(_Strike(strike.on, 0, strike.keys[:i], strike.begins), np.array([since]))[0]
            there = np.clip((at - since) / self.glide, 0.0, 1.0) if self.glide else 1.0
            pitch = np.where(at >= since, was + (key - was) * there, pitch)
        return pitch

    def voice(self, strike: _Strike, until: float) -> np.ndarray:
        """One strike as stereo audio, from its beginning to `until` at the latest."""
        t = np.arange(max(0, int((min(strike.cut + 0.005, strike.off + 12 * self.release, until) - strike.on) * SR))) / SR
        pitch = self.pitch(strike, strike.on + t)
        loud = self.envelope(t, strike.off - strike.on) * 10 ** (-self.register[1] * np.abs(pitch - self.register[0]) / 240) * (pitch > self.lowest - 0.5)
        loud *= 10 ** ((-self.softer(strike.velocity) * self.velocity - self.tremolo[1] * (0.5 + 0.5 * np.sin(2 * np.pi * self.tremolo[0] * (strike.on + t)))) / 20)
        loud *= np.clip((strike.cut + 0.005 - strike.on - t) / 0.005, 0.0, 1.0)
        hz = 440.0 * 2 ** ((pitch + 12 * self.octave - 69 + self.vibrato[1] / 100 * np.sin(2 * np.pi * self.vibrato[0] * (strike.on + t))) / 12)
        turns = np.cumsum(2 * np.pi * hz) / SR
        parts = {h: h ** -(self.dull + self.opens * self.softer(strike.velocity)) for h in range(1, 17) if h == 1 or h * hz.max(initial=0.0) < 18000}
        loud *= self.level / math.sqrt(sum(a * a for a in parts.values()) / 2)
        left, other = (loud * sum(a * wave(h * turns) for h, a in parts.items()) for wave in (np.sin, np.cos))
        return np.stack([left, (1 - self.width) * left + math.sqrt(1 - (1 - self.width) ** 2) * other], axis=1)

    def sound(self, notes: list[tuple[float, float, int, int]], t0: float, t1: float) -> np.ndarray:
        """What comes out of it between two moments, left and right, for the keys pressed so far. What they left ringing counts too."""
        late = [(on + self.late(on), off + self.late(off), n, v) for on, off, n, v in notes if off > t0 - 10]
        begin = min([t0, *(on for on, *_ in late)])
        out = np.zeros((int(round((t1 - begin) * SR)), 2))
        for strike in self.strikes(late):
            s = int((strike.on - begin) * SR)
            v = self.voice(strike, t1)[: max(0, len(out) - s)]
            out[s: s + len(v)] += v
        if self.echo[1]:
            step, dry = int(self.echo[0] * SR), out.copy()
            for k in range(1, min(int(math.log(1e-5) / math.log(self.echo[1])), len(out) // step) + 1):
                out[k * step:] += self.echo[1] ** k * dry[: -k * step]
        if self.reverb[0]:
            room = np.random.default_rng(7).standard_normal((int(1.2 * self.reverb[1] * SR), 2))
            room *= np.exp(-np.arange(len(room)) / SR * math.log(1000) / self.reverb[1])[:, None]
            out += self.reverb[0] * fftconvolve(out, room / np.sqrt((room ** 2).sum(axis=0)), axes=0)[: len(out)]
        return out[len(out) - int((t1 - t0) * SR):].astype(np.float32)

    @staticmethod
    def late(at: float) -> float:
        """How long after a message its sound comes: another time for every second, the same for the keys of one chord."""
        return LATENCY + 0.006 * math.sin(2.3 * at)


class _Port:
    """The MIDI port under the bridge's Field: it writes down every message with its time instead of sending it."""
    def __init__(self, field: "VirtualField"):
        self.field = field

    def send(self, msg):
        if msg.type == "program_change" and msg.program == self.field.fail_on_program:
            raise OSError("the port is gone")
        now = self.field.timer.perf_counter()
        if self.field.unplugged():
            return                      # nobody takes it, and nobody says so
        self.field.log.append((now, msg))
        if msg.type == "sysex":
            self.field.answer(tuple(msg.data))
        elif msg.type == "control_change":
            if msg.control == CC["tempo"] and self.field.clock_bpm:
                self.field.clock_bpm = cc_value_to_tempo(msg.value)
            if self.field.tape:
                self.field.tape.told(msg.control, now)
            self.field.turn(msg.control, msg.value, now)

    def close(self):
        pass


# --------------------------------------------------------------------------- its sounds as files

def preset(engine: str = "dimension", name: str = "holocene", **settings) -> P.PresetFile:
    """A preset file as the Field writes it: a factory one of an engine, with a short preview for its audio, or a kit."""
    meta = {"adsr": [64, 10746, 32767, 4000, 2048, 64, 18432, 18021], "fx_active": False, "fx_params": [8000] * 4 + [0] * 4, "fx_type": "delay", "lfo_active": False,
            "lfo_params": [16000, 0, 0, 16000, 0, 0, 0, 0], "lfo_type": "tremolo", "name": name, "octave": 0, "original_folder": engine, "mtime": 1411622000.0, "type": engine}
    channels, seconds = 1, 0.1
    if engine == "drum":
        channels, seconds = 2, 2.4
        spans = [int(i * 0.1 / P.DRUM_BANK_SECONDS * (P.DRUM_POSITION_SPAN - 1)) for i in range(25)]
        meta.update({"drum_version": 2, "stereo": True, "start": spans[:24], "end": spans[1:], "pitch": [0] * 24, "playmode": [P.DRUM_PLAYMODE_DEFAULT] * 24, "reverse": [P.DRUM_DIRECTION_FORWARD] * 24,
                     "volume": [P.DRUM_GAIN_UNITY] * 24, "pan": [P.DRUM_PAN_CENTRE] * 24, "pan_ab": [False] * 24, "attack": [0] * 24, "fademode": [0] * 24, "dyna_env": list(P.DRUM_ENVELOPE_DEFAULT)})
        del meta["adsr"]
    else:
        meta.update({"synth_version": 3, "knobs": [(a + b) // 2 for a, b in P.RANGES["synth"][engine]] + [0] * 4})
        if engine == "sampler":
            meta.update({"knobs": [0, 0, 546, 546, 12000, 0, 0, 8192], "base_freq": 261.6256, "fade": 0, "stereo": False})
    meta.update(settings)
    frames = int(seconds * SR)
    audio = (3000 * np.sin(np.arange(frames * channels) * (1 + sum(map(ord, name)) % 50) / 40)).astype("<i2").tobytes()
    chunks = [(b"FVER", struct.pack(">I", 0xA2805140)), (b"COMM", P.comm_chunk(channels, frames, SR)), (b"SSND", struct.pack(">II", 0, 0) + audio)]
    return P.PresetFile(b"AIFC", chunks, {k: v for k, v in meta.items() if v is not None})


def shelve(home: str, *presets: P.PresetFile, origin: str = "the Field") -> list[str]:
    """Put presets into the library of a home, and return what they are called there."""
    known = LB.load(home)
    ids = [LB.add(home, known, P.preset_bytes(p), p.name, origin)["id"] for p in presets]
    LB.save(home, known)
    return ids


@dataclass
class _Slot:
    """A sound in a slot: what the screen calls it, as it was saved, and its settings with every knob as it stands now."""
    name: str
    saved: P.PresetFile
    now: dict = made_by(default_factory=dict)

    def __post_init__(self):
        self.now = self.now or {**copy.deepcopy(self.saved.meta), "name": self.name}

    def file(self) -> bytes:
        return P.preset_bytes(P.PresetFile(self.saved.form_type, self.saved.chunks, self.now))


class _FilePipe:
    """The software Field's end of the USB cable in file mode. It answers MTP as the real one did on 2026-12-22, and has what went
    wrong there: a slot that is read again after it was written on the same visit gets no answer, and whole files are not to
    be asked for at all."""
    packet = 512

    def __init__(self, field: "VirtualField"):
        self.field, self.out, self.written, self.command, self.coming = field, [], set(), None, None
        self.over = False                               # the session was closed: that alone takes the Field out of this mode
        self.paths: list[str] = []
        for place, slot in field.slots.items():
            self._path(f"{place.replace(' ', '/slots/')}/{slot.name}.aif")
        for path in (*(f"{k}/slots/{n}/" for k in ("synth", "drum") for n in range(1, 9)), "tapes/2026-356#01/track_1.wav", *field.own):
            self._path(path)

    def _path(self, path: str) -> None:
        parts = path.strip("/").split("/")
        for i in range(1, len(parts) + 1):
            p = "/".join(parts[:i]) + ("/" if i < len(parts) or path.endswith("/") else "")
            if p not in self.paths:
                self.paths.append(p)

    def _content(self, path: str) -> bytes:
        kind, folder, *rest = path.split("/")
        return self.field.slots[f"{kind} {rest[0]}"].file() if folder == "slots" else self.field.own.get(path, b"")

    def write(self, data: bytes, ms: int = 0) -> None:
        if self.field.unplugged():
            raise mtp.Stalled("the Field took no more data (e00002c0)")
        self.field.visited(len(data))
        _, kind, code, transaction = struct.unpack("<IHHI", data[:12])
        if kind == 1:
            self.command = code, struct.unpack(f"<{(len(data) - 12) // 4}I", data[12:]), transaction
            if code in (mtp.SEND_INFO, mtp.SEND):
                return                                              # what is to be sent comes next
            data = data[:12]
        self._do(*self.command, data[12:])

    def _answer(self, transaction: int, data: bytes | None = None, code: int = mtp.OK, *params: int) -> None:
        if data is not None:
            self.out.append(struct.pack("<IHHI", 12 + len(data), 2, 0, transaction) + data)
        self.out.append(struct.pack(f"<IHHI{len(params)}I", 12 + 4 * len(params), 3, code, transaction, *params))

    def _do(self, code: int, params: tuple[int, ...], transaction: int, data: bytes) -> None:
        if code == mtp.OPEN:
            self._answer(0, None, 0x2002 if self.field.opens_no_session else mtp.OK)
        elif code == mtp.STORAGES:
            self._answer(transaction, struct.pack("<II", 1, 0x10001))
        elif code == mtp.HANDLES:
            parent = "" if params[2] == mtp.ROOT else self.paths[params[2] - 1]
            inside = [i for i, p in enumerate(self.paths, 1) if p.startswith(parent) and p != parent and "/" not in p[len(parent):].rstrip("/")]
            self._answer(transaction, struct.pack(f"<I{len(inside)}I", len(inside), *inside))
        elif code == mtp.INFO:
            path = self.paths[params[0] - 1]
            folder = path.endswith("/")
            about = struct.pack("<IHHIHIIIIIIIHII", 0x10001, mtp.FOLDER if folder else 0x3007, 0, 0 if folder else len(self._content(path)), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
            self._answer(transaction, about + mtp._text(path.rstrip("/").split("/")[-1]) + mtp._text("") + mtp._text("20261222T100000") + mtp._text(""))
        elif code == mtp.PARTIAL:
            path = self.paths[params[0] - 1]
            if path.rsplit("/", 1)[0] in self.written or path in self.field.stalls_at:
                return                                              # no answer comes
            self.field.timer.sleep(self.field.slow)
            piece = self._content(path)[params[1]: params[1] + params[2]]
            self._answer(transaction, piece, mtp.OK, len(piece))
        elif code == mtp.SEND_INFO:
            self.coming = self.paths[params[1] - 1].rstrip("/"), mtp._read_text(data, 52)[0]
            self._answer(transaction)
        elif code == mtp.SEND:
            folder, name = self.coming
            self.written.add(folder)
            self.field.take(folder.replace("/slots/", " "), name.rsplit(".", 1)[0], data)
            self._answer(transaction)
        elif code == mtp.CLOSE:
            self._answer(transaction)
            self.over = True
        else:
            raise AssertionError(f"the Field does not take operation {code:04x} well")

    def read(self, ms: int = 0) -> bytes:
        if not self.out or self.field.unplugged(0):
            raise mtp.Stalled("the Field stopped answering (e0004051)")
        self.field.visited(len(self.out[0]))
        return self.out.pop(0)

    def cancel(self, transaction: int) -> bool:
        return True

    def close(self) -> None:
        if self.field.in_file_mode and self.over and not self.field.gone_for_good:
            self.field.in_file_mode = False
            self.field.on_file_mode("normal mode")


class _VirtualEar:
    """What the software Field sends from half a second after somebody starts to listen, as on the real one: its answers, its
    clock, the notes its sequencer makes, and what a player does (VirtualField.player, timed from then on)."""
    def __init__(self, field: "VirtualField"):
        self.field, self.begin = field, field.timer.perf_counter() + Ear.DELAY
        self.until = self.begin                         # everything up to here has been handed over
        self.playing = [(self.begin + at, m) for at, m in field.player]
        self.waiting: list = []                         # what the player did that nobody has asked for yet
        self.come: list = []                            # what has come in and was not read yet
        field.ears.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self in self.field.ears:
            self.field.ears.remove(self)

    def played(self, now):
        """What the player has done by now sounds, whether or not anybody has listened yet."""
        while self.playing and self.playing[0][0] <= now:
            self.waiting.append(self.playing.pop(0))
            self.field.log.append(self.waiting[-1])

    def wait(self):
        self.field.timer.sleep(max(0.0, self.begin - self.field.timer.perf_counter()))

    def heard(self):
        """What came in since the last call, one message after another; a caller that stops in between finds the rest next time."""
        now = self.field.timer.perf_counter()
        if now >= self.begin and not self.field.unplugged(0):
            self.played(now)
            out = [(now, self.field.answers.pop(0)) for _ in list(self.field.answers)] + self.waiting
            self.waiting = []
            if self.field.clock_bpm:
                step = 60 / 24 / self.field.clock_bpm
                out += [(i * step, mido.Message("clock")) for i in range(int(self.until / step) + 1, int(now / step) + 1)]
            if self.field.tape:
                out += [(at, m) for at, m in self.field.tape.said if self.until < at <= now]
            if self.field.sequencer:
                for on, off, note, velocity in self.field.sequencer(self.field.held(now), now):
                    out += [(at, mido.Message(kind, note=note, velocity=v)) for at, kind, v in ((on, "note_on", velocity), (off, "note_off", 0)) if self.until < at <= now]
            self.until = now
            self.come += sorted(out, key=lambda m: m[0])
        while self.come:
            yield self.come.pop(0)


class _Tape:
    """The tape of the software Field from firmware 1.7.6 on, as it was measured on 2026-12-22. CC 107 starts it recording, and
    switches that off and on while it runs; CC 105 only plays; CC 104 ends both. It says start (or continue, away from its
    beginning) at once, and begins to run with the next tick of the clock. What is recorded lies on top of what was there, a
    little softer than it was live, and is played back a little early."""
    def __init__(self, field: "VirtualField", records: bool):
        self.field, self.records = field, records
        self.at = 0.0                               # where it stands or began to run, in seconds of tape
        self.began: float | None = None             # when it began to run; None while it stands
        self.recording: float | None = None         # since when it records
        self.runs: list = []                        # (began, ended, place): what it has played so far
        self.clips: list = []                       # (made at, track, place, stereo audio)
        self.said: list = []                        # start, continue and stop, with their times

    def told(self, cc: int, now: float) -> None:
        here = self.at + (max(0.0, now - self.began) if self.began is not None else 0.0)
        bpm = self.field.clock_bpm or 120.0
        bar, tick = 240.0 / bpm, 60.0 / 24 / bpm
        if cc in (CC["tape_play"], CC["tape_record"]):
            if self.began is None:
                self.began = (int((now + 0.001) / tick) + 1) * tick
                self.said.append((now + 0.001, mido.Message("start" if self.at == 0 else "continue")))
                self.recording = self.began if cc == CC["tape_record"] else None
            elif cc == CC["tape_record"]:
                self.recording = now if self.recording is None else self.keep(now)
        elif cc == CC["tape_stop"]:
            self.recording = None if self.recording is None else self.keep(now)
            if self.began is not None:
                self.runs.append((self.began, now, self.at))
            self.at, self.began = here, None
            self.said.append((now, mido.Message("stop")))
        elif self.began is None and cc in (CC["tape_start"], CC["tape_next_bar"]):
            self.at = 0.0 if cc == CC["tape_start"] else (int(here / bar + 1e-6) + 1) * bar

    def keep(self, now: float) -> None:
        if self.records:
            heard, dry = self.field.live(self.recording, now), self.field.dry(self.recording, now)
            heard = 0.6 * (heard if dry is None else heard + dry)
            self.clips.append((now, self.field.track, self.at + self.recording - self.began, heard * np.array(self.field.pan, np.float32)))

    def sound(self, t0: float, t1: float) -> np.ndarray:
        """What it plays between two moments: four stereo tracks side by side."""
        out = np.zeros((int((t1 - t0) * SR), 8), np.float32)
        for began, ended, place in [*self.runs, *([(self.began, t1, self.at)] if self.began is not None else [])]:
            for made, track, start, audio in self.clips:
                if made > began:
                    continue                        # recorded during this run or later
                first = int(round((began + start - place - TAPE_EARLY - t0) * SR))
                a, b = max(0, first, int((began - t0) * SR)), min(len(out), first + len(audio), int((ended - t0) * SR))
                if b > a:
                    out[a:b, 2 * track - 2: 2 * track] += audio[a - first: b - first]
        return out


def arpeggio(step: float = 0.125, length: float = 0.8):
    """A sequencer for VirtualField: the held notes one after another in the order they were pressed, one every `step` seconds
    for as long as a key is down, each lasting `length` of a step. It starts anew when a key is pressed after all were let go."""
    def plays(held, now):
        chords: list[list] = []
        for h in held:
            if chords and h[0] < max(off for _, off, _, _ in chords[-1]):
                chords[-1].append(h)
            else:
                chords.append([h])
        out = []
        for chord in chords:
            t, i = chord[0][0], 0
            while t < max(off for _, off, _, _ in chord) - step / 2:       # let go before half a step has passed, it starts no other
                down = [h for h in chord if h[0] <= t + 1e-3 and t < h[1]]
                out.append((t, t + length * step, *down[i % len(down)][2:]))
                t, i = t + step, i + 1
        return out
    return plays


def loop(notes, beats: float = 4.0, bpm: float = 120.0):
    """A sequencer that runs by itself, as PATTERN does with HOLD lit: (beat, length, note, velocity) over and over, since long ago."""
    def plays(held, now):
        spb = 60 / bpm
        first = int((now - 60) / (beats * spb))
        return [((k * beats + b) * spb, (k * beats + b + n) * spb, note, v) for k in range(first, int(now / (beats * spb)) + 1) for b, n, note, v in notes]
    return plays


class VirtualField(Field):
    def __init__(self, slots=None, plays=None, own=None, dead_keys=(), pan=(1.0, 1.0), sequencer=None, silent=False, track=1, takes=None, tape_seconds=None, player=(), bend_range=12, input_on=True, firmware="1.7.3",
                 clock_bpm=None, closing=0.13, tape_records=True, patches=None, stereo=False):
        super().__init__(midi_out="virtual", midi_in="virtual", audio={"index": 0, "name": "virtual", "inputs": 2 if stereo else 10, "outputs": 2, "samplerate": float(SR)})
        self.log: list[tuple[float, object]] = []       # every message sent, with its time
        self.dead_keys, self.pan, self.silent = set(dead_keys), pan, silent
        self.sequencer = sequencer                      # makes its own notes of the held ones: arpeggio(), loop(); None for none
        self.track = track                              # the selected tape track: what is played comes back on its channels
        self.takes = takes or {}                        # earlier takes on the tape, playing along: {track: (MIDI note, level)}
        self.tape_seconds = tape_seconds                # how long they last from a tape play on; None: the tape is always running
        self.player = player                            # what somebody plays on the keys: (seconds after the bridge starts listening, message)
        self.bend_range = bend_range                    # semitones of a full pitch bend, which a preset sets
        self.input_on = input_on                        # what the Mac streams in is heard; off, the keys play a plain synth
        self.stereo = stereo                            # USB audio set to 2 channels, the main mix, instead of 10
        self.firmware = firmware                        # what it answers to TE's greeting; None for one that does not answer
        self.clock_bpm = clock_bpm                      # the tempo of the MIDI clock it sends by itself, None for none
        self.closing = closing                          # how long an audio stream takes to close; 0.13 s was measured, and MIDI goes on meanwhile
        self.patches: dict[int, Patch] = patches or {}  # what the synth slots hold; the others, and the keys before a slot is loaded, play a plain tone
        self.tape = _Tape(self, tape_records) if (firmware or "") >= "1.7.6" else None     # one it can be set recording on; `takes` are the older way
        self.streaming: tuple[float, DuplexRecorder] | None = None      # what the Mac sends in, and since when
        self.answers: list = []
        self.ears: list = []                            # who is listening to it
        self.kit = drum                                 # what the keys of the kit in every drum slot sound like: drum, or bell for another kit
        self.timer = time                               # connect() puts a Clock here
        self.fail_on_program: int | None = None         # a program change that raises, like a cable pulled mid-call
        self.slots: dict[str, _Slot] = {place: _Slot(p.name, p) for place, p in (slots or {}).items()}       # "synth 3" -> the sound in it, as a file
        for n in self.patches:                          # a slot that sounds holds a file, too
            self.slots.setdefault(f"synth {n}", _Slot(f"sound {n}", preset("dimension", f"sound {n}", knobs=[1000 * n] * 4 + [0] * 4)))
        self.names: list[str] = []                      # what the sounds it was given were called
        self.plays = plays or {}                        # what a sound is like, by its name: a Patch, or for a kit what each key sounds like
        self.own: dict[str, bytes] = own or {}          # files in the human's own folders, by path
        self.in_file_mode, self.gone_for_good = False, False            # the second: it never comes back from there
        self.pull_after: int | None = None              # after so many messages and file requests somebody pulls the cable out
        self.pulled_at: float | None = None
        self.opens_no_session = False
        self.deaf = 0                                   # so many times it takes no notice of the message that opens its files
        self.slow = 0.0                                 # the seconds it takes to send a piece of a file
        self.on_file_mode = lambda what: None           # is told when it opens its files, and when it is back
        self.stalls_at: set[str] = set()                # files it stops at in the middle
        self.traffic: list[int] = []                    # the bytes that went over the cable, visit by visit

    def open(self):
        self._out = _Port(self)
        return self

    def unplugged(self, asks: int = 1) -> bool:
        """Whether the cable is out by now. The Field has a battery: what sounds then goes on sounding, and its tape goes on running."""
        if self.pull_after is not None and self.pulled_at is None:
            self.pull_after -= asks
            if self.pull_after < 0:
                self.pulled_at = self.timer.perf_counter()
        return self.pulled_at is not None

    def plug_in(self) -> None:
        self.pull_after = self.pulled_at = None

    def sent(self, kind: str) -> list:
        return [m for _, m in self.log if getattr(m, "type", None) == kind]

    def ccs(self) -> list[tuple[int, int]]:
        return [(m.control, m.value) for m in self.sent("control_change")]

    def answer(self, asked: tuple[int, ...]) -> None:
        """The two answers the real Field gave on 2026-12-22, with this one's firmware in them and no serial number."""
        if self.firmware is None:
            return
        if asked == te_file_mode(2) and self.deaf:
            self.deaf -= 1
        elif asked == IDENTITY_REQUEST:
            self.answers.append(mido.Message("sysex", data=(0x7E, 2, 6, 2, *TE, 2, 1, 2, 0, 0, 0, 0, 0)))
        elif asked == te_file_mode(2) and self.firmware >= "1.7.3":
            self.in_file_mode = True
            self.on_file_mode("file mode")
            self.traffic.append(0)
        elif asked == (*TE, 2, 0x40, 0x60, 1, GREET):
            text = f"product:OP-1;mode:normal;os_version:{self.firmware};hw_rev:6;sku:TE002AS002".encode()
            packed = [b for i in range(0, len(text), 7) for b in (0, *text[i: i + 7])]
            self.answers.append(mido.Message("sysex", data=(*TE, 2, 0x40, 0x20, 1, GREET, 0, *packed)))

    def pipe(self) -> _FilePipe | None:
        """Its file interface, while it is in file mode."""
        return _FilePipe(self) if self.in_file_mode else None

    def visited(self, n: int) -> None:
        if self.traffic:
            self.traffic[-1] += n

    def take(self, place: str, name: str, data: bytes) -> None:
        """A file is put into a slot: the sound is there at once. One with a value the Field would not have written becomes a plain sample."""
        p = P.parse_preset(data)
        ranges = ((p.meta.get("knobs"), P.RANGES["synth"].get(p.engine)), (p.meta.get("fx_params"), P.RANGES["fx"].get(p.meta.get("fx_type"))), (p.meta.get("adsr"), P.ENVELOPE_RANGES))
        if p.kind == "synth" and any(not lo <= v <= hi for values, limits in ranges if values and limits for v, (lo, hi) in zip(values, limits)):
            p = preset("sampler", name)
        if p.engine == "sampler":                       # it keeps six seconds of a sample
            channels, frames, bits = P.comm_fields(p)
            if frames > SAMPLER_SPAN_FRAMES:
                cut = {b"COMM": P.comm_chunk(channels, SAMPLER_SPAN_FRAMES, SR), b"SSND": dict(p.chunks)[b"SSND"][: 8 + SAMPLER_SPAN_FRAMES * channels * bits // 8]}
                p = P.PresetFile(p.form_type, [(name_, cut.get(name_, body)) for name_, body in p.chunks], p.meta)
        self.slots[place] = _Slot(name, p)
        self.names.append(name)

    def _place_at(self, now: float) -> str | None:
        """The slot the messages so far have put it on, like "drum 2"."""
        programs = [m.program for t, m in self.log if t <= now and getattr(m, "type", None) == "program_change"]
        of_kind = [p for p in programs if (p >= 8) == (self.loaded(now) == "drum")]
        return None if not of_kind else f"synth {of_kind[-1] + 1}" if of_kind[-1] < 8 else f"drum {of_kind[-1] - 7}"

    def turn(self, control: int, value: int, now: float) -> None:
        """A knob message changes the sound that is on, as its file shows from then on, until a reset."""
        slot, knob = self.slots.get(self._place_at(now) or ""), KNOBS.get(control)
        if slot is None:
            return
        blocks = {"engine": ("knobs", P.RANGES["synth"].get(slot.now["type"])), "fx": ("fx_params", P.RANGES["fx"].get(slot.now["fx_type"])), "lfo": ("lfo_params", P.RANGES["lfo"].get(slot.now["lfo_type"]))}
        if control == CC["reset"] and self.firmware >= "1.7.6":
            slot.now = {**copy.deepcopy(slot.saved.meta), "name": slot.name}
        elif control == CC["randomize"]:
            dice = random.Random(len(self.log))
            slot.now["fx_type"], slot.now["lfo_type"] = dice.choice(list(P.START["fx"])), dice.choice(list(P.START["lfo"]))
            for key, limits in (("knobs", P.RANGES["synth"][slot.now["type"]]), ("fx_params", P.RANGES["fx"][slot.now["fx_type"]]), ("lfo_params", P.RANGES["lfo"][slot.now["lfo_type"]]), ("adsr", P.ENVELOPE_RANGES[:4])):
                slot.now[key] = [dice.randint(lo, hi) for lo, hi in limits] + slot.now[key][4:]
        elif knob in P.ENVELOPE and "adsr" in slot.now:
            i = P.ENVELOPE.index(knob); lo, hi = P.ENVELOPE_RANGES[i]
            slot.now["adsr"] = [*slot.now["adsr"][:i], round(lo + (hi - lo) * value / 127), *slot.now["adsr"][i + 1:]]
        elif knob and knob[:-1] in blocks and blocks[knob[:-1]][1] and blocks[knob[:-1]][0] in slot.now:
            key, limits = blocks[knob[:-1]]; i = int(knob[-1]) - 1; lo, hi = limits[i]
            slot.now[key] = [*slot.now[key][:i], round(lo + (hi - lo) * value / 127), *slot.now[key][i + 1:]]

    def sound_of(self, slot: int) -> Patch | None:
        """What a synth slot sounds like: as its file says by name, or as a test has put it there."""
        there = self.slots.get(f"synth {slot}")
        return (self.plays.get(there.name) if there else None) or self.patches.get(slot)

    def recorder(self, **kw):
        return _VirtualRecorder(self)

    def duplex_recorder(self, playback, gain=1.0, blocksize=256):
        return _VirtualDuplex(self, playback, gain)

    def stream_recorder(self, path):
        return _VirtualStream(self, path)

    def ear(self) -> _VirtualEar:
        if self.midi_in_name is None:
            return super().ear()
        return _VirtualEar(self)

    def held(self, now: float) -> list[tuple[float, float, int, int]]:
        """The notes played to it so far, as (on, off, note, velocity); one still down lasts until now."""
        return [(on, now if off is None else off, n, v) for on, off, n, v in note_spans(self.log)]

    def tape_on(self, t0: float, n: int) -> np.ndarray:
        """1 at the samples from t0 on where the tape plays, else 0."""
        if self.tape_seconds is None:
            return np.ones(n, np.float32)
        t, runs = t0 + np.arange(n) / SR, np.zeros(n, np.float32)
        for at, m in self.log:
            if getattr(m, "type", None) == "control_change" and m.value and m.control in (CC["tape_play"], CC["tape_stop"]):
                runs[t >= at] = 0
                if m.control == CC["tape_play"]:
                    runs[(t >= at) & (t < at + self.tape_seconds)] = 1
        return runs

    def keys(self, t0: float, t1: float) -> np.ndarray:
        """What its keys, or the sequencer, sounded between two moments, left and right."""
        x = np.zeros(int((t1 - t0) * SR), np.float32)
        for ear in self.ears:
            ear.played(t1)
        on_patches: dict[tuple[int, float], list] = {}
        if not self.silent:
            bends = [(t, m.pitch / 8192 * self.bend_range) for t, m in self.log if getattr(m, "type", None) == "pitchwheel"]
            notes = self.held(t1)
            for on, off, note, velocity in self.sequencer(notes, t1) if self.sequencer else notes:
                slot = self.loaded(on)
                if slot != "drum" and slot and self.sound_of(slot):
                    on_patches.setdefault((slot, max(at for at, _ in self.stays() if at <= on)), []).append((on, off, note, velocity))
                elif slot == "drum":
                    kit = self.slots.get(self._place_at(on) or "")
                    self._mix(x, (kit and self.plays.get(kit.name) or self.kit)(note), on - t0, note, velocity)
                else:
                    self._mix(x, tone(note, off - on, bends=[(at - on, s) for at, s in bends]), on - t0, note, velocity)
        out = np.repeat(x[:, None], 2, axis=1)
        for (slot, since), played in on_patches.items():         # another sound cuts off for good what this one left ringing
            until = min((at for at, _ in self.stays() if at > since), default=t1)
            sound = self.sound_of(slot).sound(played, t0, t1)
            sound[max(0, int((until - t0) * SR)):] = 0.0
            out += sound
        return out

    def stays(self) -> list[tuple[float, int | str | None]]:
        """The moments at which another sound was loaded, and which."""
        out: list[tuple[float, int | str | None]] = []
        for at in [t for t, m in self.log if getattr(m, "type", None) == "program_change" or getattr(m, "type", None) == "control_change" and m.control == CC["mode"]]:
            if not out or out[-1][1] != self.loaded(at):
                out.append((at, self.loaded(at)))
        return out

    def from_the_mac(self, t0: float, t1: float) -> np.ndarray | None:
        """What the Mac streams into the input as it arrives between two moments, left and right; None when nothing is heard of it."""
        if not self.streaming or not self.input_on or self.silent:
            return None
        since, plays = self.streaming
        first = int((t0 - since - (VOCODER_LATENCY if self.vocoder else INPUT_LATENCY)) * SR)
        return plays.played(first, first + int((t1 - t0) * SR))

    @property
    def vocoder(self) -> bool:
        """Keys played while the Mac streams make the synth a vocoder."""
        return bool(self.streaming) and any(t >= self.streaming[0] for t, m in self.log if getattr(m, "type", None) == "note_on")

    def live(self, t0: float, t1: float) -> np.ndarray:
        """What the synth sounded between two moments, left and right: its keys. While the Mac streams something into the input they
        take on the level of what comes in."""
        x, voice = self.keys(t0, t1), self.from_the_mac(t0, t1)
        if voice is None or not self.vocoder:
            return x
        return x * (3.0 * np.sqrt(np.convolve(voice.mean(axis=1) ** 2, np.ones(441) / 441, "same")))[:, None]

    def dry(self, t0: float, t1: float) -> np.ndarray | None:
        """The Mac's audio as it is, which is what the input gives in tape mode while no keys are played. It goes to the main mix and
        to the tape, not to the pair of the track that records it (seen on 2026-12-22)."""
        return None if self.vocoder else self.from_the_mac(t0, t1)

    def render(self, t0: float, t1: float) -> np.ndarray:
        """What sounded between two moments, as the USB channels carry it."""
        if self.pulled_at is not None:                  # from then on nothing more comes
            t1 = max(t0, min(t1, self.pulled_at))
        x = self.live(t0, t1)
        audio = np.zeros((len(x), 10), np.float32)
        live = 2 * self.track
        audio[:, live], audio[:, live + 1] = x[:, 0] * self.pan[0], x[:, 1] * self.pan[1]
        audio[:, live: live + 2] += 5e-7 * np.random.default_rng(1).standard_normal((len(x), 2)).astype(np.float32)     # -126 dB: the selected track shows in silence
        for track, (midi, level) in self.takes.items():
            audio[:, 2 * track: 2 * track + 2] += (level * tone(midi, len(x) / SR)[: len(x)] * self.tape_on(t0, len(x)))[:, None]
        if self.tape:
            audio[:, 2:] += self.tape.sound(t0, t1)[: len(audio)]
        audio[:, 0:2] = 1.5 * (audio[:, 2::2].sum(axis=1)[:, None] * [1, 0] + audio[:, 3::2].sum(axis=1)[:, None] * [0, 1])
        dry = self.dry(t0, t1)
        if dry is not None:
            audio[:, 0:2] += 1.13 * dry[: len(audio)]
        return audio[:, :2] if self.stereo else audio

    def loaded(self, at: float) -> int | str | None:
        """What the messages before a moment had put it on: "drum", the synth slot chosen last, or None when none was."""
        slot, kit = None, False
        for t, m in self.log:
            if t > at:
                break
            if getattr(m, "type", None) == "program_change":
                slot, kit = (m.program + 1, False) if m.program < 8 else (slot, True)
            elif getattr(m, "type", None) == "control_change" and m.control == CC["mode"]:
                kit = m.value >= 64
        return "drum" if kit else slot

    def _mix(self, x, sound, at: float, note: int, velocity: int) -> None:
        if note in self.dead_keys:
            return
        s = int((at + LATENCY) * SR)
        cut = max(0, -s); s = max(0, s)
        n = min(len(sound) - cut, len(x) - s)
        if n > 0:
            x[s: s + n] += sound[cut: cut + n] * (velocity / 127.0)


class _VirtualRecorder(Recorder):
    def __init__(self, field: VirtualField):
        super().__init__(0, 10, SR)
        self.field, self.timer, self._use_perf, self._made = field, field.timer, True, None

    def start(self):
        if self.field.unplugged(0):
            raise device.sd.PortAudioError("Error opening InputStream: Internal PortAudio error [PaErrorCode -9986]")
        self._t0_adc, self._tells = self.timer.perf_counter(), not mtp.gone()
        return self

    def stop(self) -> Recording:
        if self._made is None:
            end = self.timer.perf_counter()
            self.timer.sleep(self.field.closing)
            self._made = Recording(audio=self.field.render(self._t0_adc, end), samplerate=SR, marks=list(self.marks))
            self._stayed()
        return self._made


class _VirtualDuplex(_VirtualRecorder):
    """The recorder that streams something into the input meanwhile, with the cues of the real one."""
    def __init__(self, field, playback, gain):
        super().__init__(field)
        self._plays = DuplexRecorder(0, 10, playback, SR, gain=gain)
        self.cue = self._plays.cue

    @property
    def sent(self) -> int:
        return int((self.timer.perf_counter() - self._t0_adc) * SR)

    def since(self, first):
        return self.field.render(self._t0_adc + first / SR, self.timer.perf_counter())

    def start(self):
        super().start()
        self.field.streaming = (self._t0_adc, self._plays)
        return self

    def stop(self) -> Recording:
        rec = super().stop()
        self.field.streaming = None
        return rec


class _VirtualStream(_VirtualRecorder):
    """The recorder of long captures, which writes a file."""
    def __init__(self, field, path):
        super().__init__(field)
        self.path = path

    def recent_peak(self, seconds):
        now = self.timer.perf_counter()
        return float(np.abs(self.field.render(max(self._t0_adc, now - seconds), now)).max(initial=0.0))

    def stop(self):
        audio = super().stop().audio
        sf.write(self.path, audio, SR, subtype="FLOAT")
        return self.path, len(audio)


def connect(monkeypatch, srv, field: VirtualField, real_time: bool = False) -> VirtualField:
    """Make the server's tools talk to `field`."""
    away = lambda: field.in_file_mode or field.unplugged(0)
    monkeypatch.setattr(srv, "find_midi_output", lambda hint=None: None if away() else "virtual")
    monkeypatch.setattr(srv, "find_audio_input", lambda hint=None: None if away() else field.audio)
    monkeypatch.setattr(mtp.UsbPipe, "find", lambda: None if field.unplugged(0) else field.pipe())
    monkeypatch.setattr(mtp.UsbPipe, "possible", True)
    monkeypatch.setattr(mtp, "mode", lambda: None if field.unplugged(0) else "files" if field.in_file_mode else "plays")
    if not real_time:
        field.timer = Clock()
        for module in (device, player, seed, soundcheck, tape, srv):
            monkeypatch.setattr(module, "time", field.timer)

    @contextlib.contextmanager
    def opened():
        if away():
            raise RuntimeError("OP-1 field not found over USB MIDI")
        with field:
            yield field
    monkeypatch.setattr(srv, "_field", lambda cfg, audio=None: opened())
    return field
