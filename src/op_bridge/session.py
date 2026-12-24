"""Configuration, modes, constraints and on-disk sessions.

Everything lives under OP_BRIDGE_HOME (default ~/Music/op-bridge):

    config.json                 mode, constraints, midi channel, latency
    sessions/<name>/takes/      recorded takes: <id>.wav (live pair), <id>.json (score + analysis)
    sessions/<name>/seeds/      captured seeds: <id>.json, <id>.wav
    sessions/<name>/samples/    regions cut from takes by sample_from_take: <name>.wav (listed in get_status)
    sessions/<name>/backups/    tape stem backups
    library/synth, drum/        every sound that can go into a slot, one preset file each (library.py)
    library/cards.json          what is known about them, and which sound each slot held when it was last read
    library/checks/             the recording of each sound's last soundcheck
    kits/                       what the keys of each drum kit are
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import re
import shutil
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field, asdict
from typing import Any

from .notes import pitch_class

try:
    import fcntl
except ImportError:             # Windows has none; there two servers are on their own
    fcntl = None

HOME = os.environ.get("OP_BRIDGE_HOME", os.path.expanduser("~/Music/op-bridge"))

MODES = ("freeform", "guided")


def _locked(path: str, until: float):
    """A file, locked against other servers until it is closed. None where there are no such locks: no such folder yet, nobody may
    write in it, or the system has none. TimeoutError when another server has it up to a moment (time.monotonic)."""
    try:
        file = open(path, "w") if fcntl else None
    except OSError:
        return None
    while file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            if time.monotonic() >= until:
                file.close()
                raise TimeoutError from None
            time.sleep(0.02)
        except OSError:
            file.close()
            return None
    return file


class _OwnFiles:
    """Held while a file the bridge keeps for itself (settings, device state, kit maps, sound cards) is read, changed and written.
    Of two that change one file at once the second would undo the first: two tool calls, which run side by side, or two servers,
    because every client starts one of its own."""
    wait = 30.0                 # seconds to wait for whoever has them. A visit to the Field's files holds them, and the longest takes 15 (16 MB at 1.2 MB/s)

    def __init__(self):
        self._thread, self._depth, self._file = threading.RLock(), 0, None

    def _take(self, seconds: float) -> None:
        until = time.monotonic() + seconds
        try:
            if not self._thread.acquire(timeout=seconds):
                raise TimeoutError
            self._depth += 1
            try:
                if self._depth == 1:
                    self._file = _locked(os.path.join(HOME, ".lock"), until)
            except BaseException:                       # another server has them, or Ctrl-C meanwhile
                self.__exit__()
                raise
        except TimeoutError:
            raise TimeoutError("another op-bridge server or call has the bridge's files, most likely because it is reading the Field; retry in a moment") from None

    def __enter__(self) -> "_OwnFiles":
        self._take(self.wait)
        return self

    @contextlib.contextmanager
    def if_free(self):
        """Hold them only when nobody else does, and say whether. Enough for a look at what is there, because every file is replaced whole."""
        try:
            self._take(0.0)
        except TimeoutError:
            yield False
            return
        try:
            yield True
        finally:
            self.__exit__()

    def __exit__(self, *_) -> None:
        self._depth -= 1
        if self._depth == 0 and self._file:
            self._file.close()                  # which lets go of it
            self._file = None
        self._thread.release()


OWN_FILES = _OwnFiles()


class DeviceLock:
    """Held while the Field is played or its files are read: by one call of this server at a time, and by one server, because a
    message from another would cut MIDI and audio off in the middle of a take."""
    def __init__(self):
        self._thread, self._file = threading.Lock(), None
        self.elsewhere = False                  # whether it was another server that had it when somebody asked last
        self.holder = None                      # the work of this server that has it, if that said so

    def acquire(self, timeout: float = 0.0) -> bool:
        until, self.elsewhere = time.monotonic() + timeout, False
        if not self._thread.acquire(timeout=timeout):
            return False
        try:
            self._file = _locked(os.path.join(HOME, ".device.lock"), until)
        except TimeoutError:
            self.elsewhere = True
            self.release()
            return False
        except BaseException:
            self.release()
            raise
        return True

    def release(self) -> None:
        self.holder = None
        if self._file:
            self._file.close()                  # which lets go of it
            self._file = None
        self._thread.release()

    def locked(self) -> bool:
        return self._thread.locked()


SCALES: dict[str, list[int]] = {
    "major": [0, 2, 4, 5, 7, 9, 11],
    "minor": [0, 2, 3, 5, 7, 8, 10],
    "dorian": [0, 2, 3, 5, 7, 9, 10],
    "phrygian": [0, 1, 3, 5, 7, 8, 10],
    "lydian": [0, 2, 4, 6, 7, 9, 11],
    "mixolydian": [0, 2, 4, 5, 7, 9, 10],
    "harmonic_minor": [0, 2, 3, 5, 7, 8, 11],
    "pentatonic_major": [0, 2, 4, 7, 9],
    "pentatonic_minor": [0, 3, 5, 7, 10],
    "blues": [0, 3, 5, 6, 7, 10],
    "chromatic": list(range(12)),
}


def parse_key(key: str) -> tuple[int, str]:
    """'D minor', 'F#m', 'Bb major', 'A dorian' -> (root pitch class, scale name)"""
    s = key.strip()
    m = re.match(r"^([A-Ga-g])([#b]?)\s*(.*)$", s)
    if not m:
        raise ValueError(f"cannot parse key {key!r}")
    root = pitch_class(m.group(1) + m.group(2))
    rest = m.group(3).strip().lower().replace(" ", "_")
    if rest in ("", "maj", "major"):
        scale = "major"
    elif rest in ("m", "min", "minor"):
        scale = "minor"
    elif rest in SCALES:
        scale = rest
    else:
        raise ValueError(f"unknown scale {rest!r}; known: {sorted(SCALES)}")
    return root, scale


def allowed_pitch_classes(key: str) -> set[int]:
    root, scale = parse_key(key)
    return {(root + i) % 12 for i in SCALES[scale]}


def _number(key: str, value: Any) -> float:
    try:
        n = float(value)
    except (TypeError, ValueError):
        n = math.nan
    if not math.isfinite(n):
        raise ValueError(f"{key} takes numbers, not {value!r}")
    return n


@dataclass
class Constraints:
    """What the model may do. In guided mode every field is enforced. Absent means unrestricted."""
    key: str | None = None                      # e.g. "D minor": notes must belong to it
    extra_pitch_classes: list[int] = field(default_factory=list)  # allowed on top of the key (e.g. seed notes)
    tempo: float | None = None                  # fixed tempo
    tempo_range: list[float] | None = None      # [min, max]
    max_polyphony: int = 6
    max_take_seconds: float = 240.0
    allowed_slots: list[str] | None = None      # e.g. ["synth 1", "synth 3", "drum 2"]
    allow_sound_select: bool = True             # program change
    allow_sound_design: bool = True             # engine, envelope, FX, LFO CCs and preset authoring
    allow_master: bool = True                   # master FX, EQ, drive and compressor
    allow_mixer: bool = True                    # track level, pan, mute
    allow_transport: bool = True                # tape play/stop/jump/loop, tempo CC, metronome
    allow_tempo_change: bool = True
    allowed_cc_params: list[str] | None = None  # names from device.CC the model may automate in scores
    notes: str = ""                             # free-text instructions from the human

    @classmethod
    def clean(cls, key: str, value: Any) -> Any:
        """One constraint's value, checked and converted: the rules behind both the model's set_constraints and the human's
        `op-bridge constraints set`. None means no limit. ValueError says what the constraint takes."""
        if key not in cls.__dataclass_fields__:
            raise ValueError(f"unknown constraint {key!r}; known: {', '.join(cls.__dataclass_fields__)}")
        if key.startswith("allow_"):
            if not isinstance(value, bool):
                raise ValueError(f"{key} must be true or false")
            return value
        if key == "notes":
            return str(value or "")
        if key == "max_polyphony":
            n = int(_number(key, value))
            if not 1 <= n <= 8:
                raise ValueError(f"max_polyphony must be 1 to 8 (the Field has eight voices), not {n}")
            return n
        if key == "max_take_seconds":
            s = _number(key, value)
            if s <= 0:
                raise ValueError(f"max_take_seconds must be above 0, not {s:g}")
            return s
        if key == "extra_pitch_classes":
            if not isinstance(value or [], (list, tuple)) or not all(isinstance(x, int) and 0 <= x <= 11 for x in value or []):
                raise ValueError("extra_pitch_classes must be a list of numbers 0 (C) to 11 (B)")
            return list(value or [])
        if value is None:
            return None
        if key == "key":
            parse_key(str(value))               # raises for a key the bridge cannot read
            return str(value)
        if key == "tempo":
            bpm = _number(key, value)
            if not 20 <= bpm <= 300:
                raise ValueError(f"tempo must be 20-300 BPM, not {bpm:g}")
            return bpm
        if key == "tempo_range":
            if not isinstance(value, (list, tuple)) or len(value) != 2:
                raise ValueError("tempo_range must be [low, high]")
            lo, hi = _number(key, value[0]), _number(key, value[1])
            if lo > hi:
                raise ValueError(f"tempo_range low {lo:g} is above high {hi:g}")
            return [lo, hi]
        if not isinstance(value, (list, tuple)) or not all(isinstance(x, str) for x in value):        # allowed_slots, allowed_cc_params
            raise ValueError(f'{key} must be a list of strings, like ["synth 1", "drum 2"]')
        if key == "allowed_slots":
            wrong = [x for x in value if not re.fullmatch(r"(synth|drum) [1-8]", x)]
            if wrong:
                raise ValueError(f'allowed_slots takes "synth 1" to "synth 8" and "drum 1" to "drum 8", not {wrong}')
        return list(value)

    def tighten(self, other: dict[str, Any]) -> list[str]:
        """Apply changes that only make the constraints stricter. Returns a list of what changed. A value that leaves
        nothing allowed (a tempo range or slot list that does not meet the one in force) is refused."""
        changed: list[str] = []
        for k, v in other.items():
            v, cur = self.clean(k, v), getattr(self, k)
            if k.startswith("allow_"):
                new = cur and v
            elif k in ("max_polyphony", "max_take_seconds"):
                new = min(cur, v)
            elif k == "notes":
                new = (cur + "\n" + v).strip() if v else cur
            elif v is None or k == "extra_pitch_classes":       # lifting a limit, or widening the key: the human's to do
                continue
            elif k in ("key", "tempo"):
                new = v if cur is None else cur
            elif cur is None:
                new = v
            elif k == "tempo_range":
                new = [max(v[0], cur[0]), min(v[1], cur[1])]
                if new[0] > new[1]:
                    raise ValueError(f"tempo_range {v[0]:g} to {v[1]:g} does not meet the session's {cur[0]:g} to {cur[1]:g}; only the human can move it")
            else:                                               # allowed_slots, allowed_cc_params
                new = [x for x in cur if x in v]
                if cur and not new:
                    raise ValueError(f"{k} {v} shares nothing with the session's {cur}; only the human can change that list")
            if new != cur:
                setattr(self, k, new)
                changed.append(k)
        self.check_together()
        return changed

    def check_together(self) -> None:
        """Raise ValueError when two constraints leave nothing that meets both."""
        if self.tempo is not None and self.tempo_range is not None and not self.tempo_range[0] <= self.tempo <= self.tempo_range[1]:
            raise ValueError(f"tempo {self.tempo:g} is outside tempo_range {self.tempo_range[0]:g} to {self.tempo_range[1]:g}; no tempo would be allowed")


@dataclass
class Config:
    mode: str = "freeform"
    constraints: Constraints = field(default_factory=Constraints)
    midi_channel: int = 1               # the Field's configured MIDI channel (device setting)
    latency_ms: float = 8.0             # measured note-on to audio onset
    current_session: str = "default"

    @classmethod
    def load(cls, repair: bool = False) -> "Config":
        """The saved settings, or the defaults when there are none yet. A file that cannot be read, or says something no
        setting takes, is an error, because the defaults would lift every limit the human set. With `repair` (the command
        line) what is wrong is left out and named on stderr; the mode stays the file's own, or is guided when that is lost."""
        path, cfg, wrong = os.path.join(HOME, "config.json"), cls(), []
        if not os.path.exists(path):
            return cfg
        try:
            raw = read_object(path)
        except ValueError as e:
            raw, wrong = {}, [str(e)]
        takes = {"mode": lambda v: v in MODES, "midi_channel": lambda v: v in range(1, 17), "current_session": lambda v: isinstance(v, str), "latency_ms": lambda v: isinstance(v, (int, float)) and math.isfinite(v)}
        for k, v in raw.items():                # one this version does not know, from an older one, is passed over
            if k in takes and takes[k](v):
                setattr(cfg, k, v)
            elif k in takes:
                wrong.append(f"{k} cannot be {v!r}")
        limits = raw.get("constraints") or {}
        if not isinstance(limits, dict):
            limits, wrong = {}, [*wrong, f"constraints cannot be {limits!r}"]
        for k, v in limits.items():
            try:
                if k in Constraints.__dataclass_fields__:
                    setattr(cfg.constraints, k, Constraints.clean(k, v))
            except ValueError as e:
                wrong.append(str(e))
        try:
            cfg.constraints.check_together()
        except ValueError as e:
            wrong.append(str(e)); cfg.constraints.tempo = None
        if wrong and not repair:
            raise ValueError(f"the bridge's settings in {path} are damaged: {'; '.join(wrong)}. Until they are repaired nothing is sent to the Field: "
                             "the human corrects the file, or runs `op-bridge mode guided` (or freeform), which leaves out what is wrong")
        if wrong:
            if raw.get("mode") not in MODES:
                cfg.mode = "guided"
            aside = _set_aside(path, shutil.copy2)      # a copy: the damaged file goes on being refused until the new one replaces it
            print(f"op-bridge: the settings start again in {cfg.mode} mode, without what was wrong in them ({'; '.join(wrong)}); the old file is kept as {aside}", file=sys.stderr)
        return cfg

    def save(self) -> str:
        os.makedirs(HOME, exist_ok=True)
        path = os.path.join(HOME, "config.json")
        return write_json(path, asdict(self))

    def guided(self) -> bool:
        return self.mode == "guided"

    def allows(self, capability: str) -> bool:
        """False when guided mode keeps a capability (sound_select, sound_design, master, mixer, transport, tempo_change) for the human."""
        return not self.guided() or getattr(self.constraints, f"allow_{capability}")

    def check(self, capability: str) -> None:
        """Raise PermissionError when guided mode forbids a capability."""
        if not self.allows(capability):
            raise PermissionError(f"guided mode: {capability.replace('_', ' ')} is reserved for the human (constraint allow_{capability}=false)")

    def allows_slot(self, place: str) -> bool:
        """Whether a slot, like "synth 3", is one the model may use."""
        return not self.guided() or self.constraints.allowed_slots is None or place in self.constraints.allowed_slots

    def check_slot(self, kind: str, slot: int | None, capability: str = "sound_select") -> None:
        """Raise PermissionError when guided mode forbids the capability, or keeps this slot for the human. No slot stands for
        the one the Field last used in that mode; a session with a list of allowed slots wants it named."""
        self.check(capability)
        allowed = self.constraints.allowed_slots
        if not self.allows_slot(f"{kind} {slot}"):
            raise PermissionError(f"guided mode: {kind} {slot} is not in allowed_slots {allowed}" if slot is not None
                                  else f"guided mode: say which {kind} slot, out of allowed_slots {allowed}")


@contextlib.contextmanager
def change_config():
    """The saved settings, to be changed inside the block and written at its end; an exception inside leaves them as they were."""
    with OWN_FILES:
        cfg = Config.load()
        yield cfg
        cfg.save()


# --------------------------------------------------------------------------- sessions

def session_dir(name: str) -> str:
    safe = re.sub(r"[^a-zA-Z0-9_\-]+", "-", name).strip("-") or "default"
    d = os.path.join(HOME, "sessions", safe)
    for sub in ("takes", "seeds", "samples", "backups", "speech"):
        os.makedirs(os.path.join(d, sub), exist_ok=True)
    return d


def list_sessions() -> list[str]:
    root = os.path.join(HOME, "sessions")
    if not os.path.isdir(root):
        return []
    return sorted(os.listdir(root))


_given: dict[str, int] = {}             # the ids given out in the current second, and how often
_given_lock = threading.Lock()


def new_id(prefix: str) -> str:
    """A take, seed or job id from a name and the time, never the same twice: the second one within a second ends in -2. The
    name becomes a file name, so it keeps only letters, digits, '-' and '_' (a name with a path in it cannot leave the session
    folder), and two names that differ in capitals alone are one name, as they are on a Mac's disk."""
    safe = re.sub(r"[^a-zA-Z0-9_\-]+", "-", prefix).strip("-") or "take"
    now = time.strftime("%Y%m%d-%H%M%S")
    with _given_lock:
        if not any(i.endswith(now) for i in _given):
            _given.clear()
        new = f"{safe}-{now}"
        _given[new.lower()] = n = _given.get(new.lower(), 0) + 1
    return new if n == 1 else f"{new}-{n}"


def write_json(path: str, data: Any) -> str:
    """Write through a uniquely named temporary file in the same folder, so a reader never sees a half-written file and two
    writers (a job thread and a tool call) never clobber each other's temporary file. Returns the path."""
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=os.path.basename(path) + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=1, default=lambda value: value.item() if hasattr(value, "item") else str(value))     # numpy's numbers stay numbers
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return path


def read_json(path: str) -> Any:
    with open(path) as f:
        return json.load(f)


# --------------------------------------------------------------------------- what the Field is set to

def read_object(path: str) -> dict[str, Any]:
    """The JSON object in a file; ValueError when it holds anything else."""
    try:
        data = read_json(path)
    except ValueError as e:         # not JSON, or not text
        raise ValueError(f"the file cannot be read ({e})") from None
    if not isinstance(data, dict):
        raise ValueError("the file does not hold what the bridge writes there")
    return data


def _set_aside(path: str, move=os.replace) -> str:
    """Keep a damaged file under another name, so the next write does not lose what it still holds. Returns the new path."""
    aside = f"{path}.damaged-{time.strftime('%Y%m%d-%H%M%S')}"
    move(path, aside)
    return aside


def set_aside(path: str) -> None:
    """Put a file of the bridge's own that cannot be used out of the way, and say so in the server's log."""
    print(f"op-bridge: {path} could not be read; it was kept as {_set_aside(path)} and a new one is started", file=sys.stderr)


def read_own_json(path: str) -> dict[str, Any]:
    """A JSON object the bridge keeps for itself (the device state, the sound cards), {} when there is none yet or the file is
    damaged, which is then set aside."""
    if not os.path.exists(path):
        return {}
    try:
        return read_object(path)
    except ValueError:
        set_aside(path)
        return {}


def state_path() -> str:
    return os.path.join(HOME, "device-state.json")


def read_state() -> dict[str, Any]:
    """What the Field was last set to (mode, slots, tempo) with timestamps. It tells only its firmware and, while it sends MIDI
    clock, its tempo, so anything else the human changed by hand is unknown until the bridge sets it again or is told."""
    return read_own_json(state_path())


def update_state(**fields: Any) -> dict[str, Any]:
    """Note what the Field is set to now. `source` says who says so: "bridge" set it, "human" is what the model was told,
    "field" what the Field itself sent, "detected" a guess by ear. A mode keeps its own source, because guided mode takes only
    the bridge's word for a drum kit. `turned` holds, slot by slot, the knobs messages have turned; the other slots keep theirs, and
    an empty entry clears its slot."""
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    with OWN_FILES:
        st = read_state()
        if "turned" in fields:
            fields["turned"] = {place: knobs for place, knobs in {**(st.get("turned") or {}), **fields["turned"]}.items() if knobs}
        for k, v in fields.items():
            st[k] = v
            st[k + "_at"] = now
        if "mode" in fields:
            st["mode_source"] = fields.get("source")
        os.makedirs(HOME, exist_ok=True)
        write_json(state_path(), st)
    return st
