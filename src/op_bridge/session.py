"""Configuration and on-disk sessions.

Everything lives under OP_BRIDGE_HOME (default ~/Music/op-bridge):

    config.json                 midi channel, latency, current session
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
from dataclasses import dataclass, asdict
from typing import Any

try:
    import fcntl
except ImportError:             # Windows has none; there two servers are on their own
    fcntl = None

HOME = os.environ.get("OP_BRIDGE_HOME", os.path.expanduser("~/Music/op-bridge"))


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


@dataclass
class Config:
    midi_channel: int = 1               # the Field's configured MIDI channel (device setting)
    latency_ms: float = 8.0             # measured note-on to audio onset
    current_session: str = "default"

    @classmethod
    def load(cls, repair: bool = False) -> "Config":
        """The saved settings, or the defaults when there are none yet. A file that cannot be read, or says something no
        setting takes, is an error, because the defaults may send on another MIDI channel than the Field listens on, and it
        ignores those notes without a word. With `repair` (the command line) what is wrong is left out and named on stderr."""
        path, cfg, wrong = os.path.join(HOME, "config.json"), cls(), []
        if not os.path.exists(path):
            return cfg
        try:
            raw = read_object(path)
        except ValueError as e:
            raw, wrong = {}, [str(e)]
        takes = {"midi_channel": lambda v: v in range(1, 17), "current_session": lambda v: isinstance(v, str), "latency_ms": lambda v: isinstance(v, (int, float)) and math.isfinite(v)}
        for k, v in raw.items():                # one this version does not know, from an older one, is passed over
            if k in takes and takes[k](v):
                setattr(cfg, k, v)
            elif k in takes:
                wrong.append(f"{k} cannot be {v!r}")
        if wrong and not repair:
            raise ValueError(f"the bridge's settings in {path} are damaged: {'; '.join(wrong)}. Until they are repaired nothing is sent to the Field: "
                             "the human corrects the file, or runs `op-bridge channel N` with the Field's MIDI channel, which leaves out what is wrong")
        if wrong:
            aside = _set_aside(path, shutil.copy2)      # a copy: the damaged file goes on being refused until the new one replaces it
            print(f"op-bridge: the settings start again without what was wrong in them ({'; '.join(wrong)}); the old file is kept as {aside}", file=sys.stderr)
        return cfg

    def save(self) -> str:
        os.makedirs(HOME, exist_ok=True)
        path = os.path.join(HOME, "config.json")
        return write_json(path, asdict(self))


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
    "field" what the Field itself sent, "detected" a guess by ear. `turned` holds, slot by slot, the knobs messages have turned; the other slots keep theirs, and
    an empty entry clears its slot."""
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    with OWN_FILES:
        st = read_state()
        if "turned" in fields:
            fields["turned"] = {place: knobs for place, knobs in {**(st.get("turned") or {}), **fields["turned"]}.items() if knobs}
        for k, v in fields.items():
            st[k] = v
            st[k + "_at"] = now
        os.makedirs(HOME, exist_ok=True)
        write_json(state_path(), st)
    return st
