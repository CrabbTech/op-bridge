"""Tape, mixer and master bus over MIDI, plus backups of what is on the tape."""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.signal import correlate

from . import analysis as an
from .device import MAIN_MIX, DuplexRecorder, Field, Recording, Watch, usb_layout
from .jobs import check
from .player import sleep_until

TAPE_ACTIONS = {
    "play": "tape_play", "stop": "tape_stop", "start": "tape_start", "end": "tape_end",
    "prev_bar": "tape_prev_bar", "next_bar": "tape_next_bar",
    "loop_in": "tape_loop_in", "loop_out": "tape_loop_out", "loop_toggle": "tape_loop_toggle",
}


def transport(field: Field, action: str) -> str:
    if action in TAPE_ACTIONS:
        field.cc(TAPE_ACTIONS[action], 127)
        return f"tape {action}"
    raise ValueError(f"unknown tape action {action!r}; known: {sorted(TAPE_ACTIONS)}")


def set_mixer(field: Field, track: int, volume: int | None = None, pan: int | None = None, mute: bool | None = None) -> dict[str, Any]:
    if not 1 <= track <= 4:
        raise ValueError("track must be 1-4")
    ch = track - 1
    out: dict[str, Any] = {"track": track}
    if volume is not None:
        field.cc("mixer_volume", volume, channel=ch); out["volume"] = volume
    if pan is not None:
        field.cc("mixer_pan", pan, channel=ch); out["pan"] = pan
    if mute is not None:
        field.cc("mixer_mute", 127 if mute else 0, channel=ch); out["mute"] = mute
    return out


MASTER_PARAMS = {
    "fx1": "master_fx1", "fx2": "master_fx2", "fx3": "master_fx3", "fx4": "master_fx4",
    "left": "master1", "right": "master2", "drive": "master3", "release": "master4",
    "eq_low": "eq_low", "eq_mid": "eq_mid", "eq_high": "eq_high",
}


def set_master(field: Field, values: dict[str, int]) -> dict[str, int]:
    unknown = sorted(set(values) - set(MASTER_PARAMS))
    if unknown:                                     # before anything is sent
        raise ValueError(f"unknown master parameter {unknown}; known: {sorted(MASTER_PARAMS)}")
    for k, v in values.items():
        field.cc(MASTER_PARAMS[k], int(v))
    return {k: int(v) for k, v in values.items()}


TAKEN_DB = -60.0            # a track louder than this in some quarter second has a take on it there; the noise of a tape style stays under it
LEAD = 0.1                  # seconds the look at the tape begins before a part's first sound: a loosely played note may come early


@dataclass(frozen=True)
class Place:
    """Where on the tape a part goes. Bar `bar` is its beat 0; it sounds from `begins` to `ends`, in seconds after that. What is
    looked at before the recording, and laid over it afterwards, is four seconds from its first sound on, wherever in a bar that is."""
    bar: int
    spb: float                      # seconds a beat
    begins: float
    ends: float

    @property
    def rest(self) -> int:
        """Whole bars of rest before its first sound: the tape can only be wound to a bar."""
        return int(self.begins / self.spb // 4)

    @property
    def skipped(self) -> float:
        return self.rest * 4 * self.spb

    @property
    def opens(self) -> float:
        """Where the look begins, in seconds after bar `bar`."""
        return max(self.skipped, self.begins - LEAD)

    @property
    def seconds(self) -> float:
        return min(4.0, max(1.0, self.ends - self.opens))


def _played_back(field: Field, place: Place, cancel=None) -> tuple[Recording, int]:
    """What the tape plays where a part goes: a recording, and its sample at which the part's first seconds begin."""
    field.wind(place.bar + place.rest)
    with field.ear() as ear, field.recorder() as rec:
        try:
            opens = field.roll(ear) + place.opens - place.skipped
            at = rec.mark("tape") + int((opens - time.perf_counter()) * rec.samplerate)
            sleep_until(opens + place.seconds, cancel)
        finally:
            field.cc("tape_stop", 127)
    return rec.stop(), at


def taken(field: Field, place: Place, track: int | None, cancel=None) -> bool:
    """Whether a track already plays something where a part is to go, or, when it is not known which, whether any does."""
    there, at = _played_back(field, place, cancel)
    heard, n = there.pair(usb_layout(there.audio.shape[1]).get(f"track{track}"))[at:], there.samplerate // 4
    return any(an.rms_db(heard[i: i + n]) > TAKEN_DB for i in range(0, max(1, len(heard) - n + 1), n))


def input_answers(rec: DuplexRecorder, cancel=None) -> tuple[float, float] | None:
    """How the Field's USB input answers: after how many frames of the stream a sound from the Mac is heard, and how much louder
    (a factor). A quiet chirp of a tenth of a second goes through it, a second one when the first is not clear. None when neither
    comes back: the input is off, or not on usb audio. It is heard on the main mix, while the tape stands and while it records; the
    pair of the track that records it stays silent (2026-12-22)."""
    sr = rec.samplerate
    t = np.arange(sr // 10) / sr
    chirp = 0.05 * np.sin(2 * np.pi * (300 * t + 23500 * t ** 2)) * np.hanning(len(t))
    for _ in range(2):
        at = rec.sent + sr // 10
        rec.cue(chirp, at)
        sleep_until(time.perf_counter() + 0.85, cancel)
        back = rec.since(at)[:, MAIN_MIX[0] - 1: MAIN_MIX[1]].mean(axis=1)
        if len(back) <= len(chirp):
            continue
        fit = correlate(back, chirp, mode="valid", method="fft")
        i = int(np.argmax(np.abs(fit)))
        beside = np.abs(np.delete(fit, np.arange(max(0, i - len(chirp)), min(len(fit), i + len(chirp))))).max(initial=0.0)
        gain = float(fit[i] / np.sum(chirp ** 2))
        if abs(gain) > 1e-3 and abs(fit[i]) > 3 * beside:
            return i, abs(gain)
    return None


def check_take(field: Field, take: Recording, start: int, place: Place, pair: tuple[int, int] | None = None) -> dict[str, Any]:
    """Wind back, play the first seconds of a take off the tape, and lay them over what was heard while it was recorded there, or
    over what the Mac sent. `start` is the sample of the take at which the place's bar came by, `pair` the channels on which the
    tape plays it when they are not the take's own."""
    back, at = _played_back(field, place)
    back.live_pair = pair or take.live_pair
    first = start + int(place.opens * take.samplerate)
    match, late = an.same_sound(take.mono[first: first + int(place.seconds * take.samplerate)], back.mono, take.samplerate, at)
    if match is None:
        return {"found": None, "hint": "there was nothing to look for on the tape: the part was silent in its first seconds, or is shorter than a quarter of a second. "
                                       "Ask the human to listen before you record it again"}
    out: dict[str, Any] = {"found": match >= 0.5, "match": round(match, 2), "late_ms": round(late, 1), "seconds_compared": round(place.seconds, 1)}
    return out if out["found"] else {**out, "hint": "what the tape plays there is not what was heard: the take is not on it, or the track was changed meanwhile"}


def capture_tape(field: Field, path: str, seconds: float | None = None, from_start: bool = True, silence_stop: float = 4.0, max_seconds: float = 400.0, cancel=None) -> dict[str, Any]:
    """Play the tape and record every USB channel to `path`. Stops after `seconds`, or after
    `silence_stop` seconds of digital silence once something has been heard, or at `max_seconds`;
    a set `cancel` event stops the tape and raises jobs.Cancelled."""
    rec = field.stream_recorder(path).start()
    t0 = time.perf_counter()
    heard, cancel = False, Watch(cancel, rec)       # when nothing more comes in, the last thing it heard would count as sound for minutes
    try:
        time.sleep(0.3)
        if from_start:
            field.cc("tape_start", 127); time.sleep(0.2)
        rec.mark("play")
        field.cc("tape_play", 127)
        try:
            while True:
                time.sleep(0.25)
                check(cancel)
                el = time.perf_counter() - t0
                if rec.recent_peak(0.5) > 1e-4:
                    heard = True
                    last_sound = time.perf_counter()
                if seconds is not None and el >= seconds + 0.5:
                    break
                if seconds is None and heard and time.perf_counter() - last_sound > silence_stop:
                    break
                if el > max_seconds:
                    break
        finally:
            field.cc("tape_stop", 127)          # however the capture ends, the tape does not run on
        time.sleep(0.3)
    finally:
        path, frames = rec.stop()
    layout = usb_layout(rec.channels)
    return {"path": path, "seconds": round(frames / rec.samplerate, 2), "channels": rec.channels, "layout": {k: list(v) for k, v in layout.items()}, "heard_audio": heard}


def split_stems(path: str, out_dir: str, base: str) -> dict[str, str]:
    """Split a multichannel capture into stereo files per USB pair, named by the layout."""
    import soundfile as sf
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    layout = usb_layout(audio.shape[1])
    os.makedirs(out_dir, exist_ok=True)
    out: dict[str, str] = {}
    for name, (a, b) in layout.items():
        seg = audio[:, a - 1: b]
        if an.rms_db(seg) < -150:
            continue  # empty track
        p = os.path.join(out_dir, f"{base}-{name}.wav")
        sf.write(p, seg, sr, subtype="FLOAT")
        out[name] = p
    return out
