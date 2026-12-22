"""The soundcheck: one fixed listening test for every sound in the Field's slots, and what it says about writing for the sound.

A synth sound gets twenty seconds: a short note, a long one, the octaves, soft and hard, a chord, and a second key over a held
one. A drum kit gets a second for each key. Every event falls on a whole second of the recording, so a listening model can be
told what it hears at 0:14. Playing (play), measuring (measure) and advice (facts, rules, fit, collide) are separate: a recording
that was kept can be measured again.

What a sound does on the real Field shaped the measuring. Most of the owner's sounds ring on, falling by 10 to 15 dB a second,
and many waver by 3 to 6 dB all the time; so nothing here trusts a single moment, and what still rings from the note before is
told from the note itself. The rules were set on 2000 software sounds with every kind of envelope, echo, room, chorus and slide
(tests/virtual_field.py has the like), and checked on recordings of the real ones.
"""
from __future__ import annotations

import itertools
import math
import statistics
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.signal import stft

from . import analysis as an
from . import sounds as SO
from .device import Field, Recording
from .jobs import check as _check_cancel
from .notes import DRUM_FIRST_NOTE, DRUM_LAST_NOTE, field_key_name, midi_to_name, pitch_to_midi
from .player import SILENT, listening, sleep_until

RING = 1.0                  # how long the recording goes on after the last key is let go

Notes = Sequence[tuple[float, float, int, int]]         # (start in beats, length in beats, MIDI note, velocity)


# --------------------------------------------------------------------------- the test

@dataclass(frozen=True)
class Step:
    """Keys that go down together: at which second of the recording, for how long and how hard."""
    at: float
    keys: tuple[int, ...]
    seconds: float
    velocity: int = 100
    name: str = ""


def synth_steps(centre: int = 60, registers: Sequence[int] = (24, 36, 48, 72, 84)) -> list[Step]:
    """The test for a synth sound, around C4, or a sampler's root. `registers` are up to five other keys, from low to high. The
    second key of the last two seconds is a tritone up: no partial of either note covers one of the other's."""
    c = centre
    return [Step(1.0, (c,), 0.15, name="short"), Step(3.0, (c,), 3.0, name="held"),
            *(Step(7.0 + i, (key,), 0.5, name=midi_to_name(key)) for i, key in enumerate(registers)),
            Step(12.0, (c,), 0.4, 40, "soft"), Step(13.0, (c,), 0.4, 127, "hard"), Step(14.0, (c, c + 4, c + 7), 1.0, name="triad"),
            Step(16.0, (c,), 3.0, name="under"), Step(17.0, (c + 6,), 1.0, name="over")]


def kit_steps(keys: Sequence[int] = range(DRUM_FIRST_NOTE, DRUM_LAST_NOTE + 1), first: float = 1.0) -> list[Step]:
    """The test for a drum kit: its 24 keys from the lowest up, or only `keys`, one a second, each step named as the Field names the key."""
    return [Step(first + i, (key,), 0.12, 110, field_key_name(key)) for i, key in enumerate(keys)]


def glance(centre: int = 60) -> list[Step]:
    """What it takes to know a synth sound again: one note for its print, a second key over it, and how it rings on."""
    return [Step(0.3, (centre,), 1.5, name="held"), Step(1.3, (centre + 6,), 0.5, name="over")]


@dataclass
class Take:
    """What was played and what came back."""
    recording: Recording
    at: dict[str, int]                  # the sample at which each step's keys went down, by the step's name
    steps: list[Step]
    by_itself: bool                     # the Field played notes nobody had sent: a sequencer is on, or somebody is at the keys

    def part(self, name: str, start: float, end: float) -> np.ndarray:
        """The live pair from `start` to `end` seconds after a step's keys went down."""
        zero, sr = self.at[name], self.recording.samplerate
        return self.recording.pair()[max(0, zero + int(start * sr)): max(0, zero + int(end * sr))]


def play(field: Field, steps: list[Step], cancel=None) -> Take:
    """Play the steps while recording, each at its second of the recording. Steps may overlap. `cancel` stops it between two
    events with jobs.Cancelled; closing the Field lets go of what is held."""
    moves = sorted([(s.at, True, s) for s in steps] + [(s.at + s.seconds, False, s) for s in steps], key=lambda move: move[:2])
    at: dict[str, int] = {}
    with listening(field) as ear, field.recorder() as rec:
        began = time.perf_counter() - rec.sample_at(rec.now()) / rec.samplerate
        for when, down, step in moves:
            sleep_until(began + when, cancel)
            _check_cancel(cancel)
            if down:
                at[step.name] = rec.mark(step.name)
            for key in step.keys:
                field.note_on(key, step.velocity) if down else field.note_off(key)
        sleep_until(began + moves[-1][0] + RING, cancel)
        by_itself = ear is not None and any(m.type == "note_on" for _, m in ear.heard())
    return Take(rec.stop(), at, steps, by_itself)


# --------------------------------------------------------------------------- listening

LATE = 0.008                # seconds from a key to its sound, give or take 7 ms
STEP_MS = 5.0               # of the level curves
SHORTEST_MS = 60            # no sound is asked for less
WET_DB = 6.0                # what rings on closer than this under a note moves its level by more than 1 dB in every other case, farther down in one of fifty
WEAK_DB = 12.0              # this far under another, a register or a part has to be helped
GONE_DB = 20.0              # and this far under the best one, a register is not for writing: on one of the owner's pads C1 is 13 dB louder than C4, where its chords belong
SWINGS_DB = 3.0             # when equal strikes differ by more, the level moves by itself, and one short note tells nothing of it


def _loud(audio: np.ndarray, sr: int, window_ms: float = 60.0) -> np.ndarray:
    """The level curve of a note in dBFS. 60 ms hold two periods of C1, so its octaves can be compared; for times, 20 will do."""
    return SO.level_curve(audio, sr, window_ms, STEP_MS)


def _partials(audio: np.ndarray, sr: int, hz: float, count: int = 6) -> np.ndarray:
    """The levels in dBFS of the first partials of a tone, both channels together: a sound out of phase would cancel itself. Half
    a second keeps the first six apart from those of a key a tritone away."""
    window = np.hanning(len(audio))
    power = (np.abs(np.fft.rfft(audio * window[:, None], axis=0)) ** 2).mean(axis=1) * 2 / (len(audio) * (window ** 2).sum())
    f = np.fft.rfftfreq(len(audio), 1 / sr)
    reach = [max(min(0.03 * h, 0.4) * hz, 2.5 * sr / len(audio)) for h in range(1, count + 1)]
    return np.array([10 * math.log10(power[np.abs(f - h * hz) < r].sum() + 1e-14) for h, r in enumerate(reach, 1)])


def _median(db: np.ndarray, of: np.ndarray) -> float | None:
    """The middle one of the values that count. A phaser takes single partials away; the middle one it leaves alone."""
    return float(np.median(db[of])) if of.any() else None


def _pitch(x: np.ndarray, sr: int, key: int, near: float | None = None) -> float | None:
    """The pitch a key sounds, as a MIDI number with the cents behind the point; None when there is none to hear. Where the
    fundamental stands out at the pitch it ought to have, that is it: what rings on from an octave below would mislead the ear for
    periods, which is asked otherwise."""
    if near is not None and an.note_prominence(x, sr, [near], harmonics=1)[near] >= an.HEARD_DB:
        hz, size = an.note_hz(near), 1 << 18
        first = int(hz * 0.96 * size / sr)
        level = np.log(np.abs(np.fft.rfft(x * np.hanning(len(x)), n=size))[first: int(hz * 1.04 * size / sr) + 2] + 1e-12)
        i = min(max(1, int(np.argmax(level))), len(level) - 2)
        a, b, c = level[i - 1: i + 2]
        return 69 + 12 * math.log2((first + i + 0.5 * (a - c) / (a - 2 * b + c)) * sr / size / 440)
    hz = an.note_hz(key)
    f0 = an.pitch_track(x, sr, win_s=min(0.2, max(0.05, 6 / hz)), fmin=max(18.0, hz / 5), fmax=min(9000.0, 5 * hz))[1]
    f0 = f0[f0 > 0]
    if len(f0) < 5 or np.mean(np.abs(12 * np.log2(f0 / np.median(f0))) < 1) < 0.5:
        return None
    pitch = 69 + 12 * math.log2(float(np.median(f0)) / 440)
    return pitch if an.note_prominence(x[: int(0.6 * sr)], sr, [pitch])[pitch] >= an.HEARD_DB else None


def print_of(audio: np.ndarray, sr: int, on: int, midi: int) -> list[float]:
    """Twelve numbers a sound can be known by, from the first 0.8 s of a held note at velocity 100: brightness, attack, how far it
    has sunk by then, noise, width, odd against even partials, how they fall off, and the shares of five bands. The level is not
    among them, because the volume knob is not part of the sound."""
    off = on + int(0.8 * sr)
    f = SO.measure_deep(audio[:off], sr, on, off, midi)
    curve = _loud(audio[on:off], sr, 20.0)
    odd = max(-30.0, min(30.0, f.get("odd_even_db", 0.0)))          # farther apart, one of the two is only noise
    return [round(float(v), 3) for v in (math.log2(max(20.0, f["centroid_hz"])), math.log2(1 + f["attack_ms"] / 100), (curve[-20:].mean() - curve.max()) / 10,
                                         f["flatness"] * 10, f["width"] * 2, odd / 10, f.get("tilt_db_per_octave", 0.0) / 10, *f["bands"].values())]


SWINGING = (1, 2)           # the numbers of a print that a slow swing makes others every time: the attack, and how far it has sunk


def distance(a: list[float], b: list[float], swings: bool = False) -> float | None:
    """How far apart two prints are (cards.py has what that means), without what is chance in a sound that `swings` in and out by
    itself. None when one of them is missing or was taken another way."""
    if not a or not b or len(a) != len(b):
        return None
    return round(math.dist(*([v for i, v in enumerate(p) if not (swings and i in SWINGING)] for p in (a, b))), 2)


def changed(check: dict[str, Any], take: Take) -> bool:
    """Whether a glance at a sound shows something else than its soundcheck in what a print leaves out: it played chords and does
    not now, or the other way round, or it rings on and was soon gone. On the owner's sounds the held key fell by 27 dB or more
    under a second one where the sound plays one note at a time, and by 3 at most where it plays chords; the tails were the same."""
    sr, held = take.recording.samplerate, next(s for s in take.steps if s.name == "held")
    alone, beside = (_partials(take.part("held", at, at + 0.3), sr, an.note_hz(held.keys[0] + 12 * _octaves(check))) for at in (0.65, 1.15))
    was, now = check["voices"]["held_drop_db"], _median(alone - beside, alone > alone.max() - 40)
    other_voices = None not in (was, now) and min(was, now) < 6 and max(was, now) > 14 and not (_lasts(check) or 3000) < 1500          # one that is gone by then falls anyway
    curve = _loud(take.part("held", 0.0, held.seconds + 0.95), sr, 20.0)
    tail = _falls(curve, curve.max() - 40, held.seconds, an.rms_db(take.part("held", -0.25, -0.05)))
    short, long = sorted(900 if isinstance(ms, str) else min(900, ms) for ms in (check["tail_ms"], tail))
    return other_voices or long > 3 * short + 300




def unlike(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Whether two soundchecks differ in what a print leaves out: one plays chords and the other does not, one rings on and the
    other is soon gone, or one has an octave in which the other is silent."""
    modes = {a["voices"]["mode"], b["voices"]["mode"]}
    tails = sorted(1800 if isinstance(c["tail_ms"], str) else c["tail_ms"] for c in (a, b))
    silent = [{name for name, r in c["registers"].items() if not r["tone"]} for c in (a, b)]
    return modes == {"mono", "poly"} or tails[1] > 3 * tails[0] + 300 or silent[0] != silent[1]


# --------------------------------------------------------------------------- measuring

def measure(take: Take) -> dict[str, Any]:
    """The `check` block of a card, from a take of synth_steps. ValueError when the sound is silent in the middle of the test."""
    r, sr = take.recording, take.recording.samplerate
    centre = next(s.keys[0] for s in take.steps if s.name == "held")
    floor = an.rms_db(take.part("short", -0.8, -0.05))
    held = _loud(take.part("held", 0.0, 3.0), sr)
    peak = float(held.max())
    if r.live_pair is None or peak < floor + 12:
        raise ValueError(SILENT if r.live_pair is None else f"nothing sounds at {midi_to_name(centre)}, the middle of the test: check the sound around a key it does play")
    note = take.part("held", 0.05, 2.98).mean(axis=1)
    pitch = _pitch(note, sr, centre)
    sounds_at = centre if pitch is None else pitch
    sustain = an.rms_db(take.part("held", 2.4, 2.98)) - peak
    short, curve = _loud(take.part("short", 0.0, 1.98), sr, 20.0), _loud(take.part("held", 0.0, 3.95), sr, 20.0)
    on, lives = take.at["held"], max(0.4, float(np.nonzero(held > peak - 40)[0][-1]) * STEP_MS / 1000)
    deep = SO.measure_deep(r.pair()[: on + int(3.95 * sr)], sr, on, on + int(lives * sr), sounds_at)        # by its own pitch: by the key's, a sound two octaves down seems to pulse
    tail = _falls(short, short.max() - 40, 0.15, floor)
    words = SO.describe({**deep, "release_ms": tail if isinstance(tail, int) else 1800})
    voices = _voices(take, sounds_at)
    slides = None if voices["mode"] == "mono" and voices["glide_ms"] is None else (voices["glide_ms"] or 0) / 1000
    moves = _moves(take, deep, lives, next((w for w in words if w.startswith("filter ")), None))
    velocity = _velocity(take, sounds_at, moves, slides)
    swings = (velocity["repeat_db"] or 0.0) > SWINGS_DB or bool(moves["level_hz"] and moves["level_hz"] < 2.5 and moves["level_db"] > 2 * SWINGS_DB)
    return {
        "pair": list(r.live_pair), "centre": midi_to_name(centre), "peak_db": round(peak, 1), "attack_ms": deep["attack_ms"],
        "shortest_note_ms": SHORTEST_MS if swings else max(SHORTEST_MS, round(0.7 * deep["attack_ms"])),        # a ramp is within 6 dB of its top by then
        "sustain_db": round(sustain, 1), "length_ms": _falls(curve[: int(3000 / STEP_MS)], curve.max() - 20, 0.0, floor, None) if sustain < -6 else None,
        "tail_ms": tail, "wide": "wide" in words, "swings": swings, "moves": moves, "velocity": velocity, "voices": voices,
        "registers": _registers(take, centre, sounds_at - centre, floor, slides), "print": print_of(r.pair(), sr, on, centre)}


def _falls(curve: np.ndarray, to: float, since: float, floor: float, never: Any = "") -> Any:
    """How many ms after `since` (seconds into a level curve) a sound is above a level for the last time: an echo comes back after
    a gap. When it still is at the end, `never`, or how long that is at least, as ">1800"."""
    above = np.nonzero(curve > max(to, floor + 6))[0]
    ms = max(0, round((above[-1] if len(above) else 0) * STEP_MS - (since + LATE) * 1000))
    if len(above) and above[-1] >= len(curve) - 2:
        return f">{ms // 100 * 100}" if never == "" else never
    return ms


def _moves(take: Take, deep: dict[str, Any], lives: float, once: str | None) -> dict[str, Any]:
    """What the held note does by itself, over and over, for as long as it `lives`: its level, brightness and pitch, how often a
    second and how far. A movement slower than about once a second does not come round often enough to be told. `once` is a
    filter that opens or closes."""
    sr, x = take.recording.samplerate, take.part("held", 0.25, lives - 0.02).mean(axis=1)
    level_db = 0.0
    if deep["level_mod_hz"]:
        curve, turn = _loud(x, sr, 20.0), max(2, round(1000 / deep["level_mod_hz"] / STEP_MS))
        level_db = float(np.median([np.ptp(curve[i: i + turn]) for i in range(4, len(curve) - turn - 4, turn)]))
    wave = an.pitch_modulation(*an.pitch_track(x, sr)[:2])
    return {"level_hz": deep["level_mod_hz"], "level_db": round(level_db, 1), "bright_hz": deep["brightness_mod_hz"],
            "pitch_hz": wave["rate_hz"], "pitch_cents": wave["depth_cents"] if wave["rate_hz"] else 0, "once": once}


def _voices(take: Take, pitch: float) -> dict[str, Any]:
    """Whether the sound plays keys together. Two tests have to agree, or one be beyond doubt.

    The triad: how many of its keys stand out, louder than what rang there before. On the eight sounds of the owner's Field three
    did in six, by 21 dB or more, and in the two monophonic ones only the last key, with the others 70 dB down. They may differ by
    20 dB among themselves, because filters do that. A slide leaves smudges of the notes it passes, which stand out by 12 dB at most.
    The held key: how far it falls when a second one is added. A mono sound drops it, but its echo and its room ring on, so that is
    held against how far it falls when it is really let go."""
    sr, hz = take.recording.samplerate, an.note_hz(pitch)
    alone, beside, end, gone, again = (_partials(take.part(name, at, at + 0.5), sr, hz)
                                       for name, at in (("held", 1.45), ("under", 1.45), ("held", 2.48), ("held", 3.45), ("under", 2.4)))
    clear = (alone > alone.max() - 40) & (alone > _partials(take.part("short", -0.6, -0.1), sr, hz) + 15)
    drop, let_go = _median(alone - beside, clear), _median((end - gone) - (alone - end), clear)            # beyond what it sinks by itself
    line = min(10.0, let_go / 2) if let_go is not None and let_go >= 5 else None
    dropped, stays = drop is not None and drop >= (line or 10.0), line is not None and drop < line

    early = {at: _partials(take.part("held", at, at + 0.4), sr, hz, 1)[0] for at in (0.6, 0.3, 0.06)}
    at = next(at for at, level in early.items() if level > max(early.values()) - 10)                       # while a note of this sound still sounds
    triad = next(s for s in take.steps if s.name == "triad")
    pitches = [pitch + key - triad.keys[0] for key in triad.keys]
    now, before = take.part("triad", at, at + 0.4), take.part("triad", -0.4, 0.0)
    stands = an.note_prominence(now.mean(axis=1), sr, pitches, harmonics=1)
    level = {p: _partials(now, sr, an.note_hz(p), 1)[0] for p in pitches}
    new = [p for p in pitches if stands[p] >= an.HEARD_DB and level[p] > _partials(before, sr, an.note_hz(p), 1)[0] + 2]
    heard = [p for p in new if level[p] > max(level[n] for n in new) - 25]
    clean = sum(stands[p] >= 12 for p in heard)
    if clean == 3 or clean == 2 and not dropped or len(heard) >= 2 and stays:
        mode = "poly"
    else:
        mode = "mono" if clean == 1 and not stays and (len(heard) == 1 or dropped) else "unclear"

    back, was = _median(again - beside, clear), _median(end - beside, clear)
    mono = mode == "mono"
    return {"mode": mode, "held_drop_db": None if drop is None else round(drop, 1), "let_go_db": None if let_go is None else round(let_go, 1), "triad_heard": len(heard),
            "returns": back >= 4 if mono and back is not None and max(back, was) >= 4 else None, "glide_ms": _glide(take, hz) if mono else None}


def _glide(take: Take, hz: float) -> int | None:
    """How many ms the pitch takes from the first key to within half a semitone of the second, 0 below 30. It follows the loudest
    tone between the two, not the pitch as a whole: the first key may ring on for long. None when the second is not heard."""
    sr = take.recording.samplerate
    n = int(16 * sr / hz)
    f, t, z = stft(take.part("over", -n / 2 / sr, 0.95).mean(axis=1), fs=sr, nperseg=n, noverlap=n - int(sr * STEP_MS / 1000), nfft=max(1 << 14, n), boundary=None, padded=False)
    semitones = 12 * np.log2(np.maximum(f, 1.0) / hz)
    between = (semitones > 1.5) & (semitones < 7)
    level = np.abs(z[between])
    there = (np.abs(semitones[between][level.argmax(axis=0)] - 6) < 0.5) & (level.max(axis=0) > 0.03 * level.max())
    stays = np.convolve(there, np.ones(10), "valid") == 10
    ms = round((float(t[np.argmax(stays)]) - n / 2 / sr - LATE) * 1000) if stays.any() else None
    return ms if ms is None or ms >= 30 else 0


def _registers(take: Take, centre: int, shift: float, floor: float, slides: float | None) -> dict[str, dict[str, Any]]:
    """How the sound does in every octave, from notes half a second old: `sounds` is the pitch heard, a preset's octave setting and
    all, where the first part of the note does not tell, by the second. In a mono sound that slides, only what comes after the
    slide counts. How loud a `wet` register is, is not certain: what rang on from the note before was as loud, or the pitch was
    still on its way."""
    sr, out = take.recording.samplerate, {}
    late = min(0.35, slides + LATE) if slides else 0.0
    fixed = ("short", "held", "soft", "hard", "triad", "under", "over")
    for key, name in sorted([(s.keys[0], s.name) for s in take.steps if s.name not in fixed] + [(centre, "held")]):
        note, before = take.part(name, late, 0.5), float(_loud(take.part(name, -0.2, 0.0), sr)[6:-6].max())
        level = float(_loud(note, sr)[2:-2].max())
        sounds = level > floor + 12
        x = take.part(name, max(late, 0.05), 0.5).mean(axis=1)
        pitches = [p for since in ((max(late, 0.05), 0.25) if sounds else ()) if (p := _pitch(take.part(name, since, 0.5).mean(axis=1), sr, key, key + shift)) is not None]
        pitch = min(pitches, key=lambda p: abs(p - key - shift), default=None)
        centroid = an.brightness(x, sr)["median"] if sounds else None
        out[midi_to_name(key)] = {
            "sounds": None if pitch is None else midi_to_name(round(pitch)), "cents": None if pitch is None else round(100 * (pitch - round(pitch))),
            "peak_db": round(level, 1), "centroid_hz": centroid, "tone": None if centroid is None else SO.tone_of(centroid),
            "bands": an.band_levels(x, sr), "heard": pitch is not None, "wet": before > floor + 12 and before > level - WET_DB or (slides or 0.0) > late}
    return out


def _loudest(check: dict[str, Any]) -> str | None:
    """The loudest register on its pitch, or the one nearest to the middle of the test among those within 2 dB of it: nobody hears
    those apart."""
    centre = pitch_to_midi(check["centre"])
    loud = {name: r["peak_db"] for name, r in check["registers"].items() if not r["wet"] and _on_pitch(name, r)}
    return min((name for name, level in loud.items() if level > max(loud.values()) - 2), key=lambda name: abs(pitch_to_midi(name) - centre), default=None)


def _poor(name: str, register: dict[str, Any], best_db: float, swings: bool) -> bool | None:
    """Whether a register is not for writing: next to silent beside the best one, without a pitch, or off its pitch, octaves aside.
    None when what rang on before leaves that open. In a sound whose level swings by itself, the level of one short note says
    nothing."""
    if register["peak_db"] < best_db - GONE_DB and not swings:
        return True
    return None if register["wet"] else not _on_pitch(name, register)


def _on_pitch(name: str, register: dict[str, Any]) -> bool:
    """Whether a register is heard at its pitch, octaves aside. Three quarters of a semitone are allowed, or 3 Hz: four of the
    owner's eight sounds are 1 to 2 Hz flat at the start of a note, every partial and every time, and one beats by 5 Hz. That is
    a semitone and more at C1, where nobody hears it, and 10 cents at C4."""
    if not register["heard"]:
        return False
    key, sounds = pitch_to_midi(name), pitch_to_midi(register["sounds"]) + register["cents"] / 100
    off = (sounds - key + 6) % 12 - 6
    return abs(off) <= 0.75 or abs(an.note_hz(sounds) - an.note_hz(sounds - off)) <= 3.0


def _good(check: dict[str, Any]) -> list[str]:
    """The registers to write in, from low to high: from the best one on both sides up to a poor one, through those that were left
    open. None when nearly all were."""
    registers, best = check["registers"], _loudest(check)
    if best is None or sum(not r["wet"] for r in registers.values()) < 2:
        return []
    keys, good = sorted(map(pitch_to_midi, registers)), [pitch_to_midi(best)]
    for side in ([k for k in keys if k > good[0]], [k for k in reversed(keys) if k < good[0]]):
        good += itertools.takewhile(lambda key: not _poor(midi_to_name(key), registers[midi_to_name(key)], registers[best]["peak_db"], check["swings"]), side)
    return [midi_to_name(key) for key in sorted(good)]


def _velocity(take: Take, pitch: float, moves: dict[str, Any], slides: float | None) -> dict[str, Any]:
    """What striking harder does: how many dB louder velocity 127 is than 40, and how many times brighter. The highest register was
    played just before, so its partials are left out. Not `sure` where equal strikes differ by 2 dB (`repeat_db`), as under a slow
    tremolo or a random LFO, where a slide is in the way, or where what rang before is nearly as loud; `repeat_db` is None where that is so of every pair of equal strikes."""
    sr, names, late = take.recording.samplerate, [s.name for s in take.steps], min(0.3, slides or 0.0)
    centre, before = take.steps[names.index("soft")].keys[0], take.steps[names.index("soft") - 1].keys[0]
    apart = 2 ** ((before - centre) / 12)
    own = np.array([h for h in range(1, 25) if abs(h / apart - round(h / apart)) > 0.02 or h < 0.9 * apart])
    soft, hard, rang = (_partials(take.part(name, start, end), sr, an.note_hz(pitch), 24)[own - 1]
                        for name, start, end in (("soft", late, 0.4), ("hard", late, 0.4), ("soft", -0.1, 0.0)))
    soft_db, hard_db, rang_db = (10 * math.log10((10 ** (p / 10)).sum()) for p in (soft, hard, rang))
    soft_hz, hard_hz = (float((own * 10 ** (p / 20)).sum() / (10 ** (p / 20)).sum()) for p in (soft, hard))

    def strike(name: str, start: float, end: float) -> float:
        """How loud a stretch of a note is; nan when what rang before it is nearly as loud, as under a pad that comes and goes slowly."""
        level = float(_loud(take.part(name, start, end), sr).max())
        return level if float(_loud(take.part(name, -0.2, 0.0), sr)[6:-6].max()) < level - 10 else math.nan
    apart_db = [d for name, when in (("short", (0.0, 0.15)), ("under", (0.5, 0.95))) if not math.isnan(d := abs(strike(name, *when) - strike("held", *when)))]
    repeat, slow = max(apart_db, default=None), moves["level_db"] if moves["level_hz"] and moves["level_hz"] < 2.5 else 0.0
    return {"db": round(hard_db - soft_db, 1), "brighter": round(hard_hz / soft_hz, 2), "repeat_db": None if repeat is None else round(repeat, 1),
            "sure": bool(repeat is not None and max(repeat, slow) <= 2.0 and rang_db < soft_db - 10 and slides is not None and slides < 0.3)}



# --------------------------------------------------------------------------- what it means for a part

LONG_TAIL_MS = 1500         # from here on what rings on is part of the music
HEARD_PULSE_DB = 3.0        # a level that swings by less is not heard as a pulse


def facts(check: dict[str, Any]) -> str:
    """The soundcheck of a sound in one line, for a table to choose from."""
    voices, tail, moves = check["voices"], check["tail_ms"], check["moves"]
    said = [{"poly": "plays chords", "mono": "one note at a time", "unclear": "chords not certain"}[voices["mode"]] + (f", slides in {voices['glide_ms']} ms" if voices["glide_ms"] else ""),
            "swings in and out" if check["swings"] else "speaks at once" if check["attack_ms"] < SHORTEST_MS else f"speaks in {check['attack_ms']:.0f} ms",
            f"gone after {_lasts(check) / 1000:.1f} s" if _lasts(check) else "fades while held" if check["sustain_db"] < -10 else "holds",
            "rings on for seconds" if _rings_on(check) else "stops with the key" if tail < 100 else f"rings {tail / 1000:.1f} s after the key"]
    if good := _good(check):
        louder = check["registers"][_loudest(check)]["peak_db"] - check["registers"][check["centre"]]["peak_db"]
        said.append(f"good {good[0]}-{good[-1]}" + (f", loudest around {_loudest(check)}" if louder > 6 and not check["swings"] else ""))
    tones = [(tone, [name for name, _ in group]) for tone, group in itertools.groupby(((name, r["tone"]) for name, r in check["registers"].items() if r["tone"]), key=lambda item: item[1])]
    said.append(", ".join(f"{tone} {names[0]}" + (f"-{names[-1]}" if len(names) > 1 else "") for tone, names in tones))
    if octaves := _octaves(check):
        said.append(f"sounds {_apart(octaves)} the keys")
    if moves["level_hz"] and moves["level_db"] >= HEARD_PULSE_DB:
        said.append(f"pulses {moves['level_hz']:.1f} times a second")
    said += [word for word in (moves["once"], "wide" if check["wide"] else None) if word]
    return "; ".join([part for part in said if part] + [f"level {check['peak_db']:.0f} dB"])


def rules(check: dict[str, Any]) -> list[str]:
    """What a soundcheck means for writing a part, in sentences. Only what the numbers decide: the character of a sound, and what
    it is good for, are for the ear."""
    voices, tail, moves, velocity = check["voices"], check["tail_ms"], check["moves"], check["velocity"]
    out = [{"poly": "It plays chords.",
            "mono": "Write one note at a time: while a key is held, the next one takes over" + (", and the first comes back when that is let go." if voices["returns"] else "."),
            "unclear": "Whether it plays chords is not certain: audition one before you write any."}[voices["mode"]]]
    if octaves := _octaves(check):
        out.append(f"It sounds {_apart(octaves)} the keys, so write {_apart(-octaves).replace('above', 'higher than').replace('below', 'lower than')} what you want to hear.")
    if voices["glide_ms"]:
        out.append(f"Overlapping notes slide into each other in {voices['glide_ms']} ms; a gap between them makes a clean start.")
    if check["shortest_note_ms"] > SHORTEST_MS:
        out.append(f"It needs time to speak: a note under {check['shortest_note_ms']} ms does not reach its level.")
    if _lasts(check):
        out.append(f"A note is gone after {_lasts(check) / 1000:.1f} s, however long the key is held.")
    if _rings_on(check):
        out.append("It rings on for seconds after the key: fast lines blur, and a change of harmony needs a gap or notes in common.")
    elif tail < 100 and not _lasts(check):
        out.append("It stops with the key, so the lengths you write are the lengths you hear.")
    if not any(r["heard"] for r in check["registers"].values()):
        out.append("No octave of it has a clear pitch: it is for rhythm and texture, not for a tune.")
    elif good := _good(check):
        weak, low, high = _weak(check), pitch_to_midi(good[0]), pitch_to_midi(good[-1])
        for side, limit, names in (("below", good[0], [n for n in weak if pitch_to_midi(n) < low]), ("above", good[-1], [n for n in weak if pitch_to_midi(n) > high])):
            if names:
                out.append(f"Not {side} {limit}: {', '.join(f'{n} {weak[n]}' for n in names)}.")
        top = check["registers"][_loudest(check)]["peak_db"]
        quieter = [f"{n} is {down:.0f} dB weaker" for n in good if (down := top - check["registers"][n]["peak_db"]) >= WEAK_DB and not check["swings"]]
        if quieter:
            out.append(f"It is loudest around {_loudest(check)}: {', '.join(quieter)}. Play harder there, or turn the part up.")
    if velocity["sure"] and velocity["db"] < 3:
        out.append("Velocity hardly changes it: use set_mixer or a CC for dynamics.")
    elif velocity["sure"] and velocity["brighter"] > 1.15:
        out.append("Struck harder it gets brighter, not only louder.")
    if moves["level_hz"] and moves["level_db"] >= HEARD_PULSE_DB:
        beats = [f"{name} at {60 * moves['level_hz'] / per_beat:.0f} BPM" for name, per_beat in (("quarter notes", 1), ("eighths", 2), ("sixteenths", 4)) if 60 <= 60 * moves["level_hz"] / per_beat <= 180]
        out.append(f"Its level pulses {moves['level_hz']:.1f} times a second" + (f": {' or '.join(beats)} go with it." if beats else "."))
    if moves["once"]:
        out.append(f"Its {moves['once']} while a note is held.")
    return out


def fit(notes: Notes, check: dict[str, Any], tempo: float) -> list[str]:
    """What in a part will not come out on this sound as it is written. Warnings, and only where the soundcheck leaves no doubt."""
    beat_ms, out = 60_000 / tempo, []
    if check["voices"]["mode"] == "mono":
        together, over, held = 0, 0, -math.inf
        for start, group in itertools.groupby(sorted(notes), key=lambda note: note[0]):
            keys = list(group)
            together += len(keys) > 1
            over += start < held - 0.05
            held = max(held, *(start + length for _, length, _, _ in keys))
        slides = check["voices"]["glide_ms"]
        if together:
            out.append(f"{together} chord{'s' if together > 1 else ''}, of which this sound plays one key each")
        if over:
            out.append(f"{over} note{'s' if over > 1 else ''} on top of a held one, and this sound plays one at a time: the new one takes over" + (f", sliding there in {slides} ms" if slides else "")
                       + (", and the held one comes back after it" if check["voices"]["returns"] else ""))
    shortest = check["shortest_note_ms"]
    short = sum(length * beat_ms < shortest for _, length, _, _ in notes)
    if short and shortest > SHORTEST_MS:
        out.append(f"{_notes(short)} shorter than the {shortest} ms ({shortest / beat_ms:.2f} beats) this sound needs to speak")
    weak = _weak(check)
    where = Counter(name for _, _, midi, _ in notes if (name := _nearest(check, midi)) in weak)
    if where:
        out.append(f"{_notes(sum(where.values()))} where this sound is no good: around {', around '.join(f'{name} it {weak[name]}' for name in check['registers'] if name in where)}")
    beyond = sum(_nearest(check, midi) is None for _, _, midi, _ in notes)
    if beyond:
        names = list(check["registers"])
        out.append(f"{_notes(beyond)} beyond what the soundcheck played, {names[0]} to {names[-1]}" + (", an octave around the root of its sample" if check["centre"] != "C4" else "") + ": audition them first")
    return out


def collide(parts: dict[str, tuple[Notes, dict[str, Any]]]) -> list[str]:
    """What in the parts of one section will get in each other's way. Two notes less than a fourth apart under C3 are heard as mud
    and not as two notes, whoever plays them. Levels are compared as written, velocity and register included, and only between
    soundchecks of the same day on the same tape track, because the mixer is part of what was recorded."""
    out = []
    for (one, (notes, check)), (other, (others, against)) in itertools.combinations(((name, part) for name, part in parts.items() if part[0]), 2):
        a, b = ([(start, start + length, midi + 12 * _octaves(c)) for start, length, midi, _ in n] for n, c in ((notes, check), (others, against)))
        mud = sum(max(0.0, min(x[1], y[1]) - max(x[0], y[0])) for x in a for y in b if min(x[2], y[2]) < LOW_KEY and 1 <= abs(x[2] - y[2]) <= 4)
        if mud >= 1:
            out.append(f"{one} and {other} play less than a fourth apart under C3, which is heard as mud: move one of them by an octave")
        if (check["pair"], check["at"][:10]) == (against["pair"], against["at"][:10]) and not check["swings"] and not against["swings"]:
            apart = _level(notes, check) - _level(others, against)
            if abs(apart) >= WEAK_DB:
                out.append(f"{one if apart < 0 else other} plays about {abs(apart):.0f} dB under {other if apart < 0 else one} as written and before any mixing")
    return out


LOW_KEY = 48                # C3, 131 Hz: closer than a fourth below it, two tones are one rough one


def _notes(count: int) -> str:
    return f"{count} notes are" if count > 1 else "1 note is"


def _rings_on(check: dict[str, Any]) -> bool:
    return isinstance(check["tail_ms"], str) or check["tail_ms"] > LONG_TAIL_MS


def _lasts(check: dict[str, Any]) -> int | None:
    """After how many ms a held note has sunk by 20 dB, None when it lasted through the three seconds of the test."""
    return check["length_ms"] if check["length_ms"] and check["length_ms"] < 2800 else None


def _octaves(check: dict[str, Any]) -> int:
    """How many octaves above its keys a sound is, as most of its registers have it."""
    apart = [round((pitch_to_midi(r["sounds"]) - pitch_to_midi(name)) / 12) for name, r in check["registers"].items() if r["sounds"]]
    return statistics.mode(apart) if apart else 0


def _apart(octaves: int) -> str:
    return ("an octave" if abs(octaves) == 1 else f"{abs(octaves)} octaves") + (" above" if octaves > 0 else " below")


def _weak(check: dict[str, Any]) -> dict[str, str]:
    """The registers that are not for writing, and why."""
    registers, loudest = check["registers"], _loudest(check)
    if not loudest:
        return {}
    best = registers[loudest]["peak_db"]
    return {name: ("is silent" if not r["tone"] else f"is {best - r['peak_db']:.0f} dB weaker" if r["peak_db"] < best - GONE_DB else "is off its pitch" if r["heard"] else "has no clear pitch")
            for name, r in registers.items() if _poor(name, r, best, check["swings"])}


def playable(check: dict[str, Any]) -> tuple[int, int]:
    """The lowest and the highest note a sound is good for: up to half way to the next register that is not, and half an octave
    beyond the last one that was tested. A sampler is tested within an octave of its root."""
    tested = [pitch_to_midi(name) for name in check["registers"]]
    low, high = max(SO.AUDIBLE_LOW, min(tested) - 6), min(SO.AUDIBLE_HIGH, max(tested) + 6)
    loudest = pitch_to_midi(_loudest(check) or check["centre"])
    for key in map(pitch_to_midi, _weak(check)):
        if key < loudest:
            low = max(low, (key + min(n for n in tested if n > key)) // 2 + 1)
        else:
            high = min(high, (key + max(n for n in tested if n < key)) // 2)
    return low, high


def _nearest(check: dict[str, Any], midi: int) -> str | None:
    """The register that was tested nearest to a key, None when that is more than half an octave away."""
    name = min(check["registers"], key=lambda name: abs(pitch_to_midi(name) - midi))
    return name if abs(pitch_to_midi(name) - midi) <= 6 else None


def _level(notes: Notes, check: dict[str, Any]) -> float:
    """How loud a part comes out, in dBFS: the middle one of its notes, by the long note of the test, how far the register each is
    in lies from the one of that note, and how hard it is struck."""
    by_velocity = check["velocity"]["db"] / 10 if check["velocity"]["sure"] else 1.0            # 40 to 127 is 10 dB when the level follows it
    db = {name: r["peak_db"] - check["registers"][check["centre"]]["peak_db"] for name, r in check["registers"].items()}
    return check["peak_db"] + statistics.median(db[min(db, key=lambda name: abs(pitch_to_midi(name) - midi))] + by_velocity * 20 * math.log10(max(1, velocity) / 100)
                                                for _, _, midi, velocity in notes)
