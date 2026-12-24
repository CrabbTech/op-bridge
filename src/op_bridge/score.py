"""The score: what the model asks the Field to play. Validation and compilation to timed MIDI events."""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from .device import cc_number, cc_value_to_tempo
from .notes import pitch_to_midi

Point = Annotated[list[float], Field(min_length=2, max_length=2)]       # [beat, value]

# What a score, a drum pattern or an arrangement may say for its readers; the bridge passes over it.
META_KEYS = {"name", "title", "comment", "description", "source", "book", "style"}


class _Strict(BaseModel):
    """A part of the score format. A field it does not know is refused: a misspelt one would be dropped without a word."""
    model_config = ConfigDict(extra="forbid")


class Note(_Strict):
    start: float = Field(ge=0, description="beat position, 0 = first beat")
    duration: float = Field(gt=0, description="length in beats")
    pitch: int | str = Field(description="MIDI number or note name like C4, F#3, Bb2")
    velocity: int = Field(default=96, ge=1, le=127)

    @property
    def midi(self) -> int:
        return pitch_to_midi(self.pitch)


class Automation(_Strict):
    param: str | int = Field(description="a named parameter: engine1-4, attack, decay, sustain, release, fx1-4, lfo1-4, midi_lfo1-4, master_fx1-4, master1-4, eq_low/mid/high, tape_rec_level, metronome, or a raw CC number")
    points: list[Point] = Field(description="[[beat, value 0-127], ...]; values are interpolated linearly between points, and two points on one beat make a jump")
    step: bool = Field(default=False, description="true = jump to each value instead of ramping")
    channel: int | None = Field(default=None, description="MIDI channel 1-16 override (mixer CCs use 1-4 for tracks)")

    def cc_number(self) -> int:
        return cc_number(self.param)


class Bend(_Strict):
    points: list[Point] = Field(description="[[beat, bend -8192..8191], ...], interpolated")


class Sustain(_Strict):
    start: float = Field(ge=0, description="beat where the sustain pedal (CC 64) goes down")
    end: float = Field(gt=0, description="beat where it comes up")


class Score(_Strict):
    """What the Field plays: notes, CC automation, pitch bends and sustain on a beat grid; get_guide("score") has an example."""
    tempo: float = Field(default=100.0, ge=20, le=300, description="BPM; also sets the Field's tempo and the MIDI clock rate while playing")
    beats_per_bar: int = Field(default=4, ge=1, le=16)
    swing: float = Field(default=0.0, ge=0, le=1, description="delays every second 8th note by swing x a 16th: 0 straight, 0.667 a triplet, 1.0 dotted")
    humanize_ms: float = Field(default=0.0, ge=0, le=60, description="random timing jitter, standard deviation")
    humanize_velocity: int = Field(default=0, ge=0, le=40, description="random velocity jitter, standard deviation")
    seed: int | None = Field(default=None, description="random seed for humanize, for repeatable takes")
    notes: list[Note] = Field(default_factory=list, description="the notes; a chord is notes with the same start")
    cc: list[Automation] = Field(default_factory=list, description="CC automation lanes")
    bends: list[Bend] = Field(default_factory=list, description="pitch bend lanes")
    sustain: list[Sustain] = Field(default_factory=list, description="sustain pedal spans")
    length_beats: float | None = Field(default=None, description="total length; default is the last event plus a tail")
    tail_seconds: float = Field(default=1.5, ge=0, le=20, description="recording continues this long after the last note-off")
    send_clock: bool = Field(default=True, description="send MIDI clock at the score tempo while playing")

    @model_validator(mode="before")
    @classmethod
    def _without_labels(cls, given: Any) -> Any:
        return {k: v for k, v in given.items() if k not in META_KEYS} if isinstance(given, dict) else given

    @property
    def spb(self) -> float:
        return 60.0 / self.tempo

    def end_beat(self) -> float:
        """Where the last thing ends, a note, a lane or the pedal, or length_beats when that is later."""
        ends = [n.start + n.duration for n in self.notes] + [s.end for s in self.sustain]
        ends += [beat for lane in (*self.cc, *self.bends) for beat, _ in lane.points]
        return max([0.0, self.length_beats or 0.0, *ends])

    def seconds(self) -> float:
        return self.end_beat() * self.spb + self.tail_seconds


def problems_in(e: ValidationError) -> list[str]:
    """What is wrong with a document, one line for each field: "notes.3.pitch: Field required"."""
    return [f"{'.'.join(map(str, p['loc'])) or 'score'}: {p['msg']}" for p in e.errors()]


@dataclass
class Event:
    t: float            # seconds from score start
    kind: str           # note_on, note_off, cc, bend, clock
    a: int = 0          # note / cc number / bend value
    b: int = 0          # velocity / cc value
    channel: int | None = None
    order: int = 0      # tie-breaker: note_off before note_on at the same time


def swing_spans(spans: list[tuple[float, float]], swing: float) -> list[tuple[float, float]]:
    """(start, end) in beats of every note, after swing: a note on the second 8th of a beat starts late, by swing x a 16th.
    It keeps its written length, and a note written to end exactly where another starts still ends there, at that note's
    own start after swing, so a line written legato stays legato. No note ends before it has begun."""
    if swing <= 0:
        return list(spans)

    def swung(beat: float) -> float:
        eighth = round(beat * 2)
        return beat + swing * 0.25 if eighth % 2 == 1 and abs(beat * 2 - eighth) < 1e-6 else beat

    starts = {round(s, 6) for s, _ in spans}
    out = []
    for s, e in spans:
        late = swung(s)
        end = swung(e) if round(e, 6) in starts else e + (late - s)
        out.append((late, max(end, late + 0.02)))
    return out


def _lane(points: list[list[float]], spb: float, step: bool = False) -> list[tuple[float, int]]:
    """(seconds, value) of what an automation or bend lane sends: every 8 ms along a ramp, one jump where it steps or where
    two points share a beat, and nothing while the value stays the same."""
    pts = sorted(((float(b) * spb, float(v)) for b, v in points), key=lambda p: p[0])      # points on one beat keep their order
    if not pts:
        return []
    out = [(pts[0][0], int(round(pts[0][1])))]
    for (t0, v0), (t1, v1) in zip(pts, pts[1:]):
        steps = 1 if step or t1 <= t0 else max(1, int((t1 - t0) / 0.008))
        for k in range(1, steps + 1):
            v = int(round(v0 + (v1 - v0) * k / steps))
            if v != out[-1][1]:
                out.append((t0 + (t1 - t0) * k / steps, v))
    return out


def compile_events(score: Score, humanize: bool = True) -> list[Event]:
    rng = random.Random(score.seed)
    spb = score.spb
    ev: list[Event] = []

    hits: dict[int, list[list[float]]] = {}         # per pitch: [start s, end s, velocity, place in the score]
    spans = swing_spans([(n.start, n.start + n.duration) for n in score.notes], score.swing)
    for place, (n, (start, end)) in enumerate(zip(score.notes, spans)):
        m = n.midi
        if not 0 <= m <= 127:
            raise ValueError(f"pitch {n.pitch} out of MIDI range")
        s, e, vel = start * spb, end * spb, n.velocity
        if humanize:
            if score.humanize_ms:
                s = max(0.0, s + rng.gauss(0, score.humanize_ms / 1000.0))
                e = max(s + 0.01, e + rng.gauss(0, score.humanize_ms / 1000.0))
            if score.humanize_velocity:
                vel = max(1, min(127, int(round(vel + rng.gauss(0, score.humanize_velocity)))))
        hits.setdefault(m, []).append([s, e, vel, place])
    struck: list[tuple[int, int, float, float, float]] = []
    for m, lst in hits.items():
        lst.sort()
        played: list[list[float]] = []
        for s, e, vel, place in lst:
            if played and s - played[-1][0] < 0.005:        # the same key twice at once is one hit: the longer, at the louder velocity
                played[-1][1] = max(played[-1][1], e); played[-1][2] = max(played[-1][2], vel)
                continue
            if played:                                      # a note is cut short when the same pitch starts again before it ends
                played[-1][1] = min(played[-1][1], s - 0.002)
            played.append([s, e, vel, place])
        struck += [(place, m, s, e, vel) for s, e, vel, place in played]
    for _, m, s, e, vel in sorted(struck):      # keys that go down together go down in the order written: an arpeggio plays them in it
        ev.append(Event(s, "note_on", m, int(vel), order=1))
        ev.append(Event(e, "note_off", m, 0, order=0))

    for a in score.cc:
        num, ch = a.cc_number(), None if a.channel is None else a.channel - 1
        ev.extend(Event(t, "cc", num, v, ch, order=-1) for t, v in _lane(a.points, spb, a.step))
    for bd in score.bends:
        ev.extend(Event(t, "bend", v, 0, order=-1) for t, v in _lane(bd.points, spb))
    for s in score.sustain:
        ev.append(Event(s.start * spb, "cc", 64, 127, order=-1))
        ev.append(Event(s.end * spb, "cc", 64, 0, order=-1))
    if score.send_clock:
        total = score.end_beat() * spb + score.tail_seconds
        tick = spb / 24.0
        n = int(total / tick) + 1
        ev.extend(Event(i * tick, "clock", order=-2) for i in range(n))
    ev.sort(key=lambda e: (round(e.t, 6), e.order))         # one chord ends where the next begins, though 0.6 + 0.3 and 3 x 0.3 differ in the last digit
    return ev


def played_notes(events: list[Event]) -> list[tuple[float, float, int]]:
    """(start s, end s, MIDI note) of every note the events play, in order: the score after swing, humanize and doubled
    notes, which is what a recording has to be checked against."""
    sounding: dict[int, float] = {}
    out = []
    for e in events:
        if e.kind == "note_on":
            sounding[e.a] = e.t
        elif e.kind == "note_off" and e.a in sounding:
            out.append((sounding.pop(e.a), e.t, e.a))
    return sorted(out)


def max_polyphony(score: Score) -> int:
    """Largest number of notes sounding at once, before humanize."""
    edges: list[tuple[float, int]] = []
    for n in score.notes:
        edges.append((round(n.start, 6), 1)); edges.append((round(n.start + n.duration, 6), -1))
    edges.sort(key=lambda x: (x[0], x[1]))
    cur = best = 0
    for _, d in edges:
        cur += d; best = max(best, cur)
    return best


VOICES = 8                      # the Field steals voices above this many
LONGEST_TAKE = 600              # seconds


def validate(score: Score) -> list[str]:
    """Return a list of problems (empty = ok): what the Field cannot play."""
    problems: list[str] = []
    poly = max_polyphony(score)
    if poly > VOICES:
        problems.append(f"{poly} simultaneous notes; the Field steals voices above {VOICES}")
    if score.seconds() > LONGEST_TAKE:
        problems.append(f"take is {score.seconds():.0f} s, longer than the {LONGEST_TAKE} s a take can be")
    for n in score.notes:
        try:
            m = n.midi
        except ValueError as e:
            problems.append(str(e)); continue
        if not 24 <= m <= 108:
            problems.append(f"pitch {n.pitch} is outside the useful range C1-C8")
    for a in score.cc:
        problems += _lane_problems(f"automation of {a.param}", a.points, 0, 127)
        if a.channel is not None and not 1 <= a.channel <= 16:
            problems.append(f"automation of {a.param}: channel {a.channel} is outside 1 to 16")
        try:
            a.cc_number()
        except ValueError as e:
            problems.append(str(e))
    for b in score.bends:
        problems += _lane_problems("pitch bend", b.points, -8192, 8191)
    for s in score.sustain:
        if s.end <= s.start:
            problems.append(f"the sustain pedal goes down at beat {s.start:g} and up at {s.end:g}: the end must come after the start")
    refusal = clock_refusal(score) if score.send_clock else None
    if refusal:
        problems.append(f"send_clock: {refusal}; set send_clock to false")
    return list(dict.fromkeys(problems))


def _lane_problems(what: str, points: list[list[float]], lo: int, hi: int) -> list[str]:
    """What is wrong with the points of an automation or bend lane: the first bad value and the first bad beat."""
    out = []
    bad = next((p for p in points if not lo <= p[1] <= hi), None)
    if bad:
        out.append(f"{what}: value {bad[1]:g} at beat {bad[0]:g} is outside {lo} to {hi}")
    early = next((p for p in points if p[0] < 0), None)
    if early:
        out.append(f"{what}: beat {early[0]:g} is before the start of the score")
    return out


def clock_refusal(score: Score) -> str | None:
    """Why a score may not go out with the MIDI clock, which sets how fast the Field runs, or None: the Field cannot run at its
    tempo."""
    low, high = cc_value_to_tempo(0), cc_value_to_tempo(127)
    if not low <= score.tempo <= high:
        return f"the Field's own tempo goes from {low:g} to {high:g} BPM, so it cannot follow a clock at {score.tempo:g}"
    return None


_CC_GROUPS: dict[str, set[int]] = {
    "sound_design": {1, 2, 3, 4, *range(46, 64)},                   # the MIDI LFO inputs; engine, envelope, effect, LFO, randomize, reset
    "sound_select": {93, 102},                                      # synth or drum mode, sound slot
    "master": {*range(70, 78), 90, 91, 92},                         # master effect, output levels and drive, EQ
    "mixer": {7, 9, 10},                                            # track volume, mute, pan
    "transport": {*range(78, 89), 104, 105, 106, 107},              # record level, octave, tempo, metronome, tape, tape recording
    "playing": {64, 123},                                           # sustain pedal, all notes off: part of playing notes
}


def cc_group(param: int | str) -> str:
    """What a CC belongs to, by name or number alike: sound_design, sound_select, master, mixer, transport, playing, or unknown
    (a number TE does not document for the Field). set_parameters sends each kind to the tool that is for it."""
    number = cc_number(param)
    return next((group for group, numbers in _CC_GROUPS.items() if number in numbers), "unknown")


SCORE_GUIDE = """Score format (JSON). Times are in beats; beat 0 is the first beat.
{
  "tempo": 96, "beats_per_bar": 4, "swing": 0.0, "humanize_ms": 6, "humanize_velocity": 8,
  "notes": [{"start": 0, "duration": 1, "pitch": "C4", "velocity": 96}, {"start": 1, "duration": 0.5, "pitch": 67, "velocity": 70}],
  "cc": [{"param": "engine1", "points": [[0, 20], [8, 110], [16, 20]]}, {"param": "fx4", "points": [[0, 0], [16, 90]], "step": false}],
  "bends": [{"points": [[4, 0], [5, 4096], [6, 0]]}],
  "sustain": [{"start": 0, "end": 4}],
  "length_beats": 16, "tail_seconds": 1.5, "send_clock": true
}
Pitches are MIDI numbers or names (C4 = 60). Velocity 1-127 is honored by the Field (about 20 dB of range).
Chords are just notes with the same start. Keep simultaneous notes at or below the polyphony limit.
Swing delays the notes on every second 8th by swing x a 16th: 0 is straight, 0.5 puts the off-beat 62.5 % of the way
through the beat, 0.667 on the triplet, 1.0 at 75 % (dotted). A swung note keeps its length, and a line written legato
stays legato.
Parameters for "cc": engine1-4 (the four encoders of the engine page), attack, decay, sustain, release,
fx1-4, lfo1-4, midi_lfo1-4 (the four inputs of a midi LFO), master_fx1-4, master1-4 (master left, right, drive, release),
eq_low, eq_mid, eq_high, tape_rec_level, metronome, mixer_volume / mixer_pan / mixer_mute (with "channel" 1-4 = tape
track), or a CC number. Values are 0-127. Points ramp from one to the next; two points on the same beat make a jump, and
"step": true jumps to every value. A note that restarts before it ends cuts the earlier one short.
Bends go from -8192 to 8191. How far a full one goes is the bend range of the preset (12, 13 and 24 semitones on three of
them, nothing on a fourth), so try one before you write a line on it.
The Field's own tempo goes from 40 to 180 BPM; outside that, set send_clock to false.
"""
