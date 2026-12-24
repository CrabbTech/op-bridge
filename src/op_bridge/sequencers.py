"""The Field's seven sequencers: what they are, how a hand fills them, and what the bridge does with them: it plays keys into
the one that is switched on and catches the notes it makes, which the Field sends back over MIDI.

Sources: the OP-1 field user guide for firmware 1.7 (pages 47 to 53), TE's guide to the original OP-1, whose sequencers these
are (https://teenage.engineering/guides/op-1/original/sequencers), and tries on the real Field (docs/device.md, section 20).
Nothing in this module opens a device.
"""
from __future__ import annotations

import copy
from typing import Any, Sequence

from .score import Note, Score

_ENC = ("blue", "ochre", "gray", "orange")


def _enc(*labels: str | None) -> dict[str, str | None]:
    return dict(zip(_ENC, labels))


# The catalog. "encoders" is the main page, "shift" the page reached by holding shift (None when there is none).
# "midi_driveable" says whether notes from the bridge drive the sequencer and its own notes come back, as seen on the device
# ("verified"), or what else it does; "midi_evidence" is what was seen, on firmware 1.7.3.
# What a sequencer stores (steps, grid, curve, finger patterns) is put there by hand: notes over MIDI are played, never stored.
_SEQUENCERS: list[dict[str, Any]] = [
    {
        "name": "arpeggio", "manual_page": 48,
        "screen": "note value (1/8), trigger mode ALL, a rhythm of trigger dots, HOLD",
        "drives_by": "held keys: the chord you hold is arpeggiated at the note value",
        "content": "none stored; the held notes are the material",
        "encoders": _enc("note value", "trigger mode", "trigger pattern", "hold"),
        "shift": _enc("note length", "type", "pause / skip", "swing"),
        "midi_driveable": "verified",
        "midi_evidence": "2026-12-22, synth mode: held chords came back as 16ths at the Field's tempo, from the first moment of the key, in the order the keys were pressed, then an octave up, back, and an octave down; strength as sent; a key added while it ran joined in",
        "notes": "a chord held N beats at note value 1/n yields N*n/4 notes; trigger mode (none, once, each, all, trig) and type decide which notes are added to the chord",
    },
    {
        "name": "endless", "manual_page": 48,
        "screen": "the step count (128 in the manual), note value (1/4), OFF/HOLD",
        "drives_by": "a held key plays the stored steps for as long as it is held, moved by its distance from C; the C key plays them as they were stored",
        "content": "up to 999 steps, stored by hand: hold shift and play, a chord being one step; shift + right arrow adds a rest, shift + left arrow takes the last step away",
        "encoders": _enc("note value", "swing", "trigger pattern", "hold"),
        "shift": _enc("manual mode", None, "rotate pattern", "direction"),
        "midi_driveable": "verified",
        "midi_evidence": "2026-12-22, synth mode: a held note played the stored chords and they came back, moved with the key. Short notes were played in the same way and not stored, not even with shift held down",
        "notes": "one step is 4/n beats at note value 1/n; the trigger pattern can leave gaps between them",
    },
    {
        "name": "finger", "manual_page": 49,
        "screen": "two pattern players A and B, a JOIN control, -1 +1, a keyboard graphic (same for finger drum)",
        "drives_by": "held white keys: each plays the pattern stored under it; a second key joins, replaces or fills in, by play mode",
        "content": "one pattern under each white key, filled with crosses by default; shift + a key inserts a note at the cursor",
        "encoders": _enc("move cursor", "swing", "pattern length", "hold"),
        "shift": _enc("erase notes", None, None, "play mode"),
        "midi_driveable": "verified",
        "midi_evidence": "2026-12-22, synth mode: a held key played the chords stored under it and they came back; a key with nothing stored stayed silent",
        "notes": "finger exists for synth and for drum with the same encoders",
    },
    {
        "name": "hold", "manual_page": 50,
        "screen": "the current note (D3), POLY, two keyboard rows with a break-point marker",
        "drives_by": "held keys or chords, which the sequencer sustains",
        "content": "none stored; the held notes are the material",
        "encoders": _enc("break point", "mono / poly", "transpose", "hold"),
        "shift": None,
        "midi_driveable": "verified",
        "midi_evidence": "2026-12-22, synth mode: a chord came back as it was played and ended with its keys, because the orange hold setting was off",
        "notes": "it keeps a chord sounding only with its own hold setting lit; tapping the orange encoder clears what is held",
    },
    {
        "name": "pattern", "manual_page": 50,
        "screen": "a 16-column step grid with a playhead, swing 48",
        "drives_by": "itself: with its orange hold setting lit the grid runs without a key",
        "content": "up to 16 steps placed by hand: shift + a key puts a note at the cursor, also while it runs",
        "encoders": _enc("move cursor", "swing", "pattern length", "hold"),
        "shift": _enc("erase notes", "offset notes", "move section", "play mode"),
        "midi_driveable": "runs by itself",
        "midi_evidence": "2026-12-22, synth mode: with hold lit the whole grid came back again and again, swing included (run_sequencer without chords). Without it a note from the bridge did not start the grid: the Field played the note itself, two octaves lower",
        "notes": "notes over MIDI do not start it, so ask for hold; TE's guide says a key on the Field moves the grid by its distance from C, from any screen but the sequencer's",
    },
    {
        "name": "sketch", "manual_page": 51,
        "screen": "a curve drawn on a dotted grid",
        "drives_by": "a drawn curve, traced while a key is held",
        "content": "the curve, drawn on the device with the encoders; its height is the pitch",
        "encoders": _enc("draw x", "draw y", "move x", "move y"),
        "shift": _enc("erase", "use divider", "use grid", "hold"),
        "midi_driveable": "sound only",
        "midi_evidence": "2026-12-22, synth mode: a held key traced the curve, but whatever the key the Field sent note 127; the curve only bends the sound",
        "notes": "record it as audio; hold is on the shift page",
    },
    {
        "name": "tombola", "manual_page": 51,
        "screen": "balls bouncing inside a rotating polygon (a hexagon), G-FORCE, BOUNCE",
        "drives_by": "each key drops a ball into the polygon, and every bounce plays its note, the harder the louder",
        "content": "none stored; the balls are the material",
        "encoders": _enc("rotation speed", "heaviness (g-force)", "shape (polygon sides)", "bounciness"),
        "shift": _enc("manual mode", None, None, None),
        "midi_driveable": "verified",
        "midi_evidence": "2026-12-22, synth mode: every bounce came back with its force as the strength (6 to 87 for keys struck at 100), two octaves below the key; balls went on bouncing after their keys were let go",
        "notes": "each note-on is one ball, and it stays in: ask the human to empty the tombola between tries; keep balls at or below six so the engine does not steal voices",
    },
]


def sequencer_catalog() -> list[dict[str, Any]]:
    """The seven sequencers as data, in browser order: name, screen, drives_by, content, encoders (blue, ochre, gray,
    orange), shift page or None, midi_driveable (what the bridge can do with it), midi_evidence, notes, manual_page. Returns copies."""
    return copy.deepcopy(_SEQUENCERS)


# ------------------------------------------------------------------ human-only steps (exact key presses from the manual)

HUMAN_STEPS: dict[str, str] = {
    "select_sequencer": "In synth or drum mode hold shift and press the sequencer key: the sequencer browser opens. Turn the blue encoder to ARPEGGIO, ENDLESS, FINGER, HOLD, PATTERN, SKETCH or TOMBOLA. Synth mode and drum mode each remember their own choice.",
    "enable_sequencer": "With the browser open (shift + sequencer key) and the type chosen with the blue encoder, tap the blue encoder or press the sequencer key again. The sequencer screen replaces the sound screen and it is now on: hold a key to hear it run.",
    "disable_sequencer": "Press the sequencer key on its own; each press toggles the selected sequencer off or on. Turn it off before a part that should record the bridge's notes exactly as sent.",
    "sequencer_parameters": "On the sequencer screen turn blue, ochre, gray and orange for the main page, and hold shift while turning for the shift page. No MIDI CC reaches these encoders (CC 46 to 61 stay on the sound pages), so set the values the model asks for by hand and tell it what the screen shows.",
    "arpeggio_setup": "Select and enable ARPEGGIO (shift + sequencer key, blue encoder, tap blue). Blue = note value (1/8, 1/16 ...), ochre = trigger mode (ALL or EACH), gray = trigger pattern, orange = hold. Hold shift: blue = note length, ochre = type (the arpeggio order), gray = pause / skip, orange = swing. Hold a chord to hear it.",
    "endless_setup": "Select and enable ENDLESS. To store steps hold shift and play them one after another, a chord counting as one step; shift + right arrow adds a rest, shift + left arrow takes the last step away. Let go of shift and hold any key to play them; C plays them as stored, other keys move them. Blue = note value, ochre = swing, gray = trigger pattern (a single dot = none), orange = hold (OFF or HOLD). Hold shift: blue = manual mode, gray = rotate pattern, orange = direction. Notes from the bridge play the steps but are never stored.",
    "finger_setup": "Select and enable FINGER (synth or drum). Every white key plays a pattern of its own while it is held. To put a note into one hold shift and press a key; blue moves the cursor, ochre = swing, gray = pattern length, orange = hold. Hold shift: blue = erase notes, orange = play mode (what a second key does: join, replace or fill in).",
    "hold_setup": "Select and enable HOLD. Blue = break point (the split marker on the keyboard graphic), ochre = mono / poly, gray = transpose, orange = hold; click the orange encoder to clear what is held. There is no shift page. Play a chord and it keeps sounding.",
    "pattern_setup": "Select and enable PATTERN. Blue moves the cursor over the 16 steps; hold shift and press a key to put its note there. Ochre = swing, gray = pattern length. Hold shift: blue = erase notes, ochre = offset notes, gray = move section, orange = play mode. Then turn orange until HOLD lights up: the grid runs by itself, and the bridge can read it.",
    "sketch_setup": "Select and enable SKETCH. Draw the curve, whose height is the pitch: blue = draw x, ochre = draw y, gray = move x, orange = move y. Hold shift: blue = erase, ochre = use divider (its speed), gray = use grid, orange = hold. Hold a key and the curve is traced.",
    "tombola_setup": "Select and enable TOMBOLA. Blue = rotation speed, ochre = heaviness (g-force), gray = shape (the number of polygon sides), orange = bounciness. Hold shift: blue = manual mode, which turns it by hand. Each key drops a ball that goes on bouncing after the key is let go, so empty it between tries: press the sequencer key twice and look whether the balls are gone.",
    "clear_sequencer": "HOLD: click the orange encoder (clear). PATTERN and FINGER: hold shift and use the blue encoder (erase notes). SKETCH: hold shift and use the blue encoder (erase). ENDLESS: hold shift and press the left arrow, once for each step to take away.",
    "sync_mode": "Open the tempo screen (the tempo key, marked with a metronome symbol). Blue sets the song BPM (tap tempo works too), ochre sets the sync mode: free, beat match, midi sync, PO sync; hold shift and turn ochre for 1/16 sync. Gray is tape speed, orange the metronome. Choose beat match for the bridge, with clock set to out or both under shift + COM, T1, midi: the Field then keeps the time itself, the tape always runs at its own speed, and the bridge reads the tempo off its clock. In midi sync the tape follows the bridge's clock, and a take goes to tape at the wrong speed when the two tempos differ.",
}


# ------------------------------------------------------------------ scores to and from a sequencer (no device access)

def held_chords_score(chords: Sequence[Sequence[int | str]], beats: float = 4.0, tempo: float = 100.0, velocity: int = 96,
                      gap_beats: float = 0.0, tail_seconds: float = 1.5) -> Score:
    """A score that holds one chord after another for `beats` each: what a running sequencer makes its notes of. gap_beats lets
    go of each chord that much earlier, so that the sequencer starts anew with the next one."""
    if not chords or not all(chords):
        raise ValueError("give at least one chord, and at least one note in each")
    if not 0 <= gap_beats < beats:
        raise ValueError("gap_beats must be shorter than the beats a chord lasts")
    notes = [Note(start=i * beats, duration=beats - gap_beats, pitch=pitch, velocity=velocity) for i, chord in enumerate(chords) for pitch in chord]
    return Score(tempo=tempo, notes=notes, tail_seconds=tail_seconds, length_beats=len(chords) * beats)


# ------------------------------------------------------------------ what the Field played by itself

def in_beats(caught: Sequence[tuple[float, float, int, int]], tempo: float, from_first: bool = False) -> dict[str, Any]:
    """Caught notes (on and off in seconds from beat 0, MIDI note, velocity) as a take keeps them: [start, length, note,
    velocity] in beats of `tempo`, which is noted as the whole number it is meant to be when the measured one is that close.
    With `from_first` beat 0 is where the first of them began."""
    whole, zero = round(tempo), caught[0][0] if from_first else 0.0
    return {"tempo": whole if abs(tempo - whole) < 0.1 else round(tempo, 1),
            "notes": [[round(max(0.0, on - zero) * tempo / 60.0, 3), round((off - on) * tempo / 60.0, 3), n, v] for on, off, n, v in caught]}


def caught_score(notes: Sequence[Sequence[float]], tempo: float, start_beat: float = 0.0, beats: float | None = None,
                 grid: float | None = None, transpose: int = 0) -> dict[str, Any]:
    """A score document of caught notes ([start, length, MIDI note, velocity] in beats): those that start within `beats` from
    start_beat on, which becomes beat 0. `grid` puts every start on the nearest multiple of it; of two equal notes on one step
    the stronger stays. None lasts beyond the end of the cut."""
    end = None if beats is None else start_beat + beats
    kept: dict[tuple[float, int], dict[str, Any]] = {}
    for start, length, note, velocity in notes:
        at = start if grid is None else round(start / grid) * grid
        if at < start_beat - 1e-6 or end is not None and at >= end - 1e-6:
            continue
        key = (round(at - start_beat, 3), int(note))
        if key not in kept or kept[key]["velocity"] < velocity:
            kept[key] = {"start": max(0.0, key[0]), "duration": round(max(0.02, length if end is None else min(length, end - at)), 3), "pitch": int(note) + transpose, "velocity": int(velocity)}
    out: dict[str, Any] = {"tempo": tempo, "notes": [kept[k] for k in sorted(kept)]}
    return out if beats is None else {**out, "length_beats": beats}


# ------------------------------------------------------------------ the guide, served through get_guide("sequencers")

SEQUENCER_GUIDE = """The OP-1 field's sequencers, and how this bridge composes with them.

The Field has seven: ARPEGGIO, ENDLESS, FINGER, HOLD, PATTERN, SKETCH and TOMBOLA. Synth and drum mode each remember their
own; one plays at a time, at the Field's tempo. A key, or a note from the bridge, makes the one that is on play, and the Field
sends every note it plays back over MIDI. So the bridge catches exactly what a sequencer did, as notes to keep and edit.

Who does what. The human selects a sequencer, switches it on, turns its encoders and fills it with notes: no MIDI message does
any of that, and notes from the bridge are played, never stored. Ask with human_steps enable_sequencer, then arpeggio_setup,
endless_setup, finger_setup, hold_setup, pattern_setup, sketch_setup or tombola_setup. The bridge plays chords and keys into it
in time (run_sequencer), catches the result and turns it into a score (score_from_take).

- ARPEGGIO spreads a held chord into notes, in the order the keys were pressed. Encoders: note value, trigger mode, trigger
  pattern, hold; shift: note length, type, pause-skip, swing. A chord held N beats at 1/n makes N*n/4 notes.
- TOMBOLA: each key drops a ball; every bounce plays, the harder the louder, two octaves below the key. Balls stay in after the
  key is let go. Encoders: rotation speed, heaviness, shape, bounciness; shift: manual mode.
- ENDLESS plays up to 999 stored steps while a key is held; C plays them as stored, other keys move them. Encoders: note value,
  swing, trigger pattern, hold; shift: manual mode, -, rotate pattern, direction.
- PATTERN plays a grid of 16 steps by itself once its HOLD is lit; notes from the bridge do not start it. Encoders: move cursor, swing, pattern length, hold; shift: erase notes,
  offset notes, move section, play mode.
- FINGER plays a stored pattern for each white key while it is held. Encoders: move cursor, swing, pattern length, hold; shift: erase notes, -,
  -, play mode.
- SKETCH traces a drawn curve that bends the sound; it can be recorded, not caught as notes: it sends one and the same note for
  everything, so only its sound can be had. Encoders: draw x, draw y, move x, move y; shift: erase, use divider, use grid, hold.
- HOLD keeps a chord sounding once its own hold is lit. Encoders: break point, mono-poly, transpose, hold; tapping orange clears; no shift page.
Any of them runs on by itself with HOLD lit; run_sequencer without chords then only listens. list_sequencers has what each did
on the real Field.

Recipes:
1. An arpeggio as a part. Human: ARPEGGIO on. run_sequencer([["C3","Eb3","G3"], ["Ab2","C3","Eb3"]], beats=4, tempo=96)
   returns the score it made. Change notes, velocities or the octave, then have the human press the sequencer key (off) and
   play or record_to_tape that score on any sound. It is the same every time, unlike the live one.
2. A melody out of the tombola. Human: TOMBOLA on and empty. run_sequencer([["C5","Eb5","G5","Bb5"]], beats=16), listen, pick
   the bars that work: score_from_take(id, start_beat=8, beats=4, grid=0.25). Do it a few times and compare.
3. Read what the human stored. ENDLESS: run_sequencer([["C4"]], beats=8). PATTERN with HOLD lit: run_sequencer(beats=8). Now
   it is a score to vary, move to another key, or answer with a second part. The same loop twice shows where it repeats.
4. A stored line through a chord change. Human: ENDLESS on. run_sequencer([["C4"], ["F4"], ["G4"], ["C4"]], beats=4): the steps
   move with the key.
5. Straight to tape, sequencer running: record_to_tape with the held chords as its score; the take keeps the caught notes too,
   for a second part that fits.
6. Layers: catch once, then cut the same take twice with other start_beat, transpose or grid, on two sounds.

Notes. The Field sends a sequencer's notes back with their strength and length, and play and record_to_tape catch them the
same way as run_sequencer, whose reply holds the score up to 64 notes (score_from_take has all of them). Have the human switch
the sequencer off before a caught score is played: its notes would go into the sequencer like any others. On a drum kit a chord names keys like a
pattern row does. A take made while a sequencer ran is judged by the notes that came back, and says so under played_by_the_field; a key
somebody touches during a take is only mentioned there. Without a tempo, run_sequencer leaves the Field's as it is.
audition and soundcheck say when a running sequencer spoiled them. The tempo is the Field's own (CC 80, set_tempo).
With the sync mode on beat match the Field keeps the time and the tape its speed (human_steps sync_mode); MIDI start, continue
and the song position pointer then do nothing. A seed (capture_seed) taken while the human plays with a sequencer on holds the
sequencer's notes, and score_from_take reads it too.
"""
