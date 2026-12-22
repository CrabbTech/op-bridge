"""Note names, in one place.

Two naming habits meet in this bridge. The MIDI convention calls note 60 C4: scores, samplers, keys and the analysis use
it (pitch_to_midi, midi_to_name). The Field's drum screen names its 24 keys one octave lower: the lowest, MIDI 53, is F2
there and F3 in a score. Whatever names a drum key (kit maps, pattern rows, endless steps on a kit) uses the Field's
names, the ones the player reads on the device (field_name_to_midi, field_key_name)."""
from __future__ import annotations

import re

PITCH_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_LETTERS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_ACCIDENTALS = {"": 0, "#": 1, "b": -1}
_NOTE = re.compile(r"^\s*([A-Ga-g])([#b]?)(-?\d+)\s*$")
_NUMBER = re.compile(r"^\s*-?\d+\s*$")

DRUM_KEYS = 24                                      # keys in one Field drum kit
DRUM_FIRST_NOTE = 53                                # MIDI note of the lowest one, F2 on the Field's screen
DRUM_LAST_NOTE = DRUM_FIRST_NOTE + DRUM_KEYS - 1    # MIDI 76, E4 on the Field's screen


def pitch_class(name: str) -> int:
    """0-11 for a pitch name without an octave: C, F#, Bb, and the spellings that cross a letter (Cb = 11, E# = 5, B# = 0)."""
    m = re.fullmatch(r"\s*([A-Ga-g])([#b]?)\s*", str(name))
    if not m:
        raise ValueError(f"{name!r} is not a pitch name like C, F# or Bb")
    return (_LETTERS[m.group(1).upper()] + _ACCIDENTALS[m.group(2)]) % 12


def is_note_name(text: object) -> bool:
    """True for a name with an octave (C4, F#3, Bb2), False for numbers and anything else."""
    return isinstance(text, str) and _NOTE.match(text) is not None


def _semitones(name: str) -> int | None:
    """Semitones above the C of octave 0 for a name with an octave; None when it is not one."""
    m = _NOTE.match(name)
    return None if m is None else int(m.group(3)) * 12 + _LETTERS[m.group(1).upper()] + _ACCIDENTALS[m.group(2)]


def pitch_to_midi(p: int | str) -> int:
    """MIDI number from an int, a note name in the MIDI convention (C4 = 60, F#3, Bb2) or a number sent as a string
    ("60", as remote clients often do)."""
    if isinstance(p, bool):
        raise ValueError(f"bad pitch {p!r}; use MIDI numbers or names like C4, F#3, Bb2")
    if isinstance(p, int):
        return p
    text = str(p)
    if _NUMBER.match(text):
        return int(text)
    n = _semitones(text)
    if n is None:
        raise ValueError(f"bad pitch {p!r}; use MIDI numbers or names like C4, F#3, Bb2")
    return n + 12


def midi_to_name(midi: int) -> str:
    """The MIDI convention's name of a note: 60 -> C4, 53 -> F3."""
    midi = int(midi)
    return f"{PITCH_NAMES[midi % 12]}{midi // 12 - 1}"


def field_key_name(midi: int) -> str:
    """The name the Field shows for a drum key, one octave below the MIDI convention: 53 -> F2, 63 -> D#3, 76 -> E4."""
    midi = int(midi)
    return f"{PITCH_NAMES[midi % 12]}{midi // 12 - 2}"


FIELD_KEYS = f"{field_key_name(DRUM_FIRST_NOTE)} to {field_key_name(DRUM_LAST_NOTE)}"     # "F2 to E4"


def drum_key_label(midi: int) -> str:
    """A drum key the way the player and MIDI both know it: "F2 (MIDI 53)"; outside a kit's keys just the number."""
    return f"{field_key_name(midi)} (MIDI {midi})" if DRUM_FIRST_NOTE <= midi <= DRUM_LAST_NOTE else f"MIDI {midi}"


def field_name_to_midi(name: str) -> int:
    """MIDI note of a drum key from the Field's own name for it: F2 -> 53, D#3 -> 63, E4 -> 76. ValueError outside the 24
    keys, and the message says so when the name looks like a MIDI-convention one."""
    n = _semitones(str(name))
    if n is None:
        raise ValueError(f"{name!r} is not a drum key name like F2 or D#3; the Field names its 24 drum keys {FIELD_KEYS} "
                         f"(MIDI {DRUM_FIRST_NOTE} to {DRUM_LAST_NOTE})")
    midi = n + 24
    if DRUM_FIRST_NOTE <= midi <= DRUM_LAST_NOTE:
        return midi
    text = str(name).strip()
    hint = ""
    if DRUM_FIRST_NOTE <= n + 12 <= DRUM_LAST_NOTE:
        hint = f"; if you mean MIDI {n + 12}, which a score calls {midi_to_name(n + 12)}, the Field's name for that key is {field_key_name(n + 12)}"
    raise ValueError(f"{text} is not one of the Field's drum keys, which it names {FIELD_KEYS} (MIDI {DRUM_FIRST_NOTE} to "
                     f"{DRUM_LAST_NOTE}), one octave below the MIDI names{hint}")
