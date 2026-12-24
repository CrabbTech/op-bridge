"""What a listening model is asked about a sound, a kit or a mix, the shape its answer must have, and how far that answer can be
trusted. For a sound and a kit the model gets the recording and the question alone: told a name or a number, it repeats it. Part
of what it is asked was measured too, so every answer shows whether the model heard what is there.
Standard library only: gemini.py checks the answers with this in a process of its own."""
from __future__ import annotations

import math
import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .notes import DRUM_KEYS
from .session import read_own_json


@dataclass(frozen=True)
class Question:
    """A question to a listening model. Its name stands for this very wording: scripts/eval_hearing.py finds out what a model's
    answers to it are worth, so a changed question needs a new name."""
    name: str
    system: str
    schema: dict[str, Any]


# --------------------------------------------------------------------------- the questions

_TEXT = {"type": "STRING"}


def _one_of(*choices: str) -> dict[str, Any]:
    return {"type": "STRING", "enum": list(choices)}


def _list(items: dict[str, Any], **bounds: int) -> dict[str, Any]:
    return {"type": "ARRAY", "items": items, **bounds}


def _object(**fields: dict[str, Any]) -> dict[str, Any]:
    """All of these fields, to be written in this order, so that a model says what it hears before it judges. Google's own Python
    SDK sends the order along as well: on the wire the fields have none."""
    return {"type": "OBJECT", "required": list(fields), "propertyOrdering": list(fields), "properties": fields}


SOUND = Question(
    "card-1",
    "A test recording of one synthesizer sound; the same test is used for every sound. 0:01 one short note. 0:03 the same note held for three seconds. "
    "0:07 to 0:11 short notes from low to high. 0:12 the first note played softly, 0:13 played hard. 0:14 a three-note chord. 0:16 the first note is held, "
    "at 0:17 a second key is added, at 0:18 it is let go, at 0:19 the first is let go. Mono, nothing above 8 kHz: do not judge stereo or air. "
    "Describe only what you hear; answer unsure where you cannot tell. write and avoid are instructions to a composer (note lengths, density, register, "
    "single line or chords, room for the tail), at most 30 words each.",
    _object(
        family=_one_of("bass", "pad", "strings", "keys", "organ", "bell_mallet", "pluck", "lead", "brass", "voice", "noise_fx", "percussive", "other", "unsure"),
        resembles=_TEXT,
        character=_list(_one_of("warm", "dark", "bright", "harsh", "soft", "hollow", "thick", "thin", "glassy", "metallic", "woody", "breathy", "gritty", "clean", "lo-fi",
                                "detuned", "wobbly", "pulsing", "shimmering", "smooth", "nasal", "buzzy"), minItems=2, maxItems=6),
        good_for=_list(_one_of("bass", "chords", "pad", "lead", "arp", "texture", "fx", "unsure"), minItems=1, maxItems=3),
        registers=_object(low=_one_of("good", "thin", "muddy", "weak", "unsure"), mid=_one_of("good", "thin", "muddy", "weak", "unsure"),
                          high=_one_of("good", "thin", "piercing", "weak", "unsure")),
        write=_TEXT,
        avoid=_TEXT,
        flaws=_list(_one_of("none", "clicks", "distortion", "noise", "out_of_tune", "uneven_notes")),
        controls=_object(chord=_one_of("one_note", "several_notes", "unsure"), onset=_one_of("immediate", "gradual", "unsure"),
                         held_note=_one_of("steady", "wobbles", "fades", "unsure"), soft_vs_hard=_one_of("about_equal", "hard_is_louder", "unsure"))))

KIT = Question(
    "kit-2",
    "A test recording of a drum kit: 24 drum keys, one each second, the first at 0:01, the last at 0:24. Some may be silent. Mono, nothing above 8 kHz. "
    "List all 24 in order, the silent ones too: label is the kind of drum, words what it sounds like, eight words at most. kit says in one sentence what the "
    "whole kit is like. Describe only what you hear; answer unsure where you cannot tell.",
    _object(kit=_TEXT, keys=_list(_object(
        second={"type": "INTEGER"},
        label=_one_of("kick", "snare", "clap", "rim", "closed hat", "open hat", "tom", "crash cymbal", "ride cymbal", "shaker", "tambourine", "cowbell", "conga", "perc",
                      "vocal", "bass note", "melodic", "fx", "silent", "unsure"),
        words=_TEXT), minItems=DRUM_KEYS, maxItems=DRUM_KEYS)))


PICK_EVERY, PICK_AT_ONCE = 3, 8          # seconds from one sound to the next, and how many fit into what a model is sent


def pick_question(want: str, count: int) -> Question:
    """What a model is asked about several sounds in a row: how near each comes to what somebody wants. Asked for the owner's eight
    sounds by the owner's own words (2026-12-22), Gemini had the right one first three times and among its first two seven times;
    the rules in sounds.local_rank three and four times, and chance would have been one and two."""
    return Question(
        "pick-1",
        f"{count} synthesizer sounds, one after the other, a new one every three seconds, the first at 0:01. Mono, nothing above 8 kHz. A composer wants: {want.strip().rstrip('.')}. "
        "For each of them, in order: heard says in a few words what it sounds like, fit is a number from 0 (useless for this) to 10 (exactly this). "
        "Use the whole scale, and go by what you hear only.",
        _object(sounds=_list(_object(heard=_TEXT, fit={"type": "INTEGER"}), minItems=count, maxItems=count)))


def mix_question(intent: str, parts: dict[str, str]) -> Question:
    """What a model is asked about a mix: whether it does what its writer wanted. `parts` names what each track plays. What was
    measured it is not told, because it would repeat that. Which part a problem is about, and which way it is wrong, it picks
    from a list: in free words "not too loud" cannot be told from "too loud" by a program, and the evaluation has to."""
    tracks = "; ".join(f"{track} plays {part}" for track, part in parts.items())
    return Question(
        "mix-1",
        f"A mix, mono, nothing above 8 kHz. The writer wanted: {intent.strip().rstrip('.')}. "
        + (f"Tracks: {tracks}. " if tracks else "")
        + "Say in heard what you hear, and in achieved whether that is what the writer wanted. Name in problems at most three things that stand in its way, "
          "and none where nothing does. at is its time (m:ss), what says it in your words, part is what it is about, fault what is wrong with that part, "
          "change one thing to do about it. Say unsure where you cannot tell.",
        _object(heard=_TEXT, achieved=_one_of("yes", "partly", "no", "unsure"), problems=_list(_object(
            at=_TEXT, what=_TEXT, part=_one_of("drums", "hats", "bass", "chords", "melody", "voice", "whole_mix", "other"),
            fault=_one_of("missing", "too_quiet", "too_loud", "harsh", "distorted", "other"), change=_TEXT), maxItems=3)))


def mix_facts(table: dict[str, Any]) -> list[str]:
    """What analysis.mix_table found, in words."""
    facts = [f"{track} is at {t['rms_db']:.0f} dB, sounds {t['active']:.0%} of the time and is strongest in the {max(t['bands_dbfs'], key=t['bands_dbfs'].get)} band"
             for track, t in table.get("tracks", {}).items()]
    facts += [f"{track} is silent" for track in table.get("silent_tracks", [])]
    facts += [f"{' and '.join(s['tracks'])} are about equally strong in the {s['band']} band" for s in table.get("shared", [])]
    facts += [f"{b['track']} is {b['by_db']:.0f} dB under {b['under']} in the {b['band']} band, its own strongest" for b in table.get("buried", [])]
    clipped = (table.get("main") or {}).get("clipped")
    return facts + ([f"the main mix is at full scale in {clipped:.2%} of its samples"] if clipped else [])


# --------------------------------------------------------------------------- the answers

_TYPES = {"OBJECT": dict, "ARRAY": list, "STRING": str, "INTEGER": int}
LONGEST = 400                   # letters of a text in an answer: thirty words were asked for, and it goes onto a card


def problems(answer: Any, schema: dict[str, Any], at: str = "") -> list[str]:
    """What in an answer does not fit its schema, [] when it does. Google promises the shape, but an answer goes onto a card, so
    it is looked at once more. `at` is the place in the answer. Knows as much of Google's schema language as the questions here use."""
    here = at or "the answer"
    if type(answer) is not _TYPES[schema["type"]]:
        return [f"{here} is not of type {schema['type']}"]
    if "enum" in schema and answer not in schema["enum"]:
        return [f"{here} is {answer[:40]!r}, which is not one of its choices"]
    if isinstance(answer, str) and len(answer) > LONGEST:
        return [f"{here} is {len(answer)} letters long"]
    if isinstance(answer, list):
        least, most = schema.get("minItems", 0), schema.get("maxItems", len(answer))
        found = [] if least <= len(answer) <= most else [f"{here} has {len(answer)} entries, not {least}" + (f" to {most}" if most != least else "")]
        return found + [p for i, item in enumerate(answer, 1) for p in problems(item, schema["items"], f"{at}[{i}]")]
    if isinstance(answer, dict):
        fields = schema["properties"]
        found = [f"{here} has no {name}" for name in schema["required"] if name not in answer]
        found += [f"{here} has {name[:40]!r}, which was not asked for" for name in answer if name not in fields]
        return found + [p for name in fields if name in answer for p in problems(answer[name], fields[name], f"{at}.{name}".lstrip("."))]
    return []


def decided(check: dict[str, Any]) -> dict[str, set[str]]:
    """The right answers to SOUND's control questions by what a soundcheck measured. A question is left out where the numbers do
    not decide it: an attack of 50 ms is neither immediate nor gradual, and a note that sinks by 8 dB neither steady nor fading.
    One that fades and wobbles at once has two right answers."""
    moves, velocity, voices = (check.get(part) or {} for part in ("moves", "velocity", "voices"))
    measured = (None if check.get("swings") else check.get("attack_ms"), check.get("sustain_db"), voices.get("triad_heard"), moves.get("level_db"), moves.get("pitch_cents"),
                velocity.get("db") if velocity.get("sure") else None)
    attack, sustain, chord, swing, bend, harder = (math.nan if v is None else v for v in measured)      # one that is missing is neither above nor below anything
    right = {
        "chord": {"one_note": chord == 1, "several_notes": chord > 1},
        "onset": {"immediate": attack < 30, "gradual": attack > 80},
        "held_note": {"fades": sustain < -10, "wobbles": swing >= 3 or bend >= 20, "steady": sustain > -6 and not any(moves.values()) and not attack > 1000},
        "soft_vs_hard": {"about_equal": abs(harder) < 3, "hard_is_louder": harder >= 6}}
    if check.get("swings"):                 # by its level from note to note, too slowly for one held note to show it
        del right["held_note"]
    return {question: {answer for answer, so in answers.items() if so} for question, answers in right.items() if any(answers.values())}


def sound_controls(answer: dict[str, Any], check: dict[str, Any]) -> dict[str, Any]:
    """How a model did on the questions about a sound that the soundcheck answers too: how many it got `right` of those `scored`.
    Its words are not `trusted` when it missed more than half, or was unsure of two. That catches a model that heard next to
    nothing and no more: on the owner's eight sounds, answers given for another sound passed in two of three cases. Whether a
    model hears well is for the owner to say (proven). A stricter rule threw out a description the owner agreed with."""
    said, truth = answer["controls"], decided(check)
    right = sum(said[question] in answers for question, answers in truth.items())
    return {"right": right, "scored": len(truth), "trusted": 2 * right >= len(truth) and list(said.values()).count("unsure") < 2}


USUAL_HZ = {"kick": 65, "bass note": 65, "tom": 140, "cowbell": 730, "snare": 760, "rim": 1700, "clap": 1900, "ride cymbal": 2000, "crash cymbal": 4500,
            "closed hat": 5500, "shaker": 6300, "open hat": 6600, "tambourine": 7700}             # the centroid in the middle of six of the owner's kits


def kit_controls(answer: dict[str, Any], brightness: Sequence[float | None]) -> dict[str, Any]:
    """Whether the names a model gave the keys of a kit are on the right keys. `brightness` is the centroid of each key in Hz, None
    for a silent one. The same keys have to be silent, and the names have to lie on keys as dark or bright as such drums
    usually are, better than when all are moved by one key or two: `apart` is by how many octaves they miss that, in place and
    moved. In all 15 answers of four models about the owner's kits they did, by a quarter of an octave at least and by one as a
    rule. `trusted` is None where fewer than six names tell how bright a key should be."""
    keys = answer["keys"]
    usual, apart = [USUAL_HZ.get(k["label"]) for k in keys], {}
    for by in range(-2, 3):
        misses = [abs(math.log2(usual[i + by] / hz)) for i, hz in enumerate(brightness) if hz and 0 <= i + by < len(usual) and usual[i + by]]
        apart[by] = round(sum(misses) / len(misses), 2) if len(misses) >= (6 if by == 0 else 1) else math.inf
    moved = min(octaves for by, octaves in apart.items() if by)
    counted = [k["second"] for k in keys] == list(range(1, len(brightness) + 1)) and [k["label"] == "silent" for k in keys] == [hz is None for hz in brightness]
    known = not math.isinf(apart[0])
    return {"apart": [apart[0], moved] if known else None, "trusted": False if not counted else apart[0] < moved - 0.1 if known else None}


# --------------------------------------------------------------------------- which models may be believed

def results_path(home: str) -> str:
    """Where scripts/eval_hearing.py keeps what it found out."""
    return os.path.join(home, "library", "hearing.json")


def proven(home: str, question: Question) -> list[str]:
    """The models whose answers to a question passed scripts/eval_hearing.py. Only their words are shown beside measurements."""
    return read_own_json(results_path(home)).get("passed", {}).get(question.name, [])
