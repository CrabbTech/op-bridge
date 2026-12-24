"""The library: every sound the bridge can put into a slot, each as a file the Field reads, and what is known about it.

A sound's card has layers that never mix: what its file says, what a soundcheck measured, what a listening model said, and what
the human said. The human's words come first.

What the slots hold is read off the Field (mtp.py), with every knob as it stands. A sound is known by its settings, and one made
of samples by its audio too, because names are neither stable nor unique. A slot that holds a sound of the library with some
knobs turned holds a variant of it: that has a card of its own only while a slot holds it, so turning knobs does not fill the
library with copies. It becomes a sound of the library when somebody keeps it, and it is set aside there when its slot gets
another sound: the last few of those stay.

The files lie in library/synth and library/drum, named as the sounds are called here. Preset files that the human puts there
are sounds of the library too, and one they rename or take away is renamed or gone here."""
from __future__ import annotations

import contextlib
import copy
import difflib
import hashlib
import json
import os
import re
import time
from collections.abc import Iterable, Iterator
from typing import Any

from . import effects as FX
from . import presets as P
from .mtp import Entry, FieldFiles
from .notes import midi_to_name
from .sampler import SAMPLER_SPAN_FRAMES
from .session import OWN_FILES, read_own_json, set_aside, write_json
from .sounds import midi_from_hz

KINDS = ("synth", "drum")
FILING = ("name", "mtime", "original_folder", "octave")     # where a sound is filed, and where the Field's own keys sit: a note over MIDI sounds the same at any octave
SAMPLED = ("sampler", "drum")                               # engines whose audio is the sound; in every other file it is a preview, which the Field renders anew
BEGINNING = 1 << 16                                         # so much of its audio tells one sample from another, as a rule
HEAD = {"synth": 6000, "drum": 6000 + BEGINNING}            # how much of a file holds its settings, and that much audio where it counts
VISIT = 16_000_000                                          # bytes to move in one visit at most: the Field's software ran out of memory when it had to send file after file (2026-12-22)
ASIDE = 8                                                   # how many sounds that were set aside stay in the library
PLAY_MODES = tuple(P.PLAY_MODES)                            # the file's value in steps of 4096
EMPTY: dict[str, Any] = {"version": 3, "files": {}, "slots": {}, "cards": {}}


def folder(home: str) -> str:
    return os.path.join(home, "library")


def path(home: str) -> str:
    return os.path.join(folder(home), "cards.json")


def audio(home: str, key: str) -> str:
    """The recording of a sound's last soundcheck."""
    os.makedirs(os.path.join(folder(home), "checks"), exist_ok=True)
    return os.path.join(folder(home), "checks", f"{key}.wav")


def file_of(home: str, card: dict[str, Any]) -> str:
    return os.path.join(folder(home), card["path"])


def places(kind: str | None = None) -> Iterator[str]:
    """All sound slots of the Field, or those of one kind."""
    yield from (f"{k} {n}" for k in KINDS if kind in (None, k) for n in range(1, 9))


def when() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


# --------------------------------------------------------------------------- what a file says

def _key(preset: P.PresetFile, samples: int | None) -> str:
    said = json.dumps({k: v for k, v in preset.meta.items() if k not in FILING}, sort_keys=True, separators=(",", ":")).encode()
    if preset.engine in SAMPLED:
        channels, frames, bits = P.comm_fields(preset)
        if preset.engine == "sampler":
            frames = min(frames, SAMPLER_SPAN_FRAMES)              # the Field cuts off the rest
        audio = next((body[8:][: frames * channels * bits // 8] for name, body in preset.chunks if name == b"SSND"), b"")
        said += repr((channels, frames, bits)).encode() + audio[:samples]
    return hashlib.sha1(said).hexdigest()[:12]


def content_key(preset: P.PresetFile) -> str:
    """What a sound is known by: its settings, and all of its audio where that is the sound."""
    return _key(preset, None)


def head_key(preset: P.PresetFile) -> str:
    """The same from the first part of its file, with only the beginning of its audio. That tells which sound a slot holds, and not
    for certain whether every sample in it is the same."""
    return _key(preset, BEGINNING)


def file_facts(preset: P.PresetFile) -> dict[str, Any]:
    """What a preset file says about its sound. Effect knobs are in the file's own units, 0 to 32767."""
    m, adsr = preset.meta, preset.meta.get("adsr") or []
    out: dict[str, Any] = {
        "fx": {"type": m.get("fx_type"), "on": bool(m.get("fx_active")), "knobs": dict(zip(FX.labels(m.get("fx_type")), m.get("fx_params") or []))},
        "lfo": {"type": m.get("lfo_type"), "on": bool(m.get("lfo_active"))},
    }
    if preset.kind == "synth":
        if len(adsr) > 6:
            out.update({"play_mode": PLAY_MODES[min(3, max(0, int(adsr[4])) // 4096)], "glide_raw": adsr[5], "bend_raw": adsr[6]})
        if preset.engine == "sampler" and m.get("base_freq"):
            out["root"] = midi_to_name(midi_from_hz(float(m["base_freq"])))
    return out


_BLOCKS = {"knobs": "engine", "adsr": "envelope", "fx_params": "fx", "lfo_params": "lfo", "dyna_env": "envelope"}
_WHICH_SOUND = ("start", "end", "reverse", "dbox_data")     # of a kit, what decides what a key plays


def changes(old: dict[str, Any], new: dict[str, Any]) -> list[str]:
    """What differs between two sounds' settings, in words, with the file's own values."""
    out = []
    for k in sorted({*old, *new} - set(FILING)):
        a, b = old.get(k), new.get(k)
        if a == b:
            continue
        if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
            moved = [(i, x, y) for i, (x, y) in enumerate(zip(a, b), 1) if x != y]
            out += [f"{_BLOCKS[k]} {i}: {x} to {y}" for i, x, y in moved] if k in _BLOCKS else [f"{k} of {len(moved)} key{'s' if len(moved) > 1 else ''}"]
        else:
            out.append(f"{k}: {a} to {b}")
    return out or ["its samples"]


def same_keys(card: dict[str, Any]) -> bool:
    """Whether the keys of a kit's variant still play what those of the kit do."""
    return not any(c.split(" of ")[0] in _WHICH_SOUND or c == "its samples" for c in card.get("changes") or [])


# --------------------------------------------------------------------------- reading and keeping

def load(home: str) -> dict[str, Any]:
    """All cards, brought up to date with the files in the library's folders. While somebody else has them, as during a visit to the
    Field, they are read as they are, which is enough to look something up; to change something, hold OWN_FILES first."""
    with OWN_FILES.if_free() as ours:
        known = {**copy.deepcopy(EMPTY), **read_own_json(path(home))}
        if not _whole(known):
            if ours:
                set_aside(path(home))
            known = copy.deepcopy(EMPTY)
        if _look_at_files(home, known) and ours:
            save(home, known)
    return known


def save(home: str, known: dict[str, Any]) -> None:
    """Keep the cards. A variant that no slot holds any more goes, with its recording, unless somebody has said something of it."""
    held = {there["key"] for there in known["slots"].values()}
    for key in [k for k, c in known["cards"].items() if not c["id"] and k not in held and not c.get("said") and not c.get("noted")]:
        del known["cards"][key]
        with contextlib.suppress(FileNotFoundError):
            os.remove(audio(home, key))
    os.makedirs(folder(home), exist_ok=True)
    write_json(path(home), known)


def _whole(known: dict[str, Any]) -> bool:
    """Whether what a file of cards holds has the shape that everything here relies on."""
    return all(isinstance(known[part], dict) for part in ("files", "slots", "cards")) and all(isinstance(there, dict) and {"key", "at"} <= there.keys() for there in known["slots"].values()) \
        and all(isinstance(card, dict) and {"key", "head", "kind", "engine", "name", "id", "path"} <= card.keys() for card in known["cards"].values())


def _stem(file: str) -> str:
    return os.path.splitext(os.path.basename(file))[0]


def _look_at_files(home: str, known: dict[str, Any]) -> bool:
    """Take in what has changed in the library's folders since they were last looked at, and say whether anything had."""
    there = {}
    for kind in KINDS:
        at = os.path.join(folder(home), kind)
        for name in sorted(os.listdir(at)) if os.path.isdir(at) else []:
            if name.lower().endswith((".aif", ".aiff", ".aifc")) and not name.startswith("."):
                stat = os.stat(os.path.join(at, name))
                there[f"{kind}/{name}"] = f"{stat.st_size} {stat.st_mtime_ns}"
    files, new = known["files"], [f for f, stamp in there.items() if known["files"].get(f, {}).get("stamp") != stamp]
    gone = [f for f in files if f not in there]
    for file in new:
        files[file] = {"stamp": there[file]}
        try:
            preset = P.read_preset(os.path.join(folder(home), file))
            if preset.kind != file.split("/")[0]:
                raise ValueError(f"this is a {preset.kind} sound: move it to library/{preset.kind}")
        except (ValueError, OSError) as e:
            files[file]["error"] = str(e)
            continue
        files[file]["key"] = _card(known, preset, _stem(file), "a file the human put there")["key"]
    for file in gone:
        del files[file]
    if new or gone:                             # a file may have been renamed, changed, or be there twice
        by_key: dict[str, str] = {}
        for file, about in files.items():
            by_key.setdefault(about.get("key", ""), file)
        for key, card in known["cards"].items():
            if files.get(card["path"] or "", {}).get("key") != key:
                card["path"] = by_key.get(key)
                card["id"] = card["path"] and _stem(card["path"])
                card["name"] = card["id"] or card["name"]
    return bool(new or gone)


def _card(known: dict[str, Any], preset: P.PresetFile, name: str, origin: str, whole: bool = True) -> dict[str, Any]:
    """The card of a sound, a new one if it has none. Of what a slot holds only the first part has been read as a rule: whole=False."""
    key = content_key(preset) if whole else ("part-" if preset.engine in SAMPLED else "") + head_key(preset)
    return known["cards"].setdefault(key, {"key": key, "head": head_key(preset), "kind": preset.kind, "engine": preset.engine, "name": name, "id": None, "path": None, "origin": origin,
                                           "file": file_facts(preset)})


def add(home: str, known: dict[str, Any], data: bytes, name: str, origin: str, seen_as: dict[str, Any] | None = None) -> dict[str, Any]:
    """Put a sound into the library under a name, or under the next free one like it, and return its card. One that is there
    already stays as it is, also what it is called. `seen_as` is the card it has had while only its slot held it: what is known
    of it goes along."""
    preset = P.parse_preset(data)
    card = _card(known, preset, name, origin)
    if card["id"] is None:
        stem = " ".join(re.sub(r"[/\\:\x00-\x1f]+", "-", name).split()).strip(". ")[:80] or "sound"
        taken = {_stem(f).lower() for f in known["files"] if f.startswith(preset.kind + "/")}
        free = lambda n: n.lower() not in taken and not os.path.exists(os.path.join(folder(home), preset.kind, n + ".aif"))
        card["id"] = next(n for n in (stem, *(f"{stem} {i}" for i in range(2, 10000))) if free(n))
        card.update({"name": name, "path": f"{card['kind']}/{card['id']}.aif", "origin": origin})
        stat = os.stat(P.write_file(file_of(home, card), data))
        known["files"][card["path"]] = {"stamp": f"{stat.st_size} {stat.st_mtime_ns}", "key": card["key"]}
    if seen_as:
        for layer in ("said", "noted", "check", "heard", "octave"):
            if layer in seen_as:
                card.setdefault(layer, seen_as[layer])
        if seen_as["key"] != card["key"] and not seen_as["id"]:
            card.setdefault("was", []).append(seen_as["key"])           # a kit's map may have been made of it
            if os.path.exists(audio(home, seen_as["key"])):
                os.replace(audio(home, seen_as["key"]), audio(home, card["key"]))
            for there in known["slots"].values():
                if there["key"] == seen_as["key"]:
                    there["key"] = card["key"]
            known["cards"].pop(seen_as["key"], None)
    for gone in ("of", "changes"):
        card.pop(gone, None)
    return card


# --------------------------------------------------------------------------- finding a sound

def card_in(known: dict[str, Any], place: str) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """The card of the sound a slot held when it was last read, None when it never was, and `at` what time that was."""
    there = known["slots"].get(place, {})
    return known["cards"].get(there.get("key", "")), there


def card_of(known: dict[str, Any], key: str) -> dict[str, Any] | None:
    """The card with a key, also when the sound has another one by now: a slot's sound is told by the first part of its file until
    all of it is read. None when it is gone, as a variant is that no slot holds any more."""
    return known["cards"].get(key) or next((c for c in known["cards"].values() if key in c.get("was", [])), None)


def origin_of(known: dict[str, Any], card: dict[str, Any]) -> dict[str, Any]:
    """The sound of the library that a variant came from; any other sound is its own."""
    return known["cards"].get(card.get("of") or "", card)


def called(card: dict[str, Any]) -> str:
    """A sound in a sentence."""
    differs = card.get("changes") or []
    return card["id"] or card["name"] + (f" with {', '.join(differs) if len(differs) <= 3 else f'{len(differs)} settings changed'}" if differs else "")


def find(known: dict[str, Any], name: str, kind: str | None = None) -> dict[str, Any]:
    """The sound of the library that is called so. ValueError with the nearest names when there is none, or when a synth sound
    and a kit share the name."""
    wanted = name.strip().lower()
    hits = {c["key"]: c for f, about in known["files"].items() if (c := known["cards"].get(about.get("key", ""))) and _stem(f).lower() == wanted and kind in (None, c["kind"])}
    if len(hits) == 1:
        return next(iter(hits.values()))
    if hits:
        raise ValueError(f"both a synth sound and a kit are called {name!r}: say which kind")
    names = [c["id"] for c in in_library(known, kind)]
    near = [n for n in names if wanted in n.lower()] or difflib.get_close_matches(wanted, names, 5, 0.5)
    raise ValueError(f"the library has no {'sound' if kind != 'drum' else 'kit'} called {name!r}" + (f"; near it: {', '.join(near[:8])}" if near else "") + ". sounds() lists what there is")


def in_library(known: dict[str, Any], kind: str | None = None) -> list[dict[str, Any]]:
    return sorted((c for c in known["cards"].values() if c["id"] and kind in (None, c["kind"])), key=lambda c: (c["kind"] != "synth", c["id"].lower()))


_IS, _FOR, _NAME, _LIKE, _BESIDES = 5, 4, 3, 2, 1      # how much a word of a search counts, by where it fits


def _words(value: Any) -> set[str]:
    if isinstance(value, dict):
        value = list(value.values())
    return set().union(*map(_words, value)) if isinstance(value, list) else set(re.findall(r"[a-z0-9#]+", str(value or "").lower()))


def _fits(word: str, has: set[str]) -> bool:
    forms = {word, word[:-1]} if len(word) > 3 and word.endswith("s") else {word}           # "pads" finds a pad
    return any(h == w or len(w) > 3 and h.startswith(w) for w in forms for h in has)


def matching(known: dict[str, Any], words: str, said_of: dict[str, Any], kind: str | None = None) -> list[dict[str, Any]]:
    """The sounds of the library that the words fit, the best first. A word counts most where it says what a sound is, in the
    human's words and in the class a model gave it; then in what it is good for, in its name, in what it resembles and is made
    with, and least in what was measured or noted of it. So "warm bass" finds the basses before every sound with a warm
    register. What a model advised against finds nothing, and none of its words do where `said_of`, which has what else is said
    of each sound by its key, leaves them out because the bridge does not believe them. A sound that fits fewer of the words
    than the best one, and less than half as well, is left out."""
    wanted, found = {w for w in re.findall(r"[a-z0-9#]+", words.lower()) if len(w) > 2 and w not in _SMALL_WORDS}, []
    for card in in_library(known, kind):
        about, fx, lfo = said_of.get(card["key"]) or {}, card["file"].get("fx") or {}, card["file"].get("lfo") or {}
        answer = (card.get("heard") or {}).get("answer") or {} if about.get("a_model_heard") else {}
        layers = [(_IS, _words([[w["text"] for w in card.get("said", [])], about.get("human_of_another_version"), answer.get("family")])),
                  (_FOR, _words(answer.get("good_for"))), (_NAME, _words([card["id"], card["name"]])),
                  (_LIKE, _words([answer.get("resembles"), answer.get("character"), about.get("a_model_heard"), card["engine"], fx.get("type"), lfo.get("type")])),
                  (_BESIDES, _words([[w["text"] for w in card.get("noted", [])], about.get("measured"), about.get("play_mode"), about.get("keys"), answer.get("write")]))]
        fit = [max((weight for weight, has in layers if _fits(w, has)), default=0) for w in wanted]
        if any(fit):
            found.append((-sum(fit), -sum(map(bool, fit)), card["id"].lower(), card))
    found.sort(key=lambda hit: hit[:3])
    return [card for score, count, _, card in found if count <= found[0][1] or 2 * score <= found[0][0]]


_SMALL_WORDS = {"and", "are", "but", "for", "from", "like", "not", "some", "sound", "sounds", "that", "the", "this", "very", "with"}


def to_start_from(home: str, known: dict[str, Any], engine: str) -> tuple[P.PresetFile, dict[str, Any]]:
    """A sound of an engine to make a new one from: a factory preset if there is one, which the Field marks with the folder it came
    from, and of those the one that nobody has touched for the longest."""
    def rank(card: dict[str, Any], preset: P.PresetFile) -> tuple:
        return made_here(card), preset.meta.get("original_folder") in (None, "snapshot"), float(preset.meta.get("mtime") or 0.0)
    found = [(P.read_preset(file_of(home, c)), c) for c in in_library(known, "synth") if c["engine"] == engine]
    if not found:
        raise ValueError(f"the library has no sound with the engine {engine!r} to start from; it has {', '.join(sorted({c['engine'] for c in in_library(known, 'synth')})) or 'none yet'}. "
                         "Ask the human to load a preset of it into a slot (human_steps load_preset): soundcheck() then brings it into the library")
    return min(found, key=lambda f: rank(f[1], f[0]))


def slots_of(known: dict[str, Any], card: dict[str, Any]) -> list[str]:
    return [p for p in places(card["kind"]) if known["slots"].get(p, {}).get("key") == card["key"]]


def versions(known: dict[str, Any], card: dict[str, Any]) -> list[dict[str, Any]]:
    """Other sounds of the same engine and name, and the one this is a variant of."""
    root = origin_of(known, card)
    return [c for c in known["cards"].values() if c["key"] != card["key"] and c["kind"] == card["kind"] and c["engine"] == card["engine"]
            and (c["name"].lower() == card["name"].lower() or c["key"] == root["key"] or c.get("of") == root["key"])]


# --------------------------------------------------------------------------- words

def say(card: dict[str, Any], words: str, by_human: bool) -> None:
    """Write words onto a card: the human's among what the human said, a model's beside them."""
    card.setdefault("said" if by_human else "noted", []).append({"at": when(), "text": words.strip()})


def newest(card: dict[str, Any], layer: str) -> str | None:
    """The latest words of a layer that holds a list of them."""
    return card[layer][-1]["text"] if card.get(layer) else None


# --------------------------------------------------------------------------- a visit to the Field

def _slot_folder(place: str) -> str:
    return place.replace(" ", "/slots/")


def entry_in(files: FieldFiles, place: str) -> Entry | None:
    """The file of the sound in a slot, None for an empty slot, and for one that was written on this visit."""
    return next((e for e in files.inside(_slot_folder(place)) if not e.folder), None)


def _head(files: FieldFiles, entry: Entry, kind: str) -> P.PresetFile:
    preset = P.parse_preset(files.read(entry.path, HEAD[kind]), cut=True)
    return P.parse_preset(files.read(entry.path, HEAD["drum"]), cut=True) if kind == "synth" and preset.engine in SAMPLED else preset


def look(home: str, known: dict[str, Any], files: FieldFiles, wanted: Iterable[str], fetch: bool = True) -> list[str]:
    """Read which sounds the slots hold. With fetch, one the library does not have comes into it, as many as one visit allows; the
    slots whose sound has to wait for the next are returned."""
    waiting = []
    for place in wanted:
        entry = entry_in(files, place)
        if entry is None:
            known["slots"].pop(place, None)
            continue
        try:
            head = _head(files, entry, place.split()[0])
        except ValueError as e:             # not from the bridge, which reads back what it writes
            known["slots"][place] = {"key": "", "at": when(), "error": f"{entry.name} is no preset the bridge can read ({e})"}
            continue
        card = _seen(home, known, place, _stem(entry.name), head)
        if card["id"] or card.get("of") or not fetch:
            continue
        if files.moved + entry.size > VISIT:
            waiting.append(place)
        else:
            add(home, known, files.read(entry.path), card["name"], "the Field", card)
    return waiting


def _seen(home: str, known: dict[str, Any], place: str, name: str, head: P.PresetFile) -> dict[str, Any]:
    """Note which sound a slot holds. One that nobody has met is a variant when a sound of its name and engine is in the library:
    of the one the slot held before, else of the one that is nearest to it."""
    before, key = card_in(known, place)[0], head_key(head)
    met = [c for c in known["cards"].values() if c["head"] == key and c["kind"] == head.kind]
    card = before if before in met else next((c for c in met if c["id"]), None) or (met[0] if met else None)
    if card is None:
        card = _card(known, head, name, "the Field", whole=False)
        near = [c for c in in_library(known, card["kind"]) if c["engine"] == card["engine"] and name.lower() in (c["name"].lower(), c["id"].lower(), P.name_on_screen(c["id"]))]
        root = before and origin_of(known, before)["key"]
        differ = {c["key"]: changes(P.read_preset(file_of(home, c)).meta, head.meta) for c in near}
        if differ:
            card["of"] = root if root in differ else min(differ, key=lambda key: len(differ[key]))
            card["changes"] = differ[card["of"]]
    card["octave"] = int(head.meta.get("octave") or 0)          # where its keys on the Field stood last: put() brings that back
    known["slots"][place] = {"key": card["key"], "at": when()}
    return card


def _kept(home: str, known: dict[str, Any], place: str, card: dict[str, Any], name: str, data: bytes) -> dict[str, Any]:
    """What a slot holds, read to its end, as a sound of the library: the one that is there already, or a new one. `card` is what its
    beginning looked like. Two recordings may begin alike, and what is known of the other does not go for this one."""
    there = known["cards"].get(content_key(P.parse_preset(data)))
    if there is None or there["id"] is None:
        aside = bool(card.get("of") or card["id"])
        there = add(home, known, data, f"{name} {time.strftime('%d%b').lower()}" if aside else name, f"in {place} until {when()[:16]}", None if card["id"] else card)
        if aside:
            there.update({"aside": when(), "name": name})
    if "octave" in card:
        there["octave"] = card["octave"]
    return there


def make_room(home: str, known: dict[str, Any], files: FieldFiles, wanted: list[str], new: dict[str, dict[str, Any]], keep: bool = True) -> tuple[dict[str, str | None], list[str]]:
    """Before slots get other sounds: read what they hold, and set aside in the library what it does not have in just this way, so
    that nothing the human has turned or sampled is lost; keep=False for what is not worth it. As many slots as one visit
    allows, with what `new` has for them counted in. Returns what each of those holds, by name, and the slots that are left for
    the next visit."""
    held: dict[str, str | None] = {}
    coming, left = 0, []                # what goes the other way after this counts too
    for place in wanted:
        entry, size = entry_in(files, place), os.path.getsize(file_of(home, new[place])) if place in new else 0
        if held and files.moved + coming + size + (entry.size if entry else 0) > VISIT:
            left.append(place)
            continue
        look(home, known, files, [place], fetch=False)
        (card, there), coming = card_in(known, place), coming + size
        if entry and there.get("error") and keep:           # whatever it is, the human may want it back
            P.write_file(_out(home, f"{place} {entry.name}"), files.read(entry.path))
        elif card and entry and keep and (card["id"] is None or card["engine"] in SAMPLED):
            card = _kept(home, known, place, card, _stem(entry.name), files.read(entry.path))
            known["slots"][place]["key"] = card["key"]
        held[place] = card and card["id"]
    return held, left


def tidy(home: str, spare: Iterable[str | None]) -> None:
    """Of the sounds that were set aside the last few stay in the library, those in `spare`, and all that somebody has said something of."""
    with OWN_FILES:
        known, spare = load(home), set(spare)
        aside = sorted((c for c in known["cards"].values() if c["id"] and c.get("aside") and not c.get("said") and not c.get("noted")), key=lambda c: c["aside"])
        for card in aside[:-ASIDE]:
            if card["id"] not in spare and not slots_of(known, card):
                remove(home, known, card)
        save(home, known)


def fetch_own(home: str, known: dict[str, Any], files: FieldFiles) -> list[str]:
    """Fetch the presets the human has saved on the Field (its snapshots and folders of their own) that the library does not have
    yet, as many as one visit allows, and return what they are called here."""
    got, seen = [], known.setdefault("own", {})
    folders = [f for kind in KINDS for f in files.inside(kind) if f.folder and f.name != "slots"]
    for e in (e for f in folders for e in files.inside(f.path)):
        if e.folder or not e.name.lower().endswith((".aif", ".aiff", ".aifc")) or seen.get(e.path) == [e.size, e.changed] or files.moved + e.size > VISIT:
            continue
        before = len(known["files"])
        with contextlib.suppress(ValueError):               # plain audio that the Field has not made a preset of
            card = add(home, known, files.read(e.path), _stem(e.name), f"the Field's folder {e.path.split('/')[1]}")
            got += [card["id"]] if len(known["files"]) > before else []
        seen[e.path] = [e.size, e.changed]
    return got


def put(home: str, known: dict[str, Any], files: FieldFiles, place: str, card: dict[str, Any]) -> None:
    """Put a sound of the library into a slot, in place of what is there. The Field calls it by the name of the file; one that was
    set aside gets back the name it had. What the slot holds then has to be read on another visit: asked for it at once, the
    Field stalled (2026-12-22). Until then it is noted as this very sound, which tells it from another that begins alike."""
    with open(file_of(home, card), "rb") as f:
        data = f.read()
    preset = P.parse_preset(data)
    if card.get("octave") not in (None, preset.meta.get("octave", 0)):
        data = P.preset_bytes(P.PresetFile(preset.form_type, preset.chunks, {**preset.meta, "octave": card["octave"]}))
    files.put(_slot_folder(place), P.name_on_screen(card["name"] if card.get("aside") else card["id"]) + ".aif", data)
    known["slots"][place] = {"key": card["key"], "at": when()}


def settings_in(files: FieldFiles, place: str) -> dict[str, Any]:
    """The settings of the sound in a slot, every knob as it stands."""
    return _head(files, entry_in(files, place), place.split()[0]).meta


# --------------------------------------------------------------------------- taking a sound out

MADE_HERE = "made by the bridge"


def made_here(card: dict[str, Any]) -> bool:
    """Whether the bridge has made a sound, kept it because it was asked to, or set it aside when its slot got another."""
    return bool(card.get("aside")) or str(card.get("origin")).startswith((MADE_HERE, "kept from "))


def _out(home: str, name: str) -> str:
    return os.path.join(folder(home), "removed", f"{time.strftime('%Y-%m-%d-%H%M%S')} {name}")


def remove(home: str, known: dict[str, Any], card: dict[str, Any]) -> str:
    """Take a sound out of the library; its file goes into the folder "removed"."""
    to = _out(home, f"{card['kind']} {os.path.basename(card['path'])}")
    os.makedirs(os.path.dirname(to), exist_ok=True)
    os.replace(file_of(home, card), to)
    del known["files"][card["path"]]
    card["id"] = card["path"] = None
    return to
