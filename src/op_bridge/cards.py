"""Cards: what the bridge knows about every sound, kept with the sound and not with the slot it happens to sit in.

A card has layers that never mix: what the preset file says, what a soundcheck measured, what a listening model said, and what
the human said. The human's words come first and are never put on another sound by a guess.

A sound is known by the content of its preset file, because names are neither stable nor unique on this Field: a file that is
copied into a slot comes back named after the slot, and three files called de4d-mall hold three different sounds. Which sound is
in which slot rests on the newest evidence: a copy of the Field's disk, an install by the bridge, the human's word, or a
soundcheck that recognised it.
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import os
import re
import time
from collections.abc import Iterator
from typing import Any

from . import effects as FX
from . import presets as P
from .notes import midi_to_name
from .session import OWN_FILES, read_object, read_own_json, set_aside, write_json
from .soundcheck import distance, unlike
from .sounds import midi_from_hz

FILING = ("name", "mtime", "original_folder")       # what changes when the Field files a sound somewhere else, and not the sound
PLAY_MODES = tuple(P.PLAY_MODES)                    # the file's value in steps of 4096
# How far apart the prints of one sound lie at most, and of two sounds at least. On the owner's Field (2026-12-22, eight sounds) two
# soundchecks of a sound were up to 0.2 apart, a single note and its soundcheck up to 0.41, and the two sounds most alike 1.03.
SAME, OTHER = 0.5, 0.9
_BY = {"disk": "disk", "installed": "install"}      # what a kind of copy says about the slots; the others only show which sounds there are
EMPTY: dict[str, Any] = {"version": 1, "adopted": {"copies": {}, "settled": []}, "slots": {}, "notes_by_slot": {}, "cards": {}}


def path(home: str) -> str:
    return os.path.join(home, "sounds", "cards.json")


def content_key(preset: P.PresetFile) -> str:
    """What a sound is known by. The audio counts only where it is the sound: in an engine's preset it is a preview, which the
    Field renders anew each time it saves (6 of 31 otherwise equal files differ in it)."""
    said = json.dumps({k: v for k, v in preset.meta.items() if k not in FILING}, sort_keys=True, separators=(",", ":")).encode()
    if preset.engine in ("sampler", "drum"):
        said += hashlib.sha1(next((body for name, body in preset.chunks if name == b"SSND"), b"")).digest()
    return hashlib.sha1(said).hexdigest()[:12]


def file_facts(preset: P.PresetFile) -> dict[str, Any]:
    """What a preset file says about its sound. Effect knobs are in the file's own units, 0 to 32767."""
    m, adsr = preset.meta, preset.meta.get("adsr") or []
    out: dict[str, Any] = {
        "octave": int(m.get("octave") or 0),
        "fx": {"type": m.get("fx_type"), "on": bool(m.get("fx_active")), "knobs": dict(zip(FX.labels(m.get("fx_type")), m.get("fx_params") or []))},
        "lfo": {"type": m.get("lfo_type"), "on": bool(m.get("lfo_active"))},
    }
    if preset.kind == "synth":
        out["knobs"], out["adsr"] = m.get("knobs"), adsr
        if len(adsr) > 6:
            out.update({"play_mode": PLAY_MODES[min(3, max(0, int(adsr[4])) // 4096)], "glide_raw": adsr[5], "bend_raw": adsr[6]})
        if preset.engine == "sampler" and m.get("base_freq"):
            out["root"] = midi_to_name(midi_from_hz(float(m["base_freq"])))
    return out


# --------------------------------------------------------------------------- the copies of the Field's disk

def copies(home: str) -> list[tuple[str, str, int]]:
    """The copies of the Field's disk on this computer as (when, folder, bytes in its presets), oldest first. The folder's name
    says when; one that has only a date in it is as old as its oldest file."""
    out = []
    for path in P.backup_dirs(home, installed=True):
        stamp = re.match(r"(\d{4}-\d\d-\d\d)-(\d\d)(\d\d)(\d\d)-", folder := os.path.basename(path))
        files = [os.stat(f) for f in P.preset_paths(path)]
        if files:
            out.append((f"{stamp[1]} {stamp[2]}:{stamp[3]}:{stamp[4]}" if stamp else _when(min(f.st_mtime for f in files)), folder, sum(f.st_size for f in files)))
    return sorted(out)


def _when(at: float | None = None) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(at))


def _place(file: str) -> str:
    """Where on the Field a preset file of a copy belongs: "synth 3" for a slot, else the folder, like "snapshot"."""
    folders, name = file.split(os.sep), os.path.splitext(os.path.basename(file))[0]
    kind = next(k for k in ("synth", "drum") if k in folders)
    return f"{kind} {int(name)}" if name in map(str, range(1, 9)) and folders[-2] in (kind, "user") else folders[-2]


# --------------------------------------------------------------------------- reading and keeping

def load(home: str) -> dict[str, Any]:
    """All cards, brought up to date with copies of the disk that have come since, and with what older versions of the bridge kept
    by slot: the sound index and the palette notes. Those two files are read and never written, or moved when they are damaged:
    the palette's holds the human's settings. A copy that has grown was still being made when it was read, and is read again."""
    with OWN_FILES:
        known = {**copy.deepcopy(EMPTY), **read_own_json(path(home))}
        if isinstance(known["adopted"], dict):
            known["adopted"] = {**copy.deepcopy(EMPTY["adopted"]), **known["adopted"]}          # a file from before some of it was kept
        if not _whole(known):
            set_aside(path(home))
            known = copy.deepcopy(EMPTY)
        before = json.dumps(known["adopted"])
        for when, folder, size in copies(home):
            if known["adopted"]["copies"].get(folder) != size:
                _adopt_copy(home, known, when, folder)
                known["adopted"]["copies"][folder] = size
        for name, file, adopt in (("index", os.path.join(home, "sounds", "index.json"), _adopt_index), ("palette", os.path.join(home, "config.json"), _adopt_palette)):
            stamp = f"{os.path.getmtime(file)} {os.path.getsize(file)}" if os.path.exists(file) else None
            if stamp and known["adopted"].get(name) != stamp:
                with contextlib.suppress(ValueError):
                    adopt(known, read_object(file))
                known["adopted"][name] = stamp
        if json.dumps(known["adopted"]) != before:
            save(home, known)
    return known


def _whole(known: dict[str, Any]) -> bool:
    """Whether what a file of cards holds has the shape that everything here relies on."""
    return all(isinstance(known[part], dict) for part in ("adopted", "slots", "notes_by_slot", "cards")) and isinstance(known["adopted"].get("copies"), dict) \
        and isinstance(known["adopted"].get("settled"), list) and all(isinstance(there, dict) and {"key", "by", "at"} <= there.keys() for there in known["slots"].values()) \
        and all(isinstance(card, dict) and {"key", "kind", "engine", "seen"} <= card.keys() for card in known["cards"].values())


def save(home: str, known: dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path(home)), exist_ok=True)
    write_json(path(home), known)


def _adopt_copy(home: str, known: dict[str, Any], when: str, folder: str) -> None:
    root = os.path.join(home, "field-backup")
    by = _BY.get(folder.rsplit("-", 1)[-1])
    for file in P.preset_paths(os.path.join(root, folder)):
        where = _place(file)
        in_slot = by and where[-1:].isdigit()
        try:
            preset = P.read_preset(file)
        except (ValueError, OSError) as e:
            if in_slot and put(known, where, "", by, when):
                known["slots"][where]["doubt"] = f"its file in that copy cannot be read: {e}"
            continue
        key = content_key(preset)
        card = known["cards"].setdefault(key, {"key": key, "kind": preset.kind, "engine": preset.engine, "seen": []})
        if (sighting := {"at": when, "where": where, "name": preset.name}) not in card["seen"]:
            card["seen"] = sorted([*card["seen"], sighting], key=lambda s: s["at"])         # a copy may turn up late
        card["file"] = {"from": os.path.relpath(file, root), **file_facts(preset)}
        if in_slot:
            before = card_in(known, where)[0]
            put(known, where, key, by, when)
            if before and before["key"].startswith("told-") and known["slots"][where]["key"] == key:       # the human had named it before any copy of the disk showed it
                if name_of(before).lower() in {s["name"].lower() for s in card["seen"]}:
                    if join(known, before, card) and os.path.exists(audio(home, before["key"])):
                        os.replace(audio(home, before["key"]), audio(home, key))
                elif name_of(card).isdigit():       # the Field had not named it yet, so it may be that sound: the human is asked
                    known["notes_by_slot"].setdefault(where, []).extend({"text": f"{name_of(before)}: {said['text']}", "at": said["at"]} for said in before.get("said", []))


def _adopt_index(known: dict[str, Any], index: dict[str, Any]) -> None:
    """The audits of the older sound index. Each belongs to the sound that had its engine and name in the copy of the disk nearest
    to it in time. None was checked by ear, so they are kept to look at and nothing is decided by them."""
    for sid, entry in sorted((index.get("sounds") or {}).items(), key=lambda item: str(item[1].get("updated") or "")):
        place, name = f"{entry.get('kind')} {entry.get('slot')}", str(entry.get("name") or "")
        near = [(abs(seconds(s["at"]) - seconds(entry.get("updated"))), key) for key, card in known["cards"].items() for s in card["seen"]
                if card["engine"] == entry.get("engine") and s["name"] == name and (not name.isdigit() or s["where"] == place)]
        if near:
            known["cards"][min(near)[1]]["old_audit"] = {"index_id": sid, "at": entry.get("updated"), "summary": entry.get("summary"), "per_register": entry.get("per_register"),
                                                         "note": "three notes of 1.2 s, labelled from a copy of the disk and not checked by ear"}


def _adopt_palette(known: dict[str, Any], config: dict[str, Any]) -> None:
    """The palette notes of older versions. They were kept by slot, and no copy of the disk shows what the slots held when they were
    written, so they wait beside their slot until the human says whether they still fit."""
    for place, note in (config.get("palette") or {}).items():
        note = note if isinstance(note, dict) else {"description": note}
        text = str(note.get("description") or "")
        waiting = known["notes_by_slot"].get(place, [])
        if text and text not in (*known["adopted"]["settled"], *(n["text"] for n in waiting)):
            known["notes_by_slot"][place] = [*waiting, {"at": note.get("updated"), "text": text}]


def seconds(when: str | None) -> float:
    """A moment as a card notes it, to compare it with the date of a file."""
    for form in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return time.mktime(time.strptime(str(when), form))
        except ValueError:
            pass
    return 0.0


# --------------------------------------------------------------------------- which sound is where

def put(known: dict[str, Any], place: str, key: str, by: str, when: str | None = None) -> bool:
    """Note that a sound is in a slot, unless something newer is known about the slot, and say whether it was noted."""
    when = when or _when()
    newest = when >= known["slots"].get(place, {}).get("at", "")
    if newest:
        known["slots"][place] = {"key": key, "by": by, "at": when, "doubt": None}
    return newest


def card_in(known: dict[str, Any], place: str) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """The card of the sound in a slot, None when that is not known, and the evidence: `by` whom, `at` what time, and `doubt`."""
    there = known["slots"].get(place, {})
    return known["cards"].get(there.get("key", "")), there


def evidence(there: dict[str, Any]) -> str:
    """How the bridge knows which sound is in a slot, in words."""
    day, minute = str(there.get("at", ""))[:10], str(there.get("at", ""))[:16]
    return {"disk": f"as in the copy of the Field's disk of {day}", "install": f"put there by the bridge on {day}", "told": f"the human said so on {day}",
            "ear": f"known by ear, {minute}"}.get(there.get("by", ""), "unknown: no copy of the Field's disk has shown it yet")


def name_of(card: dict[str, Any]) -> str:
    """The newest name of a sound that is a name, and not the number of a slot."""
    names = [s["name"] for s in card["seen"] if s["name"] and not s["name"].isdigit()]
    return names[-1] if names else card["seen"][-1]["name"] if card["seen"] else "unnamed"


def called(card: dict[str, Any]) -> str:
    """A sound in a sentence: its name, or where it was heard first when it has none."""
    return f"the {'sound' if card['kind'] == 'synth' else 'kit'} {name_of(card)}" if card["key"].startswith("ear-") else name_of(card)


def named(known: dict[str, Any], name: str, kind: str | None = None) -> list[dict[str, Any]]:
    """The cards of a name, the one seen last first."""
    found = [c for c in known["cards"].values() if name.strip().lower() in {s["name"].lower() for s in c["seen"]} and kind in (None, c["kind"])]
    return sorted(found, key=lambda c: c["seen"][-1]["at"], reverse=True)


def versions(known: dict[str, Any], card: dict[str, Any]) -> list[dict[str, Any]]:
    """Other cards of the same engine and name: a sound whose knobs were turned and saved is another sound."""
    return [c for c in named(known, name_of(card), card["kind"]) if c["key"] != card["key"] and c["engine"] == card["engine"]] if card["seen"] else []


def tell(known: dict[str, Any], place: str, name: str, by: str = "told") -> dict[str, Any]:
    """The human says which sound is in a slot now (or a soundcheck of a kit heard it, by "ear"). When no sound of that name is
    known, or several are, it gets a card of its own: a copy of the disk shows later which one it was, and until then nobody's
    words are put on a guess."""
    kind, name = place.split()[0], name.strip()
    called = named(known, name, kind)
    if len(called) == 1:
        card = called[0]
    else:
        key = "told-" + hashlib.sha1(f"{place if called else kind} {name.lower()}".encode()).hexdigest()[:8]
        card = known["cards"].setdefault(key, {"key": key, "kind": kind, "engine": None, "seen": [{"at": _when(), "where": place, "name": name}]})
    put(known, place, card["key"], by)
    return card


def rename(known: dict[str, Any], place: str, name: str) -> None:
    """The human calls the sound in a slot by another name than before. It is the same card, and what is on it stays."""
    card, _ = card_in(known, place)
    card["seen"].append({"at": _when(), "where": place, "name": name.strip()})
    put(known, place, card["key"], "told")


def join(known: dict[str, Any], old: dict[str, Any], card: dict[str, Any]) -> bool:
    """Two cards turn out to be of one sound: what the older one knows goes onto the other, and it is gone. True when its
    soundcheck is the newer one, whose recording then has to follow."""
    newer = bool(old.get("check")) and old["check"]["at"] > card.get("check", {"at": ""})["at"]
    for layer in ("said", "noted"):
        if old.get(layer):
            card[layer] = sorted(old[layer] + card.get(layer, []), key=lambda words: words["at"])
    for layer in ("check", "heard"):
        if old.get(layer) and old[layer]["at"] > card.get(layer, {"at": ""})["at"]:
            card[layer] = old[layer]
    for there in known["slots"].values():
        if there["key"] == old["key"]:
            there["key"] = card["key"]
    del known["cards"][old["key"]]
    return newer


def _apart(a: dict[str, Any], b: dict[str, Any]) -> float | None:
    """How far apart the prints of two soundchecks are. Where one says that the sound swings by itself and the other missed it, it
    may still be the same sound."""
    full, rest = distance(a["print"], b["print"]), distance(a["print"], b["print"], swings=True)
    swing = [bool(check.get("swings")) for check in (a, b)]
    return rest if full is not None and (all(swing) or any(swing) and rest <= SAME) else full


def keep_check(known: dict[str, Any], place: str, check: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Put what a soundcheck heard in a slot onto the card of that sound, and say in words what it means for the slot. The sound is
    the one the slot was thought to hold, unless its earlier soundcheck was clearly of another one. A sound that has had none is
    taken at its word, also when it sounds like one in another slot: two presets may do that."""
    expected, _ = card_in(known, place)
    apart = {c["key"]: d for c in known["cards"].values() if c.get("check") and c["kind"] == place.split()[0] and (d := _apart(c["check"], check)) is not None}
    twins = [key for key, d in apart.items() if d <= SAME and not unlike(known["cards"][key]["check"], check)]
    twin = known["cards"][min(twins, key=apart.get)] if twins else None
    own = apart.get(expected["key"]) if expected else None
    if own is not None and own <= SAME and expected["key"] not in twins:
        own = (SAME + OTHER) / 2            # its long note is the same, but it plays chords now, or rings on
    card = expected
    if expected and own is None:
        said = "its first soundcheck"
        if twin and twin["key"].startswith("ear-") and twin["seen"][0]["where"] == place:
            said = "heard before, when no copy of the disk had shown it yet"
            join(known, twin, expected)
        elif twin:
            said += f"; it sounds like {name_of(twin)}, so if the human has loaded that one here, say so with describe_sound(is_now=...)"
    elif expected and own <= SAME:
        said = "the same as at its last soundcheck"
    elif expected and own < OTHER and not twin:
        said = f"{name_of(expected)}, changed a little since its last soundcheck"
        expected.pop("heard", None)         # what a model said was about the sound as it was
    else:
        said = f"not {called(expected)} any more: it is " if expected else "it is "
        if twin:
            card, said = twin, said + called(twin)
            put(known, place, card["key"], "ear")
        else:
            card, said = meet(known, place, check["print"]), said + "a sound the bridge has not met before"
    card["check"] = check
    known["slots"][place]["doubt"] = None
    return card, said


def meet(known: dict[str, Any], place: str, heard: list[float]) -> dict[str, Any]:
    """A card for a sound that is heard in a slot for the first time and that nobody has named. `heard` is what tells it from others."""
    key = "ear-" + hashlib.sha1(json.dumps(heard).encode()).hexdigest()[:8]
    card = known["cards"][key] = {"key": key, "kind": place.split()[0], "engine": None, "seen": [{"at": _when(), "where": place, "name": f"heard in {place}"}]}
    put(known, place, key, "ear")
    return card


def recognise(known: dict[str, Any], place: str, sound: list[float]) -> tuple[bool, str] | None:
    """Whether one note, by its print, is of the sound a slot is thought to hold, and that in words. If so, it is noted with the
    slot, and if not, the slot is in doubt: one note tells that it is another sound, but not which. None when it could be either,
    or when that sound has had no soundcheck to compare with."""
    card, there = card_in(known, place)
    apart = distance(card["check"]["print"], sound, card["check"].get("swings", False)) if card and card.get("check") else None
    if apart is None or SAME < apart < OTHER:
        return None
    if apart <= SAME:
        put(known, place, card["key"], "ear")
        return True, f"still {called(card)}, known by one note"
    there["doubt"] = f"a note played on {_when()[:16]} did not sound like {called(card)}: the human may have loaded another sound or turned its knobs. soundcheck([\"{place}\"]) finds out"
    return False, there["doubt"]


def say(known: dict[str, Any], place: str, words: str, by_human: bool) -> dict[str, Any]:
    """Write words onto the card of the sound in a slot: the human's among what the human said, a model's beside them. Refuses
    where the bridge is not sure which sound that is, because words would end up on the wrong one."""
    card, there = card_in(known, place)
    if card is None or there.get("doubt"):
        raise ValueError(f"which sound is in {place} is not certain ({there.get('doubt') or 'nothing has shown it yet'}): name it with is_now, or run soundcheck([\"{place}\"]) first")
    card.setdefault("said" if by_human else "noted", []).append({"at": _when(), "text": words.strip()})
    return card


def settle(known: dict[str, Any], place: str, fits: bool, words: str | None = None) -> None:
    """The human has said whether the older notes of a slot are about the sound that is there now. If so they go onto its card, or
    `words` in their place; either way they wait no longer."""
    waiting = known["notes_by_slot"].get(place)
    if not waiting:
        raise ValueError(f"no older note is waiting for {place}")
    for text in ([words] if words else [n["text"] for n in waiting]) if fits else []:
        say(known, place, text, True)
    known["adopted"]["settled"] += [n["text"] for n in known["notes_by_slot"].pop(place)]


# --------------------------------------------------------------------------- what the tools show

def newest(card: dict[str, Any], layer: str) -> str | None:
    """The latest words of a layer that holds a list of them."""
    return card[layer][-1]["text"] if card.get(layer) else None


def audio(home: str, key: str) -> str:
    """The recording of a sound's last soundcheck."""
    return os.path.join(home, "sounds", "checks", f"{key}.wav")


def places(known: dict[str, Any], kind: str | None = None) -> Iterator[str]:
    """All sound slots of the Field, or those of one kind."""
    for k in ("synth", "drum"):
        if kind in (None, k):
            yield from (f"{k} {n}" for n in range(1, 9))
