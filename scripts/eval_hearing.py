"""Find out what a listening model's words about your sounds are worth, before the bridge shows them beside its measurements.

This sends recordings to Google with your key and costs money, so it runs only when you start it, one part at a time:

    uv run python scripts/eval_hearing.py --part kit       the kits whose keys you have labelled by ear, against your labels
    uv run python scripts/eval_hearing.py --part sound     the synth slots that had a soundcheck: read what it says of each, and say which descriptions fit
    uv run python scripts/eval_hearing.py --part mix       three of your tape backups, as they are and with one thing spoiled

Your ears decide. A run never costs more than --budget. The results are kept in sounds/hearing.json under OP_BRIDGE_HOME, and a
model that has passed a part is believed from then on, about sounds, kits or mixes.
"""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import os
import re
import sys
import tempfile
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import soundfile as sf
from scipy import signal

from op_bridge import analysis as an, cards, gemini, hearing, kits, listener, session
from op_bridge.device import usb_layout
from op_bridge.notes import DRUM_FIRST_NOTE

MAX_TOKENS = 4096           # what an answer may use, thinking included
INTENT = "a balanced mix: the bass is plainly heard under the chords, the drums keep time without sticking out, and nothing is distorted"
Found = dict[str, Any]      # what a part found out about a model: `passed`, `found` in words, and what else is worth keeping


class Purse:
    """The money of a run. Before a question goes out, the most it can cost has to fit in what is left."""

    def __init__(self, budget: float):
        self.budget, self.spent = budget, 0.0

    def ask(self, model: str, question: hearing.Question, wav: str, about: str) -> dict[str, Any]:
        """The review of a model's answer about a recording. Its `answer` is None when the text did not fit the question."""
        seconds, (into, out) = sf.info(wav).duration, gemini.rates(model)
        text = question.system + json.dumps(question.schema) + listener.DEFAULT_QUESTION
        most = ((32 * seconds + len(text)) * into + MAX_TOKENS * out) / 1e6       # 32 tokens a second of audio, and no text has more tokens than letters
        if self.spent + most > self.budget:
            raise RuntimeError(f"stopped before asking {model} about {about}: that may cost up to ${most:.3f}, and ${self.spent:.3f} of ${self.budget:.2f} are spent. "
                               "Start this part again with a larger --budget: what this model said in it so far does not count")
        self.spent += most                                  # a request that fails on the way may be billed too
        review = listener.listen(session.HOME, wav, os.path.join(session.HOME, "sounds", "reviews"), seconds=seconds, backend="gemini", model=model,
                                 max_tokens=MAX_TOKENS, system=question.system, schema=question.schema)
        self.spent += (review.get("estimated_cost") or {"usd": most})["usd"] - most
        print(f"  {model}  {about:<34} {'' if review['usable'] else review['assessment'] + '  '}${self.spent:.4f} of ${self.budget:.2f}", flush=True)
        return review


# --------------------------------------------------------------------------- a kit

def kit(purse: Purse, model: str) -> Found:
    answers = []
    for km, wav in labelled():
        answer = purse.ask(model, hearing.KIT, wav, km.kit_name)["answer"] or {"keys": []}
        said = {DRUM_FIRST_NOTE - 1 + k["second"]: k for k in answer["keys"]}
        print(f"\n  {km.kit_name}\n  {'key':5}{'you':15}{'the bridge':15}{model}")
        for midi, key in sorted(km.keys.items()):
            print(f"  {key.field_name:5}{key.label if key.human else '':15}{key.audio_label or key.label:15}{said.get(midi, {}).get('label', '-'):15}{said.get(midi, {}).get('words', '')}")
        answers.append((km, answer))
    return judge_kits(answers)


def labelled() -> list[tuple[kits.KitMap, str]]:
    """The kits with keys you have labelled by ear, each with the recording of its soundcheck. One that was checked in two slots
    counts once, as it was heard last."""
    found = {}
    for path in sorted(glob.glob(os.path.join(kits.kits_dir(session.HOME), "drum-slot-*.json")), key=os.path.getmtime):
        km = kits.load_kit_map_file(path)
        if any(key.human for key in km.keys.values()) and os.path.exists(wav := cards.audio(session.HOME, km.stem)):
            found[km.kit_name] = km, wav
    if not found:
        raise RuntimeError('no kit with labels of yours has had a soundcheck: run soundcheck(["drum 1"]) and correct the names of its keys first')
    return list(found.values())


def judge_kits(answers: list[tuple[kits.KitMap, dict[str, Any]]]) -> Found:
    """Passed with three quarters of the keys you have labelled by ear, and more than the bridge's own classifier gets. An answer
    that may be a key off (hearing.kit_controls) names none of them right, because the bridge would not use it."""
    right = own = asked = 0
    for km, answer in answers:
        said = {DRUM_FIRST_NOTE - 1 + k["second"]: k["label"] for k in answer["keys"]} if hearing.kit_controls(answer, km.brightness())["trusted"] else {}
        yours = {midi: key for midi, key in km.keys.items() if key.human}
        asked += len(yours)
        right += sum(alike(key.label, said.get(midi, "")) for midi, key in yours.items())
        own += sum(alike(key.label, key.audio_label or "") for key in yours.values())
    return {"passed": right >= 0.75 * asked and right > own, "found": f"{right} of the {asked} keys you have labelled in {len(answers)} kits, the bridge's own classifier {own}"}


def alike(yours: str, other: str) -> bool:
    """Whether two labels name the same kind of sound: "tight snare" and "snare" do, and any cymbal is one."""
    a, b = kits.label_class(yours), kits.label_class(other)
    return a == b or {a, b} == {"cymbal", "ride"} if a and b else yours.strip().lower() == other.strip().lower()


# --------------------------------------------------------------------------- synth sounds

def checked() -> dict[str, tuple[str, dict[str, Any], str]]:
    """The sounds in the synth slots that had a soundcheck, by key: the slot with the sound's name, the card and the recording."""
    known, out = cards.load(session.HOME), {}
    for place in cards.places(known, "synth"):
        card = cards.card_in(known, place)[0]
        wav = os.path.join(session.HOME, "sounds", "checks", f"{card['key']}.wav") if card else ""
        if card and card.get("check") and os.path.exists(wav):
            out[card["key"]] = (f"{place} {cards.name_of(card)}", card, wav)
    if not out:
        raise RuntimeError('no synth slot had a soundcheck yet: run soundcheck() first')
    return out


def sound(purse: Purse, model: str) -> Found:
    said = {}
    for slot, card, wav in checked().values():
        review = purse.ask(model, hearing.SOUND, wav, slot)
        said[slot.split()[1]] = describe(slot, card, review["answer"])
    print("\n" + "\n".join(said.values()))
    fits = input("\n  Which descriptions fit what you hear? Slot numbers, like 1 2 5: ") if sys.stdin.isatty() else None
    if fits is None:
        print(f"\n  Which descriptions fit what you hear? Say so with: --part sound --models {model} --fits 1 2 5")
    return judge_sounds(said, None if fits is None else re.findall(r"[1-8]", fits))


def describe(slot: str, card: dict[str, Any], answer: dict[str, Any] | None) -> str:
    """What a model says about a sound, under what you have said about it."""
    controls = hearing.sound_controls(answer, card["check"]) if answer else {"right": 0, "scored": 0}
    return (f"  {slot}\n    you:   {cards.newest(card, 'said') or '(nothing yet)'}\n    model: "
            + (f"{answer['family']}; {answer['resembles']}; {', '.join(answer['character'])}" if answer else "no usable answer")
            + f"\n    {controls['right']} of {controls['scored']} questions right that were measured too")


def judge_sounds(said: dict[str, str], fits: list[str] | None) -> Found:
    """Passed when you say that three quarters of its descriptions fit. Nobody else can: what a sound is like was never measured."""
    if not said:
        raise RuntimeError("this model has not described your sounds yet: run --part sound without --fits first")
    if fits is None:
        return {"passed": False, "found": "you have not said yet which descriptions fit", "said": said}
    unknown = set(fits) - set(said)
    if unknown:
        raise RuntimeError(f"nothing was said about synth {', '.join(sorted(unknown))}: the model described {', '.join(said)}")
    return {"passed": len(set(fits)) >= 0.75 * len(said), "found": f"{len(set(fits))} of its {len(said)} descriptions fit", "fits": sorted(set(fits)), "said": said}


# --------------------------------------------------------------------------- a mix

Stems = dict[str, np.ndarray]
# What is done to a mix, the part an answer has to name for it (None: whichever), and what it has to say is wrong with that part.
FAULTS: dict[str, tuple[Callable[[Stems, int], np.ndarray], str | None, tuple[str, ...]]] = {
    "bass 12 dB down": (lambda stems, sr: sum(stems.values()) - 0.75 * stems["bass"], "bass", ("too_quiet", "missing")),
    "no bass": (lambda stems, sr: sum(stems.values()) - stems["bass"], "bass", ("too_quiet", "missing")),
    "main mix clipped": (lambda stems, sr: np.clip(4.0 * sum(stems.values()), -1.0, 1.0), None, ("distorted",)),
    "hats 10 dB up": (lambda stems, sr: sum(stems.values()) + 2.16 * signal.sosfiltfilt(signal.butter(2, 4000, "highpass", fs=sr, output="sos"), stems["drums"], axis=0),
                      "hats", ("too_loud", "harsh"))}


def mix(purse: Purse, model: str) -> Found:
    found = tapes()
    asked = [(name, None) for name in found] + list(zip(itertools.cycle(found), FAULTS))
    said: list[tuple[str | None, dict | None]] = []
    with tempfile.TemporaryDirectory() as d:
        for name, fault in asked:
            stems, parts, sr = found[name]
            wav = os.path.join(d, "mix.wav")
            sf.write(wav, FAULTS[fault][0](stems, sr) if fault else sum(stems.values()), sr, subtype="FLOAT")
            said.append((fault, purse.ask(model, hearing.mix_question(INTENT, parts), wav, f"{name[:20]}, {fault or 'as it is'}")["answer"]))
    print()
    for (name, fault), (_, answer) in zip(asked, said):
        print(f"  {name}, {fault or 'as it is'}: names {', '.join(sorted(named(answer))) or 'none of the faults'}")
        for problem in answer["problems"] if answer else []:
            print(f"    {problem['at']} {problem['part']} {problem['fault']}: {problem['what']} -> {problem['change']}")
    return judge_mixes(said)


def tapes() -> dict[str, tuple[Stems, dict[str, str], int]]:
    """A stretch of the newest tape backup with at least three tracks on it, from each of the last three sessions that have one."""
    out: dict[str, tuple[Stems, dict[str, str], int]] = {}
    for backups in sorted(glob.glob(os.path.join(session.HOME, "sessions", "*", "backups")), key=os.path.getmtime, reverse=True):
        for path in sorted(glob.glob(os.path.join(glob.escape(backups), "*-all.wav")), key=os.path.getmtime, reverse=True):
            stems, parts, sr = stretch(path)
            if len(parts) >= 3:
                name = os.path.basename(path).removesuffix("-all.wav")
                print(f"  {name}: {', '.join(f'{track} {part}' for track, part in parts.items())}")
                out[name] = stems, parts, sr
                break
        if len(out) == 3:
            return out
    raise RuntimeError(f"{len(out)} of your sessions have a tape backup with three tracks on it, and three are needed: backup_tape makes one")


def stretch(path: str, seconds: int = 20) -> tuple[Stems, dict[str, str], int]:
    """The stretch of a tape in which the softest of its tracks is loudest: every track's audio, scaled so that all together just
    fit, and what each track plays. The drums are the track with the most air, the bass is the loudest of the others under 250 Hz;
    those two go by these names in the audio."""
    with sf.SoundFile(path) as f:
        sr, layout = f.samplerate, {name: pair for name, pair in usb_layout(f.channels).items() if name != "main"}
        levels = np.array([[an.rms_db(second[:, a - 1: b]) for a, b in layout.values()] for second in f.blocks(sr, dtype="float32", always_2d=True)])
        levels = levels[:, levels.max(axis=0) > an.SILENCE_DB]
        softest = [levels[i: i + seconds].mean(axis=0).min(initial=0.0) for i in range(max(1, len(levels) - seconds))]
        f.seek(int(np.argmax(softest)) * sr)
        audio = f.read(seconds * sr, dtype="float32", always_2d=True)
    bands = {track: t["bands_dbfs"] for track, t in an.mix_table(audio, sr, layout)["tracks"].items()}
    parts = dict.fromkeys(bands, "chords or melody")
    if len(bands) > 1:
        drums = max(bands, key=lambda track: bands[track]["air"])
        parts[drums] = "drums"
        parts[max(bands.keys() - {drums}, key=lambda track: max(bands[track]["sub"], bands[track]["bass"]))] = "bass"
    stems = {part if part in ("drums", "bass") else track: audio[:, layout[track][0] - 1: layout[track][1]] for track, part in parts.items()}
    loudest = float(np.abs(sum(stems.values())).max()) if stems else 1.0
    return {name: 0.9 / loudest * audio for name, audio in stems.items()}, parts, sr


def named(answer: dict | None) -> set[str]:
    """The faults an answer names: the right part, and wrong in the right way."""
    problems = answer["problems"] if answer else []
    return {fault for fault, (_, part, wrong) in FAULTS.items() if any(p["fault"] in wrong and part in (None, p["part"]) for p in problems)}


def judge_mixes(said: list[tuple[str | None, dict | None]]) -> Found:
    """Passed with three of the four faults named, and at most one mix faulted that was left as it is."""
    right = sum(fault in named(answer) for fault, answer in said if fault)
    alarms = sum(bool(named(answer)) for fault, answer in said if not fault)
    return {"passed": right >= 3 and alarms <= 1, "found": f"{right} of {len(FAULTS)} faults named, {alarms} false alarms on {len(said) - len(FAULTS)} mixes as they are"}


# --------------------------------------------------------------------------- the results

PARTS: dict[str, tuple[str, Callable[[Purse, str], Found]]] = {        # the question each part is about, and what asks it
    "kit": (hearing.KIT.name, kit), "sound": (hearing.SOUND.name, sound), "mix": (hearing.mix_question("", {}).name, mix)}


def results() -> dict[str, Any]:
    return session.read_own_json(hearing.results_path(session.HOME)).get("results", {})


def keep(model: str, part: str, found: Found) -> None:
    """Write down what a part found out about a model, and which models may be believed about what."""
    with session.OWN_FILES:
        known = results()
        known.setdefault(PARTS[part][0], {})[model] = {"at": time.strftime("%Y-%m-%d %H:%M:%S"), **found}
        path = hearing.results_path(session.HOME)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        session.write_json(path, {"passed": {question: [m for m, was in models.items() if was["passed"]] for question, models in known.items()}, "results": known})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=PARTS, required=True)
    ap.add_argument("--models", nargs="+", choices=gemini.MODELS, default=[gemini.DEFAULT_MODEL])
    ap.add_argument("--budget", type=float, default=0.50, help="the most this run may cost, in US dollars")
    ap.add_argument("--fits", nargs="*", metavar="SLOT", help="with --part sound, after a run: the synth slots whose descriptions fit; asks Google nothing")
    a = ap.parse_args(argv)
    if a.fits is not None and (a.part != "sound" or len(a.models) != 1):
        ap.error("--fits goes with --part sound and one model")
    purse, stopped = Purse(a.budget), None
    try:
        gemini.api_key(session.HOME)                # without one nothing goes out, and nothing is to be counted
        for model in a.models:
            if a.fits is None:
                print(f"\nSending recordings to Google for {model}:")
                found = PARTS[a.part][1](purse, model)
            else:
                found = judge_sounds(results().get(hearing.SOUND.name, {}).get(model, {}).get("said", {}), a.fits)
            keep(model, a.part, found)
            print(f"\n  {model}, {a.part}: {'passed' if found['passed'] else 'not passed'}. {found['found']}")
    except (RuntimeError, ValueError) as error:
        stopped = error
    print(f"\n{stopped or 'The results are in ' + hearing.results_path(session.HOME)}\nThis run cost at most ${purse.spent:.4f} by Google's prices of {gemini.PRICING_CHECKED}.")
    return 1 if stopped else 0


if __name__ == "__main__":
    sys.exit(main())
