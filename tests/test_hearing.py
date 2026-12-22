"""What a listening model is asked and what its answers are worth: hearing.py on soundchecks of the software Field, and the script
that finds out which models to believe, with a made-up one in Google's place. Nothing leaves the computer."""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from op_bridge import analysis as an, cards, gemini, hearing as H, kits, listener, server as srv, session, soundcheck
from op_bridge.device import usb_layout
from op_bridge.player import play_score
from op_bridge.score import Score
from tests.virtual_field import SR, Patch, VirtualField, connect

FLASH, CARBON, NEON = "gemini-3.8-flash", "gemini-4-carbon", "gemini-4-neon"
SOUNDS = {      # what is in the synth slots, and what somebody who listens says about it: chord, onset, held note, soft against hard
    "synth 1": (Patch(mode="mono"), ("one_note", "immediate", "steady", "hard_is_louder")),
    "synth 2": (Patch(attack=0.4, velocity=0.0), ("several_notes", "gradual", "steady", "about_equal")),
    "synth 3": (Patch(decay=0.5, sustain=0.02), ("several_notes", "immediate", "fades", "hard_is_louder")),
    "synth 4": (Patch(mode="mono", vibrato=(5.0, 40.0), velocity=0.0), ("one_note", "immediate", "wobbles", "about_equal"))}


def answer(chord: str, onset: str, held_note: str, soft_vs_hard: str, **other) -> dict:
    return {"family": "bass", "resembles": "an FM bass", "character": ["dark", "warm"], "good_for": ["bass"], "registers": {"low": "good", "mid": "good", "high": "thin"},
            "write": "Short single notes.", "avoid": "Chords.", "flaws": ["none"],
            "controls": {"chord": chord, "onset": onset, "held_note": held_note, "soft_vs_hard": soft_vs_hard}, **other}


@pytest.fixture(scope="module")
def checks() -> dict[str, tuple[np.ndarray, dict]]:
    """A soundcheck of every sound: the recording and what was measured."""
    out = {}
    with pytest.MonkeyPatch.context() as patch:
        field = connect(patch, srv, VirtualField(patches={int(place[-1]): sound for place, (sound, _) in SOUNDS.items()}))
        with field:
            for place in SOUNDS:
                field.select_synth_slot(int(place[-1]))
                take = soundcheck.play(field, soundcheck.synth_steps())
                out[place] = take.recording.pair(), soundcheck.measure(take)
    return out


# --------------------------------------------------------------------------- what an answer is worth

def test_a_model_that_hears_what_was_measured_is_trusted(checks):
    for place, (_, right) in SOUNDS.items():
        assert H.sound_controls(answer(*right), checks[place][1]) == {"right": 4, "scored": 4, "trusted": True}, (place, checks[place][1])


def test_a_model_that_does_not_hear_it_or_is_unsure_of_it_is_not(checks):
    for place, wrong in {"synth 1": "synth 2", "synth 2": "synth 1", "synth 3": "synth 4", "synth 4": "synth 3"}.items():
        controls = H.sound_controls(answer(*SOUNDS[wrong][1]), checks[place][1])
        assert controls["right"] <= 2 and controls["scored"] == 4 and not controls["trusted"], (place, controls)
    unsure = H.sound_controls(answer("one_note", "unsure", "unsure", "hard_is_louder"), checks["synth 1"][1])
    assert unsure == {"right": 2, "scored": 4, "trusted": False}


def test_what_the_numbers_do_not_decide_is_not_held_against_a_model(checks):
    between = {**checks["synth 1"][1], "attack_ms": 50, "sustain_db": -8, "velocity": {"db": 9.0, "sure": False}}
    assert H.decided(between) == {"chord": {"one_note"}}
    assert "held_note" not in H.decided({**checks["synth 1"][1], "swings": True}), "too slow for one held note to show it"
    assert "held_note" not in H.decided({**checks["synth 1"][1], "attack_ms": 2100, "sustain_db": 0, "moves": {}}), "still rising when the key is let go"
    pulsing = {**checks["synth 3"][1], "moves": {**checks["synth 3"][1]["moves"], "level_hz": 5.0, "level_db": 8.0}}
    assert H.decided(pulsing)["held_note"] == {"fades", "wobbles"}, "a note that does both has two right answers"


def test_the_words_about_a_kit_count_only_when_they_are_laid_to_the_right_keys():
    """Told by how bright every key is, because the bridge's own names for them are worse than a good model's."""
    drums = ["kick", "kick", "snare", "snare", "perc", "clap", "silent", "closed hat", "shaker", "closed hat", "open hat", "tom", "tom", "perc", "tom", *["perc"] * 8, "silent"]
    bright = [None if d == "silent" else 1.3 * H.USUAL_HZ.get(d, 2400) for d in drums]
    named = lambda labels: {"kit": "", "keys": [{"second": s, "label": label, "words": ""} for s, label in enumerate(labels, 1)]}
    heard = ["fx" if d == "perc" else "rim" if i == 3 else d for i, d in enumerate(drums)]
    assert H.kit_controls(named(heard), bright)["trusted"] is True, "a snare that it calls a rim is no slip"
    full = [hz or 2400 for hz in bright]
    assert H.kit_controls(named(["fx" if d == "silent" else d for d in heard]), full)["trusted"] is True
    assert H.kit_controls(named(["fx", *("fx" if d == "silent" else d for d in heard[:-1])]), full)["trusted"] is False, "every key sounds, and all names are a key late"
    for wrong in ({"kit": "", "keys": [{**k, "second": k["second"] + 1} for k in named(heard)["keys"]]}, named(["silent"] * 24), named(heard[:23]), named([heard[1], heard[6], *heard[2:6], heard[0], *heard[7:]]), named(["kick"] * 24)):
        assert H.kit_controls(wrong, bright)["trusted"] is False
    assert H.kit_controls(named(["silent" if d == "silent" else "kick" if i < 5 else "vocal" for i, d in enumerate(drums)]), bright)["trusted"] is None, "voices may be as bright as they like"


def test_a_mix_is_asked_about_without_what_was_measured(monkeypatch):
    field = connect(monkeypatch, srv, VirtualField(track=1, takes={2: (60, 0.3), 3: (64, 0.3)}))
    with field:
        audio = play_score(field, Score.model_validate({"tempo": 120, "notes": [{"start": 0, "duration": 8, "pitch": "C2"}]})).recording.audio
    facts = "; ".join(H.mix_facts(an.mix_table(audio, SR, usb_layout(10), 120)))
    assert all(said in facts for said in ("track4 is silent", "strongest in the bass band", "track2 and track3 are about equally strong in the mid band")), facts
    question = H.mix_question("the bass carries the low end. ", {"track1": "bass", "track2": "pad"})
    assert "The writer wanted: the bass carries the low end. Tracks: track1 plays bass; track2 plays pad." in question.system and "dB" not in question.system, "it would repeat the numbers"
    assert H.problems(about(), question.schema) == H.problems(about(("bass", "too_quiet")), question.schema) == []
    assert H.problems(about(("bass", "not too quiet")), question.schema), "what is wrong is picked from a list"
    assert "letters long" in H.problems({**about(), "heard": "x" * 500}, question.schema)[0], "it goes onto a card"


# --------------------------------------------------------------------------- scripts/eval_hearing.py

@pytest.fixture
def ev(monkeypatch):
    spec = importlib.util.spec_from_file_location("eval_hearing", Path(__file__).resolve().parents[1] / "scripts" / "eval_hearing.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with open(os.path.join(session.HOME, "secrets.env"), "w") as f:
        f.write("GEMINI_API_KEY=made-up-key\n")
    return module


def run(ev, *args: str) -> tuple[int, str]:
    """Start the script as a human does: how it ended and what it said."""
    said = io.StringIO()
    with contextlib.redirect_stdout(said):
        code = ev.main(["--part", *args])
    return code, said.getvalue()


@pytest.fixture
def model(monkeypatch):
    """Put a made-up model in Google's place: `hears` gets the recording as Google would and how many it had before."""
    def install(hears) -> list[dict]:
        asked: list[dict] = []

        def run(command, request, *args):
            x, sr = sf.read(request["audio_path"])
            text = json.dumps(hears(x, sr, len(asked)))
            asked.append(request)
            return gemini.parse_response({"candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": "STOP"}],
                                          "usageMetadata": {"promptTokenCount": 1000, "candidatesTokenCount": 300, "thoughtsTokenCount": 200, "totalTokenCount": 1500}},
                                         request["model"], request["schema"])
        monkeypatch.setattr(listener, "run_process", run)
        return asked
    return install


@pytest.fixture
def slots(checks):
    """The checked sounds as the bridge keeps them."""
    folder = os.path.join(session.HOME, "sounds", "checks")
    os.makedirs(folder)
    known = {"version": 1, "adopted": {"copies": {}, "settled": []}, "notes_by_slot": {}, "slots": {}, "cards": {}}
    for place, (audio, check) in checks.items():
        key = f"key{place[-1]}"
        sf.write(os.path.join(folder, f"{key}.wav"), audio, SR, subtype="FLOAT")
        known["slots"][place] = {"key": key, "by": "told", "at": "2026-12-22 12:00:00"}
        known["cards"][key] = {"key": key, "kind": "synth", "engine": "fm", "seen": [{"at": "2026-12-22 12:00:00", "where": place, "name": f"sound {place[-1]}"}],
                               "check": check, "said": [{"at": "2026-12-22 12:00:00", "text": "a mellow bass"}]}
    session.write_json(os.path.join(session.HOME, "sounds", "cards.json"), known)
    return known


def results() -> dict:
    return session.read_json(H.results_path(session.HOME))["results"]


def test_the_owner_says_whether_a_models_descriptions_of_sounds_fit(ev, model, slots, monkeypatch):
    """Nobody has measured what a sound is like, so nobody else can."""
    right = [answer(*said) for _, said in SOUNDS.values()]
    asked = model(lambda x, sr, n: right[n % 4])
    code, said = run(ev, "sound", "--models", FLASH)
    assert code == 0 and "a mellow bass" in said and "an FM bass" in said and "4 of 4 questions right" in said, "its words stand under the human's"
    assert H.proven(session.HOME, H.SOUND) == [] and "--fits" in said, "not before somebody has read them"
    assert "3 of its 4 descriptions fit" in run(ev, "sound", "--models", FLASH, "--fits", "1", "2", "4")[1] and H.proven(session.HOME, H.SOUND) == [FLASH]
    run(ev, "sound", "--models", FLASH, "--fits", "1", "2")
    assert H.proven(session.HOME, H.SOUND) == [] and results()[H.SOUND.name][FLASH]["fits"] == ["1", "2"] and len(asked) == 4, "a verdict costs nothing"
    code, said = run(ev, "sound", "--models", NEON, "--fits")
    assert code == 1 and "has not described your sounds yet" in said and H.proven(session.HOME, H.SOUND) == [], "a model that was never asked has not passed"
    code, said = run(ev, "sound", "--models", FLASH, "--fits", "7")
    assert code == 1 and "nothing was said about synth 7" in said
    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)
    monkeypatch.setattr("builtins.input", lambda question: "1, 2 and 3")
    run(ev, "sound", "--models", CARBON)
    assert H.proven(session.HOME, H.SOUND) == [CARBON] and H.proven(session.HOME, H.KIT) == [], "in a terminal it asks at once"


def test_a_kit_is_judged_by_the_labels_a_human_gave(ev, model, monkeypatch):
    human = {53: "kick", 54: "tight kick", 55: "snare", 56: "tambourine", **dict.fromkeys(range(57, 61), "closed hat")}
    measured = {**dict.fromkeys(range(53, 77), "perc"), 53: "kick", 54: "kick", 55: "tom", 56: "tom", 62: "snare", 64: "tom", 70: "silent"}
    with connect(monkeypatch, srv, VirtualField(dead_keys={70})) as field:
        field.select_drum_slot(1)
        take = soundcheck.play(field, soundcheck.kit_steps())
    keys = {midi: kits.KitKey(midi=midi, label=human.get(midi, measured[midi]), source="human" if midi in human else "audio",
                              audio_label=measured[midi] if midi in human else None, features={"centroid_hz": H.USUAL_HZ.get(kits.label_class(human.get(midi, measured[midi])), 2400)}) for midi in range(53, 77)}
    km = kits.load_kit_map_file(kits.save_kit_map(session.HOME, 1, kits.KitMap(kit_name="made up", keys=keys)))
    os.makedirs(os.path.dirname(cards.audio(session.HOME, "")))
    take.recording.save(cards.audio(session.HOME, km.stem))

    def hears(called):
        def listen(x, sr, n):
            heard = ["silent" if an.peak_db(x[int(s * sr): int((s + 0.4) * sr)]) < -90 else called.get(52 + s, {"perc": "fx"}.get(measured[52 + s], measured[52 + s])) for s in range(1, 25)]
            return {"kit": "a dry kit", "keys": [{"second": i, "label": label, "words": "short"} for i, label in enumerate(heard, 1)]}
        return listen
    model(hears({**human, 54: "kick", 57: "ride cymbal", 58: "shaker"}))
    code, said = run(ev, "kit", "--models", FLASH)
    assert code == 0 and "6 of the 8 keys you have labelled in 1 kits, the bridge's own classifier 2" in said, said
    assert H.proven(session.HOME, H.KIT) == [FLASH]
    model(hears({**human, 57: "snare", 58: "snare", 59: "snare"}))
    run(ev, "kit", "--models", CARBON)
    model(lambda x, sr, n: {"kit": "", "keys": [{"second": s, "label": {"perc": "fx", "silent": "fx"}.get(label := human.get(52 + s, measured[52 + s]), label), "words": ""} for s in range(1, 25)]})
    run(ev, "kit", "--models", NEON)
    assert results()[H.KIT.name][NEON]["found"].startswith("0 of the 8") and H.proven(session.HOME, H.KIT) == [FLASH], "it heard a key that is silent, so its words may be a key off"


@pytest.fixture
def tapes(monkeypatch):
    """A tape of drums, a bass and two chord tones in each of three sessions."""
    field = connect(monkeypatch, srv, VirtualField(track=1, takes={2: (36, 0.7), 3: (60, 0.1), 4: (64, 0.1)}))
    beat = [{"start": b / 2, "duration": 0.1, "pitch": 53 if b % 2 == 0 else 58, "velocity": 127 if b % 2 == 0 else 60} for b in range(48)]
    with field:
        field.select_drum_slot(1)
        audio = play_score(field, Score.model_validate({"tempo": 120, "notes": beat}), percussion=True).recording.audio
    for name in ("one", "two", "three"):
        folder = os.path.join(session.HOME, "sessions", name, "backups")
        os.makedirs(folder)
        sf.write(os.path.join(folder, f"song-{name}-all.wav"), audio / 2, SR)


def about(*problems: tuple[str, str]) -> dict:
    return {"heard": "drums, a bass and chords", "achieved": "partly" if problems else "yes",
            "problems": [{"at": "0:02", "what": f"{part} {fault}, not the others", "part": part, "fault": fault, "change": "Turn it."} for part, fault in problems]}


def test_a_model_passes_on_mixes_when_it_hears_what_was_done_to_them(ev, model, tapes):
    plain: dict[str, float] = {}

    def hears(x, sr, n):
        now = {**an.band_levels(x, sr), "crest": an.peak_db(x) - an.rms_db(x)}
        plain.update({} if plain else now)
        if now["crest"] < plain["crest"] - 4:
            return about(("whole_mix", "distorted"))
        if now["bass"] < plain["bass"] - 3:
            return about(("bass", "too_quiet"))
        return about(("hats", "harsh")) if now["presence"] > plain["presence"] + 3 else about()
    asked = model(hears)
    code, said = run(ev, "mix", "--models", FLASH)
    assert code == 0 and "0:02 bass too_quiet: bass too_quiet, not the others -> Turn it." in said
    assert results()["mix-1"][FLASH]["found"] == "4 of 4 faults named, 0 false alarms on 3 mixes as they are"
    assert len(asked) == 7 and all("track1 plays drums; track2 plays bass" in request["system"] for request in asked)
    assert not [request for request in asked if "Measured" in request["system"]], "the numbers would give the fault away"
    model(lambda x, sr, n: about(("bass", "missing"), ("drums", "distorted"), ("hats", "too_loud")))
    run(ev, "mix", "--models", CARBON)
    assert results()["mix-1"][CARBON]["found"].startswith("4 of 4 faults named, 3 false alarms"), "it always complains"
    model(lambda x, sr, n: about(("bass", "too_loud"), ("hats", "too_quiet"), ("whole_mix", "other")) if hears(x, sr, n)["problems"] else about())
    run(ev, "mix", "--models", NEON)
    assert results()["mix-1"][NEON]["found"].startswith("0 of 4 faults named, 0 false alarms"), "it hears that something is wrong, and has it the wrong way round"
    assert H.proven(session.HOME, H.mix_question("", {})) == [FLASH]


def test_a_run_stops_before_it_can_cost_more_than_it_may(ev, model, slots):
    right = [answer(*said) for _, said in SOUNDS.values()]
    asked = model(lambda x, sr, n: right[n % 4])
    assert run(ev, "sound", "--models", CARBON, "--budget", "0.05")[0] == 1 and not asked, "the 4096 tokens an answer may take cost 0.08 alone"
    code, said = run(ev, "sound", "--models", CARBON, "--budget", "0.12")
    assert code == 1 and 0 < len(asked) < 4 and "larger --budget" in said and float(said.rsplit("cost at most $", 1)[1].split()[0]) <= 0.12
    assert not os.path.exists(H.results_path(session.HOME)), "half a part says nothing about a model"
