"""The library and the Field's slots: which sound is where, putting sounds into slots, keeping the ones that were shaped, and what
happens when the Field's file mode does not do as it should. The software Field (virtual_field.py) has what the real one did."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest
from mcp.server.mcpserver.exceptions import ToolError

from op_bridge import hearing as HE, library as LB, presets as P, server as srv, session
from op_bridge.sampler import SAMPLER_SPAN_FRAMES
from tests.conftest import needs_field
from tests.virtual_field import VirtualField, _Slot, connect, preset, shelve

BOTTOM, MYSTIC, GLASS = preset("fm", "big bottom"), preset("pulse", "mystic"), preset("dimension", "glass")
CHERRY, VINYL = preset("drum", "cherry"), preset("drum", "vinyl", start=[7] * 24)


@pytest.fixture
def home(tmp_path, monkeypatch):
    d = tmp_path / "home"; d.mkdir()
    monkeypatch.setenv("OP_BRIDGE_HOME", str(d))
    for module in (session, srv):
        monkeypatch.setattr(module, "HOME", str(d))
    return str(d)


@pytest.fixture
def field(home, monkeypatch):
    return connect(monkeypatch, srv, VirtualField(slots={"synth 3": BOTTOM, "synth 5": MYSTIC, "drum 1": CHERRY}, firmware="1.7.6"))


def read(*places):
    return srv._read_slots(srv._cfg(), None, list(places or LB.places()))


def in_library(kind=None):
    return [c["id"] for c in LB.in_library(LB.load(session.HOME), kind)]


# --------------------------------------------------------------------------- what the slots hold

def test_reading_the_slots_brings_every_sound_into_the_library(field):
    read()
    slots = srv.sounds()["slots"]
    assert slots["synth 3"]["sound"] == "big bottom" and slots["drum 1"]["sound"] == "cherry" and slots["synth 1"]["sound"] is None
    assert in_library() == ["big bottom", "mystic", "cherry"] and srv.sounds()["library"]["synth"] == {"big bottom": "fm: nobody has listened to it yet", "mystic": "pulse: nobody has listened to it yet"}
    assert len(field.traffic) == 1 and not field.in_file_mode, "one visit, and the Field plays again"
    file = P.read_preset(os.path.join(session.HOME, "library", "drum", "cherry.aif"))
    assert file.meta == field.slots["drum 1"].saved.meta and dict(file.chunks)[b"SSND"] == dict(CHERRY.chunks)[b"SSND"], "whole, with its audio"
    read()
    assert in_library() == ["big bottom", "mystic", "cherry"] and field.traffic[1] < 100_000 < 400_000 < field.traffic[0], "what is known is not fetched again"


def test_a_sound_the_human_has_loaded_is_noticed(field):
    read()
    field.take("synth 3", "glass", P.preset_bytes(GLASS))
    assert srv.sounds()["slots"]["synth 3"]["sound"] == "big bottom", "nothing has read the slot since"
    read("synth 3")
    assert srv.sounds()["slots"]["synth 3"]["sound"] == "glass" and "glass" in in_library()


def test_turned_knobs_make_a_variant_and_no_copy(field):
    read()
    srv.describe_sound("synth 3", "mellow, lovely in fourths")
    srv.select_sound("synth", 3)
    for value in (10, 20, 30):
        srv.set_parameters({"engine1": value, "octave": 127})
        assert "engine1 to" in srv.sounds()["slots"]["synth 3"]["turned_since"]
        read("synth 3")
    row = srv.sounds()["slots"]["synth 3"]
    assert row["variant_of"] == "big bottom" and row["changed"] == [f"engine 1: 16383 to {round(30 / 127 * 32767)}"] and "turned_since" not in row
    assert row["human_of_another_version"] == "mellow, lovely in fourths" and in_library("synth") == ["big bottom", "mystic"]
    assert len(LB.load(session.HOME)["cards"]) == 4, "the settings in between are forgotten"
    srv.revert_sound(); read("synth 3")
    assert srv.sounds()["slots"]["synth 3"]["sound"] == "big bottom" and "variant_of" not in srv.sounds()["slots"]["synth 3"]


def test_the_octave_of_the_fields_own_keys_makes_no_other_sound(field):
    read()
    field.slots["synth 3"].now["octave"] = -2
    read("synth 3")
    assert "variant_of" not in srv.sounds()["slots"]["synth 3"], "a note over MIDI sounds the same at any octave"


def test_presets_the_human_has_saved_on_the_field_come_along(home, monkeypatch):
    own = {"synth/snapshot/2026-270#01.aif": P.preset_bytes(preset("voltage", "2026-270#01")), "drum/mine/field recording.wav": b"RIFF", "synth/mine/just audio.aif": b"FORM\0\0\0\4AIFF"}
    field = connect(monkeypatch, srv, VirtualField(slots={"synth 3": BOTTOM}, own=own))
    read()
    assert in_library() == ["2026-270#01", "big bottom"]
    read()
    assert field.traffic[1] < 15_000 < 20_000 < field.traffic[0], "they are fetched once"


# --------------------------------------------------------------------------- loading and keeping

def test_a_sound_goes_into_a_slot_and_back(home, field):
    shelve(home, GLASS, VINYL)
    out = srv.load_sounds({"synth 3": "glass", "Drum  1": "vinyl"}, wait=True)["loaded"]
    assert out == {"synth 3": {"now": "glass", "before": "big bottom"}, "drum 1": {"now": "vinyl", "before": "cherry"}}
    assert field.slots["synth 3"].name == "glass" and srv.sounds()["slots"]["drum 1"]["sound"] == "vinyl" and not field.in_file_mode
    srv.load_sounds({place: was["before"] for place, was in out.items()}, wait=True)
    assert field.slots["synth 3"].saved.meta == BOTTOM.meta and field.slots["drum 1"].name == "cherry"


def test_what_the_human_has_turned_is_never_lost(home, field):
    shelve(home, GLASS); read()
    field.slots["synth 3"].now["knobs"] = [111, 222, 3333, 444, 0, 0, 0, 0]                 # at the device: the bridge has not seen it
    before = srv.load_sounds({"synth 3": "glass"}, wait=True)["loaded"]["synth 3"]["before"]
    assert before.startswith("big bottom ") and before in in_library("synth") and field.slots["synth 3"].name == "glass"
    srv.load_sounds({"synth 3": before}, wait=True)
    assert field.slots["synth 3"].now["knobs"] == [111, 222, 3333, 444, 0, 0, 0, 0] and field.slots["synth 3"].name == "big bottom", "also what the screen calls it"


def test_a_shaped_sound_is_kept_and_can_be_loaded_anywhere(field):
    read()
    srv.select_sound("synth", 5); srv.set_parameters({"engine2": 127, "attack": 90, "fx3": 1})
    kept = srv.keep_sound("synth 5", "slow mystic", words="this one, please")
    assert kept["kept"] and kept["sound"] == "slow mystic" and kept["human"] == "this one, please" and field.slots["synth 5"].name == "mystic", "the slot stays as it is"
    assert srv.load_sounds({"synth 1": "slow mystic"}, wait=True)["loaded"]["synth 1"] == {"now": "slow mystic", "before": None}
    assert {**field.slots["synth 1"].now, "name": ""} == {**field.slots["synth 5"].now, "name": ""} and field.slots["synth 1"].saved.meta["knobs"][1] != MYSTIC.meta["knobs"][1]
    again = srv.keep_sound("synth 1", "another name")
    assert not again["kept"] and again["sound"] == "slow mystic" and "just as the library has it" in again["message"]


def test_a_random_roll_can_be_kept(field):
    read(); srv.select_sound("synth", 5)
    srv.randomize_sound()
    rolled = {**field.slots["synth 5"].now}
    srv.keep_sound("synth 5", "lucky")
    srv.revert_sound()
    srv.load_sounds({"synth 5": "lucky"}, wait=True)
    assert {**field.slots["synth 5"].now, "name": ""} == {**rolled, "name": ""}


def test_two_sounds_of_one_name_get_names_of_their_own(home, field):
    assert shelve(home, preset("dna", "murk", knobs=[1] * 8), preset("dna", "Murk", knobs=[4700] * 8), preset("dna", "murk", knobs=[1] * 8)) == ["murk", "Murk 2", "murk"]
    srv.load_sounds({"synth 1": "MURK 2"}, wait=True)
    assert field.slots["synth 1"].saved.meta["knobs"] == [4700] * 8 and field.slots["synth 1"].name == "murk 2"


def test_many_sounds_take_several_visits_and_none_gets_too_long(home, field, monkeypatch):
    monkeypatch.setattr(LB, "VISIT", 1_000_000)
    kits = shelve(home, *(preset("drum", f"kit {i}", start=[i] * 24) for i in range(8)))
    field.slots = {}
    out = srv.load_sounds({f"drum {i}": kit for i, kit in enumerate(kits, 1)}, wait=True)["loaded"]
    assert [v["now"] for v in out.values()] == kits and len(field.traffic) == 5, "two kits a visit, and one to read them back"
    assert max(field.traffic) < 1_000_000


def test_a_preset_the_field_does_not_take_is_reported(home, field):
    shelve(home, preset("cluster", "too far", knobs=[32767, 0, 512, 3, 0, 0, 0, 0]))
    out = srv.load_sounds({"synth 3": "too far"}, wait=True)["loaded"]["synth 3"]
    assert out["wanted"] == "too far" and "as a plain sample" in out["problem"] and out["before"] == "big bottom"
    assert in_library("synth") == ["big bottom", "too far"], "what it made of it does not come into the library"


def test_a_name_that_is_not_there_is_answered_with_the_nearest(home, field):
    shelve(home, GLASS, CHERRY, preset("fm", "cherry"))
    for call, says in ((lambda: srv.load_sounds({"synth 1": "glas"}), "near it: glass"), (lambda: srv.load_sounds({"synth 1": "vinyl"}), "no sound called 'vinyl'"), (lambda: srv.load_sounds({"synth 9": "glass"}), "no sound slot"),
                       (lambda: srv.sounds("cherry"), "say which kind"), (lambda: srv.sounds("synth 7"), "nobody has read yet"), (lambda: srv.load_sounds({}), "at least one")):
        with pytest.raises(ToolError, match=says):
            call()
    assert not field.traffic and srv.sounds("cherry", kind="drum")["engine"] == "drum"


def test_a_kit_that_differs_late_in_its_audio_is_not_lost(home, field):
    """Two recordings of one length may begin alike, with silence for one. Told by its beginning, the second was replaced without a copy."""
    read(); shelve(home, VINYL)
    chunks = dict(CHERRY.chunks)
    ssnd = bytearray(chunks[b"SSND"]); ssnd[300_000:300_400] = b"\x55" * 400
    other = P.PresetFile(CHERRY.form_type, [(name, bytes(ssnd) if name == b"SSND" else body) for name, body in CHERRY.chunks], dict(CHERRY.meta))
    field.take("drum 1", "cherry", P.preset_bytes(other))
    srv.describe_sound("cherry", "dusty")

    def load(name):
        done = srv.load_sounds({"drum 1": name}, wait=True)["loaded"]["drum 1"]
        assert done.get("now") == name, done
        return done["before"]
    before = load("vinyl")
    assert before != "cherry" and "human" not in srv.sounds(before), "what was said of the one does not go for the other"
    assert load(before) == "vinyl" and dict(field.slots["drum 1"].saved.chunks)[b"SSND"] == bytes(ssnd)
    assert load("cherry") == before and load(before) == "cherry", "each is known as itself, though they begin alike"
    field.take("drum 1", "cherry", P.preset_bytes(CHERRY))              # the human loads the first again: only its end tells
    assert load("vinyl") == "cherry" and list(srv.sounds()["set_aside"]) == [before], "it is in the library already"


def test_the_octave_a_sound_stood_at_comes_back_with_it(home, field):
    shelve(home, GLASS); read()
    field.slots["synth 3"].now["octave"] = -2
    before = srv.load_sounds({"synth 3": "glass"}, wait=True)["loaded"]["synth 3"]["before"]
    assert before == "big bottom", "the octave of the Field's own keys makes no other sound"
    srv.load_sounds({"synth 3": before}, wait=True)
    assert field.slots["synth 3"].now["octave"] == -2


def test_of_what_was_set_aside_the_last_few_stay(home, field):
    shelve(home, GLASS); read()
    for n in range(LB.ASIDE + 3):
        field.take("synth 3", "big bottom", P.preset_bytes(BOTTOM)); field.slots["synth 3"].now["knobs"] = [n + 1] * 4 + [0] * 4
        if n == 0:
            read("synth 3"); srv.describe_sound("synth 3", "keep this one")
        srv.load_sounds({"synth 3": "glass"}, wait=True)
    aside = srv.sounds()["set_aside"]
    assert len(aside) == LB.ASIDE + 1 and any("human" in srv.sounds(name) for name in aside), "and what the human has said something of"
    assert len(os.listdir(home + "/library/removed")) == 2 and srv.sounds()["library"]["synth"].keys() == {"big bottom", "glass", "mystic"}
    assert srv.remove_sound(next(name for name in aside if "human" not in srv.sounds(name)))["removed"]


def test_names_are_put_on_the_screen_as_the_field_can_write_them(home, field):
    for i, name in enumerate(("Größer & Lauter!", "x" * 300, "ドラム")):
        shelve(home, preset("fm", name[:40], knobs=[2000 * (i + 1)] * 4 + [0] * 4))
    kept = {place: name for place, name in zip(("synth 1", "synth 2", "synth 4"), srv.sounds()["library"]["synth"])}
    assert all("now" in v for v in srv.load_sounds(kept, wait=True)["loaded"].values())
    assert sorted(field.names) == ["groer lauter", "sound", "x" * 24]


def test_a_slot_that_cannot_be_read_does_not_stop_the_others(home, field):
    shelve(home, GLASS)
    class Odd:
        name = "strange"
        file = staticmethod(lambda: b"FORM\0\0\0\x04AIFF")
    field.slots["synth 5"] = Odd
    checked = srv.soundcheck(["synth 3", "synth 5"], hear=False, wait=True)["checked"]
    assert checked["synth 3"]["measured"] and "no preset the bridge can read" in checked["synth 5"]["hint"]
    assert srv.load_sounds({"synth 5": "glass"}, wait=True)["loaded"]["synth 5"] == {"now": "glass", "before": None}
    assert any("strange" in f for f in os.listdir(home + "/library/removed")), "whatever it was, the human can have it back"


def test_sounds_that_are_in_no_slot_are_listened_to_in_a_borrowed_one(home, field):
    shelve(home, GLASS, preset("voltage", "organ"), VINYL)
    field.slots["synth 8"] = field.slots["synth 5"]
    out = srv.soundcheck(sounds=["glass", "organ", "vinyl"], hear=False, wait=True)["checked"]
    assert list(out) == ["glass", "organ", "vinyl"] and out["glass"]["measured"] and out["glass"]["recording"] and "BD" in out["vinyl"]["roles"]
    assert field.names == ["glass", "organ", "mystic", "vinyl"] and "drum 8" in field.slots, "one after the other, and then its own sound again; an empty slot has none"
    played = len(field.sent("note_on"))
    srv.soundcheck(sounds=["glass"], hear=False, wait=True)
    assert len(field.sent("note_on")) == played and "measured" in srv.sounds(find="glass")["found"]["synth"]["glass"]


def test_a_sample_that_the_field_cuts_off_is_still_that_sound(home, field):
    """A factory sampler sound has 264604 samples, and the Field keeps 264600."""
    frames = SAMPLER_SPAN_FRAMES + 4
    long = preset("sampler", "suitcase")
    sound = (3000 * np.sin(np.arange(frames) / 40)).astype("<i2").tobytes()
    shelve(home, P.PresetFile(long.form_type, [(b"COMM", P.comm_chunk(1, frames, 44100)) if name == b"COMM" else (name, b"\0" * 8 + sound) if name == b"SSND" else (name, body) for name, body in long.chunks], long.meta))
    assert srv.load_sounds({"synth 3": "suitcase"}, wait=True)["loaded"]["synth 3"]["now"] == "suitcase"
    assert P.comm_fields(field.slots["synth 3"].saved)[1] == SAMPLER_SPAN_FRAMES
    srv.load_sounds({"synth 3": "big bottom"}, wait=True)
    assert "set_aside" not in srv.sounds(), "it was not taken for another sound"


def test_a_field_that_takes_no_notice_is_asked_again(home, field):
    field.deaf = 1
    assert srv.keep_sound("synth 3", "x")["kept"]
    field.deaf = 5
    with pytest.raises(ToolError, match="did not open its files.*T4"):
        srv.keep_sound("synth 3", "y")


def test_a_vocoder_is_not_listened_to_without_a_voice(home, field):
    field.slots["synth 4"] = _Slot("wahts up", preset("vocoder", "wahts up"))
    out = srv.soundcheck(["synth 4"], hear=False, wait=True)["checked"]["synth 4"]
    assert "speak_through_vocoder(text, slot=4)" in out["hint"] and not field.sent("note_on")


def test_the_slots_can_be_read_without_a_sound(home, field):
    """The human loads one preset after another for the library, and nobody has time to listen in between."""
    out = srv.soundcheck(["synth"], play=False, wait=True)
    assert out["slots"]["synth 3"]["sound"] == "big bottom" and out["slots"]["synth 1"]["sound"] is None and out["new_in_library"] == ["big bottom", "mystic"]
    field.take("synth 1", "glass", P.preset_bytes(GLASS))
    assert srv.soundcheck(["synth"], play=False, wait=True)["new_in_library"] == ["glass"]
    assert not field.sent("note_on") and not field.sent("program_change"), "nothing was played, and the sound that was on stays on"
    with pytest.raises(ToolError, match="only reads the slots"):
        srv.soundcheck(sounds=["glass"], play=False)


def test_the_slot_that_is_borrowed_can_be_one_that_is_checked(home, field):
    """A kit with a turned knob is known by the first part of its file, and as a sound of its own once it has been set aside."""
    shelve(home, VINYL); read()
    field.take("drum 8", "cherry", P.preset_bytes(CHERRY)); field.slots["drum 8"].now["lfo_active"] = True
    out = srv.soundcheck(["drum 8"], sounds=["vinyl"], hear=False, wait=True)["checked"]
    assert "BD" in out["drum 8"]["roles"] and "BD" in out["vinyl"]["roles"], out
    assert field.slots["drum 8"].name == "cherry" and field.slots["drum 8"].saved.meta["lfo_active"] is True, "with the knob as the human had it"


# --------------------------------------------------------------------------- choosing

def test_a_sound_is_found_by_words(home, field):
    shelve(home, BOTTOM, MYSTIC, GLASS, preset("dimension", "holocene", fx_type="mother", fx_active=True), CHERRY)
    srv.describe_sound("mystic", "pulsing electric piano"); srv.describe_sound("big bottom", "warm, round bass", by_human=False)
    found = lambda words, **kw: [name for sounds in srv.sounds(find=words, **kw)["found"].values() for name in sounds]
    assert found("electric piano") == ["mystic"] and found("warm bass") == ["big bottom"] and found("dimension") == ["glass", "holocene"]
    assert found("dimension mother") == ["holocene", "glass"], "the one with the most of the words first"
    assert found("a sound that is like a warm bass, for the slow parts") == ["big bottom"], "small words find nothing"
    assert found("drum", kind="synth") == [] and "nothing in the library" in srv.sounds(find="xylophone")["hint"]
    assert srv.sounds()["library"]["synth"]["mystic"] == "pulse: pulsing electric piano"


def heard_as(home, name, family, good_for=("lead",), resembles="a synth", character=("clean", "soft"), avoid="", trusted=True):
    """What a model that passed our test said of a sound of the library, as a soundcheck keeps it."""
    session.write_json(HE.results_path(home), {"passed": {HE.SOUND.name: ["ears"]}})
    known = LB.load(home)
    LB.find(known, name)["heard"] = {"at": LB.when(), "model": "ears", "question": HE.SOUND.name, "controls": {"trusted": trusted, "right": 3 if trusted else 1, "scored": 3},
                                     "answer": {"family": family, "resembles": resembles, "character": list(character), "good_for": list(good_for), "write": "", "avoid": avoid}}
    LB.save(home, known)


def test_a_search_puts_what_a_sound_is_before_what_was_measured_of_it(home, field):
    """With two hundred sounds nearly every one has a warm register or a bass among the things to avoid, so a word counts by where it fits."""
    shelve(home, *(preset(engine, name, fx_params=[8000 + i] * 4 + [0] * 4) for i, (engine, name) in enumerate([("sampler", "let tee bee"), ("fm", "drill sgt"), ("fm", "sub bass"), ("dsynth", "chronx"), ("sampler", "scanner")])))
    heard_as(home, "let tee bee", "bass", ["bass"], "808 sub bass", ["dark", "warm"])
    heard_as(home, "drill sgt", "pluck", ["bass", "lead"], "plucked synth horn", ["warm", "buzzy"])
    heard_as(home, "sub bass", "lead", ["lead", "bass"], "pure flute whistle")
    heard_as(home, "chronx", "pad", ["pad", "chords"], "soft flute pad", ["soft", "warm"], avoid="fast bass lines")
    heard_as(home, "scanner", "bass", ["bass"], "formant synth bass", trusted=False)
    found = lambda words: list(srv.sounds(find=words)["found"].get("synth", {}))
    assert found("bass") == ["let tee bee", "drill sgt", "sub bass"], "the bass, then what is good for one; not what a model warned of, nor what the bridge does not believe"
    assert found("warm bass") == ["let tee bee", "drill sgt", "sub bass"], "a warm pad fits less than half as well as the best, and is left out"
    assert found("sub bass") == ["let tee bee", "sub bass", "drill sgt"] and found("pads for chords") == ["chronx"] and found("scanner") == ["scanner"]
    assert found("warm") == ["chronx", "drill sgt", "let tee bee"], "alike, they come by name"
    srv.describe_sound("chronx", "a flute, soft")
    assert found("soft flute") == ["chronx", "sub bass"], "what fits as many of the words stays, however much better the human's own words fit"


def test_a_large_library_is_listed_by_what_its_sounds_are(home, field, monkeypatch):
    """A line for each of two hundred sounds is more than anybody reads: their names by class, and a search for the rest."""
    names = shelve(home, *(preset("dimension", f"tone {i:02d}", fx_params=[8000 + i] * 4 + [0] * 4) for i in range(1, 8)), preset("vocoder", "droid"), CHERRY)
    for name, family in zip(names, ("bass", "bass", "pad", "keys", "pad")):
        heard_as(home, name, family)
    heard_as(home, "tone 06", "lead", trusted=False)
    srv.describe_sound("tone 03", "my favourite pad"); srv.describe_sound("droid", "a robot choir, words clear", by_human=False)
    lines = srv.sounds()["library"]["synth"]
    assert lines["tone 01"].startswith("dimension: bass, clean, soft") and lines["droid"] == "vocoder: a robot choir, words clear", "what an agent noted is better than nothing"
    monkeypatch.setattr(srv, "LISTED", 7)
    out = srv.sounds()
    assert out["library"]["synth"] == {"sounds": 8, "by_what_they_are": {"bass": "tone 01, tone 02", "keys": "tone 04", "pad": "tone 03, tone 05", "not classified": "tone 06, tone 07", "vocoder": "droid"},
                                       "in_the_humans_words": {"tone 03": "my favourite pad"}, "next": out["library"]["synth"]["next"]}
    assert "sounds(find=" in out["library"]["synth"]["next"] and out["library"]["drum"] == {"cherry": "drum: nobody has listened to it yet"}, "kits keep their lines"
    assert list(srv.sounds(find="pad")["found"]["synth"]) == ["tone 03", "tone 05"], "the human's words first"


# --------------------------------------------------------------------------- the folder

def test_files_the_human_puts_renames_or_takes_away(home):
    os.makedirs(home + "/library/synth")
    P.write_preset(home + "/library/synth/other.aiff", MYSTIC)
    assert srv.author_synth_preset("darker", based_on="other", knobs=[0.1] * 4)["made_from"] == "other"
    for name in ("other.aiff", "darker.aif"):
        os.remove(home + "/library/synth/" + name)
    P.write_preset(home + "/library/synth/from a friend.aif", GLASS)
    srv.describe_sound("from a friend", "like wine glasses")
    os.rename(home + "/library/synth/from a friend.aif", home + "/library/synth/wine.aif")
    assert srv.sounds()["library"]["synth"] == {"wine": "dimension: like wine glasses"}, "the words follow the sound"
    os.rename(home + "/library/synth/wine.aif", home + "/wine.aif")
    assert "library" not in srv.sounds() or not srv.sounds()["library"].get("synth")
    os.rename(home + "/wine.aif", home + "/library/synth/wine.aif")
    assert srv.sounds("wine")["human"][0]["text"] == "like wine glasses", "and wait for it"


def test_a_file_that_is_no_preset_is_named_and_does_no_harm(home):
    shelve(home, GLASS)
    for name, data in (("song.aif", b"FORM\0\0\0\4AIFF"), ("half.aif", P.preset_bytes(BOTTOM)[:5000]), ("kit.aif", P.preset_bytes(CHERRY)), ("notes.txt", b"hello")):
        with open(f"{home}/library/synth/{name}", "wb") as f:
            f.write(data)
    out = srv.sounds()
    assert out["library"]["synth"] == {"glass": "dimension: nobody has listened to it yet"}
    assert {k: v[:26] for k, v in out["files_that_cannot_be_read"].items()} == {"synth/song.aif": f"{home}/library/synth/song.aif"[:26], "synth/half.aif": f"{home}/library/synth/half.aif"[:26], "synth/kit.aif": "this is a drum sound: move"}


def test_only_what_the_bridge_has_made_can_be_taken_out(home, field):
    read(); srv.select_sound("synth", 5); srv.set_parameters({"engine1": 1}); srv.keep_sound("synth 5", "try")
    gone = srv.remove_sound("try")
    assert gone["removed"] == "try" and os.path.exists(gone["kept_as"]) and in_library("synth") == ["big bottom", "mystic"]
    with pytest.raises(ToolError, match="not of the bridge's making"):
        srv.remove_sound("mystic")
    srv.set_parameters({"engine1": 2}); srv.keep_sound("synth 5", "try", words="keep that one")
    with pytest.raises(ToolError, match="described by the human"):
        srv.remove_sound("try")


@pytest.mark.parametrize("damage", ['{"cards": []}', '{"cards": {"abc": {}}}', '{"slots": {"synth 1": "x"}}', '{"files": null}', "{", "[]"])
def test_damaged_cards_are_put_aside_and_the_files_read_again(home, damage):
    shelve(home, GLASS)
    with open(home + "/library/cards.json", "w") as f:
        f.write(damage)
    assert srv.sounds()["library"]["synth"] == {"glass": "dimension: nobody has listened to it yet"} and any("cards.json." in f for f in os.listdir(home + "/library"))


def test_two_servers_do_not_undo_each_others_words(home):
    shelve(home, GLASS)
    code = "import sys; from op_bridge import server as srv; [srv.describe_sound('glass', f'{sys.argv[1]} {i}') for i in range(12)]"
    for p in [subprocess.Popen([sys.executable, "-c", code, who], env={**os.environ, "OP_BRIDGE_HOME": home}) for who in "ab"]:
        assert p.wait() == 0
    assert len(srv.sounds("glass")["human"]) == 24


# --------------------------------------------------------------------------- when the Field does not do as it should

def test_a_visit_that_stalls_leaves_the_field_playing(field):
    read()
    field.stalls_at = {"synth/slots/5/mystic.aif"}
    with pytest.raises(ToolError, match="stopped answering"):
        srv.keep_sound("synth 5", "x")
    assert not field.in_file_mode and srv.select_sound("synth", 5)["sound"] == "mystic"


def test_a_field_that_opens_no_session_is_let_go(field):
    field.opens_no_session = True
    with pytest.raises(ToolError, match="opened no file session"):
        srv.keep_sound("synth 5", "x")
    assert not field.in_file_mode, "or it would stay on its connect screen, and the next visit would find the cable taken"


def test_a_slot_whose_sound_cannot_be_put_back_is_named(home, field, monkeypatch):
    read()
    monkeypatch.setattr(field, "take", lambda *a: (_ for _ in ()).throw(srv.mtp.Stalled("the Field stopped answering")))
    with pytest.raises(ToolError, match=r'synth 5 still holds another sound.*load_sounds\(\{"synth 5": "mystic"\}\) puts that back'):
        srv.sound_search("synth 5", "bass", "x", iterations=2, hear=False, wait=True)


def test_a_visit_is_refused_where_it_cannot_end_well(home, field, monkeypatch):
    monkeypatch.setattr(srv.mtp.UsbPipe, "possible", False)
    with pytest.raises(ToolError, match="on a Mac only"):
        srv.keep_sound("synth 3", "x")
    monkeypatch.setattr(srv.mtp.UsbPipe, "possible", True)
    code = "import fcntl, sys, time; f = open(sys.argv[1], 'w'); fcntl.flock(f, fcntl.LOCK_EX); print('held', flush=True); time.sleep(20)"
    other = subprocess.Popen([sys.executable, "-c", code, home + "/.device.lock"], stdout=subprocess.PIPE, text=True)
    try:
        assert other.stdout.readline() == "held\n"
        with pytest.raises(ToolError, match="another op-bridge server"):
            srv.keep_sound("synth 3", "x")
        assert not field.traffic
    finally:
        other.kill()
    assert srv.keep_sound("synth 3", "x")["kept"], "the lock goes with the one who held it"


def test_a_field_that_does_not_come_back_is_for_the_human(field):
    field.gone_for_good = True
    field.stalls_at = {"synth/slots/3/big bottom.aif"}
    with pytest.raises(ToolError, match="(?s)stopped answering.*has not come back.*Do not hold COM"):
        srv.soundcheck(["synth 3"], wait=True)


def test_no_visit_while_the_tape_runs(home, monkeypatch):
    for stereo, says in ((False, "tape is running"), (True, "cannot tell whether.*10CH")):         # a take plays on track 2, and track 1 is selected; in stereo mode only the mix is there
        field = connect(monkeypatch, srv, VirtualField(slots={"synth 3": BOTTOM}, takes={} if stereo else {2: (48, 0.1)}, stereo=stereo))
        with pytest.raises(ToolError, match=says):
            srv.keep_sound("synth 3", "x")
        assert not field.traffic


def test_the_file_mode_can_be_opened_by_hand(home, monkeypatch):
    field = connect(monkeypatch, srv, VirtualField(slots={"synth 3": BOTTOM}, firmware="1.7.0"))
    with pytest.raises(ToolError, match="press T4 without shift"):
        srv.keep_sound("synth 3", "x")
    field.in_file_mode = True
    assert srv.keep_sound("synth 3", "x")["sound"] == "x" and not field.in_file_mode


def test_nothing_is_replaced_before_what_was_there_is_safe(home, field, monkeypatch):
    shelve(home, GLASS); read()
    field.slots["synth 3"].now["knobs"] = [9] * 8
    order = []
    monkeypatch.setattr(P, "write_file", lambda path, data, real=P.write_file: (order.append("kept"), real(path, data))[1])
    monkeypatch.setattr(field, "take", lambda *a, real=field.take: (order.append("replaced"), real(*a))[1])
    srv.load_sounds({"synth 3": "glass"}, wait=True)
    assert order == ["kept", "replaced"]
    assert json.load(open(home + "/library/cards.json"))["slots"]["synth 3"]["key"] == LB.content_key(GLASS)


# --------------------------------------------------------------------------- the real Field

def _knob(block, kind, i, value):
    lo, hi = P.RANGES[block][kind][i]
    return lo + (hi - lo) * value / 127


@needs_field
def test_a_sound_of_the_real_field_is_shaped_kept_loaded_and_put_back(spare_slot):
    """What the bridge turns is in the file it keeps, by the measured ranges; a kept sound comes back into the slot as it was; and the
    Field takes a sound with its knobs at both ends."""
    assert srv.author_synth_preset("opb start", based_on=srv.sounds(f"synth {spare_slot}")["sound"], slot=f"synth {spare_slot}", fx="delay", lfo="tremolo", knobs=[0.4] * 4)["loaded"], "a sound whose knobs are known"
    place, known = f"synth {spare_slot}", LB.load(session.HOME)
    held = LB.card_in(known, place)[0]
    meta = P.read_preset(LB.file_of(session.HOME, held)).meta
    srv.select_sound("synth", spare_slot)
    srv.set_parameters({"engine1": 30, "engine2": 100, "release": 90, "fx1": 10})
    kept = srv.keep_sound(place, "opb kept")
    now = P.read_preset(os.path.join(session.HOME, "library", "synth", "opb kept.aif")).meta
    assert kept["kept"] and now["type"] == meta["type"] and now["knobs"][2:] == meta["knobs"][2:] and now["lfo_params"] == meta["lfo_params"]
    for got, wanted in ((now["knobs"][0], _knob("synth", meta["type"], 0, 30)), (now["knobs"][1], _knob("synth", meta["type"], 1, 100)), (now["fx_params"][0], _knob("fx", meta["fx_type"], 0, 10)),
                        (now["adsr"][3], 64 + (16320 - 64) * 90 / 127)):
        assert abs(got - wanted) < 330, (got, wanted)
    srv.randomize_sound()
    out = srv.author_synth_preset("opb ends", based_on="opb kept", slot=f"synth {spare_slot}", fx="grid", lfo="element", knobs=[0.0, 1.0, 0.0, 1.0], fx_knobs=[1.0, 0.0, 1.0, 0.0], lfo_knobs=[1.0, 0.0, 1.0, 1.0])
    rolled = out["loaded"][place]["before"]
    assert out["loaded"][place]["now"] == "opb ends" and rolled.startswith(held["name"]), "the roll was kept, too: nobody had said that it was not worth it"
    assert srv.load_sounds({place: "opb kept"}, wait=True)["loaded"][place] == {"now": "opb kept", "before": "opb ends"}


@needs_field
def test_the_real_field_names_the_sounds_in_its_slots(field_home):
    eight = [f"synth {n}" for n in range(1, 9)]
    known = srv._read_slots(srv._cfg(), None, eight)
    rows = srv.sounds(kind="synth")["slots"]
    assert all(rows[place]["sound"] for place in eight) and all(os.path.exists(LB.file_of(field_home, LB.card_in(known, place)[0])) for place in eight), rows
    again = LB.load(field_home)["cards"].keys()
    srv._read_slots(srv._cfg(), None, eight)
    assert LB.load(field_home)["cards"].keys() == again, "read twice, a slot is the same sound"
