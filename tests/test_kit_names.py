"""Which key a drum name reaches: the same rule for pattern rows, auditions, kit maps and the endless sequencer, taken from
the map saved for the kit, with the player's own words above the classifier's. Real tool functions, files in a temporary home."""
import json
import os
from concurrent.futures import ThreadPoolExecutor

import pytest

from mcp.server.mcpserver.exceptions import ToolError

from op_bridge import kits as KT, library as LB, presets as P, server as srv, session
from tests.virtual_field import VirtualField, bell, connect, preset


@pytest.fixture
def home(tmp_path, monkeypatch):
    d = tmp_path / "home"
    d.mkdir()
    monkeypatch.setenv("OP_BRIDGE_HOME", str(d))
    monkeypatch.setattr(session, "HOME", str(d))
    monkeypatch.setattr(srv, "HOME", str(d))
    return str(d)


def _in_slot(home, slot, name):
    """Have the bridge know a kit in a drum slot, as if it had read it, and return the key of its card."""
    known = LB.load(home)
    card = LB.add(home, known, P.preset_bytes(preset("drum", name)), name, "the Field")
    known["slots"][f"drum {slot}"] = {"key": card["key"], "at": LB.when(), "octave": 0}
    LB.save(home, known)
    return card["key"]


def _kit(home, slot, labels, roles=None, name="a kit"):
    """A kit in a drum slot that has been read and listened to."""
    keys = {m: KT.KitKey(midi=m, field_name=KT.field_key_name(m), label=label, source="audio", confidence=0.8) for m, label in labels.items()}
    km = KT.KitMap(kit_name=name, slot=slot, keys=keys, roles=roles or {}, sound=_in_slot(home, slot, name))
    if roles is None:
        km.set_roles({})
    KT.save_kit_map(home, slot, km)


def _soundcheck(slot, **kw):
    """What a soundcheck says about the kit in a drum slot."""
    return srv.soundcheck([f"drum {slot}"], wait=True, **kw)["checked"][f"drum {slot}"]


def _playing(monkeypatch, **kits):
    """A Field with kits in its drum slots, named like d2="cherry"."""
    return connect(monkeypatch, srv, VirtualField({f"drum {d[1:]}": preset("drum", name) for d, name in kits.items()}, {"bells": bell}))


def _keys(pattern, kit_map=None, **kw):
    """({row: MIDI note}, where the names came from, the warnings) for a one-bar pattern of four steps."""
    out = srv.compile_drum_pattern({"tempo": 100, "steps_per_bar": 4, **({"kit_map": kit_map} if kit_map else {}), "patterns": {"A": pattern}}, **kw)
    return {row: int(key.split("MIDI ")[1].rstrip(")")) for row, key in out["summary"]["keys"].items()}, out["names_from"], out["summary"]["warnings"]


def test_a_pattern_plays_the_keys_of_the_kit_it_is_for(home):
    _kit(home, 5, {57: "kick", 66: "snare", 70: "closed hat", 71: "open hat"})
    keys, source, warnings = _keys({"BD": "x...", "SN": "..x.", "CH": "x.x.", "OH": "...x"}, kit_slot=5)
    assert keys == {"BD": 57, "SN": 66, "CH": 70, "OH": 71} and source == "the map of a kit, the kit in drum slot 5" and warnings == []
    keys, source, _ = _keys({"BD": "x...", "SN": "..x."}, kit_slot=6)
    assert keys == {"BD": 53, "SN": 55} and "default layout" in source and 'soundcheck(["drum 6"])' in source
    assert "guesses" in _keys({"CB": "x..."}, kit_slot=6)[2][0], "a cowbell key is a guess on a kit nobody mapped"
    srv.set_device_state(mode="drum", drum_slot=5)
    keys, source, _ = _keys({"BD": "x..."})
    assert keys == {"BD": 57} and "last slot the bridge knew about" in source
    assert _keys({"BD": "x..."}, kit_map={"BD": 60}, kit_slot=5)[:2] == ({"BD": 60}, "the document's own kit_map")


def test_what_a_key_is_called_is_what_a_pattern_finds_it_by(home):
    _kit(home, 5, {53: "kick", 60: "closed hat", 66: "perc", 70: "perc", 72: "perc", 73: "perc", 74: "perc"})
    with pytest.raises(ToolError, match="SH"):
        _keys({"SH": "x.x."}, kit_slot=5)
    for key, label in ((66, "crash"), (70, "ride cymbal"), (72, "soft shaker"), (73, "cowbell"), (74, "rimshot")):
        srv.describe_kit_key(5, key, label=label, by_human=True)
    assert _keys({"SH": "x.x.", "cowbell": "..x.", "RS": "x...", "CY": "x...", "ride": "xxxx"}, kit_slot=5)[0] == {"SH": 72, "cowbell": 73, "RS": 74, "CY": 66, "ride": 70}


def test_a_kit_picked_for_another_slot_takes_its_map_along(home, monkeypatch):
    """The human swaps kits after they were mapped: the names a pattern uses follow the kit once the slots have been read."""
    for slot, name, kick in ((1, "hard spunch", 53), (6, "aeroplane", 60), (2, "some kit", 55)):
        _kit(home, slot, {kick: "kick"}, name=name)
    _playing(monkeypatch, d1="aeroplane", d2="vinyl", d6="aeroplane")
    srv._read_slots(srv._cfg(), None, ["drum 1", "drum 2", "drum 6"])
    keys, source, warnings = _keys({"BD": "x..."}, kit_slot=1)
    assert keys == {"BD": 60} and source == "the map of aeroplane, the kit in drum slot 1" and warnings == []
    assert srv.sounds("drum 1")["kit"] == srv.sounds("drum 6")["kit"] and srv.sounds("aeroplane")["in_slots"] == ["drum 1", "drum 6"]
    assert "no map is saved for drum slot 2" in _keys({"BD": "x..."}, kit_slot=2)[1], "nobody has listened to that kit, and the names of another are not lent to it"
    table = srv.sounds(kind="drum")["slots"]
    assert table["drum 1"]["keys"] == {"BD": "C3"} and "keys" not in table["drum 2"] and 'soundcheck(["drum 2"])' in table["drum 2"]["not_heard_yet"]
    srv.describe_kit_key(1, "C3", label="thud", by_human=True)
    assert srv.sounds("drum 6")["kit"]["keys"]["60"]["label"] == "thud", "a name belongs to the kit"
    with pytest.raises(ToolError, match="no kit map saved for drum slot 2"):
        srv.describe_kit_key(2, others_right=True)


def test_a_map_of_a_slot_that_was_never_read_comes_with_a_doubt(home):
    """Which kit the slot holds now is not known then."""
    KT.save_kit_map(home, 2, KT.KitMap(kit_name="some kit", slot=2, keys={55: KT.KitKey(midi=55, field_name="G2", label="kick")}, roles={"BD": 55}))
    keys, _, warnings = _keys({"BD": "x..."}, kit_slot=2)
    assert keys == {"BD": 55} and "nobody has read which kit drum slot 2 holds" in warnings[0]
    with pytest.raises(ToolError, match="onto the wrong kit"):
        srv.describe_kit_key(2, "G2", label="thud")


def test_labels_by_ear_follow_a_kit_through_its_slots_and_names(home, monkeypatch):
    field = _playing(monkeypatch, d6="aeroplane")
    _soundcheck(6)
    srv.describe_kit_key(6, 61, label="ping", by_human=True)
    field.slots = {"drum 1": field.slots["drum 6"], "drum 6": VirtualField({"drum 1": preset("drum", "bells")}).slots["drum 1"]}
    assert "C#3: ping" in _soundcheck(1, again=True)["keys"] and "ping" not in _soundcheck(6)["keys"], "also when it is listened to once more"
    os.rename(home + "/library/drum/aeroplane.aif", home + "/library/drum/plane.aif")
    assert srv.sounds("plane")["kit"]["keys"]["61"]["label"] == "ping" and srv.sounds(kind="drum")["slots"]["drum 1"]["sound"] == "plane"


def test_a_drum_part_of_an_arrangement_plays_the_keys_of_its_slot(home, monkeypatch):
    _kit(home, 5, {57: "kick", 66: "snare"})
    f = connect(monkeypatch, srv, VirtualField())
    song = {"tempo": 170, "order": ["A"], "nodes": {"A": {"type": "section", "bars": 1}, "beat": {
        "type": "part", "sound": {"kind": "drum", "slot": 5}, "clips": {"A": {"pattern": {"steps_per_bar": 4, "patterns": {"A": {"BD": "x...", "SN": "..x."}}}}}}}}
    assert srv.play_arrangement_part(song, "beat")["played"] and [m.note for m in f.sent("note_on")] == [57, 66]


def test_a_name_the_saved_kit_lacks_is_refused_with_what_it_holds(home):
    _kit(home, 5, {57: "kick", 66: "snare"})
    with pytest.raises(ToolError, match="CB") as e:
        _keys({"CB": "x..."}, kit_slot=5)
    assert "A2 kick" in str(e.value) and "F#3 snare" in str(e.value)


def test_key_names_are_the_ones_on_the_fields_screen_everywhere(home, monkeypatch):
    f = connect(monkeypatch, srv, VirtualField())
    assert _keys({"F2": "x...", "E4": ".x..", "63": "..x."}, kit_slot=6)[0] == {"F2": 53, "E4": 76, "63": 63}
    assert _keys({"BD": "x...", "OH": "..x."}, kit_map={"BD": "F2", "OH": "D#3"})[0] == {"BD": 53, "OH": 63}
    srv.audition(["E4"], 0.2, kind="drum", slot=6)
    assert f.sent("note_on")[-1].note == 76
    _kit(home, 6, {53: "kick", 76: "perc"})
    srv.describe_kit_key(6, "E4", label="shaker", by_human=True)
    assert KT.load_kit_map(home, 6).keys[76].label == "shaker"
    with pytest.raises(ToolError, match="F2"):
        _keys({"C2": "x..."}, kit_slot=6)


def test_a_key_marked_avoid_serves_no_role_and_warns_when_named(home):
    _kit(home, 2, {53: "kick", 60: "closed hat", 63: "AVOID - bad hat", 64: "open hat"}, roles={"BD": 53, "CH": 60, "OH": 63})
    km = KT.load_kit_map(home, 2)
    assert km.avoided() == {63: "AVOID - bad hat"} and km.for_patterns()["OH"] == 64, "the open hat moves to a key that can serve"
    keys, _, warnings = _keys({"BD": "x...", "D#3": "..x."}, kit_slot=2)
    assert keys["D#3"] == 63 and any("AVOID" in w for w in warnings)
    srv.set_device_state(mode="drum", drum_slot=2)
    own = _keys({"OH": "x..."}, kit_map={"OH": 63})[2]
    assert "AVOID" in own[0] and "last slot the bridge knew about" in own[0], "a document with its own names may be for another kit"
    srv.describe_kit_key(2, 64, role="OH")
    srv.describe_kit_key(2, 64, label="AVOID - clicks", by_human=True)
    km = KT.load_kit_map(home, 2)
    assert "OH" not in km.roles and km.bound_roles() == {}, "a key marked AVOID loses the role it was given by hand, too"
    with pytest.raises(ToolError, match="AVOID"):
        srv.describe_kit_key(2, 64, role="OH")


def test_a_role_tied_to_a_key_by_name_survives_later_labels(home):
    _kit(home, 3, {53: "kick", 55: "snare", 60: "closed hat", 68: "cymbal"})
    srv.describe_kit_key(3, 68, role="OH")
    srv.describe_kit_key(3, 64, label="open hat", by_human=True)
    km = KT.load_kit_map(home, 3)
    assert km.roles["OH"] == 68 and km.bound_roles() == {"OH": 68} and km.keys[64].label == "open hat"
    srv.describe_kit_key(3, 55, label="cowbell", by_human=True)
    assert "SN" not in KT.load_kit_map(home, 3).roles, "a role worked out from a label follows the label"


def test_a_key_tied_to_one_role_leaves_the_others_to_the_other_keys(home):
    """The factory positions would make F2 the kick, G2 the snare, and the three toms low, middle and high by their pitch."""
    keys = {m: KT.KitKey(midi=m, field_name=KT.field_key_name(m), label=label, source="audio", confidence=0.8, features={"f0_hz": hz, "pitchedness": 1.0})
            for m, label, hz in ((53, "kick", 50), (54, "kick", 60), (55, "snare", 200), (56, "snare", 210), (70, "tom", 90), (71, "tom", 120), (72, "tom", 160), (68, "cymbal", 5000))}
    km = KT.KitMap(kit_name="a kit", slot=3, keys=keys, sound=_in_slot(home, 3, "a kit"))
    km.set_roles({})
    assert {r: km.roles[r] for r in ("BD", "BD2", "SN", "SN2", "TOM_LOW", "TOM_MID", "TOM_HIGH")} == {"BD": 53, "BD2": 54, "SN": 55, "SN2": 56, "TOM_LOW": 70, "TOM_MID": 71, "TOM_HIGH": 72}
    KT.save_kit_map(home, 3, km)
    for role, key in (("kick", 54), ("SN", 56), ("low tom", 72), ("ride", 68)):
        srv.describe_kit_key(3, key, role=role)
    keys = _keys({r: "x..." for r in ("BD", "BD2", "SN", "SN2", "LT", "MT", "HT", "CY")}, kit_slot=3)[0]
    assert keys == {"BD": 54, "BD2": 53, "SN": 56, "SN2": 55, "LT": 72, "MT": 70, "HT": 71, "CY": 68}, "a key serves twice only when no other can"


def _write_old_map(home, slot, name, keys, roles):
    """A map as the bridge wrote it before it recorded which roles were tied to a key by name."""
    os.makedirs(KT.kits_dir(home), exist_ok=True)
    with open(KT.kit_map_path(home, slot, name), "w") as f:
        json.dump({"kit_name": name, "slot": slot, "keys": keys, "roles": roles, "sound": _in_slot(home, slot, name)}, f)


def test_an_old_file_shows_which_roles_were_tied_by_hand(home):
    keys = {"53": "kick", "60": "closed hat", "64": "open hat", "68": "cymbal"}
    km = KT.KitMap.from_dict({"slot": 4, "keys": keys, "roles": {"BD": 53, "CH": 60, "OH": 68, "SN": 64}})
    assert km.bound_roles() == {}, "a cymbal is no open hat and an open hat is no snare: those roles are left over from older labels"
    assert km.roles["OH"] == 64 and "SN" not in km.roles
    assert KT.KitMap.from_dict({"keys": keys, "roles": {"BD": 53, "ZAP": 68}}).bound_roles() == {"ZAP": 68}, "no label gives ZAP, so somebody did"


def test_roles_of_an_old_file_go_on_following_its_labels(home):
    audio = {"confidence": 0.8, "source": "audio"}
    keys = {"53": {"label": "kick", **audio}, "55": {"label": "snare", **audio}, "60": {"label": "closed hat", "source": "human"},
            "62": {"label": "closed hat", **audio}, "64": {"label": "closed hat", **audio}}
    _write_old_map(home, 3, "old kit", keys, {"BD": 53, "SN": 55, "CH": 60, "OH": 62, "ZAP": 64})
    assert _keys({"CH2": "x..."}, kit_slot=3)[0] == {"CH2": 64}, "names that came later are there as well"
    srv.describe_kit_key(3, 55, label="cowbell")            # the model's label, which is merged with the human's in the file
    km = KT.load_kit_map(home, 3)
    assert km.bound_roles() == {"ZAP": 64} and km.keys[60].human
    assert "SN" not in km.roles, "the snare's key is now a cowbell"
    srv.describe_kit_key(3, 57, label="snare", by_human=True)
    assert KT.load_kit_map(home, 3).roles["SN"] == 57


def test_another_word_for_a_role_reaches_the_key_it_was_tied_to(home):
    _kit(home, 5, {53: "kick", 57: "kick", 64: "tom", 70: "tom"})
    srv.describe_kit_key(5, 57, role="kick")
    srv.describe_kit_key(5, 70, role="LT")
    assert _keys({"BD": "x...", "low tom": ".x.."}, kit_slot=5)[0] == {"BD": 57, "low tom": 70}
    _write_old_map(home, 6, "k", {"53": "kick", "64": "tom", "70": "perc"}, {"BD": 53, "LT": 70})
    assert _keys({"low tom": ".x.."}, kit_slot=6)[0] == {"low tom": 70}


def test_the_only_kick_goes_on_playing_BD_whatever_else_it_is_tied_to(home):
    _kit(home, 3, {53: "kick", 55: "snare", 60: "closed hat"})
    for key, role in ((53, "BD2"), (55, "SN2")):
        srv.describe_kit_key(3, key, role=role)
    roles = KT.load_kit_map(home, 3).roles
    assert (roles["BD"], roles["BD2"], roles["SN"], roles["SN2"]) == (53, 53, 55, 55)


def test_a_key_tied_to_one_role_serves_another_only_when_it_must(home):
    _kit(home, 5, {53: "kick", 57: "closed hat", 60: "closed hat"})
    srv.describe_kit_key(5, 60, role="ZAP")
    assert _keys({"ZAP": "x...", "CH": ".x.."}, kit_slot=5)[0] == {"ZAP": 60, "CH": 57}
    srv.describe_kit_key(5, 53, role="THUD")
    assert _keys({"THUD": "x...", "BD": ".x.."}, kit_slot=5)[0] == {"THUD": 53, "BD": 53}, "the only kick there is"


def test_labels_given_while_the_kit_is_mapped_again_are_all_kept(home):
    _kit(home, 5, {m: "perc" for m in range(53, 77)})
    mapped = KT.load_kit_map(home, 5)
    with ThreadPoolExecutor(8) as calls:
        both = [calls.submit(*call, **more) for m in range(53, 77) for call, more in (((KT.save_kit_map, home, 5, mapped), {}), ((srv.describe_kit_key, 5, m), {"label": f"mine {m}", "by_human": True}),
                                                                                      ((KT.save_kit_map, home, 5, mapped), {}))]
    assert all(c.result() for c in both)
    assert {m: k.label for m, k in KT.load_kit_map(home, 5).keys.items()} == {m: f"mine {m}" for m in range(53, 77)}


def test_a_new_mapping_leaves_no_clip_of_the_last_one(home, monkeypatch):
    _playing(monkeypatch, d5="cherry")
    folder = os.path.join(session.session_dir("default"), "kits", "drum-5")
    os.makedirs(folder)
    open(os.path.join(folder, "53_F3.wav"), "w").close()        # what a bridge that named keys an octave higher left there
    assert "roles" in _soundcheck(5) and sorted(os.listdir(folder)) == sorted(f"{m}_{KT.field_key_name(m)}.wav" for m in range(53, 77))


def test_mapping_a_kit_again_keeps_what_the_human_said(home, monkeypatch):
    _playing(monkeypatch, d5="hard spunch")
    _soundcheck(5)
    srv.describe_kit_key(5, 66, label="cowbell", by_human=True)
    srv.describe_kit_key(5, 70, role="ZAP")
    srv.describe_kit_key(5, 59, description="too loud, keep it under velocity 60", by_human=True)
    srv.describe_kit_key(5, 60, description="works as the off-beat hat")
    again = _soundcheck(5, again=True)
    keys = srv.sounds("drum 5")["kit"]["keys"]
    assert keys["59"]["notes"].startswith("too loud") and keys["60"]["agents_noted"].startswith("works as"), "words about a key that nobody has named stay as well"
    assert again["roles"]["ZAP"] == "A#3" and "F#3: cowbell" in again["keys"] and KT.load_kit_map(home, 5).keys[66].human


@pytest.mark.parametrize("name", ["ドラム", "Ö", "a/b: c"])
def test_a_kit_may_have_a_name_that_is_hard_on_file_names(home, monkeypatch, name):
    _playing(monkeypatch, d1=name.replace("/", "-"))
    assert _soundcheck(1)["sound"] == name.replace("/", "-").replace(":", "-") + "" and name.replace("/", "-").replace(":", "-") + ".aif" in os.listdir(home + "/library/drum")
    assert srv.describe_kit_key(1, "B2", label="tambourine", by_human=True)["key"]["label"] == "tambourine" and "SH" in srv.sounds(kind="drum")["slots"]["drum 1"]["keys"]


def test_a_shaker_is_taken_before_a_tambourine(home):
    _kit(home, 5, {53: "kick", 59: "tambourine", 72: "shaker"})
    _kit(home, 6, {53: "kick", 59: "tambourine"}, name="another")
    assert _keys({"SH": "x..."}, kit_slot=5)[0] == {"SH": 72} and _keys({"SH": "x..."}, kit_slot=6)[0] == {"SH": 59}


def test_two_kits_of_one_name_keep_their_own_key_names(home, monkeypatch):
    field = connect(monkeypatch, srv, VirtualField({"drum 1": preset("drum", "hard spunch"), "drum 2": preset("drum", "hard spunch", start=[7] * 24, original_folder=None, stereo=False)}))
    _soundcheck(1)
    srv.describe_kit_key(1, "B2", label="tambourine", by_human=True)
    field.kit = bell
    _soundcheck(2)
    assert [srv.sounds(kind="drum")["slots"][f"drum {n}"]["sound"] for n in (1, 2)] == ["hard spunch", "hard spunch"] and srv.sounds("drum 2")["variant_of"] == "hard spunch"
    assert srv.keep_sound("drum 2", "soft spunch")["sound"] == "soft spunch"
    assert "tambourine" not in _soundcheck(2, again=True)["keys"] and srv.sounds("drum 1")["kit"]["keys"]["59"]["label"] == "tambourine", "neither map was written over the other"


def test_a_pilots_words_about_a_key_stand_beside_the_humans(home, monkeypatch):
    _playing(monkeypatch, d2="cherry")
    _soundcheck(2)
    srv.describe_kit_key(2, "B2", label="tambourine", description="bright, for the off-beats", by_human=True)
    srv.describe_kit_key(2, "B2", description="probably a hat")
    key = srv.sounds("drum 2")["kit"]["keys"]["59"]
    assert (key["label"], key["notes"], key["agents_noted"]) == ("tambourine", "bright, for the off-beats", "probably a hat")


def test_the_choke_warning_does_not_depend_on_how_the_keys_are_written(home):
    doc = {"tempo": 100, "steps_per_bar": 4, "patterns": {"A": {"OH": "x...", "CH_CHOKE": "x..."}}}
    for choke in ({"OH": "CH_CHOKE"}, {"63": "61"}, {"D#3": "C#3"}):
        assert any("hit together" in w for w in srv.compile_drum_pattern({**doc, "choke": choke}, kit_slot=6)["summary"]["warnings"]), choke
