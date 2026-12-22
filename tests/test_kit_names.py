"""Which key a drum name reaches: the same rule for pattern rows, auditions, kit maps and the endless sequencer, taken from
the map saved for the kit, with the player's own words above the classifier's. Real tool functions, files in a temporary home."""
import json
import os
from concurrent.futures import ThreadPoolExecutor

import pytest

from mcp.server.mcpserver.exceptions import ToolError

from op_bridge import kits as KT, server as srv, session
from tests.test_preset_authoring import field_file
from tests.virtual_field import VirtualField, bell, connect, drum


@pytest.fixture
def home(tmp_path, monkeypatch):
    d = tmp_path / "home"
    d.mkdir()
    monkeypatch.setenv("OP_BRIDGE_HOME", str(d))
    monkeypatch.setattr(session, "HOME", str(d))
    monkeypatch.setattr(srv, "HOME", str(d))
    monkeypatch.setattr(srv, "CATALOG", str(d / "engine-catalog.json"))
    return str(d)


def _kit(home, slot, labels, roles=None, name="a kit"):
    keys = {m: KT.KitKey(midi=m, field_name=KT.field_key_name(m), label=label, source="audio", confidence=0.8) for m, label in labels.items()}
    km = KT.KitMap(kit_name=name, slot=slot, keys=keys, roles=roles or {})
    if roles is None:
        km.set_roles({})
    KT.save_kit_map(home, slot, km)


def _soundcheck(slot, **kw):
    """What a soundcheck says about the kit in a drum slot."""
    return srv.soundcheck([f"drum {slot}"], wait=True, **kw)["checked"][f"drum {slot}"]


def _keys(pattern, kit_map=None, **kw):
    """({row: MIDI note}, where the names came from, the warnings) for a one-bar pattern of four steps."""
    out = srv.compile_drum_pattern({"tempo": 100, "steps_per_bar": 4, **({"kit_map": kit_map} if kit_map else {}), "patterns": {"A": pattern}}, **kw)
    return {row: int(key.split("MIDI ")[1].rstrip(")")) for row, key in out["summary"]["keys"].items()}, out["names_from"], out["summary"]["warnings"]


def test_a_pattern_plays_the_keys_of_the_kit_it_is_for(home):
    _kit(home, 5, {57: "kick", 66: "snare", 70: "closed hat", 71: "open hat"})
    keys, source, warnings = _keys({"BD": "x...", "SN": "..x.", "CH": "x.x.", "OH": "...x"}, kit_slot=5)
    assert keys == {"BD": 57, "SN": 66, "CH": 70, "OH": 71} and "drum slot 5" in source and warnings == []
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


def test_a_kit_picked_for_another_slot_takes_its_map_along(home):
    """The human swaps kits after they were mapped; the names a pattern uses then follow the kit, as a copy of the disk shows it."""
    for slot, name, kick in ((1, "hard spunch", 53), (6, "aeroplane", 60), (2, "some kit", 55)):
        _kit(home, slot, {kick: "kick"}, name=name)
    field_file(home, "2030-01-01-100000-disk/drum/user/1", "drum", "aeroplane"); field_file(home, "2030-01-01-100000-disk/drum/user/2", "drum", "vinyl", octave=1)
    for slot in (4, 6):                             # the aeroplane's file twice more; the vinyl's is another one, by its octave
        field_file(home, f"2030-01-01-100000-disk/drum/user/{slot}", "drum", str(slot))
    keys, source, warnings = _keys({"BD": "x..."}, kit_slot=1)
    assert keys == {"BD": 60} and "'aeroplane'" in source and "in slot 6" in source and warnings == []
    assert _keys({"BD": "x..."}, kit_slot=4)[0] == {"BD": 60}, "a kit is known by its file, also where the Field calls it by its slot"
    here, there = srv.sounds("drum", 1), srv.sounds("drum", 6)
    assert here["sound"] == there["sound"] == "aeroplane" and here["kit"]["map_from"] == source and there["kit"]["map_from"] == "the map saved for drum slot 6 (aeroplane)"
    assert here["kit"]["roles"] == {"BD": 60}
    keys, _, warnings = _keys({"BD": "x..."}, kit_slot=2)
    assert keys == {"BD": 55} and "holds the kit 'vinyl'" in warnings[0] and 'soundcheck(["drum 2"])' in warnings[0], "nobody has mapped that kit: the old map serves, with a warning"
    table = srv.sounds("drum")["slots"]
    assert table["drum 1"]["keys"] == {"BD": "C3"} and 'soundcheck(["drum 2"])' in table["drum 2"]["keys"], "the table names no keys of another kit"
    srv.describe_kit_key(1, "C3", label="thud", by_human=True)
    assert "drum-slot-1-aeroplane" in KT.load_kit_map(home, 1).path and srv.sounds("drum", 1)["kit"]["keys"]["60"]["label"] == "thud"


def test_names_are_refused_while_the_map_is_of_another_kit(home, monkeypatch):
    """A copy of the folder may date every file today: that does not say which kit a map is of."""
    _kit(home, 2, {55: "kick"}, name="some kit")
    field_file(home, "2026-10-01-100000-disk/drum/user/2", "drum", "vinyl")
    os.utime(KT.load_kit_map(home, 2).path)
    doubt = srv.sounds("drum", 2)["doubt"]
    assert "drum slot 2 holds the kit 'vinyl'" in doubt and doubt.endswith('soundcheck(["drum 2"]) makes the right one') and doubt == srv.sounds("drum")["slots"]["drum 2"]["doubt"]
    for names in ({"key": 60, "label": "thud"}, {"others_right": True}):
        with pytest.raises(ToolError, match="onto the wrong kit.*vinyl"):
            srv.describe_kit_key(2, **names)
    connect(monkeypatch, srv, VirtualField())
    _soundcheck(2)
    assert srv.describe_kit_key(2, 60, label="thud")["key"]["label"] == "thud"


def test_a_mapped_kit_is_shown_with_every_key_before_any_copy_of_the_disk_has_shown_it(home):
    _kit(home, 5, {57: "kick", 66: "snare"}, name="hard spunch")
    kit = srv.sounds("drum", 5)["kit"]
    assert kit["map_from"] == "the map saved for drum slot 5 (hard spunch)" and kit["keys"]["66"]["label"] == "snare" and kit["roles"]["SN"] == 66


def test_a_kit_mapped_anew_is_called_what_the_disk_calls_it(home, monkeypatch):
    for slot, name, kick in ((1, "hard spunch", 53), (6, "aeroplane", 60), (2, "some kit", 55)):
        _kit(home, slot, {kick: "kick"}, name=name)
    srv.describe_kit_key(6, 61, label="ping", by_human=True)
    field_file(home, "2030-01-01-100000-disk/drum/user/1", "drum", "aeroplane"); field_file(home, "2030-01-01-100000-disk/drum/user/2", "drum", "vinyl", octave=1)
    connect(monkeypatch, srv, VirtualField())
    out = _soundcheck(1)
    assert out["sound"] == "aeroplane" and "C#3: ping" in out["keys"] and srv.sounds("drum", 1)["kit"]["keys"]["61"]["source"] == "human", "a label by ear belongs to the kit"
    assert "doubt" in srv.sounds("drum", 2) and _soundcheck(2)["sound"] == "vinyl" and "doubt" not in srv.sounds("drum", 2), "nobody had mapped that one"
    assert _soundcheck(1, kit_name="mine")["sound"] == "mine"


def test_the_kit_the_human_names_is_the_kit_in_the_slot_from_then_on(home, monkeypatch):
    field_file(home, "2026-10-01-100000-disk/drum/user/1", "drum", "aeroplane")
    srv.describe_sound("drum", 1, "airy, for the verses")
    connect(monkeypatch, srv, VirtualField())
    assert _soundcheck(1, kit_name="mine")["sound"] == "mine"
    row = srv.describe_sound("drum", 1, "dry and close")["drum 1"]
    assert row["sound"].startswith("mine") and row["human"] == "dry and close" and "doubt" not in row and row["keys"]
    assert [w["text"] for w in srv.sounds("drum", name="aeroplane")["human"]] == ["airy, for the verses"], "nothing said of the new kit lands on the old one"


def test_labels_by_ear_follow_a_kit_to_another_slot_and_back(home, monkeypatch):
    _kit(home, 6, {60: "kick", 61: "perc", 62: "perc"}, name="aeroplane")
    srv.describe_kit_key(6, 61, label="ping", by_human=True)
    field_file(home, "2030-01-01-100000-disk/drum/user/1", "drum", "aeroplane")
    srv.describe_kit_key(1, 62, label="thud", by_human=True)
    field_file(home, "2030-01-02-100000-disk/drum/user/6", "drum", "6"); field_file(home, "2030-01-02-100000-disk/drum/user/1", "drum", "vinyl", octave=1)
    said = lambda: {key["label"] for key in srv.sounds("drum", 6)["kit"]["keys"].values() if key["source"] == "human"}
    assert said() == {"ping", "thud"}, "the slot's own map is older than what was said of the kit since"
    connect(monkeypatch, srv, VirtualField())
    _soundcheck(6)
    assert said() == {"ping", "thud"} and srv.sounds("drum", 6)["kit"]["map_from"] == "the map saved for drum slot 6 (aeroplane)"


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
    km = KT.KitMap(kit_name="a kit", slot=3, keys=keys)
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
        json.dump({"kit_name": name, "slot": slot, "keys": keys, "roles": roles}, f)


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
    connect(monkeypatch, srv, VirtualField())
    folder = os.path.join(session.session_dir("default"), "kits", "drum-5")
    os.makedirs(folder)
    open(os.path.join(folder, "53_F3.wav"), "w").close()        # what a bridge that named keys an octave higher left there
    assert "roles" in _soundcheck(5) and sorted(os.listdir(folder)) == sorted(f"{m}_{KT.field_key_name(m)}.wav" for m in range(53, 77))


def test_mapping_a_kit_again_keeps_what_the_human_said(home, monkeypatch):
    field = connect(monkeypatch, srv, VirtualField())
    assert _soundcheck(5, kit_name=" hard spunch ")["sound"] == "hard spunch"
    srv.describe_kit_key(5, 66, label="cowbell", by_human=True)
    srv.describe_kit_key(5, 70, role="ZAP")
    srv.describe_kit_key(5, 59, description="too loud, keep it under velocity 60", by_human=True)
    srv.describe_kit_key(5, 60, description="works as the off-beat hat")
    again = _soundcheck(5, again=True)
    keys = srv.sounds("drum", 5)["kit"]["keys"]
    assert keys["59"]["notes"].startswith("too loud") and keys["60"]["pilot"].startswith("works as"), "words about a key that nobody has named stay as well"
    assert again["sound"] == "hard spunch" and again["roles"]["ZAP"] == "A#3" and "F#3: cowbell" in again["keys"], "nobody named the kit this time: it is known by its sound"
    assert KT.load_kit_map(home, 5).keys[66].human and KT.load_kit_map(home, 5).keys[66].label == "cowbell"
    assert "cowbell" in _soundcheck(5, kit_name="Hard Spunch")["keys"], "however the name is written"
    field.kit = bell
    other = _soundcheck(5, kit_name="another kit")
    assert other["sound"] == "another kit" and "ZAP" not in other["roles"] and "cowbell" not in other["keys"], "a kit that sounds different starts afresh"


def test_another_kit_in_the_slot_is_noticed_by_how_its_keys_sound(home, monkeypatch):
    """Nobody tells the bridge when the human picks another kit; its key names must not end up on that one. The new one can be
    played at once, whether it gets a name or not."""
    field = connect(monkeypatch, srv, VirtualField())
    _soundcheck(2, kit_name="cherry")
    srv.describe_kit_key(2, "B2", label="tambourine", by_human=True)
    field.kit = bell
    heard = _soundcheck(2)
    assert "not cherry any more" in heard["slot_holds"] and "tambourine" not in heard["keys"] and heard["sound"] == "a kit without a name"
    row = srv.sounds("drum")["slots"]["drum 2"]
    assert row["keys"] == heard["roles"] and "doubt" not in row and row["sound"].startswith("heard in drum 2"), row
    srv.describe_kit_key(2, "B2", label="ping", by_human=True)
    assert "the map saved for drum slot 2" in _keys({"PERC": "x..."}, kit_slot=2)[1] and _soundcheck(2)["slot_holds"] == "still the same kit, known by six keys"
    assert _soundcheck(6)["slot_holds"].endswith("it is the kit heard in drum 2") and srv.sounds("drum", 6)["kit"]["keys"]["59"]["label"] == "ping", "it is known in another slot as well"
    assert _soundcheck(2, kit_name="bells")["sound"] == "bells" and "B2: ping" in _soundcheck(2, again=True)["keys"]
    field.kit = drum
    back = _soundcheck(4)
    assert back["sound"] == "cherry" and back["slot_holds"] == "it is cherry" and "B2: tambourine" in back["keys"], "it is known again in another slot, with its names"


def test_a_kit_that_gets_another_name_stays_the_same_kit(home, monkeypatch):
    connect(monkeypatch, srv, VirtualField())
    _soundcheck(2, kit_name="chery")
    srv.describe_sound("drum", 2, "my favourite kit, dusty")
    srv.describe_kit_key(2, "B2", label="tambourine", by_human=True)
    assert "B2: tambourine" in _soundcheck(2, kit_name="cherry")["keys"]
    row = srv.sounds("drum")["slots"]["drum 2"]
    assert row["sound"].startswith("cherry ") and row["human"] == "my favourite kit, dusty" and _soundcheck(2)["slot_holds"].startswith("still cherry")


@pytest.mark.parametrize("name", ["ドラム", "Ö", "!!!"])
def test_a_kit_may_have_a_name_that_no_file_can_have(home, monkeypatch, name):
    connect(monkeypatch, srv, VirtualField())
    assert _soundcheck(1, kit_name=name)["sound"] == name
    assert srv.describe_kit_key(1, "B2", label="tambourine", by_human=True)["key"]["label"] == "tambourine" and "SH" in srv.sounds("drum")["slots"]["drum 1"]["keys"]


def test_a_map_from_before_does_not_say_which_of_two_namesakes_it_is_of(home, monkeypatch):
    field = connect(monkeypatch, srv, VirtualField())
    field_file(home, "2026-10-01-100000-disk/drum/user/1", "drum", "hard spunch"); field_file(home, "2026-10-01-100000-disk/drum/user/2", "drum", "hard spunch", octave=1)
    _write_old_map(home, 1, "hard spunch", {"53": "kick", "59": "tambourine"}, {"BD": 53})
    assert "several kits called 'hard spunch'" in srv.sounds("drum", 1)["doubt"]
    with pytest.raises(ToolError, match="several kits"):
        srv.describe_kit_key(1, others_right=True)
    _soundcheck(1)
    assert "doubt" not in srv.sounds("drum", 1) and field.sent("note_on")


def test_a_shaker_is_taken_before_a_tambourine(home):
    _kit(home, 5, {53: "kick", 59: "tambourine", 72: "shaker"})
    _kit(home, 6, {53: "kick", 59: "tambourine"}, name="another")
    assert _keys({"SH": "x..."}, kit_slot=5)[0] == {"SH": 72} and _keys({"SH": "x..."}, kit_slot=6)[0] == {"SH": 59}


def test_two_kits_of_one_name_keep_their_own_key_names(home, monkeypatch):
    field = connect(monkeypatch, srv, VirtualField())
    field_file(home, "2026-10-01-100000-disk/drum/user/1", "drum", "hard spunch"); field_file(home, "2026-10-01-100000-disk/drum/user/2", "drum", "hard spunch", octave=1)
    _soundcheck(1)
    srv.describe_kit_key(1, "B2", label="tambourine", by_human=True)
    assert "kit" not in srv.sounds("drum", 2) and 'soundcheck(["drum 2"])' in srv.sounds("drum")["slots"]["drum 2"]["keys"], "its keys are not those of its namesake"
    field.kit = bell
    assert "tambourine" not in _soundcheck(2)["keys"] and "doubt" not in srv.sounds("drum", 2)
    assert srv.sounds("drum", 1)["kit"]["keys"]["59"]["label"] == "tambourine" and len(KT.saved_maps(home)) == 2, "neither map was written over the other"


def test_a_pilots_words_about_a_key_stand_beside_the_humans(home, monkeypatch):
    connect(monkeypatch, srv, VirtualField())
    _soundcheck(2, kit_name="cherry")
    srv.describe_kit_key(2, "B2", label="tambourine", description="bright, for the off-beats", by_human=True)
    srv.describe_kit_key(2, "B2", description="probably a hat")
    key = srv.sounds("drum", 2)["kit"]["keys"]["59"]
    assert (key["label"], key["notes"], key["pilot"]) == ("tambourine", "bright, for the off-beats", "probably a hat")


def test_the_choke_warning_does_not_depend_on_how_the_keys_are_written(home):
    doc = {"tempo": 100, "steps_per_bar": 4, "patterns": {"A": {"OH": "x...", "CH_CHOKE": "x..."}}}
    for choke in ({"OH": "CH_CHOKE"}, {"63": "61"}, {"D#3": "C#3"}):
        assert any("hit together" in w for w in srv.compile_drum_pattern({**doc, "choke": choke}, kit_slot=6)["summary"]["warnings"]), choke
