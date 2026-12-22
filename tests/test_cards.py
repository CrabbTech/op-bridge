"""What the bridge knows about sounds: which one is in which slot, and that words stay with the sound they were said of."""
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from op_bridge import cards as CA, kits as KT, server as srv, session
from tests.conftest import YOURS
from tests.test_preset_authoring import field_file
from tests.virtual_field import VirtualField, connect

MELLOW = {"knobs": [3000, 15000, 1000, 0, 15000, 0, 100, 1500], "adsr": [576, 4160, 17408, 15808, 5120, 7872, 18432, 28005]}


@pytest.fixture
def home(tmp_path, monkeypatch):
    d = tmp_path / "home"; d.mkdir()
    monkeypatch.setenv("OP_BRIDGE_HOME", str(d))
    for module in (session, srv):
        monkeypatch.setattr(module, "HOME", str(d))
    monkeypatch.setattr(srv, "CATALOG", str(d / "engine-catalog.json"))
    return str(d)


def _slots():
    return srv.sounds()["slots"]


def test_all_sixteen_slots_are_in_one_table(home):
    field_file(home, "2026-10-01-100000-disk/synth/user/3", "fm", "big bottom", **MELLOW, fx_type="punch", fx_active=True)
    field_file(home, "2026-10-01-100000-disk/synth/snapshot/growl", "dimension", "growl", original_folder="snapshot")
    table = srv.sounds()
    assert len(table["slots"]) == 16 and table["in_browser"] == ["growl (dimension)"], "a snapshot is in no slot, but the human can load it"
    assert table["slots"]["synth 3"] == {"sound": "big bottom (fm)", "state": "as in the copy of the Field's disk of 2026-10-01", "measured": "nothing yet: soundcheck()", "play_mode": "mono", "effect": "punch"}
    assert "no copy of the Field's disk" in table["slots"]["synth 4"]["state"] and set(srv.sounds("drum")["slots"]) == {f"drum {n}" for n in range(1, 9)}
    one = srv.sounds("synth", 3)
    assert one["effect"]["character"] and one["file"]["play_mode"] == "mono" and srv.sounds(name="BIG bottom")["slot"] == "synth 3"
    assert "no copy" in srv.sounds(name="nobody")["hint"]


def test_words_stay_with_the_sound_when_it_moves(home):
    field_file(home, "2026-10-01-100000-disk/synth/user/3", "fm", "big bottom", **MELLOW)
    row = srv.describe_sound("synth", 3, "mellow bass, not for chords")["synth 3"]
    assert row["human"] == "mellow bass, not for chords"
    srv.describe_sound("synth", 3, "sits well under pads", by_human=False)
    field_file(home, "2026-10-02-100000-disk/synth/user/3", "dimension", "glass pad")
    field_file(home, "2026-10-02-100000-disk/synth/user/6", "fm", "6", **MELLOW)        # the Field calls a file that was copied in by its slot
    slots = _slots()
    assert slots["synth 6"]["sound"] == "big bottom (fm)" and slots["synth 6"]["human"] == "mellow bass, not for chords" and slots["synth 6"]["pilot"] == "sits well under pads"
    assert "human" not in slots["synth 3"] and srv.select_sound.__name__ and srv.sounds("synth", 6)["human"][0]["text"] == "mellow bass, not for chords"


def test_two_sounds_of_one_name_keep_their_own_words(home):
    field_file(home, "2026-10-01-100000-disk/synth/user/1", "digital", "de4d-mall", knobs=[1, 2, 3, 4, 0, 0, 0, 0])
    srv.describe_sound("synth", 1, "best lead")
    field_file(home, "2026-10-02-100000-disk/synth/user/1", "digital", "de4d-mall", knobs=[9, 2, 3, 4, 0, 0, 0, 0])
    row = _slots()["synth 1"]
    assert "human" not in row and row["human_of_another_version"] == "best lead", "somebody turned a knob and saved it: nobody has said anything about that sound"


def test_words_are_refused_until_the_sound_is_certain(home):
    with pytest.raises(ToolError, match="is_now"):
        srv.describe_sound("synth", 2, "airy")
    row = srv.describe_sound("synth", 2, "airy", is_now="Cloud Nine")["synth 2"]
    assert row["sound"].startswith("Cloud Nine") and row["human"] == "airy" and "the human said so" in row["state"]
    field_file(home, "2030-10-02-100000-disk/synth/user/2", "dimension", "cloud nine")
    row = _slots()["synth 2"]
    assert row["sound"] == "cloud nine (dimension)" and row["human"] == "airy", "the disk shows what the human had named"


def test_a_sound_the_human_named_is_found_on_the_disk_by_any_of_its_names(home, monkeypatch):
    """The Field calls a file that was copied into a slot by the slot's number, so the name may only be on an older copy."""
    connect(monkeypatch, srv, VirtualField())
    for n in (1, 2):
        field_file(home, f"2026-10-0{n}-100000-disk/synth/snapshot/de4d-mall", "digital", "de4d-mall", knobs=[n, 2, 3, 4, 0, 0, 0, 0])
    srv.describe_sound("synth", 4, "the warm one", is_now="de4d-mall")
    recording = srv.soundcheck(["synth 4"], wait=True)["checked"]["synth 4"]["recording"]
    assert srv.hear_take(recording)
    field_file(home, "2030-10-04-100000-disk/synth/user/4", "digital", "4", knobs=[2, 2, 3, 4, 0, 0, 0, 0])
    page = srv.sounds("synth", 4)
    assert page["human"][0]["text"] == "the warm one" and page["measured"] and page["recording"] != recording and srv.hear_take(page["recording"]), "its recording has come along"
    srv.describe_sound("synth", 5, "airy", is_now="Cloud Nine")
    field_file(home, "2030-10-05-100000-disk/synth/user/5", "dimension", "5")
    row = _slots()["synth 5"]
    assert row["sound"] == "5 (dimension)" and "Cloud Nine: airy" in row["said_of_the_slot"][0], "nothing says that it is that sound, so the human is asked"
    assert srv.describe_sound("synth", 5, note_fits=True)["synth 5"]["human"] == "Cloud Nine: airy"


def test_words_are_not_put_on_a_guess_among_sounds_of_one_name(home):
    """The owner's Field has three sounds called de4d-mall."""
    for n in (1, 2):
        field_file(home, f"2026-10-01-100000-disk/synth/snapshot/a{n}", "digital", "de4d-mall", knobs=[n] * 8)
    row = srv.describe_sound("synth", 4, "the warm one", is_now="de4d-mall")["synth 4"]
    assert row["human"] == "the warm one" and "engine unknown" in row["sound"] and all("said" not in c for c in CA.load(home)["cards"].values() if c.get("file")), "nobody knows which of the two it is"
    field_file(home, "2030-01-01-100000-disk/synth/user/4", "digital", "de4d-mall", knobs=[2] * 8)
    row = _slots()["synth 4"]
    assert row["sound"] == "de4d-mall (digital)" and row["human"] == "the warm one", "now the disk has shown it"


def test_a_copy_of_the_disk_that_turns_up_late_does_not_act_on_the_present(home):
    field_file(home, "2026-10-05-100000-disk/synth/user/3", "fm", "new name", knobs=[3] * 8)
    srv.describe_sound("synth", 3, "round")
    old = field_file(home, "2026-09-01-100000-disk/synth/user/3", "fm", "older", knobs=[4] * 8)
    os.truncate(old, os.path.getsize(old) // 3)
    field_file(home, "2026-09-01-100000-disk/synth/user/5", "fm", "old name", knobs=[3] * 8)
    row = _slots()["synth 3"]
    assert row["sound"] == "new name (fm)" and "doubt" not in row and row["human"] == "round"


def test_snapshots_stay_in_the_list_whatever_happens_to_the_slots(home, monkeypatch):
    connect(monkeypatch, srv, VirtualField())
    field_file(home, "2026-10-01-100000-disk/synth/snapshot/growl", "dimension", "growl", original_folder="snapshot")
    srv.describe_sound("synth", 2, is_now="Cloud Nine")
    srv.soundcheck(["synth 5"])
    field_file(home, "2030-01-01-100000-installed/synth/user/1", "fm", "new", knobs=[9] * 8)
    assert srv.sounds()["in_browser"] == ["growl (dimension)"]


def test_a_sound_with_turned_knobs_is_not_taken_for_the_saved_one(home, monkeypatch):
    connect(monkeypatch, srv, VirtualField(firmware="1.7.6"))
    field_file(home, "2026-10-01-100000-disk/synth/user/3", "dna", "murk")
    srv.soundcheck(["synth 3"])
    before = CA.load(home)["cards"]
    srv.select_sound("synth", 3)
    srv.set_parameters({"attack": 120, "release": 110})
    heard = srv.soundcheck(["synth 3"])["checked"]["synth 3"]
    assert "attack to 120" in heard["not_kept"] and "revert_sound" in heard["not_kept"] and heard["measured"] and CA.load(home)["cards"] == before
    srv.select_sound("synth", 3)
    fit = srv.validate_score({"tempo": 100, "notes": [{"start": 0, "duration": 1, "pitch": "C4"}]})["fit"]
    assert len(fit) == 1 and "attack to 120" in fit[0], "what was measured is not held against a part any more"
    srv.revert_sound()
    assert srv.soundcheck(["synth 3"])["checked"]["synth 3"]["slot_holds"] == "still murk, known by one note"


@pytest.mark.parametrize("damage", ['{"adopted": []}', '{"cards": []}', '{"notes_by_slot": null}', '{"cards": {"abc": {}}}', '{"slots": {"synth 1": "x"}}', "{", "[]"])
def test_a_damaged_file_of_cards_is_put_aside_and_the_disk_read_again(home, damage):
    field_file(home, "2026-10-01-100000-disk/synth/user/3", "fm", "murk")
    os.makedirs(os.path.join(home, "sounds"))
    with open(CA.path(home), "w") as f:
        f.write(damage)
    assert _slots()["synth 3"]["sound"] == "murk (fm)" and any("damaged" in name for name in os.listdir(os.path.join(home, "sounds")))


def test_a_file_of_cards_from_an_earlier_version_is_no_damaged_one(home):
    field_file(home, "2026-10-01-100000-disk/synth/user/3", "fm", "big bottom")
    srv.describe_sound("synth", 3, "my favourite bass")
    known = json.load(open(CA.path(home)))
    del known["adopted"]["settled"]
    json.dump(known, open(CA.path(home), "w"))
    assert _slots()["synth 3"]["human"] == "my favourite bass" and not [f for f in os.listdir(os.path.dirname(CA.path(home))) if "damaged" in f]


def test_a_folder_nobody_may_write_in_does_not_lock_the_next_call_out(home):
    """The lock file could not be made, and every later call from another thread waited for ever."""
    _slots()
    os.chmod(home, 0o555)
    try:
        assert _slots()
    finally:
        os.chmod(home, 0o755)
    with ThreadPoolExecutor(1) as other:
        assert other.submit(_slots).result(timeout=10)


def test_a_call_that_is_refused_changes_nothing(home, monkeypatch):
    connect(monkeypatch, srv, VirtualField())
    field_file(home, "2026-10-01-100000-disk/synth/user/3", "fm", "big bottom")
    srv.select_sound("synth", 3)
    srv.set_parameters({"attack": 100})
    with pytest.raises(ToolError, match="no older note is waiting"):
        srv.describe_sound("synth", 3, is_now="big bottom", note_fits=True)
    assert _slots()["synth 3"]["turned_by_the_bridge"] == "attack to 100"


def test_one_damaged_kit_map_does_not_hide_the_other_sounds(home, monkeypatch):
    connect(monkeypatch, srv, VirtualField())
    srv.soundcheck(["drum 2"], kit_name="cherry", wait=True)
    path = KT.load_kit_map(home, 2).path
    os.truncate(path, 500)
    assert "soundcheck" in _slots()["drum 2"]["keys"] and srv.soundcheck(["drum 2"], wait=True)["checked"]["drum 2"]["sound"] == "cherry"


def test_two_servers_do_not_undo_each_others_words(home):
    """Every client starts a server of its own."""
    for n in (1, 2):
        field_file(home, f"2026-10-01-100000-disk/synth/user/{n}", "fm", f"sound {n}", knobs=[n] * 8)
    CA.load(home)
    writes = "import sys; from op_bridge import server as s\nfor i in range(25): s.describe_sound('synth', int(sys.argv[1]), f'word {i}')"
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path), "OP_BRIDGE_HOME": home}
    for p in [subprocess.Popen([sys.executable, "-c", writes, n], env=env) for n in "12"]:
        assert p.wait(60) == 0
    assert [len(srv.sounds("synth", n)["human"]) for n in (1, 2)] == [25, 25]


def test_the_newest_word_on_a_slot_counts(home):
    for day, name in ((1, "one"), (2, "two")):
        field_file(home, f"2026-10-0{day}-100000-disk/synth/user/4", "fm", name, knobs=[day] * 8)
    assert _slots()["synth 4"]["sound"] == "two (fm)"
    srv.describe_sound("synth", 4, is_now="one")
    assert _slots()["synth 4"]["sound"] == "one (fm)", "the human has loaded it again since"
    field_file(home, "2030-01-01-100000-installed/synth/user/4", "fm", "three", knobs=[3] * 8)
    field_file(home, "2030-01-01-100000-replaced/synth/4", "fm", "one", knobs=[1] * 8)
    assert _slots()["synth 4"]["sound"] == "three (fm)" and "put there by the bridge" in _slots()["synth 4"]["state"]


def test_a_copy_that_is_still_being_made_is_read_again_when_it_is_whole(home):
    """Somebody asks for the sounds while backup_disk or install_presets is writing."""
    field_file(home, "2026-10-01-100000-disk/synth/user/1", "fm", "one", knobs=[1] * 8)
    second = field_file(home, "2026-10-01-100000-disk/synth/user/2", "fm", "two", knobs=[2] * 8)
    whole = open(second, "rb").read()
    os.truncate(second, len(whole) // 3)
    slots = _slots()
    assert slots["synth 1"]["sound"] == "one (fm)" and "cut short" in slots["synth 2"]["doubt"] and slots["synth 2"].get("sound") is None
    with open(second, "wb") as f:
        f.write(whole)
    field_file(home, "2026-10-01-100000-disk/synth/user/3", "fm", "three", knobs=[3] * 8)
    slots = _slots()
    assert [slots[f"synth {n}"]["sound"] for n in (1, 2, 3)] == ["one (fm)", "two (fm)", "three (fm)"] and "doubt" not in slots["synth 2"]
    assert len(srv.sounds("synth", 1)["file"]) and len(CA.load(home)["cards"]) == 3 and all(len(c["seen"]) == 1 for c in CA.load(home)["cards"].values()), "nothing is counted twice"


def test_two_presets_that_sound_alike_stay_two_sounds(home, monkeypatch):
    """The software Field plays the same tone in every slot, as two versions of a preset may."""
    connect(monkeypatch, srv, VirtualField())
    field_file(home, "2026-10-01-100000-disk/synth/user/1", "dna", "murk", knobs=[1] * 8)
    field_file(home, "2026-10-01-100000-disk/synth/user/3", "dna", "felt", knobs=[2] * 8)
    checked = srv.soundcheck(["synth 1", "synth 3"], wait=True)["checked"]
    assert checked["synth 1"]["slot_holds"] == "its first soundcheck" and checked["synth 3"]["sound"] == "felt (dna)" and "sounds like murk" in checked["synth 3"]["slot_holds"]
    again = srv.soundcheck(["synth 3"])["checked"]["synth 3"]
    assert again["slot_holds"] == "still felt, known by one note" and _slots()["synth 3"]["sound"] == "felt (dna)", "its own card is as near as the other"


def test_a_sound_no_disk_has_shown_is_known_again_in_another_slot(home, monkeypatch):
    connect(monkeypatch, srv, VirtualField())
    first, second = (srv.soundcheck([place])["checked"][place]["slot_holds"] for place in ("synth 1", "synth 2"))
    assert first == "it is a sound the bridge has not met before" and second == "it is the sound heard in synth 1"


def test_what_older_versions_kept_by_slot_is_read_and_left_as_it_is(home):
    field_file(home, "2026-09-27-120000-disk/synth/user/5", "dimension", "growl")
    field_file(home, "2026-12-22-120000-disk/synth/user/5", "pulse", "mystic")
    os.makedirs(os.path.join(home, "sounds"))
    index = {"sounds": {"synth-5-growl": {"kind": "synth", "slot": 5, "engine": "dimension", "name": "growl", "updated": "2026-09-27 14:21:24", "summary": {"attack_ms": 9}}}}
    session.write_json(os.path.join(home, "sounds", "index.json"), index)
    cfg = session.Config(palette={"synth 5": {"description": "a growling bass", "updated": "2026-09-30 15:58"}}); cfg.save()
    before = [open(os.path.join(home, *f), "rb").read() for f in (("sounds", "index.json"), ("config.json",))]
    row = _slots()["synth 5"]
    assert "human" not in row and "a growling bass" in row["said_of_the_slot"][0] and "2026-09-30" in row["said_of_the_slot"][0], "nobody knows which sound that was"
    assert srv.sounds(name="growl")["old_audit"]["summary"] == {"attack_ms": 9} and "old_audit" not in srv.sounds("synth", 5)
    assert before == [open(os.path.join(home, *f), "rb").read() for f in (("sounds", "index.json"), ("config.json",))]
    row = srv.describe_sound("synth", 5, note_fits=True)["synth 5"]
    assert row["human"] == "a growling bass" and "said_of_the_slot" not in row and "said_of_the_slot" not in _slots()["synth 5"], "the human said that it still fits"
    with pytest.raises(ToolError, match="no older note is waiting"):
        srv.describe_sound("synth", 5, note_fits=False)


def test_a_note_the_human_has_answered_for_does_not_come_back(home):
    notes = {"synth 1": "glassy pad. Audition A3 v90: -12 dB", "synth 2": "a kazoo", "synth 3": "round bass"}
    session.Config(palette={place: {"description": text, "updated": "2026-09-30 15:58"} for place, text in notes.items()}).save()
    for n in (1, 2, 3):
        field_file(home, f"2026-10-01-100000-disk/synth/user/{n}", "fm", f"sound {n}", knobs=[n] * 8)
    assert srv.describe_sound("synth", 1, "glassy pad", note_fits=True)["synth 1"]["human"] == "glassy pad", "without what a pilot had added to it"
    assert "human" not in srv.describe_sound("synth", 2, note_fits=False)["synth 2"]
    cfg = session.Config.load(); cfg.mode = "guided"; cfg.save()                      # writes the file that holds the notes anew
    slots = _slots()
    assert [("said_of_the_slot" in slots[f"synth {n}"]) for n in (1, 2, 3)] == [False, False, True] and len(srv.sounds("synth", 1)["human"]) == 1


@pytest.mark.skipif(not os.path.exists(os.path.join(YOURS, "sounds", "index.json")), reason="needs the files of somebody who has used the bridge")
def test_your_own_files_are_all_found_a_place(home):
    for name in ("field-backup", "sounds", "kits"):
        if os.path.isdir(os.path.join(YOURS, name)):
            shutil.copytree(os.path.join(YOURS, name), os.path.join(home, name), ignore=shutil.ignore_patterns("*.wav", "cards.json"))
    shutil.copy2(os.path.join(YOURS, "config.json"), home)
    known = CA.load(home)
    with open(os.path.join(YOURS, "sounds", "index.json")) as f:
        audits = json.load(f)["sounds"]
    sightings = {(c["engine"], s["name"]) for c in known["cards"].values() for s in c["seen"]}
    assert all((a["engine"], a["name"]) in sightings for a in audits.values() if a.get("engine"))
    assert all(CA.card_in(known, place)[0] for place in known["slots"]) and len(json.dumps(srv.sounds())) < 12_000, "the table stays small enough to read every time"
