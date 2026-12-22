"""Authoring and installing presets, end to end on files: a temporary home holds copies of a "Field's disk" written in the
Field's own layout, the real tools learn from them, compose, and install onto a folder that stands in for the mounted disk."""
import os
import shutil

import numpy as np
import pytest
import soundfile as sf
from mcp.server.mcpserver.exceptions import ToolError

from op_bridge import authoring as AU, presets as P, server as srv, session
from op_bridge.session import Config

NEUTRAL = [8000] * 8        # what the Field writes for an effect nobody has touched


@pytest.fixture
def home(tmp_path, monkeypatch):
    d = tmp_path / "home"; d.mkdir()
    monkeypatch.setenv("OP_BRIDGE_HOME", str(d))
    monkeypatch.setattr(session, "HOME", str(d)); monkeypatch.setattr(srv, "HOME", str(d))
    monkeypatch.setattr(srv, "CATALOG", str(d / "engine-catalog.json"))
    monkeypatch.setattr(P, "find_field_volume", lambda: None)
    return str(d)


def field_file(home, where, engine, name, **meta):
    """One preset file as the Field writes it, at field-backup/<where>.aif. A factory preset unless original_folder says otherwise."""
    pf = P.silent_template()
    pf.meta.update({"type": engine, "name": name, "original_folder": engine, "fx_type": "delay", "fx_params": NEUTRAL, "fx_active": False,
                    "lfo_type": "tremolo", "lfo_params": [16000, 0, 0, 16000, 0, 0, 0, 0], "lfo_active": False,
                    "adsr": [64, 10746, 32767, 4000, 2048, 64, 18432, 18021], **meta})
    pf.meta = {k: v for k, v in pf.meta.items() if v is not None}
    path = os.path.join(home, "field-backup", where + ".aif")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return P.write_preset(path, pf)


@pytest.fixture
def disk(home):
    """Two copies of a disk and what an install replaced: five dimension presets, one dna, and one the bridge installed itself."""
    a, b, c = "2026-10-01-100000-disk", "2026-10-02-100000-replaced", "2026-10-03-100000-disk"
    field_file(home, f"{a}/synth/user/1", "dimension", "holocene", knobs=[10000, 20000, 4096, 9000, 0, 0, 0, 0], mtime=1411622000.0)
    field_file(home, f"{a}/synth/user/2", "dna", "chord tilt", knobs=[4301, 5200, 0, 0, 0, 0, 0, 0], adsr=[320, 16320, 0, 11712, 14336, 6432, 4000, 9829],
               fx_type="spring", fx_params=[1816, 16448, 0, 32767, 0, 0, 0, 0], lfo_type="value", lfo_params=[9728, 2592, 11264, 1024, 0, 0, 0, 0])
    for i, first in enumerate((12000, 14000, 16000), 3):
        field_file(home, f"{a}/synth/user/{i}", "dimension", f"dim {i}", knobs=[first, 20000, 4096 * i, 9000, 0, 0, 0, 0], mtime=1411623000.0 + i)
    field_file(home, f"{b}/synth/1", "dimension", "mine", knobs=[2000, 20000, 4096, 9000, 0, 0, 0, 0], original_folder=None, mtime=1790000000.0,
               fx_type="mother", fx_params=[22115, 0, 8152, 11263, 0, 0, 0, 0], fx_active=True,
               lfo_params=[24158, 1420, 4991, 4815, 0, 0, 0, 0], lfo_active=True)
    field_file(home, f"{c}/synth/snapshot/mine", "dimension", "mine", knobs=[2500, 20000, 4096, 9000, 0, 0, 0, 0], original_folder=None, mtime=1791000000.0)
    field_file(home, f"{c}/synth/user/1", "dimension", "holocene", knobs=[10000, 20000, 4096, 9000, 0, 0, 0, 0], mtime=1411622000.0,
               fx_params=[9216, 32767, 1623, 6658, 0, 0, 0, 0], fx_active=True)
    field_file(home, "2026-10-04-100000-installed/synth/user/7", "dimension", "ours", knobs=[32000, 32000, 32000, 32000, 0, 0, 0, 0])
    return home


def staged(home, slot):
    return P.read_preset(os.path.join(home, "staging", "synth", f"{slot}.aif")).meta


# --------------------------------------------------------------------------- learning

def test_every_distinct_preset_is_learned_once_from_every_copy(disk):
    first = srv.learn_engines()
    assert first["presets_read"] == 8 and first["synth_engines"] == ["dimension", "dna"] and first["fx"] == ["delay", "mother", "spring"]
    examples = P.catalog_examples(srv.CATALOG, "synth", "dimension")
    assert [e["name"] for e in examples] == ["holocene", "dim 3", "dim 4", "dim 5", "mine", "mine"], "all six kept, the second holocene is the same sound"
    assert srv.learn_engines()["new_examples"] == 0, "learning again adds nothing"
    delays = P.catalog_examples(srv.CATALOG, "fx", "delay")
    assert [(e["params"][0], e["active"]) for e in delays] == [(8000, False), (9216, True)]
    seen = srv.list_engines()["from_this_field"]
    assert seen["synth"]["dimension"] == ["dim 3", "dim 4", "dim 5", "holocene", "mine"] and seen["lfo"] == ["tremolo", "value"]


def test_a_damaged_copy_or_catalog_is_reported_and_costs_nothing_else(disk):
    path = os.path.join(disk, "field-backup", "2026-10-01-100000-disk", "synth", "user", "3.aif")
    data = open(path, "rb").read()
    open(path, "wb").write(data[:len(data) // 3])       # its settings come first and are still whole
    out = srv.learn_engines()
    assert out["presets_read"] == 7 and len(out["unreadable"]) == 1 and "3.aif: the file is cut short" in out["unreadable"][0]
    slots = srv.sounds("synth")["slots"]
    assert slots["synth 1"]["sound"] == "holocene (dimension)" and "sound" not in slots["synth 3"] and "sound" not in slots["synth 8"]
    with pytest.raises(ToolError, match="cut short"):
        srv.restore_slot("synth", 3)
    assert srv.list_staged_presets() == []
    open(srv.CATALOG, "w").write('{"synth": {"dimen')
    assert srv.learn_engines()["presets_read"] == 7
    assert any(f.startswith("engine-catalog.json.damaged-") for f in os.listdir(disk)), "what the damaged catalog still held is kept"


def test_the_table_of_sounds_says_that_the_copy_of_a_slot_is_damaged(home):
    path = field_file(home, "2026-10-01-100000-disk/synth/user/3", "dimension", "growl")
    os.truncate(path, os.path.getsize(path) // 3)
    assert "cut short" in str(srv.sounds("synth")["slots"]["synth 3"])


# --------------------------------------------------------------------------- composing

def test_a_preset_starts_from_the_factory_one_and_moves_within_what_the_field_has_written(disk):
    srv.learn_engines()
    out = srv.author_synth_preset(4, "dimension", "Wide Pad", knobs=[1.0, 0.9, 0.5, None], adsr=[None, None, 0.5])
    m = staged(disk, 4)
    assert out["sources"]["engine_from"].startswith("holocene (") and "original_folder" not in m and m["name"] == "wide pad"
    assert m["knobs"][:4] == [16000, 20000, 12288, 9000], "encoder 1 reaches the highest value seen, 2 has only one, 3 is half way, 4 was left alone"
    assert out["sources"]["knobs_applied_within_observed_range"] == [1, 3] and out["sources"]["knobs_kept_from_example"] == [2]
    assert "learn_engines" in out["sources"]["hint"] and out["sources"]["other_examples"] == ["dim 3", "dim 4", "dim 5", "mine"]
    assert m["adsr"][:4] == [64, 10746, 16384, 4000] and m["adsr"][4:] == [2048, 64, 18432, 18021]
    assert m["fx_active"] is False and m["lfo_active"] is False, "nothing was asked of the effect or the LFO, so they stay as the preset had them"
    srv.author_synth_preset(5, "dimension", "again", based_on="mine")
    assert staged(disk, 5)["knobs"][0] == 2500, "the newest preset of that name"
    with pytest.raises(ToolError, match="no dimension preset called 'nope'.*holocene"):
        srv.author_synth_preset(5, "dimension", "x", based_on="nope")
    with pytest.raises(ToolError, match="'cluster' has not been seen.*dimension.*learn_engines"):
        srv.author_synth_preset(5, "cluster", "x")


def test_two_snapshots_open_an_engine_to_its_whole_range(disk):
    srv.learn_engines()
    out = srv.author_synth_preset(6, "dna", "before", knobs=[0.5, 0.5, 0.5, 0.5])
    assert out["sources"]["knobs_kept_from_example"] == [1, 2, 3, 4] and "human_steps teach_engine" in out["sources"]["hint"]
    assert "hold the sound key for two seconds" in srv.human_steps("teach_engine")
    for name, end in (("2026-10-05-0901", 0), ("2026-10-05-0902", 32767)):
        field_file(disk, f"2026-10-05-100000-disk/synth/snapshot/{name}", "dna", "chord tilt", knobs=[end] * 4 + [0] * 4, original_folder="snapshot", mtime=1792000000.0)
    assert srv.learn_engines()["new_examples"] == 2
    out = srv.author_synth_preset(6, "dna", "after", knobs=[0.0, 0.5, 1.0, None])
    assert staged(disk, 6)["knobs"][:4] == [0, 16384, 32767, 0] and "hint" not in out["sources"]
    assert out["sources"]["engine_from"].startswith("chord tilt (2026-10-01"), "the snapshots widen the range; the sound still starts from the factory preset"


def test_effects_and_lfos_take_values_somebody_set_up(disk):
    srv.learn_engines()
    out = srv.author_synth_preset(1, "dna", "echo", fx="delay", lfo="tremolo")
    m = staged(disk, 1)
    assert m["fx_params"][:4] == [9216, 32767, 1623, 6658] and m["fx_active"] is True, "not the untouched 8000s"
    assert m["lfo_params"][:4] == [24158, 1420, 4991, 4815] and m["lfo_active"] is True, "not the one with its amounts at zero"
    assert out["sources"]["fx_from"] == "holocene" and out["sources"]["lfo_from"] == "mine" and "lfo_hint" not in out["sources"]
    out = srv.author_synth_preset(1, "dna", "keep", fx="spring", lfo="value", fx_active=False, fx_knobs=[0.2, 0.4])
    m = staged(disk, 1)
    assert m["fx_params"][:4] == [1816, 16448, 0, 32767] and "fx_from" not in out["sources"], "the preset's own spring is kept"
    assert m["fx_active"] is False and m["lfo_active"] is True and out["sources"]["fx_knobs_kept"] == [1, 2]
    srv.author_synth_preset(1, "dna", "half", fx="delay", fx_knobs=[None, 0.5], lfo="tremolo", lfo_knobs=[None, 0.0, 0.0])
    m = staged(disk, 1)
    assert m["fx_params"][:2] == [9216, 20384] and m["lfo_params"][:4] == [24158, 0, 0, 4815]
    assert "lfo2 (pitch amount) or lfo3 (volume level)" in srv.author_synth_preset(1, "dna", "still", lfo="tremolo", lfo_knobs=[None, 0.0, 0.0])["sources"]["lfo_hint"]
    with pytest.raises(ToolError, match="no file from this Field uses the LFO 'midi'"):
        srv.author_synth_preset(1, "dna", "x", lfo="midi")
    with pytest.raises(ToolError, match="unknown effect 'reverb'"):
        srv.author_synth_preset(1, "dna", "x", fx="reverb")


def test_play_mode_and_glide_reach_the_file(disk, tmp_path):
    srv.learn_engines()
    voice = P.Voice(play_mode="mono", portamento=1.0, bend_range=0.0)
    out = srv.author_synth_preset(2, "dimension", "bass", voice=voice)
    assert staged(disk, 2)["adsr"][4:] == [5120, 6432, 4000, 18021] and any("mono" in u for u in out["sources"]["unverified"])
    wav = str(tmp_path / "s.wav"); sf.write(wav, 0.5 * np.sin(np.arange(22050) * 0.06).astype(np.float32), 44100)
    out = srv.author_sampler_preset(3, wav, "lead", voice=P.Voice(play_mode="unison"), fx="delay", loop=False)
    m = staged(disk, 3)
    assert m["adsr"][4] == 14336 and m["fx_params"][:4] == [9216, 32767, 1623, 6658] and len(out["derived"]["unverified"]) == 2
    with pytest.raises(ValueError):
        P.Voice(play_mode="duo")


# --------------------------------------------------------------------------- installing

@pytest.fixture
def mounted(disk, tmp_path, monkeypatch):
    """The Field in disk mode: a folder with its sixteen slots, which goes away when it is ejected."""
    vol = tmp_path / "OP-1"
    for kind in ("synth", "drum"):
        os.makedirs(vol / kind / "user")
    shutil.copy(os.path.join(disk, "field-backup", "2026-10-03-100000-disk", "synth", "user", "1.aif"), vol / "synth" / "user" / "4.aif")
    monkeypatch.setattr(P, "find_field_volume", lambda: str(vol))
    monkeypatch.setattr(P, "eject_volume", lambda volume: True)
    monkeypatch.setattr(srv, "find_midi_output", lambda: "OP-1 field"); monkeypatch.setattr(srv, "find_audio_input", lambda: {"name": "OP-1 field", "inputs": 10})
    return str(vol)


def test_a_copy_cut_short_never_reaches_the_slot(disk, mounted, monkeypatch):
    srv.learn_engines()
    path = srv.author_synth_preset(4, "dimension", "wide pad")["staged"]
    slot = os.path.join(mounted, "synth", "user", "4.aif")
    before, want = open(slot, "rb").read(), open(path, "rb").read()
    whole = shutil.copyfileobj
    monkeypatch.setattr(shutil, "copyfileobj", lambda fi, fo, n=0: fo.write(fi.read()[:len(want) // 3]))
    out = srv.install_presets(wait=True)
    assert out["installed"] == [] and "differs from the staged file" in out["failed"][0]["error"] and out["ejected"] is False
    assert open(slot, "rb").read() == before and os.path.exists(path), "the old sound is still there and the staged file waits for a retry"
    assert os.listdir(os.path.dirname(slot)) == ["4.aif"], "no half file is left beside it"
    monkeypatch.setattr(shutil, "copyfileobj", whole)
    out = srv.install_presets(wait=True)
    assert [(i["slot"], i["name"]) for i in out["installed"]] == [(4, "wide pad")] and out["failed"] == [] and out["ejected"] is True
    assert open(slot, "rb").read() == want and not os.path.exists(path)
    assert open(os.path.join(out["backup_of_replaced"], "synth", "4.aif"), "rb").read() == before


def test_a_damaged_staged_file_is_shown_and_blocks_the_install(disk, mounted):
    srv.learn_engines()
    good = srv.author_synth_preset(1, "dna", "fine")["staged"]
    bad = srv.author_synth_preset(2, "dna", "broken")["staged"]
    data = open(bad, "rb").read(); open(bad, "wb").write(data[:-5000])
    assert [("error" in e, e.get("name")) for e in srv.list_staged_presets()] == [(False, "fine"), (True, None)]
    out = srv.install_presets(wait=True)
    assert out["installed"] == [] and [f["slot"] for f in out["failed"]] == [2] and "cut short" in out["failed"][0]["problems"][0]
    assert os.path.exists(good) and os.listdir(os.path.join(mounted, "synth", "user")) == ["4.aif"], "nothing was copied"
    srv.discard_staged("synth", 2)
    assert [i["name"] for i in srv.install_presets(wait=True)["installed"]] == ["fine"]


def test_a_file_unlike_the_fields_own_blocks_the_install_whatever_its_engine(disk, mounted):
    good = srv.author_synth_preset(1, "dna", "fine")["staged"]
    pf = P.read_preset(good)
    for wrong, words in (({"octave": 40}, "octave 40"), ({"knobs": [10 ** 6] * 8}, "knobs must be 8 integers"), ({"adsr": [-5] * 3}, "adsr must be 8 integers from 0"),
                         ({"fx_type": "bogus"}, "fx_type 'bogus' unknown"), ({"name": "THIS NAME IS FAR TOO LONG"}, "longer than 12"), ({"synth_version": 9}, "synth_version 9")):
        P.write_preset(os.path.join(os.path.dirname(good), "2.aif"), P.PresetFile(pf.form_type, list(pf.chunks), {**pf.meta, **wrong}))
        out = srv.install_presets(wait=True)
        assert out["installed"] == [] and [f["slot"] for f in out["failed"]] == [2] and any(words in p for p in out["failed"][0]["problems"]), (wrong, out)
    assert os.listdir(os.path.join(mounted, "synth", "user")) == ["4.aif"], "nothing was copied"


def test_the_field_takes_back_what_it_wrote_itself(disk, mounted):
    """A firmware can bring an effect the bridge has never heard of; a sound saved with it can still be restored."""
    field_file(disk, "2026-10-05-100000-replaced/synth/6", "dimension", "from later", knobs=[1000, 20000, 4096, 9000, 0, 0, 0, 0], fx_type="shimmer")
    srv.restore_slot("synth", 6)
    assert [i["name"] for i in srv.install_presets(wait=True)["installed"]] == ["from later"]


def test_a_file_the_bridge_wrote_is_checked_however_often_it_was_copied(disk, mounted):
    """What an install wrote is on the Field afterwards, so it comes back in the copies of the disk and in what the next install replaces."""
    bad = dict(knobs=[1000, 20000, 4096, 9000, 0, 0, 0, 0], octave=40)
    for where in ("2026-10-05-100000-installed/synth/user/6", "2026-10-06-100000-disk/synth/user/6", "2026-10-07-100000-replaced/synth/6"):
        field_file(disk, where, "dimension", "too high", **bad)
    srv.restore_slot("synth", 6, backup="2026-10-07-100000-replaced")
    out = srv.install_presets(wait=True)
    assert out["installed"] == [] and "octave 40" in out["failed"][0]["problems"][0]
    field_file(disk, "2026-10-04-200000-disk/synth/user/6", "dimension", "too high", **bad)
    assert [i["name"] for i in srv.install_presets(wait=True)["installed"]] == ["too high"], "the Field had it before the bridge did"


def test_restoring_a_slot_brings_back_what_was_there_before_the_last_install(disk):
    """The Field writes a slot's file anew when it saves it, and then may call the sound by the slot's number, so the newest copy
    of the disk can hold the installed sound under another name."""
    def copy(where, name, first):
        field_file(disk, f"{where}/8", "dimension", name, knobs=[first, 20000, 4096, 9000, 0, 0, 0, 0])
    copy("2026-10-01-100000-disk/synth/user", "first", 1000); copy("2026-10-02-100000-replaced/synth", "second", 2000); copy("2026-10-02-100000-installed/synth/user", "ours", 3000)
    out = srv.restore_slot("synth", 8)
    assert out["preset"]["name"] == "second" and [(o["backup"], o["name"]) for o in out["other_backups"]] == [("2026-10-02-100000-installed", "ours"), ("2026-10-01-100000-disk", "first")]
    copy("2026-10-03-100000-disk/synth/user", "8", 3100)
    assert srv.restore_slot("synth", 8)["preset"]["name"] == "second", "8 is ours, turned a little by hand"
    copy("2026-10-04-100000-disk/synth/user", "theirs", 4000); copy("2026-10-05-100000-disk/synth/user", "theirs", 4000)
    out = srv.restore_slot("synth", 8)
    assert out["preset"]["name"] == "theirs" and [o["name"] for o in out["other_backups"]] == ["8", "second", "ours", "first"], "saved there since; every other sound once"
    copy("2026-10-06-100000-disk/synth/user", "cut", 5000)
    os.truncate(os.path.join(disk, "field-backup", "2026-10-06-100000-disk", "synth", "user", "8.aif"), 3000)
    out = srv.restore_slot("synth", 8)
    assert out["preset"]["name"] == "theirs" and "error" in out["other_backups"][0], "a damaged copy is named, not taken"
    with pytest.raises(ToolError, match="the copy in 2026-10-06-100000-disk is damaged"):
        srv.restore_slot("synth", 8, backup="2026-10-06-100000-disk")
    assert srv.restore_slot("synth", 8, backup="2026-10-01-100000-disk")["preset"]["name"] == "first"
    assert srv.restore_slot("synth", 2)["preset"]["name"] == "chord tilt", "never replaced: the newest copy of the disk that has it"
    assert srv.restore_slot("synth", 7)["preset"]["name"] == "ours", "the only copy there is"
    for day, name in (("04", "one"), ("05", "two")):
        field_file(disk, f"2026-10-{day}-100000-installed/synth/user/6", "dna", name)
    assert srv.restore_slot("synth", 6)["preset"]["name"] == "one", "what an install before the last one put there"
    field_file(disk, "2026-10-06-100000-disk/synth/user/5", None, "a plain sample")
    assert srv.restore_slot("synth", 5)["preset"]["name"] == "a plain sample", "a file that names no engine can go back as well"


def test_other_files_in_the_staging_folder_do_no_harm(disk, mounted):
    good = srv.author_synth_preset(1, "dna", "fine")["staged"]
    for stray in ("notes.aif", "1 copy.aif", "9.aif", "12.aif"):
        shutil.copy(good, os.path.join(os.path.dirname(good), stray))
    assert [e["name"] for e in srv.list_staged_presets()] == ["fine"]
    assert [(i["slot"], i["name"]) for i in srv.install_presets(wait=True)["installed"]] == [(1, "fine")]


def test_what_goes_beyond_the_fields_files_is_said(disk):
    out = srv.author_synth_preset(1, "dna", "high", octave=9)
    assert staged(disk, 1)["octave"] == 4 and out["sources"]["octave_limited"].startswith("9 -> 4") and any("octave 4" in u for u in out["sources"]["unverified"])
    out = srv.author_synth_preset(1, "dna", "plain", octave=-2)
    assert staged(disk, 1)["octave"] == -2 and "octave_limited" not in out["sources"] and "unverified" not in out["sources"]


def test_without_a_catalog_the_envelope_stays_within_the_ranges_measured_on_a_field(disk):
    srv.author_synth_preset(1, "dimension", "env", adsr=[1.0, 0.0, None, 0.0])
    assert staged(disk, 1)["adsr"][:4] == [7232, 2624, 32767, 919]


def test_every_authored_preset_passes_the_check_before_installing(disk):
    srv.learn_engines()
    for slot, engine in enumerate(("dimension", "dna"), 1):
        srv.author_synth_preset(slot, engine, "a", knobs=[1, 1, 1, 1], adsr=[1, 1, 1, 1], fx="mother", lfo="value", voice=P.Voice(play_mode="legato", volume=1.0))
    assert AU.check_staged(disk) == []
    cfg = Config.load(); cfg.mode = "guided"; cfg.constraints.allow_sound_design = False; cfg.save()
    with pytest.raises(ToolError, match="guided mode"):
        srv.author_synth_preset(1, "dna", "x")
