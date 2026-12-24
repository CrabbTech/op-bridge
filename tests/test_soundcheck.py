"""The soundcheck: what it finds out about a sound, and what the bridge then says about a part written for it. The sounds are made
by the software Field (virtual_field.Patch), so what they do is known; one test listens to the real one."""
import time

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from op_bridge import library as LB, presets as P, server as srv, session, soundcheck as SC
from tests.conftest import needs_field
from tests.virtual_field import Patch, VirtualField, bell, connect, preset

ORGAN, PLUCK, PAD = Patch(), Patch(decay=0.15, sustain=0.0), Patch(attack=0.5, release=1.0, width=0.6)
BASS = Patch(mode="mono", glide=0.08, dull=1.6, register=(36, 8.0))                 # one voice, and 8 dB weaker with every octave away from C2
EIGHT = [ORGAN, PLUCK, PAD, BASS, Patch(dull=2.5), Patch(tremolo=(5.0, 8.0)), Patch(octave=-1), Patch(width=0.9)]        # no two alike
CHORDS = [(bar * 4.0 + 0.0, 3.5, key, 100) for bar in range(4) for key in (60, 64, 67)]


@pytest.fixture
def home(tmp_path, monkeypatch):
    d = tmp_path / "home"; d.mkdir()
    monkeypatch.setenv("OP_BRIDGE_HOME", str(d))
    for module in (session, srv):
        monkeypatch.setattr(module, "HOME", str(d))
    return str(d)


@pytest.fixture
def check(monkeypatch):
    """What the soundcheck finds out about a patch."""
    def listen(patch: Patch) -> dict:
        with connect(monkeypatch, srv, VirtualField(patches={1: patch})) as field:
            field.select_synth_slot(1)
            return {"at": "2026-12-22 14:00:00", **SC.measure(SC.play(field, SC.synth_steps()))}
    return listen


# --------------------------------------------------------------------------- listening

@pytest.mark.parametrize("patch, facts, rules", [
    (ORGAN, ["plays chords", "speaks at once", "holds", "good C1-C6"], ["It plays chords."]),
    (PLUCK, ["plays chords", "gone after 0.4 s"], ["gone after 0.4 s, however long the key is held"]),
    (Patch(decay=0.02, sustain=0.0), ["gone after 0.1 s; stops with the key; good"], ["however long the key is held"]),
    (PAD, ["speaks in 3", "holds", "wide"], ["needs time to speak: a note under 2"]),
    (BASS, ["one note at a time, slides in 8", "good C1-C4, loudest around C2", "dark C1-C2"],
     ["Write one note at a time", "slide into each other in 8", "Not above C4: C5 is 24 dB weaker, C6 is 32 dB weaker", "loudest around C2: C4 is 16 dB weaker. Play harder there"]),
    (Patch(octave=-1, lowest=48), ["sounds an octave below the keys", "good C3-C6"], ["write an octave higher", "Not below C3: C1 is silent, C2 is silent"]),
    (Patch(tremolo=(0.7, 20.0)), ["swings in and out", "good C1-C6"], ["It plays chords."]),
    (Patch(attack=4.0, release=2.0), ["speaks in 2", "rings on for seconds"], ["needs time to speak: a note under 1"]),
    (Patch(tremolo=(5.0, 8.0), velocity=0.5), ["pulses 5.0 times a second"], ["eighths at 150 BPM or sixteenths at 75 BPM", "Velocity hardly changes it"]),
    (Patch(decay=0.8, sustain=0.05, release=0.6, opens=0.8), ["gone after 2.4 s", "rings on for seconds"], ["a change of harmony needs a gap", "Struck harder it gets brighter"]),
], ids=["organ", "pluck", "tick", "pad", "bass", "low organ", "slow tremolo", "slow pad", "tremolo", "bell"])
def test_what_a_sound_does_is_found_out_and_said(check, patch, facts, rules):
    found = check(patch)
    said, advice = SC.facts(found), " ".join(SC.rules(found))
    assert all(fact in said for fact in facts), said
    assert all(rule in advice for rule in rules), advice
    if "swings in and out" in facts or patch is ORGAN:
        assert "time to speak" not in advice and "Not above" not in advice and "Not below" not in advice, "one short note says nothing of a level that swings by itself"
    assert "filter opens" not in said and ("stops with the key" not in said or "lengths you hear" not in advice), "a note that is gone has no brightness, and its length is its own"


# --------------------------------------------------------------------------- a part on its sound

def test_a_part_that_fits_its_sound_gets_no_warning(check):
    organ, bass = check(ORGAN), check(BASS)
    line = [(beat, 0.9, key, 100) for beat, key in enumerate((36, 43, 34, 36))]
    assert SC.fit(CHORDS, organ, 120) == SC.fit(line, bass, 120) == [] and SC.fit([(b, 1.03, k, 100) for b, _, k, _ in line], bass, 120) == [], "a hair of overlap is how one plays legato"
    assert SC.fit([(b, 1.0, 60, 100) for b in range(8)], check(PLUCK), 90) == [], "holding a key longer than its sound lasts does no harm"


def test_what_will_not_come_out_is_said_in_notes_and_beats(check):
    bass, pad = check(BASS), check(PAD)
    assert SC.fit([(b, l, k - 24, v) for b, l, k, v in CHORDS], bass, 120) == ["4 chords, of which this sound plays one key each"]
    pedal = SC.fit([(0.0, 8.0, 36, 100), *((1.0 + i, 0.5, 43, 100) for i in range(7))], bass, 120)
    assert len(pedal) == 1 and pedal[0].startswith("7 notes on top of a held one, and this sound plays one at a time") and "sliding there in 8" in pedal[0] and pedal[0].endswith("and the held one comes back after it")
    high = SC.fit([(0, 1, 36, 100), (1, 1, 71, 100), (2, 1, 85, 100)], bass, 120)
    assert high == ["2 notes are where this sound is no good: around C5 it is 24 dB weaker, around C6 it is 32 dB weaker"]
    short = SC.fit([(i / 4, 0.25, 60, 100) for i in range(8)], pad, 120)
    assert len(short) == 1 and short[0].startswith("8 notes are shorter than the 2") and SC.fit([(i / 4, 0.25, 60, 100) for i in range(8)], pad, 40) == [], "a sixteenth is long enough at 40 BPM"


def test_two_parts_that_get_in_each_others_way_are_named(check):
    organ, low, quiet = check(ORGAN), check(Patch(octave=-1)), check(Patch(level=0.02))
    bass, thirds = [(b, 1.0, 36, 100) for b in range(8)], [(0.0, 8.0, 40, 100)]
    assert SC.collide({"bass": (bass, organ), "chords": (CHORDS, organ)}) == []
    assert SC.collide({"bass": (bass, organ), "left hand": (thirds, organ)}) == ["bass and left hand play less than a fourth apart under C3, which is heard as mud: move one of them by an octave"]
    assert "mud" in SC.collide({"bass": (bass, organ), "left hand": ([(0.0, 8.0, 52, 100)], low)})[0], "that sound plays an octave below its keys"
    assert SC.collide({"bass": (bass, organ), "octaves": ([(0.0, 8.0, 48, 100)], organ)}) == [], "an octave doubles a line"
    assert SC.collide({"lead": (CHORDS, quiet), "bass": (bass, organ)}) == ["lead plays about 20 dB under bass as written and before any mixing"]
    assert SC.collide({"lead": (CHORDS, {**quiet, "at": "2026-12-24 10:00:00"}), "bass": (bass, organ)}) == [], "somebody may have turned the mixer since"
    assert SC.collide({"pad": ([(0.0, 16.0, 64, 100)], check(Patch(attack=2.0, release=2.0))), "bass": (bass, organ)}) == [], "a slow pad is as loud as it gets, not as it begins"


# --------------------------------------------------------------------------- through the tools

def test_a_score_is_held_against_the_sound_it_is_for(home, monkeypatch):
    connect(monkeypatch, srv, VirtualField({"synth 2": preset("fm", "big bottom"), "synth 5": preset("dimension", "air")}, {"big bottom": BASS, "air": PAD}))
    checked = srv.soundcheck(["synth 2", "synth 5"], wait=True)["checked"]
    assert checked["synth 2"]["measured"].startswith("one note at a time") and srv.sounds()["slots"]["synth 5"]["measured"].startswith("plays chords; speaks in 3")
    chords = {"tempo": 120, "notes": [{"start": 0, "duration": 2, "pitch": p} for p in ("C2", "E2", "G2")]}
    srv.select_sound("synth", 5)
    assert srv.validate_score(chords)["fit"] == []
    srv.select_sound("synth", 2)
    srv.describe_sound("synth 2", "mellow bass, lovely in fourths")
    fit = srv.validate_score(chords)["fit"]
    assert "plays one key each" in fit[0] and fit[-1] == "the human said of this sound: mellow bass, lovely in fourths", "the ear decides, so it is quoted"
    assert srv.play(chords, wait=True)["fit"] == fit
    song = {"tempo": 120, "order": ["A", "B"], "nodes": {"A": {"type": "section", "bars": 1}, "B": {"type": "section", "bars": 1},
            "bass": {"type": "part", "sound": {"kind": "synth", "slot": 2}, "clips": {s: {"score": {"length_beats": 4, "notes": [{"start": 0, "duration": 3.9, "pitch": "C2"}]}} for s in "AB"}},
            "pad": {"type": "part", "sound": {"kind": "synth", "slot": 5}, "clips": {"A": {"score": {"length_beats": 4, "notes": [{"start": 0, "duration": 3.9, "pitch": "D#2"}]}}}}}}
    out = srv.compile_arrangement(song)
    assert out["together"] == {"bass and pad play less than a fourth apart under C3, which is heard as mud: move one of them by an octave": "in A"}, out.get("together")


def _song(low, slot):
    return {"tempo": 120, "order": ["A"], "nodes": {"A": {"type": "section", "bars": 1}, "bass": {"type": "part", "sound": {"kind": "synth", "slot": slot},
            "clips": {"A": {"score": {"length_beats": 4, "notes": [{"start": i, "duration": 0.9, "pitch": low + step} for i, step in enumerate((0, 3, 7))]}}}}}}


def test_a_part_is_moved_into_the_range_its_sound_was_found_to_have(home, monkeypatch):
    f = connect(monkeypatch, srv, VirtualField({"synth 3": preset("sampler", "suitcase", base_freq=523.25)}, patches={1: Patch(lowest=48), 2: ORGAN}))
    srv._read_slots(srv._cfg(), None, ["synth 3"])
    played = lambda: [m.note for m in f.sent("note_on")][-3:]
    srv.play_arrangement_part(_song(36, 1), "bass")
    assert played() == [36, 39, 43], "nothing is known of that sound yet"
    srv.soundcheck(["synth 1", "synth 2"], wait=True)
    out = srv.play_arrangement_part(_song(36, 1), "bass")
    assert played() == [48, 51, 55] and "moved 1 octave up" in out["warnings"][0] and "by its soundcheck" in out["warnings"][0]
    out = srv.play_arrangement_part(_song(36, 1), "bass", auto_transpose=False)
    assert played() == [36, 39, 43] and out["warnings"] == ["2 notes are where this sound is no good: around C2 it is silent"]
    assert srv.play_arrangement_part(_song(36, 2), "bass")["warnings"] == [] and played() == [36, 39, 43]
    assert "the root of its sample" in srv.play_arrangement_part(_song(36, 3), "bass")["warnings"][0] and played() == [60, 63, 67]
    srv.soundcheck(["synth 3"], wait=True)
    assert "by its soundcheck" in srv.play_arrangement_part(_song(36, 3), "bass")["warnings"][0] and played() == [60, 63, 67], "a sampler was tested around its root only"
    assert "3 notes are beyond what the soundcheck played, C4 to C6" in srv.play_arrangement_part(_song(36, 3), "bass", auto_transpose=False)["warnings"][0]


def test_a_part_says_which_sound_it_went_to_and_can_bring_its_own(home, monkeypatch):
    """A pilot that cannot hear does not notice that the drums are still loaded."""
    f = connect(monkeypatch, srv, VirtualField({"synth 2": preset("fm", "big bottom")}, {"big bottom": ORGAN}, firmware="1.7.6", clock_bpm=80))
    srv._read_slots(srv._cfg(), None, ["synth 2"])
    line = {"tempo": 80, "notes": [{"start": i, "duration": 0.8, "pitch": p} for i, p in enumerate(("C2", "G5"))]}
    srv.play_drums({"tempo": 80, "steps_per_bar": 4, "patterns": {"A": {"BD": "x..."}}}, kit_slot=1)
    for reply in (srv.validate_score(line), srv.play(line), srv.record_to_tape(line)):
        assert "drum 1 is a drum kit" in reply["problems"][0] and "C2, G5 are not" in reply["problems"][0]
    assert not f.tape.clips and srv.validate_score(line, kind="synth", slot=2)["ok"]
    assert srv.play(line, kind="synth", slot=2)["sound"] == "synth 2, big bottom" and srv.play(line)["sound"] == "synth 2, big bottom"
    srv.select_sound("drum", 1)
    out = srv.record_to_tape(line, kind="synth", slot=2)
    assert out["recorded"] and out["sound"] == "synth 2, big bottom" and srv.get_take(out["take_id"])["sound"] == "synth 2, big bottom" and out["on_tape"]["found"]
    with pytest.raises(ToolError, match="go together"):
        srv.play(line, slot=2)


def _auditioned(field, slots, **kw) -> tuple[dict, int]:
    """What soundcheck says of some slots, and how many notes it played for that."""
    before = len(field.sent("note_on"))
    return srv.soundcheck(slots, wait=True, **kw)["checked"], len(field.sent("note_on")) - before


def _load(field, place, sound):
    """The human puts another sound into a slot at the device."""
    field.take(place, sound.name, P.preset_bytes(sound))


def test_a_song_begins_with_what_the_slots_hold_now(home, monkeypatch):
    """The human loads other sounds between two songs. Only a sound nobody has listened to is played."""
    field = connect(monkeypatch, srv, VirtualField(patches=dict(enumerate(EIGHT, 1)), plays={"new": Patch(attack=0.2, dull=0.5)}))
    first, notes = _auditioned(field, ["synth"])
    assert list(first) == [f"synth {n}" for n in range(1, 9)] and notes == 8 * 14 and all(row["measured"] and row["how_to_write"] for row in first.values())
    srv.describe_sound("synth 3", "airy")
    again, notes = _auditioned(field, ["synth"])
    assert notes == 0 and {k: v for k, v in again["synth 3"].items() if k != "human"} == first["synth 3"] and again["synth 3"]["human"] == "airy"
    _load(field, "synth 1", field.slots["synth 3"].saved); _load(field, "synth 7", preset("fm", "new")); field.slots.pop("synth 8")
    changed, notes = _auditioned(field, ["synth"])
    assert notes == 14 and changed["synth 1"]["sound"] == "sound 3" and changed["synth 1"]["human"] == "airy", "a sound that has moved brings along what is known of it"
    assert changed["synth 7"]["sound"] == "new" and changed["synth 7"]["measured"] != first["synth 7"]["measured"] and changed["synth 8"] == {"hint": "the slot is empty"}
    assert _auditioned(field, ["synth 1"], again=True)[1] == 14, "unless the whole test is wanted"


def test_a_sound_with_turned_knobs_is_tested_as_it_is_now(home, monkeypatch):
    """What a model said of the sound still holds when it sounds the same with the knobs turned, and not when it does not."""
    field = connect(monkeypatch, srv, VirtualField({"synth 3": preset("dna", "wobble")}, {"wobble": Patch(tremolo=(0.7, 20.0))}))
    _auditioned(field, ["synth 3"])
    known = LB.load(home); card = LB.find(known, "wobble")
    card["heard"] = {"at": "2026-12-22 15:00:00", "model": "m", "question": "card-1", "controls": {"trusted": True, "right": 5, "scored": 5}, "answer": {"family": "pad", "resembles": "a slow fan", "character": ["soft", "dark"], "good_for": ["pad"]}}
    LB.save(home, known)
    srv.select_sound("synth", 3); srv.set_parameters({"lfo1": 3})
    now, notes = _auditioned(field, ["synth 3"])
    assert notes == 14 and now["synth 3"]["variant_of"] == "wobble" and now["synth 3"]["a_model_heard"]["resembles"] == "a slow fan"
    assert _auditioned(field, ["synth 3"])[1] == 0, "that variant has been listened to, too"
    field.plays["wobble"] = PLUCK
    srv.set_parameters({"sustain": 0})
    now, notes = _auditioned(field, ["synth 3"])
    assert notes == 14 and "a_model_heard" not in now["synth 3"] and "gone after" in now["synth 3"]["measured"] and "gone after" not in srv.sounds("wobble")["how_to_write"][0]


def test_a_kit_is_listened_to_once(home, monkeypatch):
    field = connect(monkeypatch, srv, VirtualField({"drum 2": preset("drum", "cherry")}, {"bells": bell}))
    first, notes = _auditioned(field, ["drum 2"])
    assert notes == 24 and first["drum 2"]["sound"] == "cherry" and "F2:" in first["drum 2"]["keys"]
    again, notes = _auditioned(field, ["drum 2"])
    assert notes == 0 and again["drum 2"]["roles"] == first["drum 2"]["roles"] and "names all 24" in again["drum 2"]["keys"]
    field.slots["drum 2"].now["dyna_env"] = [900, 8192, 0, 0, 0, 0, 0, 0]
    turned, notes = _auditioned(field, ["drum 2"])
    assert notes == 0 and turned["drum 2"]["variant_of"] == "cherry" and turned["drum 2"]["roles"] == first["drum 2"]["roles"], "its keys are what they were"
    field.slots["drum 2"].now["start"] = [7] * 24
    assert _auditioned(field, ["drum 2"])[1] == 24, "but not when they play other parts of the sample"
    _load(field, "drum 2", preset("drum", "bells"))
    other, notes = _auditioned(field, ["drum 2"])
    assert notes == 24 and other["drum 2"]["sound"] == "bells" and other["drum 2"]["roles"] != first["drum 2"]["roles"]


def test_without_names_it_goes_to_every_slot_that_is_not_the_humans(home, monkeypatch):
    field = connect(monkeypatch, srv, VirtualField(patches={2: ORGAN}, slots={"drum 1": preset("drum", "cherry")}))
    job = srv.soundcheck()
    assert job["expected_seconds"] == 5 + 16 * 0.5 + 8 * 23 + 8 * 28 and srv.cancel_job(job["job_id"])
    while srv.job_status(job["job_id"])["status"] == "running":
        time.sleep(0.01)
    for allowed in (["synth 2", "drum 1"], ["synth 2"]):
        session.Config(mode="guided", constraints=session.Constraints(allowed_slots=allowed)).save()
        assert list(_auditioned(field, None)[0]) == allowed
    srv.select_sound("synth", 2)
    before = len(field.log)
    _auditioned(field, None, again=True)
    assert {m.program for _, m in field.log[before:] if getattr(m, "type", None) == "program_change"} == {1}, "nor does it load another one for a moment"
    for slots, constraints, why in ((["synth 1"], {"allowed_slots": ["synth 2"]}, "not in allowed_slots"), (["drum"], {"allowed_slots": ["synth 2"]}, "none of these"), (None, {"allow_sound_select": False}, "Choose from sounds")):
        session.Config(mode="guided", constraints=session.Constraints(**constraints)).save()
        with pytest.raises(ToolError, match=why):
            srv.soundcheck(slots)


def test_a_silent_sound_is_named_and_the_others_are_checked(home, monkeypatch):
    connect(monkeypatch, srv, VirtualField(patches={1: Patch(lowest=72), 2: ORGAN}))
    checked = srv.soundcheck(["synth 1", "synth 2"], wait=True)["checked"]
    assert "nothing sounds at C4" in checked["synth 1"]["error"] and checked["synth 2"]["measured"]
    with pytest.raises(ToolError, match="synth 9"):
        srv.soundcheck(["synth 9"])


@needs_field
def test_a_sound_of_the_real_field_is_known_again(home):
    first = srv.soundcheck(["synth 1"], wait=True, hear=False)["checked"]["synth 1"]
    assert first["measured"] and first["how_to_write"], first
    began = time.monotonic()
    assert srv.soundcheck(["synth 1"], wait=True, hear=False)["checked"]["synth 1"]["measured"] == first["measured"] and time.monotonic() - began < 12, "read, and not played again"
