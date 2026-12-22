"""Guided mode as a whole, on the software Field: with every permission taken away each tool that changes something is run,
and nothing but notes may reach the Field; slots and keys hold on every path that plays; and a form asks the human for hand
work only when the call behind it can go ahead."""
import json
import os

import anyio
import numpy as np
import pytest
import soundfile as sf
from mcp import Client
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ElicitResult

from op_bridge import presets as P, server as srv, session
from op_bridge.device import CC
from op_bridge.session import Config, Constraints
from tests.virtual_field import VirtualField, connect

SCORE = {"tempo": 100, "send_clock": False, "tail_seconds": 0.3, "notes": [{"start": 0, "duration": 1, "pitch": "C4"}]}
BEAT = {"tempo": 100, "steps_per_bar": 8, "patterns": {"A": {"BD": "x...x...", "SN": "..x...x."}}}
LOCKED = dict(key="C major", tempo=100.0, allowed_slots=[], allow_sound_select=False, allow_sound_design=False, allow_master=False, allow_mixer=False,
              allow_transport=False, allow_tempo_change=False, allowed_cc_params=[])


def _song(sound, **clip):
    return {"tempo": 100, "nodes": {"A": {"type": "section", "bars": 1}, "p": {"type": "part", **({"sound": sound} if sound else {}), "clips": {"A": clip}}}, "order": ["A"]}


@pytest.fixture
def home(tmp_path, monkeypatch):
    d = tmp_path / "home"
    d.mkdir()
    monkeypatch.setenv("OP_BRIDGE_HOME", str(d))
    monkeypatch.setattr(session, "HOME", str(d))
    monkeypatch.setattr(srv, "HOME", str(d))
    monkeypatch.setattr(srv, "CATALOG", str(d / "engine-catalog.json"))
    monkeypatch.setattr(P, "find_field_volume", lambda *a, **k: None)
    return str(d)


@pytest.fixture
def field(home, monkeypatch):
    return connect(monkeypatch, srv, VirtualField())


def _guided(**constraints):
    Config(mode="guided", constraints=Constraints(**constraints)).save()


def _wav(home):
    path = os.path.join(home, "tone.wav")
    sf.write(path, 0.3 * np.sin(2 * np.pi * 220 * np.arange(22050) / 44100), 44100)
    return path


def _set_on_the_field(field):
    """Everything sent but notes, bends and clock: (CC number, value) and ("program", n)."""
    return field.ccs() + [("program", m.program) for m in field.sent("program_change")]


# --------------------------------------------------------------------------- everything taken away

# Every tool that changes something, with arguments it takes in freeform mode, and whether guided mode refuses it here.
REFUSED = {
    "select_sound": {"kind": "synth", "slot": 1}, "set_parameters": {"values": {"engine1": 10}}, "randomize_sound": {}, "revert_sound": {},
    "soundcheck": {"slots": ["drum 2"]}, "author_synth_preset": {"slot": 1, "engine": "cluster", "name": "x"},
    "author_sampler_preset": {"slot": 1, "wav_path": "tone.wav", "name": "x"}, "install_presets": {}, "restore_slot": {"kind": "synth", "slot": 1},
    "tape": {"action": "play"}, "set_tempo": {"bpm": 100}, "set_mixer": {"track": 1, "volume": 10}, "set_master": {"values": {"drive": 10}}, "backup_tape": {"seconds": 1},
    "sound_search": {"slot": 1, "want": "bass"},
    "set_effect": {"knobs": {"1": 50}, "fx_type": "delay"}, "set_master_effect": {"knobs": {"1": 50}, "fx_type": "delay"},
}
PLAYED = {
    "audition": {"pitches": ["C4"], "seconds": 0.3}, "play": {"score": SCORE}, "run_sequencer": {"chords": [["C4"]], "tempo": 100},
    "record_to_tape": {"score": SCORE}, "play_drums": {"pattern": BEAT},
    "play_arrangement_part": {"arrangement": _song({"kind": "drum"}, pattern=BEAT), "part": "p"}, "detect_mode": {}, "panic": {},
    "speak_through_vocoder": {"text": "hi", "chords": [["C3", "G3"]], "tempo": 100}, "stream_to_tape": {"wav_path": "tone.wav", "start": "now"}, "probe_usb_input": {"seconds": 0.3},
}
NOT_THE_FIELD = {        # they write the bridge's own files, listen, or read the disk
    "use_session", "set_constraints", "describe_sound", "sample_from_take", "discard_staged", "learn_engines", "backup_disk", "listen_to_take", "cancel_job", "capture_seed",
    "describe_kit_key", "set_device_state",
}


@pytest.mark.anyio
async def test_the_table_below_covers_every_tool_that_changes_something(home):
    async with Client(srv._server) as c:
        writers = {t.name for t in (await c.list_tools()).tools if not t.annotations.read_only_hint}
    assert writers == REFUSED.keys() | PLAYED.keys() | NOT_THE_FIELD, "a new tool needs a place in this table"


@pytest.mark.parametrize("tool", sorted(REFUSED))
def test_with_every_permission_taken_away_these_tools_refuse(field, home, tool):
    _guided(**LOCKED)
    args = {k: _wav(home) if k == "wav_path" else v for k, v in REFUSED[tool].items()}
    with pytest.raises(ToolError, match="guided mode|reserved for the human"):
        getattr(srv, tool)(**args)
    assert field.log == [] and P.staged_presets(home) == []


@pytest.mark.parametrize("tool", sorted(PLAYED))
def test_with_every_permission_taken_away_these_tools_send_only_notes(field, home, tool):
    _guided(**LOCKED)
    args = {k: _wav(home) if k == "wav_path" else v for k, v in PLAYED[tool].items()}
    out = getattr(srv, tool)(**args)
    assert not (isinstance(out, dict) and out.get("problems")), out
    allowed = {(CC["sustain_pedal"], 0), (123, 0), (CC["tape_stop"], 127)}       # letting go of notes, and the tape stop that is always safe
    assert set(_set_on_the_field(field)) <= allowed and not field.sent("clock"), out
    if tool in ("play_drums", "play_arrangement_part"):
        assert any("no sound is loaded" in w for w in out["warnings"]), "the caller learns that the part plays on whatever the Field holds"


# --------------------------------------------------------------------------- slots and keys

def _refusal(call):
    """What a refused call says: its error, or the problems in its result."""
    try:
        out = call()
    except ToolError as e:
        return str(e)
    return "; ".join(out.get("problems") or [])


@pytest.mark.parametrize("sound, allowed", [({"kind": "synth", "slot": 1}, True), ({"kind": "synth", "slot": 3}, False), ({"kind": "drum", "slot": 2}, True), ({"kind": "drum"}, False),
                                            (None, True)])
def test_a_list_of_allowed_slots_holds_for_every_way_to_play_one(field, home, sound, allowed):
    """A sound without a slot is the one the Field last used in that mode, which could be any: the slot has to be named."""
    _guided(allowed_slots=["synth 1", "drum 2"])
    kind, slot = (sound or {}).get("kind"), (sound or {}).get("slot")
    calls = [lambda: srv.play_arrangement_part(_song(sound, **({"pattern": BEAT} if kind == "drum" else {"chords": [{"notes": ["C3"], "beats": 4}]})), "p")]
    if kind == "drum":
        calls += [lambda: srv.play_drums(BEAT, kit_slot=slot)]
    if slot:
        calls += [lambda: srv.select_sound(kind, slot), lambda: srv.audition(["C4"], 0.2, kind=kind, slot=slot), lambda: srv.soundcheck([f"{kind} {slot}"], wait=True)]
        if kind == "synth":
            calls += [lambda: srv.speak_through_vocoder(text="hi", slot=slot)]
    for call in calls:
        field.log.clear()
        if allowed:
            call()
            assert field.sent("note_on") or field.sent("program_change") or (CC["slot_select"], 127) in field.ccs() or field.ccs()
        else:
            assert "allowed_slots" in _refusal(call) and field.log == []


def test_the_key_binds_melodies_and_leaves_drums_alone(field, home):
    _guided(key="C major")
    sharp = {**SCORE, "notes": [{"start": 0, "duration": 1, "pitch": "C#4"}]}
    assert srv.play(sharp)["problems"] == srv.validate_score(sharp)["problems"] == ["notes outside C major: C#4"]
    assert srv.run_sequencer([["C4", "F#4"]])["problems"] == ["notes outside C major: F#4"]
    assert srv.play_arrangement_part(_song({"kind": "synth", "slot": 1}, chords=[{"notes": ["A#3"], "beats": 4}]), "p")["problems"] == ["notes outside C major: A#3"]
    assert srv.speak_through_vocoder(text="hi", chords=[["D3", "F#3"]])["problems"] == ["notes outside C major: F#3"]
    assert field.log == [], "nothing sounded"
    assert srv.compile_drum_pattern({**BEAT, "patterns": {"A": {"58": "x......."}}})["problems"] == [], "a drum key called A#2 is in no key"
    assert srv.play_drums(BEAT, record=False)["played"] and srv.play_arrangement_part(_song({"kind": "drum", "slot": 1}, pattern=BEAT), "p")["played"]
    assert srv.play(sharp, record=False)["played"], "the kit is loaded now, so these notes are its keys"
    assert srv.run_sequencer([["F#2"]], beats=1)["played"]


def test_a_kit_that_is_only_claimed_does_not_lift_the_key(field, home):
    """The model reports the mode and writes the document, so neither can free a melody from the key the human set."""
    _guided(key="C major", allow_sound_select=False, allow_transport=True)
    sharp = {**SCORE, "notes": [{"start": 0, "duration": 1, "pitch": "C#4"}]}
    part = _song({"kind": "drum"}, score={"length_beats": 4, "notes": sharp["notes"]})
    session.update_state(mode="drum", drum_slot=1, source="bridge")
    assert srv.play(sharp, record=False)["played"], "the bridge loaded that kit itself"
    field.log.clear()
    for claim in (lambda: srv.set_device_state(mode="drum", drum_slot=1), lambda: session.update_state(mode="drum", source="detected")):
        claim()
        for call in (lambda: srv.play(sharp), lambda: srv.record_to_tape(sharp), lambda: srv.run_sequencer([[61]]), lambda: srv.validate_score(sharp),
                     lambda: srv.play_arrangement_part(part, "p"), lambda: srv.play_arrangement_part({**part, "nodes": {**part["nodes"], "p": {"type": "part", "clips": part["nodes"]["p"]["clips"]}}}, "p")):
            assert _refusal(call) == "notes outside C major: C#4"
    assert field.log == [], "nothing sounded"
    sharps = {**BEAT, "kit_map": {"BD": 54, "SN": 56}}                       # F#2 and G#2
    assert srv.play_arrangement_part(_song({"kind": "drum"}, pattern=sharps), "p")["played"], "a drum pattern is in no key wherever it plays"


def test_a_dry_run_names_what_playing_would_be_refused_for(field, home):
    """compile_arrangement and compile_drum_pattern are asked before anybody arms a track, so they know the slot rules too."""
    drums, keys = _song({"kind": "drum", "slot": 2}, pattern=BEAT), _song({"kind": "synth", "slot": 3}, chords=[{"notes": ["C3"], "beats": 4}])
    for limits, words in ((dict(allow_sound_select=False), "sound select is reserved"), (dict(allowed_slots=["synth 1"]), "is not in allowed_slots")):
        _guided(**limits)
        for doc in (drums, keys):
            dry = srv.compile_arrangement(doc)["parts"]["p"]["problems"]
            assert len(dry) == 1 and words in dry[0] and srv.play_arrangement_part(doc, "p")["problems"] == dry
        dry = srv.compile_drum_pattern(BEAT, kit_slot=2)["problems"]
        assert len(dry) == 1 and words in dry[0] and srv.play_drums(BEAT, kit_slot=2)["problems"] == dry
    assert field.log == []
    Config().save()
    assert srv.compile_arrangement(drums)["parts"]["p"]["problems"] == srv.compile_drum_pattern(BEAT, kit_slot=2)["problems"] == []


def test_a_sound_search_changes_the_slot_so_it_needs_sound_select(field, home):
    _guided(allow_sound_select=False)
    with pytest.raises(ToolError, match="sound select is reserved"):
        srv.sound_search(3, "bass", iterations=1)
    assert field.log == []


def test_the_pedal_is_part_of_a_score_and_not_a_parameter(field, home):
    for name in ("sustain_pedal", "64", "all_notes_off"):
        with pytest.raises(ToolError, match="panic"):
            srv.set_parameters({name: 127})
    assert field.log == [], "a pedal pressed here would stay down"


def test_a_slot_the_human_keeps_is_not_written_from_files_either(field, home):
    _guided(allowed_slots=["synth 1"])
    for call in (lambda: srv.restore_slot("synth", 5), lambda: srv.author_sampler_preset(5, _wav(home), "x")):
        with pytest.raises(ToolError, match="synth 5 is not in allowed_slots"):
            call()
    Config().save()
    srv.author_sampler_preset(5, _wav(home), "early")
    srv.author_sampler_preset(1, _wav(home), "mine")
    _guided(allowed_slots=["synth 1"])
    out = srv.install_presets(wait=True)
    assert out["installed"] == [] and [(b["slot"], "allowed_slots" in b["problems"][0]) for b in out["failed"]] == [(5, True)], "staged before the human set the list"


# --------------------------------------------------------------------------- a part for the tape

def test_a_sound_that_is_loaded_already_is_not_loaded_again_on_an_armed_track(field, home):
    srv.select_sound("drum", 3)
    field.log.clear()
    out = srv.play_drums(BEAT, kit_slot=3, to_tape=True)
    assert out["to_tape"] and "1.7.6" in out["armed_by_hand"] and "loaded_after_arming" not in out and set(_set_on_the_field(field)) <= {(CC["tape_stop"], 127), (CC["sustain_pedal"], 0), (123, 0)}
    assert "last set to drum 3, so nothing was loaded" in out["not_loaded"], "the bridge knows only what it set, so it says what it relied on"
    out = srv.play_drums(BEAT, kit_slot=4, to_tape=True)
    assert "select_sound before they arm" in out["loaded_after_arming"] and "not_loaded" not in out and field.sent("program_change")


# --------------------------------------------------------------------------- forms

async def _asked(tool, args, answer=None):
    """Call a tool from a client that shows forms: (the questions the human saw, the reply)."""
    seen = []

    async def human(ctx, params):
        seen.append(params.message)
        return ElicitResult(action="accept" if answer else "decline", content=answer)
    async with Client(srv._server, elicitation_callback=human) as c:
        return seen, await c.call_tool(tool, args)


@pytest.mark.anyio
@pytest.mark.parametrize("tool, args", [
    ("record_to_tape", {"score": {**SCORE, "notes": [{"start": 0, "duration": 1, "pitch": "C#4"}]}}),
    ("play_drums", {"pattern": BEAT, "kit_slot": 5, "to_tape": True}),
    ("play_drums", {"pattern": {**BEAT, "patterns": {"A": {"BDD": "x..."}}}, "kit_slot": 1, "to_tape": True}),
    ("play_arrangement_part", {"arrangement": _song({"kind": "synth", "slot": 1}, chords=[{"notes": ["C3"], "beats": 4}]), "part": "q", "to_tape": True}),
    ("play_arrangement_part", {"arrangement": _song({"kind": "synth", "slot": 1}, chords=[{"notes": ["C#3"], "beats": 4}]), "part": "p", "to_tape": True}),
    ("speak_through_vocoder", {"text": "hi", "slot": 6, "to_tape": True}),
    ("speak_through_vocoder", {"text": "hi", "chords": [["C#3"]], "to_tape": True}),
    ("speak_through_vocoder", {"to_tape": True}),
    ("speak_through_vocoder", {"text": "far too many words for a take that may last no longer than four seconds in all", "to_tape": True}),
    ("speak_through_vocoder", {"text": "hi", "voice": "No Such Voice", "to_tape": True}),
    ("stream_to_tape", {"text": "hi", "start": "play"}),
    ("stream_to_tape", {"wav_path": "/nowhere/x.wav", "start": "now"}),
    ("stream_to_tape", {"wav_path": "words.wav", "start": "now"}),
    ("stream_to_tape", {"wav_path": "long.wav", "start": "now"}),
    ("set_master_effect", {"knobs": {"feedback": 50}}),
    ("install_presets", {}),
])
async def test_nobody_is_asked_to_prepare_the_field_for_a_call_that_is_refused(field, home, tool, args):
    srv.author_sampler_preset(5, _wav(home), "early")
    _guided(key="C major", allowed_slots=["synth 1", "drum 1"], allow_transport=False, allow_master=False, max_take_seconds=4)
    sf.write(os.path.join(home, "long.wav"), np.zeros(5 * 8000), 8000)
    with open(os.path.join(home, "words.wav"), "w") as f:
        f.write("not a sound")
    if args.get("wav_path", "/")[0] != "/":
        args = {**args, "wav_path": os.path.join(home, args["wav_path"])}
    seen, reply = await _asked(tool, args)
    told = json.dumps(reply.structured_content) if reply.structured_content else reply.content[0].text
    assert seen == [] and field.log == [] and "declined" not in told and (reply.is_error or "problems" in told), (seen, told)


@pytest.mark.anyio
@pytest.mark.parametrize("tool, args", [
    ("record_to_tape", {"score": SCORE}), ("play_drums", {"pattern": BEAT, "kit_slot": 1, "to_tape": True}), ("speak_through_vocoder", {"text": "hi", "slot": 1, "to_tape": True}),
    ("play_arrangement_part", {"arrangement": _song({"kind": "synth", "slot": 1}, chords=[{"notes": ["C3"], "beats": 4}]), "part": "p", "to_tape": True}),
    ("stream_to_tape", {"text": "hi", "start": "now"}),
])
async def test_a_call_that_can_go_ahead_asks_once_and_waits_for_the_answer(field, home, tool, args):
    _guided(key="C major", allowed_slots=["synth 1", "drum 1"])
    seen, reply = await _asked(tool, args)
    assert len(seen) == 1 and "declined" in reply.structured_content["aborted"] and all(m.type == "sysex" for _, m in field.log), "it only asked the Field for its firmware"
    seen, reply = await _asked(tool, args, {"ready": True} if tool == "stream_to_tape" else {"ready": True, "track": "T1"})
    assert len(seen) == 1 and not reply.is_error and "aborted" not in reply.structured_content and (field.log or tool == "stream_to_tape")


# --------------------------------------------------------------------------- calls that run side by side

@pytest.mark.anyio
async def test_settings_changed_by_parallel_calls_are_all_kept(field, home):
    _guided()
    async with Client(srv._server) as c:
        async with anyio.create_task_group() as calls:
            for slot in range(1, 9):
                calls.start_soon(c.call_tool, "describe_sound", {"kind": "synth", "slot": slot, "words": f"words {slot}", "is_now": f"sound {slot}"})
            calls.start_soon(c.call_tool, "set_constraints", {"changes": {"allow_master": False}})
            calls.start_soon(c.call_tool, "use_session", {"name": "together"})
            for state in ({"mode": "synth"}, {"note": "a new tape"}, {"master_fx": "delay"}, {"tempo_bpm": 96}):
                calls.start_soon(c.call_tool, "set_device_state", state)
    cfg, state = Config.load(), session.read_state()
    assert [srv.sounds("synth", slot)["human"][0]["text"] for slot in range(1, 9)] == [f"words {slot}" for slot in range(1, 9)]
    assert cfg.constraints.allow_master is False and cfg.current_session == "together"
    assert (state["mode"], state["note"], state["master_fx"], state["tempo_bpm"]) == ("synth", "a new tape", "delay", 96)
