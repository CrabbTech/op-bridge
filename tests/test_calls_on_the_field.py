"""The tools that change something, on the software Field: every one has a place in the tables below, the ones that play
run through, and a form asks the human for hand work only when the call behind it can go ahead."""
import json
import os

import anyio
import numpy as np
import pytest
import soundfile as sf
from mcp import Client
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ElicitResult

from op_bridge import server as srv, session
from op_bridge.device import CC
from op_bridge.session import Config
from tests.virtual_field import VirtualField, connect, preset, shelve

SCORE = {"tempo": 100, "send_clock": False, "tail_seconds": 0.3, "notes": [{"start": 0, "duration": 1, "pitch": "C4"}]}
BEAT = {"tempo": 100, "steps_per_bar": 8, "patterns": {"A": {"BD": "x...x...", "SN": "..x...x."}}}


def _song(sound, **clip):
    return {"tempo": 100, "nodes": {"A": {"type": "section", "bars": 1}, "p": {"type": "part", **({"sound": sound} if sound else {}), "clips": {"A": clip}}}, "order": ["A"]}


@pytest.fixture
def home(tmp_path, monkeypatch):
    d = tmp_path / "home"
    d.mkdir()
    monkeypatch.setenv("OP_BRIDGE_HOME", str(d))
    monkeypatch.setattr(session, "HOME", str(d))
    monkeypatch.setattr(srv, "HOME", str(d))
    return str(d)


@pytest.fixture
def field(home, monkeypatch):
    return connect(monkeypatch, srv, VirtualField())


def _wav(home):
    path = os.path.join(home, "tone.wav")
    sf.write(path, 0.3 * np.sin(2 * np.pi * 220 * np.arange(22050) / 44100), 44100)
    return path


def _set_on_the_field(field):
    """Everything sent but notes, bends and clock: (CC number, value) and ("program", n)."""
    return field.ccs() + [("program", m.program) for m in field.sent("program_change")]


# --------------------------------------------------------------------------- every tool that changes something

# Every tool that changes something, with arguments it takes: the ones that set something on the Field, and the ones that play.
SET = {
    "select_sound": {"kind": "synth", "slot": 1}, "set_parameters": {"values": {"engine1": 10}}, "randomize_sound": {}, "revert_sound": {},
    "soundcheck": {"slots": ["drum 2"]}, "author_synth_preset": {"slot": "synth 1", "engine": "cluster", "name": "x"},
    "author_sampler_preset": {"slot": "synth 1", "wav_path": "tone.wav", "name": "x"}, "load_sounds": {"sounds": {"synth 1": "x"}}, "keep_sound": {"slot": "synth 1", "name": "x"}, "remove_sound": {"name": "x"},
    "tape": {"action": "play"}, "set_tempo": {"bpm": 100}, "set_mixer": {"track": 1, "volume": 10}, "set_master": {"values": {"drive": 10}}, "backup_tape": {"seconds": 1},
    "sound_search": {"slot": "synth 1", "want": "bass", "name": "x"},
    "set_effect": {"knobs": {"1": 50}, "fx_type": "delay"}, "set_master_effect": {"knobs": {"1": 50}, "fx_type": "delay"},
}
PLAYED = {
    "audition": {"pitches": ["C4"], "seconds": 0.3}, "play": {"score": SCORE}, "run_sequencer": {"chords": [["C4"]], "tempo": 100},
    "record_to_tape": {"score": SCORE}, "play_drums": {"pattern": BEAT},
    "play_arrangement_part": {"arrangement": _song({"kind": "drum"}, pattern=BEAT), "part": "p"}, "detect_mode": {}, "panic": {},
    "speak_through_vocoder": {"text": "hi", "chords": [["C3", "G3"]], "tempo": 100}, "stream_to_tape": {"wav_path": "tone.wav", "start": "now"}, "probe_usb_input": {"seconds": 0.3},
}
NOT_THE_FIELD = {        # they write the bridge's own files, or listen
    "use_session", "describe_sound", "sample_from_take", "listen_to_take", "cancel_job", "capture_seed",
    "describe_kit_key", "set_device_state",
}


@pytest.mark.anyio
async def test_the_table_below_covers_every_tool_that_changes_something(home):
    async with Client(srv._server) as c:
        writers = {t.name for t in (await c.list_tools()).tools if not t.annotations.read_only_hint}
    assert writers == SET.keys() | PLAYED.keys() | NOT_THE_FIELD, "a new tool needs a place in this table"


@pytest.mark.parametrize("tool", sorted(PLAYED))
def test_the_tools_that_play_run_through_on_the_field(field, home, tool):
    args = {k: _wav(home) if k == "wav_path" else v for k, v in PLAYED[tool].items()}
    out = getattr(srv, tool)(**args)
    assert not (isinstance(out, dict) and out.get("problems")), out


# --------------------------------------------------------------------------- the pedal

def test_the_pedal_is_part_of_a_score_and_not_a_parameter(field, home):
    for name in ("sustain_pedal", "64", "all_notes_off"):
        with pytest.raises(ToolError, match="panic"):
            srv.set_parameters({name: 127})
    assert field.log == [], "a pedal pressed here would stay down"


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
    ("play_drums", {"pattern": {**BEAT, "patterns": {"A": {"BDD": "x..."}}}, "kit_slot": 1, "to_tape": True}),
    ("play_arrangement_part", {"arrangement": _song({"kind": "synth", "slot": 1}, chords=[{"notes": ["C3"], "beats": 4}]), "part": "q", "to_tape": True}),
    ("speak_through_vocoder", {"to_tape": True}),
    ("speak_through_vocoder", {"text": "hi", "voice": "No Such Voice", "to_tape": True}),
    ("stream_to_tape", {"wav_path": "/nowhere/x.wav", "start": "now"}),
    ("stream_to_tape", {"wav_path": "words.wav", "start": "now"}),
])
async def test_nobody_is_asked_to_prepare_the_field_for_a_call_that_is_refused(field, home, tool, args):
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
    seen, reply = await _asked(tool, args)
    assert len(seen) == 1 and "declined" in reply.structured_content["aborted"] and all(m.type == "sysex" for _, m in field.log), "it only asked the Field for its firmware"
    seen, reply = await _asked(tool, args, {"ready": True} if tool == "stream_to_tape" else {"ready": True, "track": "T1"})
    assert len(seen) == 1 and not reply.is_error and "aborted" not in reply.structured_content and (field.log or tool == "stream_to_tape")


# --------------------------------------------------------------------------- calls that run side by side

@pytest.mark.anyio
async def test_settings_changed_by_parallel_calls_are_all_kept(field, home):
    names = shelve(home, *(preset("fm", f"sound {n}", knobs=[2000 * n] * 4 + [0] * 4) for n in range(1, 9)))
    async with Client(srv._server) as c:
        async with anyio.create_task_group() as calls:
            for name in names:
                calls.start_soon(c.call_tool, "describe_sound", {"sound": name, "words": f"words of {name}"})
            calls.start_soon(c.call_tool, "use_session", {"name": "together"})
            for state in ({"mode": "synth"}, {"note": "a new tape"}, {"master_fx": "delay"}, {"tempo_bpm": 96}):
                calls.start_soon(c.call_tool, "set_device_state", state)
    cfg, state = Config.load(), session.read_state()
    assert [srv.sounds(name)["human"][0]["text"] for name in names] == [f"words of {name}" for name in names]
    assert cfg.current_session == "together"
    assert (state["mode"], state["note"], state["master_fx"], state["tempo_bpm"]) == ("synth", "a new tape", "delay", 96)
