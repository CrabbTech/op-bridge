"""The MCP surface as a client sees it, driven in-process through the SDK's own Client (protocol 2026-07-28): the typed
schemas, titles, hints and cache hint in tools/list, the take resources and the audio block, and the forms the tools put
to the human when the client can show them. No test opens the device: the calls that would reach the Field run against a
stand-in that records what was sent, and the Field must not be in disk mode."""
import base64
import contextlib
import io
import json
import os
import time

import anyio
import numpy as np
import pytest
import soundfile as sf
from mcp import Client, MCPError
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ElicitResult
from PIL import Image as PILImage

from op_bridge import server as srv, session
from op_bridge.player import TakeResult
from op_bridge.score import Automation, Note, Score, validate
from op_bridge.session import Config, read_state, session_dir
from tests.virtual_field import VirtualField, connect, preset, shelve


@pytest.fixture
def home(tmp_path, monkeypatch):
    """An empty home for the server, the session module and the catalogue; nothing in the real ~/Music/op-bridge is touched."""
    d = tmp_path / "home"
    d.mkdir()
    monkeypatch.setenv("OP_BRIDGE_HOME", str(d))
    monkeypatch.setattr(session, "HOME", str(d))
    monkeypatch.setattr(srv, "HOME", str(d))
    return str(d)


class _SentLog:
    """Stands in for the connected Field: remembers what the bridge would send and opens no device."""
    def __init__(self):
        self.sent = []

    def __getattr__(self, name):
        return lambda *a, **k: self.sent.append((name, *a))


@pytest.fixture
def field_log(monkeypatch):
    log = _SentLog()
    monkeypatch.setattr(srv, "_field", lambda cfg: contextlib.nullcontext(log))
    monkeypatch.setattr(srv, "play_score", lambda field, score, **kw: TakeResult(None, None, 0, 0.0))
    return log


def _take(tid: str, seconds: float = 2.0, sr: int = 44100) -> str:
    """A saved take in the current session: WAV, record and spectrogram, the files the tools and resources read."""
    d = session_dir(Config.load().current_session)
    t = np.arange(int(seconds * sr)) / sr
    x = np.stack([0.4 * np.sin(2 * np.pi * 220 * t), 0.2 * np.sin(2 * np.pi * 330 * t)], axis=1).astype("float32")
    wav = os.path.join(d, "takes", tid + ".wav")
    sf.write(wav, x, sr, subtype="FLOAT")
    session.write_json(os.path.join(d, "takes", tid + ".json"), {"id": tid, "kind": "take", "score": {"tempo": 100}, "analysis": {"peak_db": -8.0, "notes_heard": 1}, "wav": wav})
    PILImage.new("RGB", (8, 4), (20, 20, 20)).save(os.path.join(d, "takes", tid + ".png"))
    return wav


def _data(result):
    assert not result.is_error, result.content
    return result.structured_content


def _text(result) -> str:
    return "\n".join(c.text for c in result.content if getattr(c, "type", "") == "text")


def _answer(asked: list, content=None, action="accept"):
    """An elicitation callback for the in-memory client: records the question, returns one fixed answer."""
    async def cb(ctx, params):
        asked.append(params.message)
        return ElicitResult(action=action, content=content)
    return cb


SCORE = {"tempo": 100, "notes": [{"start": 0, "duration": 1, "pitch": "D4"}]}
BEAT = {"tempo": 100, "kit_map": {"BD": 53, "SN": 55}, "patterns": {"A": {"BD": "x.......x.......", "SN": "....x.......x..."}}}


# --------------------------------------------------------------------------- what tools/list says

@pytest.mark.anyio
async def test_tools_list_carries_types_titles_hints_and_a_cache_hint(home):
    async with Client(srv._server) as c:
        res = await c.list_tools()
        tools = {t.name: t for t in res.tools}
        assert len(tools) == 58 and "hear_take" in tools
        assert res.ttl_ms == 3_600_000 and res.cache_scope == "public", "the tool list never changes while the server runs"
        assert all(t.title for t in res.tools) and tools["record_to_tape"].title == "Record to tape"
        play = tools["play"].input_schema
        assert "Score" in play["$defs"] and {"tempo", "notes", "cc", "bends", "sustain", "swing"} <= set(play["$defs"]["Score"]["properties"])
        assert play["$defs"]["Note"]["properties"]["pitch"]["description"].startswith("MIDI number")
        assert "ready" not in tools["record_to_tape"].input_schema["properties"], "the form fills it, not the model"
        tape = tools["record_to_tape"].input_schema
        assert "$defs" not in tape and tape["properties"]["score"] == tools["validate_score"].input_schema["properties"]["score"] == {
            "type": "object", "additionalProperties": True, "description": 'a score document, the format play takes and get_guide("score") describes'}, \
            "the score format is published once, in play"
        sel = tools["select_sound"].input_schema["properties"]
        assert sel["kind"]["enum"] == ["synth", "drum"] and (sel["slot"]["minimum"], sel["slot"]["maximum"]) == (1, 8)
        assert set(tools["human_steps"].input_schema["properties"]["topic"]["enum"]) == set(srv.HUMAN_STEPS)
        assert {"play", "stop", "loop_in", "next_bar"} <= set(tools["tape"].input_schema["properties"]["action"]["enum"])
        assert tools["set_effect"].input_schema["properties"]["knobs"]["additionalProperties"]["type"] == "number", "the fazer takes a rate in Hz"
        assert tools["play"].output_schema is None and not [t.name for t in res.tools if t.output_schema and srv._names_no_field(t.output_schema)], \
            "a schema that names no field of the result says nothing, and is left out"
        assert '"title"' not in json.dumps([(t.input_schema, t.output_schema) for t in res.tools]), "titles generated from parameter names are left out"
        a = {n: t.annotations for n, t in tools.items()}
        assert a["get_status"].read_only_hint is True and a["play"].destructive_hint is False
        assert a["randomize_sound"].destructive_hint and a["load_sounds"].destructive_hint and not a["keep_sound"].destructive_hint and a["record_to_tape"].destructive_hint
        assert a["set_tempo"].idempotent_hint and a["select_sound"].idempotent_hint
        assert a["sound_search"].open_world_hint and a["soundcheck"].open_world_hint and a["listen_to_take"].open_world_hint and not a["play"].open_world_hint
        assert a["sounds"].read_only_hint and not a["sounds"].open_world_hint and not a["describe_sound"].read_only_hint
        assert [p.name for p in (await c.list_prompts()).prompts] == ["make_a_track"]


# Many clients send the whole tool list to the model with every request, so its size is paid for in every conversation.
# The count is the one a client can make: each tool as it comes over the wire, as JSON. When this fails, the list has grown:
# move how-to and history from a description into the guide it names, or raise the budget on purpose.
TOOL_LIST_BUDGET = 74_500       # characters; about 4 to a token
DESCRIPTION_LIMIT = 1_200       # of one tool: what it does, what it takes and what comes back. The rest is a guide's


def _size(tool) -> int:
    return len(json.dumps(tool.model_dump(by_alias=True, exclude_none=True)))


@pytest.mark.anyio
async def test_the_tool_list_stays_within_its_budget(home):
    async with Client(srv._server) as c:
        tools = (await c.list_tools()).tools
    sizes = sorted(((_size(t), t.name) for t in tools), reverse=True)
    total = sum(n for n, _ in sizes)
    assert total <= TOOL_LIST_BUDGET, f"the tool list takes {total:,} characters, over its budget of {TOOL_LIST_BUDGET:,}; the largest: {sizes[:8]}"
    long = {t.name: len(t.description) for t in tools if len(t.description) > DESCRIPTION_LIMIT}
    assert not long, f"longer than {DESCRIPTION_LIMIT:,} characters, so part of it belongs in a guide: {long}"


def test_an_output_schema_stays_only_when_it_names_a_field():
    assert srv._names_no_field(None) and srv._names_no_field({"type": "object", "additionalProperties": True})
    assert srv._names_no_field({"type": "object", "properties": {"result": {"type": "array", "items": {"type": "object", "additionalProperties": True}}}, "required": ["result"]})
    assert not srv._names_no_field({"type": "object", "properties": {"takes": {"type": "array"}, "total": {"type": "integer"}}})
    assert not srv._names_no_field({"type": "object", "properties": {"result": {"type": "object", "properties": {"id": {"type": "string"}}}}})


@pytest.mark.anyio
async def test_a_tool_without_a_published_schema_still_answers_with_structured_content(home):
    async with Client(srv._server) as c:
        assert _data(await c.call_tool("list_sessions", {})) == {"result": []}
        assert _data(await c.call_tool("get_status", {}))["mode"] == "freeform"
        assert isinstance(_data(await c.call_tool("job_status", {}))["jobs"], list)


# What left a description went into the guide that the description names. Each row: the tool, that guide, and phrases of the
# sentences that moved, none of which the guide had before (the phrases are long enough to be those sentences and no others).
MOVED = [("record_to_tape", "tape", ["listens whether the track is free where the part begins", "found is null when the tape does not tell",
                                     "no tempo change is sent, which would cancel the arm", "neither the track nor an earlier take on it can be seen"]),
         ("stream_to_tape", "tape", ["first sends a quiet chirp through the input and records nothing when it is not heard", "the lag between sent and heard audio, about 200 ms",
                                     "0.94 was measured", "feeds only the vocoder and the sampler", "waits count_in_beats at `tempo`"]),
         ("speak_through_vocoder", "tape", ["waveform 0, formant 64, bands 120, mix 0", "velocity about 90", "the last chord holds to the end",
                                            "100 ms through the vocoder and 200 ms on the dry input path"]),
         ("listen_to_take", "listening", ["A request is never sent twice by itself", "Google may still bill a request it has received",
                                          "saves the excerpt and a review with the source's timestamps", "does not touch the Field"]),
         ("soundcheck", "sounds", ["shows its connect screen", "a synth sound for 20 s, a kit's 24 keys", "the sound that was selected is selected again afterwards",
                                   "the recording can be heard and looked at under its id"]),
         ("author_synth_preset", "sounds", ["none has been heard yet", "lowercase letters, digits, space, '-' and '#', 12 characters", "the first way is quicker"]),
         ("run_sequencer", "sequencers", ["back with their strength and length", "play and record_to_tape catch them the same way", "its notes would go into the sequencer like any others"])]


@pytest.mark.anyio
async def test_what_left_a_description_is_in_the_guide_it_names(home):
    async with Client(srv._server) as c:
        tools = {t.name: t for t in (await c.list_tools()).tools}
        for name, topic, words in MOVED:
            assert f'get_guide("{topic}")' in tools[name].description, name
            guide = " ".join(_text(await c.call_tool("get_guide", {"topic": topic})).split())       # a guide's lines break anywhere
            assert not [w for w in words if w not in guide], (name, topic)


@pytest.mark.anyio
async def test_no_text_the_model_reads_names_a_merged_tool_or_a_guide_that_is_not_there(home):
    """A tool that was merged into another must not be left behind in a description, a guide, the instructions or, anywhere in
    the package, an error's hint. And every guide that any of these names is one get_guide has."""
    import importlib
    import inspect
    import pkgutil
    import re
    from typing import get_args
    import op_bridge
    from op_bridge import knowledge
    topics = set(get_args(srv.GuideTopic))
    async with Client(srv._server) as c:
        tools = {t.name: t for t in (await c.list_tools()).tools}
    guides = {t: knowledge.guide(t) for t in topics - {"manual", "midi"}}      # those two are Teenage Engineering's
    read = {**{f"description of {n}": t.description + json.dumps(t.input_schema) for n, t in tools.items()},
            **{f"guide {t}": text for t, text in guides.items()}, "instructions": srv.INSTRUCTIONS, "human_steps": json.dumps(srv.HUMAN_STEPS),
            **{f"{m.name}.py": inspect.getsource(importlib.import_module(f"op_bridge.{m.name}")) for m in pkgutil.iter_modules(op_bridge.__path__)}}
    assert "server.py" in read and "soundcheck.py" in read
    for where, text in read.items():
        assert not [w for w in ("list_seeds", "get_seed", "list_jobs") if re.search(rf"\b{w}\b", text)], where
        assert set(re.findall(r'get_guide\("([a-z_]+)"', text)) <= topics, where
    assert set(guides) == topics - {"manual", "midi"} and all(len(g) > 200 for g in guides.values())


@pytest.mark.anyio
async def test_schema_refuses_bad_arguments_before_the_device_is_touched(home, field_log):
    async with Client(srv._server) as c:
        r = await c.call_tool("select_sound", {"kind": "synth", "slot": 9})
        assert r.is_error and "slot" in _text(r) and "less than or equal to 8" in _text(r)
        r = await c.call_tool("select_sound", {"kind": "piano", "slot": 1})
        assert r.is_error and "'synth' or 'drum'" in _text(r)
        r = await c.call_tool("set_device_state", {"slot": 3})
        assert r.is_error and "no argument 'slot'; it takes mode, synth_slot" in _text(r), "a misspelt argument would leave the default in force"
        assert not (await c.call_tool("get_status", {"random_string": "x"})).is_error, "what a client adds to a tool without arguments"
        r = await c.call_tool("human_steps", {"topic": "make_coffee"})
        assert r.is_error and "Input should be" in _text(r)
        assert field_log.sent == [], "nothing reached the Field"
        # the fazer's rate in Hz is a float, which the schema now admits
        d = _data(await c.call_tool("set_effect", {"knobs": {"rate_hz": 2.5, "depth": 100}, "fx_type": "fazer"}))
        assert d["effect"] == "fazer" and ("cc", "fx3", srv.FX.fazer_rate_cc(2.5)) in field_log.sent and ("cc", "fx4", 100) in field_log.sent
        # a score with an unknown automation parameter is a problem to read, not a crash
        v = _data(await c.call_tool("validate_score", {"score": {**SCORE, "cc": [{"param": "cutoff", "points": [[0, 1]]}]}}))
        assert v["ok"] is False and any("cutoff" in p for p in v["problems"]) and v["events"] is None
        # remote clients often send the score as JSON text; it is parsed
        v = _data(await c.call_tool("validate_score", {"score": json.dumps(SCORE)}))
        assert v["ok"] is True and v["events"] > 0
        # a score of the wrong shape comes back as problems too, and every one of them; play and record_to_tape refuse it outright
        wrong = {**SCORE, "tempo": 900, "notes": [{"start": 0, "pitch": "C4"}, {"start": -1, "duration": 1, "pitch": "C4"}]}
        v = _data(await c.call_tool("validate_score", {"score": wrong}))
        assert v["ok"] is False and [p.split(":")[0] for p in v["problems"]] == ["tempo", "notes.0.duration", "notes.1.start"], v
        r = await c.call_tool("play", {"score": wrong})
        assert r.is_error and "notes.0.duration" in _text(r)
        # record_to_tape takes the score as a plain object, so the call itself names every field that is wrong, and where the format is
        sent = list(field_log.sent)
        r = await c.call_tool("record_to_tape", {"score": wrong})
        assert r.is_error and all(p in _text(r) for p in ("tempo:", "notes.0.duration:", "notes.1.start:", "the format play takes", 'get_guide("score")')), _text(r)
        r = await c.call_tool("record_to_tape", {"score": {**SCORE, "tempi": 100}})
        assert r.is_error and "tempi" in _text(r), "a field the format does not have is refused, not dropped"
        assert field_log.sent == sent, "nothing more reached the Field"
        # ids stay inside the session folder
        r = await c.call_tool("get_take", {"take_id": "../../config"})
        assert r.is_error and "not a take id" in _text(r)


# --------------------------------------------------------------------------- resources and audio

@pytest.mark.anyio
async def test_take_resources_and_the_audio_block(home):
    wav = _take("take-proto")
    async with Client(srv._server) as c:
        templates = {t.uri_template for t in (await c.list_resource_templates()).resource_templates}
        assert {"opbridge://guide/{topic}", "opbridge://takes/{id}.json", "opbridge://takes/{id}.png", "opbridge://takes/{id}.wav"} <= templates
        g = await c.read_resource("opbridge://guide/score")
        assert "tempo" in g.contents[0].text and g.ttl_ms == 300_000 and g.cache_scope == "private"
        j = await c.read_resource("opbridge://takes/take-proto.json")
        assert j.contents[0].mime_type == "application/json" and json.loads(j.contents[0].text)["wav"] == wav
        w = await c.read_resource("opbridge://takes/take-proto.wav")
        assert w.contents[0].mime_type == "audio/wav" and base64.b64decode(w.contents[0].blob)[:4] == b"RIFF"
        p = await c.read_resource("opbridge://takes/take-proto.png")
        assert p.contents[0].mime_type == "image/png" and base64.b64decode(p.contents[0].blob)[:4] == b"\x89PNG"
        with pytest.raises(MCPError):
            await c.read_resource("opbridge://takes/nope.wav")
        h = await c.call_tool("hear_take", {"id": "take-proto", "start_s": 0.5, "seconds": 1.0, "format": "wav"})
        assert not h.is_error and h.content[0].type == "audio" and h.content[0].mime_type == "audio/wav"
        assert _text(h) == "0.50 to 1.50 s of the 2.00 s of take-proto, 16-bit WAV, channels 1 and 2."
        raw = io.BytesIO(base64.b64decode(h.content[0].data))
        assert sf.info(raw).subtype == "PCM_16"
        raw.seek(0)
        x, sr = sf.read(raw, always_2d=True)
        assert sr == 44100 and x.shape == (44100, 2)
        m = await c.call_tool("hear_take", {"id": "take-proto", "start_s": 0.5, "seconds": 1.0})
        assert not m.is_error and m.content[0].type == "audio" and m.content[0].mime_type == "audio/mpeg" and m.structured_content is None
        assert _text(m) == "0.50 to 1.50 s of the 2.00 s of take-proto, MP3, channels 1 and 2 mixed to mono."
        heard = sf.info(io.BytesIO(base64.b64decode(m.content[0].data)))
        assert heard.format == "MP3" and heard.channels == 1 and heard.samplerate == 44100 and len(m.content[0].data) < len(h.content[0].data) / 10
        r = await c.call_tool("hear_take", {"id": "take-proto", "start_s": 5.0})
        assert r.is_error and "past the end" in _text(r)
        r = await c.call_tool("hear_take", {"id": "take-proto", "format": "flac"})
        assert r.is_error and "'mp3' or 'wav'" in _text(r)
        listed = _data(await c.call_tool("list_takes", {}))
        assert listed == {"takes": [{"id": "take-proto", "kind": "take", "seconds": 2.0, "notes_heard": 1, "peak_db": -8.0, "tape_track": None}], "total": 1}
        assert _data(await c.call_tool("list_takes", {"kind": "tape", "limit": 5})) == {"takes": [], "total": 0}
        assert _data(await c.call_tool("list_takes", {"kind": "seed"})) == {"takes": [], "total": 0}, "the seeds are a kind of their own, from their own folder"
        for wrong in ({"kind": "seeds"}, {"limit": 0}, {"limit": 201}):
            assert (await c.call_tool("list_takes", wrong)).is_error, wrong
        assert _data(await c.call_tool("get_status", {}))["takes"] == ["take-proto"]


# --------------------------------------------------------------------------- forms for the human

@pytest.mark.anyio
async def test_forms_ask_the_human_when_the_client_can_show_them(home, field_log):
    asked: list[str] = []
    async with Client(srv._server, elicitation_callback=_answer(asked, {"track": "T2", "ready": True})) as c:
        d = _data(await c.call_tool("record_to_tape", {"score": SCORE, "name": "form"}))
        assert d["recorded"] is True and d["tape_track"] == 2
        assert len(asked) == 1 and "hold shift and press record" in asked[0]
        assert srv.get_take(d["take_id"])["tape_track"] == 2, "the record remembers the track the human named"
        assert ("cc", "tape_stop", 127) in field_log.sent
    sent = len(field_log.sent)
    async with Client(srv._server, elicitation_callback=_answer(asked, action="decline")) as c:
        d = _data(await c.call_tool("record_to_tape", {"score": SCORE}))
        assert d["recorded"] is False and "declined" in d["aborted"] and len(field_log.sent) == sent, "nothing went to the Field"
        d = _data(await c.call_tool("play_drums", {"pattern": BEAT, "to_tape": True, "record": False}))
        assert d["played"] is False and "declined" in d["aborted"] and "grid" in d
        d = _data(await c.call_tool("play_drums", {"pattern": BEAT, "record": False}))
        assert d["played"] is True and d["to_tape"] is False, "off the tape there is nothing to ask"
        d = _data(await c.call_tool("stream_to_tape", {"wav_path": _take("take-dry"), "start": "now"}))
        assert d["streamed"] is False and "declined" in d["aborted"] and "usb audio" in asked[-1] and "press play" in asked[-1]
        assert len(asked) == 4
    async with Client(srv._server, elicitation_callback=_answer(asked, {"ready": False})) as c:
        d = _data(await c.call_tool("play_drums", {"pattern": BEAT, "to_tape": True, "record": False}))
        assert d["played"] is False and "ready = false" in d["aborted"]
    async with Client(srv._server) as c:   # a client without forms: the tool runs as before and the model relays human_steps
        d = _data(await c.call_tool("record_to_tape", {"score": SCORE}))
        assert d["recorded"] is True and d["tape_track"] is None
    assert len(asked) == 5


@pytest.mark.anyio
async def test_a_sound_goes_onto_the_field_from_a_client(home, monkeypatch):
    """Nobody is asked for anything: the bridge opens the Field's files itself."""
    field = connect(monkeypatch, srv, VirtualField({"synth 3": preset("fm", "big bottom")}))
    shelve(home, preset("dimension", "glass"))
    asked: list[str] = []
    async with Client(srv._server, elicitation_callback=_answer(asked, action="decline")) as c:
        assert _data(await c.call_tool("load_sounds", {"sounds": {"synth 3": "glass"}}))["loaded"]["synth 3"] == {"now": "glass", "before": "big bottom"}
        assert _data(await c.call_tool("sounds", {"name": "synth 3"}))["sound"] == "glass" and _data(await c.call_tool("keep_sound", {"slot": "synth 3", "name": "x"}))["kept"] is False
        d = _data(await c.call_tool("load_sounds", {"sounds": {"synth 3": "big bottom"}, "wait": False}))
        assert d["status"] == "running" and d["kind"] == "load_sounds"
        for _ in range(60):
            st = _data(await c.call_tool("job_status", {"job_id": d["job_id"]}))
            if st["status"] != "running":
                break
            await anyio.sleep(0.05)
        assert st["status"] == "done" and field.slots["synth 3"].name == "big bottom" and asked == []


@pytest.mark.anyio
async def test_master_effect_form_remembers_the_answer(home, field_log):
    asked: list[str] = []
    async with Client(srv._server) as c:
        r = await c.call_tool("set_master_effect", {"knobs": {"range": 64}})
        assert r.is_error and "unknown" in _text(r)
    async with Client(srv._server, elicitation_callback=_answer(asked, {"fx_type": "delay"})) as c:
        d = _data(await c.call_tool("set_master_effect", {"knobs": {"2": 30}}))
        assert d["set"] == {"2": 30} and ("cc", "master_fx2", 30) in field_log.sent and asked == [], "a position is the same knob on every effect: no need to ask"
        d = _data(await c.call_tool("set_master_effect", {"knobs": {"range": 64}}))
        assert d["master_effect"] == "delay" and d["set"] == {"range": 64} and ("cc", "master_fx1", 64) in field_log.sent
        assert len(asked) == 1 and "T3" in asked[0] and read_state()["master_fx"] == "delay"
    async with Client(srv._server) as c:   # remembered: no form is needed any more
        assert _data(await c.call_tool("set_master_effect", {"knobs": {"feedback": 90}}))["master_effect"] == "delay"
    assert len(asked) == 1


# --------------------------------------------------------------------------- guards the review found open

def test_guided_mode_gaps_are_closed(home):
    cfg = Config.load(); cfg.mode = "guided"; cfg.constraints.allow_sound_select = False; cfg.constraints.allow_transport = False; cfg.save()
    with pytest.raises(ToolError, match="select_sound"):
        srv.set_parameters({"slot_select": 3})
    with pytest.raises(ToolError, match="set_tempo"):
        srv.set_parameters({"tempo": 60})
    score = Score(tempo=100, notes=[Note(start=0, duration=1, pitch="C4")], cc=[Automation(param="slot_select", points=[[0, 3]])], send_clock=False)
    assert any("selects a sound" in p for p in validate(score, cfg))
    out = srv.compile_drum_pattern(BEAT)
    assert out["problems"] == [] and out["score"]["send_clock"] is False, "transport is the human's: the clock is dropped and the beat still plays"
    with pytest.raises(ToolError, match="list of strings"):
        srv.set_constraints({"allowed_slots": "synth 1"})
    with pytest.raises(ToolError, match="takes numbers"):
        srv.set_constraints({"tempo": "fast"})
    with pytest.raises(ToolError, match="true or false"):
        srv.set_constraints({"allow_master": "no"})
    assert Config.load().constraints.tempo is None and Config.load().constraints.allowed_slots is None


def test_ids_stay_where_they_belong(home):
    assert session.new_id("../../x").startswith("x-"), "a take name cannot leave the session folder"
    a = srv._run_or_job("test", "same", 100.0, False, lambda job: {"ok": True})
    b = srv._run_or_job("test", "same", 100.0, False, lambda job: {"ok": True})
    assert a["job_id"] != b["job_id"], "two jobs started in the same second keep distinct ids"
    for j in (a, b):
        for _ in range(100):
            if srv.job_status(j["job_id"])["status"] != "running":
                break
            time.sleep(0.05)
        assert srv.job_status(j["job_id"])["result"] == {"ok": True}


def test_describe_kit_key_reports_what_the_file_holds(home, monkeypatch):
    from op_bridge import kits as KT, library as LB
    kit = preset("drum", "proto")
    connect(monkeypatch, srv, VirtualField({"drum 2": kit}))
    srv._read_slots(srv._cfg(), None, ["drum 2"])
    km = KT.KitMap(kit_name="proto", slot=2, sound=LB.content_key(kit), roles={"BD": 53, "SN": 55},
                   keys={53: KT.KitKey(midi=53, field_name="F2", label="kick", source="audio", confidence=0.8),
                         55: KT.KitKey(midi=55, field_name="G2", label="snare", notes="by ear", source="human", confidence=1.0)})
    KT.save_kit_map(home, 2, km)
    # a model's label never displaces the owner's, and the response says what was kept; the role binding survives the merge
    out = srv.describe_kit_key(2, "G2", label="rim", role="RS")
    assert out["key"]["label"] == "snare" and out["key"]["source"] == "human" and "outranks" in out["note"]
    kept = srv.sounds("drum 2")["kit"]
    assert out["roles"]["RS"] == kept["roles"]["RS"] == 55 and kept["roles"]["BD"] == 53 and kept["keys"]["55"]["notes"] == "by ear"
    # the owner's own word replaces it
    out = srv.describe_kit_key(2, 55, label="rim", by_human=True)
    assert out["key"]["label"] == "rim" and "note" not in out and srv.sounds("drum 2")["kit"]["keys"]["55"]["label"] == "rim"
