"""What a score plays and what is refused before anything sounds: swing, doubled notes, lanes, tempo, and the guided-mode
rules, which must not depend on whether a control is given by name or by number."""
import json
import re

import pytest

from mcp.server.mcpserver.exceptions import ToolError

from op_bridge import drums as DR, server as srv, session
from op_bridge.device import CC
from op_bridge.score import Note, Score, cc_group, compile_events, played_notes, validate
from op_bridge.session import Config, Constraints


@pytest.fixture
def home(tmp_path, monkeypatch):
    d = tmp_path / "home"
    d.mkdir()
    monkeypatch.setenv("OP_BRIDGE_HOME", str(d))
    monkeypatch.setattr(session, "HOME", str(d))
    monkeypatch.setattr(srv, "HOME", str(d))
    return str(d)


def _guided(**constraints):
    cfg = Config(mode="guided", constraints=Constraints(**constraints))
    cfg.save()
    return cfg


def _played(**score):
    s = Score(tempo=60, send_clock=False, **score)
    return [(round(a, 3), round(b, 3), m) for a, b, m in played_notes(compile_events(s))]


# --------------------------------------------------------------------------- what sounds

@pytest.mark.parametrize("beats", [0.25, 0.3, 1 / 3, 0.6, 2 / 3, 0.7, 1.2, 1.4, 3.3])
@pytest.mark.parametrize("tempo", [60, 80, 97, 120])
def test_a_chord_is_let_go_before_the_next_one_goes_down(tempo, beats):
    """0.6 + 0.3 and 3 x 0.3 are the same beat, though not the same number: five voices are never ten."""
    score = Score(tempo=tempo, notes=[Note(start=i * beats, duration=beats, pitch=48 + i % 3 + p) for i in range(24) for p in (0, 4, 7, 11, 14)])
    assert validate(score, Config()) == []
    down, most = set(), 0
    for e in compile_events(score):
        if e.kind in ("note_on", "note_off"):
            (down.add if e.kind == "note_on" else down.discard)(e.a)
            most = max(most, len(down))
    assert most == 5 and not down


@pytest.mark.parametrize("swing, offbeat", [(0, 0.5), (0.5, 0.625), (0.667, 0.667), (1.0, 0.75)])
def test_swing_means_the_same_in_a_score_and_in_a_drum_grid(swing, offbeat):
    line = _played(swing=swing, notes=[{"start": i / 2, "duration": 0.25, "pitch": 60 + i} for i in range(4)])
    assert [a for a, _, _ in line] == pytest.approx([0, offbeat, 1, 1 + offbeat], abs=0.001)
    grid = DR.compile_drums(DR.parse_pattern({"tempo": 60, "swing": swing, "steps_per_bar": 8, "patterns": {"A": {"CH": "xxxx...."}}}))
    assert [n.start for n in grid.notes] == pytest.approx([a for a, _, _ in line], abs=0.001) and grid.swing == 0, "already in the grid's notes"


def test_a_swung_legato_line_stays_legato_and_no_note_goes_backwards():
    line = _played(swing=1.0, notes=[{"start": i / 2, "duration": 0.5, "pitch": 60 + i} for i in range(4)] + [{"start": 2.5, "duration": 0.01, "pitch": 70}])
    assert all(line[i][1] == pytest.approx(line[i + 1][0], abs=0.001) for i in range(3)) and all(b > a for a, b, _ in line)


def test_a_swung_note_never_ends_before_it_starts():
    line = _played(swing=1.0, notes=[{"start": 0.5, "duration": 0.1, "pitch": 60}, {"start": 0.6, "duration": 0.4, "pitch": 62}])
    assert sorted(m for *_, m in line) == [60, 62], "a note that ends before it starts is never let go of"
    assert all(end > start for start, end, _ in line)


def test_the_same_key_twice_at_once_is_one_hit():
    twice = [{"start": 0, "duration": 0.2, "pitch": "C4", "velocity": 60}, {"start": 0, "duration": 1, "pitch": 60, "velocity": 110}, {"start": 0.5, "duration": 1, "pitch": 60}]
    assert _played(notes=twice) == [(0, 0.498, 60), (0.5, 1.5, 60)]
    on = [e for e in compile_events(Score(tempo=60, notes=twice, send_clock=False)) if e.kind == "note_on"]
    assert [e.b for e in on] == [110, 96] and len(on) == 2


def test_a_lane_plays_in_time_order_and_two_points_on_a_beat_jump():
    def lane(points, **kw):
        s = Score(tempo=60, send_clock=False, notes=[], cc=[{"param": "fx1", "points": points, **kw}], length_beats=2)
        return [(round(e.t, 2), e.b) for e in compile_events(s) if e.kind == "cc"]
    assert lane([[1, 40], [0, 10]], step=True) == lane([[0, 10], [1, 40]], step=True) == [(0, 10), (1, 40)]
    jump = lane([[0, 10], [1, 10], [1, 90], [2, 90]])
    assert jump == [(0, 10), (1, 90)], "nothing is sent while a value stays the same"
    bend = Score(tempo=60, send_clock=False, notes=[], bends=[{"points": [[0, 0], [2, 0], [2, 4096], [4, 4096]]}])
    assert [(e.t, e.a) for e in compile_events(bend) if e.kind == "bend"] == [(0, 0), (2, 4096)], "a bend that stays put is sent once"
    assert lane([[0, 90], [1, 90], [1, 10], [2, 10]]) == [(0, 90), (1, 10)], "points on one beat keep the order they were written in"
    ramp = lane([[0, 0], [1, 127]])
    assert lane([[1, 127], [0, 0]]) == ramp, "the points may come in any order"
    assert ramp[0] == (0, 0) and ramp[-1] == (1, 127) and [v for _, v in ramp] == sorted({v for _, v in ramp}) and len(ramp) > 100


def test_a_score_lasts_until_its_last_event_of_any_kind():
    note = {"start": 0, "duration": 1, "pitch": 60}
    for last in ({"sustain": [{"start": 0, "end": 8}]}, {"cc": [{"param": "fx1", "points": [[0, 0], [8, 9]]}]}, {"bends": [{"points": [[8, 0]]}]}, {"length_beats": 8}):
        assert Score(tempo=60, tail_seconds=0, notes=[note], **last).seconds() == 8, last


# --------------------------------------------------------------------------- what is refused

def test_a_score_may_carry_a_name_and_a_comment(home):
    labelled = {"name": "riff", "comment": "the hook", "tempo": 100, "notes": [{"start": 0, "duration": 1, "pitch": 60}]}
    assert srv.validate_score(labelled)["ok"] and "name" not in Score.model_validate(labelled).model_dump()


def test_a_misspelt_field_is_named_and_not_dropped(home):
    note = {"start": 0, "duration": 1, "pitch": "C4"}
    for wrong, where in (({"swng": 0.5}, "swng"), ({"notes": [{**note, "vel": 90}]}, "notes.0.vel"), ({"cc": [{"param": "fx1", "points": [[0, 1]], "chanel": 2}]}, "cc.0.chanel"),
                         ({"sustain": [{"start": 0, "end": 1, "value": 3}]}, "sustain.0.value")):
        out = srv.validate_score({"tempo": 100, "notes": [note], **wrong})
        assert out["ok"] is False and [p.split(":")[0] for p in out["problems"]] == [where], out
        with pytest.raises(ToolError, match=where):
            srv.play({"tempo": 100, "notes": [note], **wrong})


def test_one_mistake_is_reported_once(home):
    out = srv.validate_score({"tempo": 100, "notes": [{"start": i, "duration": 1, "pitch": "C9"} for i in range(5)]})
    assert out["problems"] == ["pitch C9 is outside the useful range C1-C8"]


def test_a_tempo_the_field_cannot_run_at_needs_the_clock_off(home):
    fast = {"tempo": 200, "notes": [{"start": 0, "duration": 1, "pitch": "C4"}]}
    assert "40 to 180 BPM" in srv.validate_score(fast)["problems"][0] and "set send_clock to false" in srv.validate_score(fast)["problems"][0]
    assert srv.validate_score({**fast, "send_clock": False})["ok"]
    drums = srv.compile_drum_pattern({"tempo": 200, "patterns": {"A": {"BD": "x..............."}}})
    assert drums["problems"] == [] and drums["score"]["send_clock"] is False and "the MIDI clock is left out" in drums["summary"]["warnings"][0], "a pattern cannot say so itself"


def test_values_the_field_cannot_take_are_named(home):
    bad = {"tempo": 100, "notes": [{"start": 0, "duration": 1, "pitch": "C4"}],
           "cc": [{"param": "fx1", "points": [[0, 10], [1, 200]]}, {"param": "fx2", "points": [[-1, 5]]}, {"param": "mixer_volume", "points": [[0, 5]], "channel": 17},
                  {"param": "wobble", "points": [[0, 5]]}],
           "bends": [{"points": [[0, 9000]]}], "sustain": [{"start": 2, "end": 1}]}
    text = " | ".join(srv.validate_score(bad)["problems"])
    for part in ("automation of fx1: value 200 at beat 1 is outside 0 to 127", "automation of fx2: beat -1 is before the start", "channel 17 is outside 1 to 16",
                 "wobble", "pitch bend: value 9000", "the end must come after the start"):
        assert part in text, (part, text)


def test_every_control_has_a_group_and_a_number_is_judged_like_its_name(home):
    assert {name: cc_group(name) for name in CC if cc_group(name) == "unknown"} == {}
    assert all(cc_group(name) == cc_group(number) == cc_group(str(number)) for name, number in CC.items())
    cfg = _guided(allow_sound_design=False, allow_master=False, allow_mixer=False, allow_transport=False, allow_sound_select=False)
    for param, words in {"engine1": "sound design", 46: "sound design", "midi_lfo1": "sound design", "master_fx1": "master bus", "91": "master bus", "mixer_pan": "mixer",
                         7: "mixer", "tape_play": "transport", 106: "transport", 107: "transport", 102: "selects a sound"}.items():
        s = Score(tempo=100, notes=[], cc=[{"param": param, "points": [[0, 1]]}], length_beats=1, send_clock=False)
        assert any(words in p for p in validate(s, cfg)), (param, validate(s, cfg))
    pedal = Score(tempo=100, notes=[], cc=[{"param": 64, "points": [[0, 1]]}], length_beats=1, send_clock=False)
    assert validate(pedal, cfg) == [], "the sustain pedal is part of playing"
    for given in ({"engine2": 3}, {"47": 3}):
        with pytest.raises(ToolError, match="reserved for the human"):
            srv.set_parameters(given)
    for given, tool in (({"master_fx1": 3}, "set_master"), ({"70": 3}, "set_master"), ({"mixer_pan": 3}, "set_mixer"), ({"tempo": 3}, "set_tempo")):
        with pytest.raises(ToolError, match=f"use {tool}"):
            srv.set_parameters(given)


def test_an_allowed_list_reads_names_and_numbers_alike(home):
    cfg = _guided(allowed_cc_params=["fx1", "47"])
    def verdict(param):
        return validate(Score(tempo=100, notes=[], cc=[{"param": param, "points": [[0, 1]]}], length_beats=1, send_clock=False), cfg)
    assert verdict("fx1") == verdict(CC["fx1"]) == verdict("engine2") == [] and "allowed list" in verdict("fx2")[0] and "allowed list" in verdict(CC["fx2"])[0]
    assert "TE documents" in verdict(119)[0]


def test_the_session_tempo_holds_for_scores_sweeps_and_set_tempo(home):
    cfg = _guided(tempo_range=[80, 100])
    note = [{"start": 0, "duration": 1, "pitch": 60}]
    assert validate(Score(tempo=90, notes=note), cfg) == [] and any("80 to 100" in p for p in validate(Score(tempo=120, notes=note), cfg))
    sweep = Score(tempo=90, notes=note, cc=[{"param": "tempo", "points": [[0, 0], [1, 127]]}])
    assert any("automation of the tempo runs from 40 to 180" in p for p in validate(sweep, cfg))
    with pytest.raises(ToolError, match="80 to 100"):
        srv.set_tempo(120)
    fixed = _guided(tempo=96)
    assert any("must be 96" in p for p in validate(Score(tempo=97, notes=note), fixed))
    locked = _guided(allow_tempo_change=False)
    assert any("reserved for the human" in p for p in validate(sweep, locked))
    assert any(p.startswith("send_clock: a clock at the score's tempo") for p in validate(Score(tempo=90, notes=note), locked)) and validate(Score(tempo=90, notes=note, send_clock=False), locked) == []
    assert validate(Score(tempo=96, notes=note), _guided(allow_tempo_change=False, tempo=96)) == [], "the session's own tempo changes nothing"


def test_a_score_does_not_reach_past_the_allowed_slots(home):
    pick = Score(tempo=100, notes=[], cc=[{"param": "slot_select", "channel": 3, "points": [[0, 127]]}], length_beats=1, send_clock=False)
    assert validate(pick, _guided()) == [] and any("use select_sound" in p for p in validate(pick, _guided(allowed_slots=["synth 1"])))


# --------------------------------------------------------------------------- the examples in the guides

def _example(topic):
    """The first JSON document in a guide, without its // remarks."""
    text = re.sub(r"\s+//.*", "", srv.get_guide(topic))
    return text[text.index("{\n"):]


def test_every_guides_example_is_accepted_by_its_tool(home):
    decode = json.JSONDecoder().raw_decode
    score, _ = decode(_example("score"))
    assert srv.validate_score(score)["ok"] is True
    pattern, _ = decode(_example("drums"))
    assert srv.compile_drum_pattern(pattern)["problems"] == []
    chords = [json.loads(re.search(r'{"chords": \[({.*?}), \.\.\.\]}', srv.get_guide("arrangement"))[1])]
    arrangement, _ = decode(_example("arrangement").replace('"score": {...}', f'"score": {json.dumps(score)}').replace('"chords": [...]', f'"chords": {json.dumps(chords)}')
                            .replace('"pattern": {...}', f'"pattern": {json.dumps(pattern)}'))
    parts = srv.compile_arrangement(arrangement)["parts"]
    assert {name: (p["problems"], p["sections_with_clips"]) for name, p in parts.items()} == {"keys": ([], ["intro", "A", "B", "A", "intro"]), "drums": ([], ["A", "B", "A"])}, parts
