"""The node-based arrangement compiles to one score per part with sections in path order."""
import pytest

from op_bridge.arrangement import compile_arrangement
from op_bridge.score import compile_events

DOC = {
    "tempo": 120, "beats_per_bar": 4,
    "nodes": {
        "intro": {"type": "section", "bars": 1},
        "A": {"type": "section", "bars": 2},
        "B": {"type": "section", "bars": 1},
        "keys": {"type": "part", "sound": {"kind": "synth", "slot": 2}, "track": 2,
                 "clips": {"intro": {"chords": [{"notes": ["C3", "E3", "G3"], "beats": 4}]},
                           "A": {"chords": [{"notes": ["F3", "A3"], "beats": 2, "rhythm": "x.x."}, {"notes": ["G3", "B3"], "beats": 2}]},
                           "B": {"as": "intro", "transpose": 12}}},
        "drums": {"type": "part", "sound": {"kind": "drum", "slot": 1}, "track": 1,
                  "clips": {"A": {"pattern": {"kit_map": {"BD": 53, "CH": 60}, "patterns": {"a": {"BD": "x.......", "CH": "x.x.x.x."}}, "steps_per_bar": 8}}}},
        "sweep": {"type": "automation", "part": "keys", "param": "fx3", "sections": {"A": [[0, 20], [8, 100]]}},
    },
    "edges": [["intro", "A"], ["A", "B"], ["B", "A"]],
}


def test_edges_walk_and_sections_place_clips_in_order():
    out = compile_arrangement(DOC)
    assert out["order"] == ["intro", "A", "B", "A"] and out["total_bars"] == 6 and out["seconds"] == 12.0
    keys = out["parts"]["keys"].score
    starts = sorted({n.start for n in keys.notes})
    assert starts[0] == 0.0                                   # intro chord at the top
    assert any(abs(s - 4.0) < 1e-9 for s in starts)           # A starts at bar 2
    b_notes = [n for n in keys.notes if 12.0 <= n.start < 16.0]
    assert b_notes and {n.midi for n in b_notes} == {60, 64, 67}   # B reuses the intro an octave up
    # one lane per time through A, so the knob is not dragged back across the B between them
    assert [(lane.param, lane.points) for lane in keys.cc] == [("fx3", [[4.0, 20], [12.0, 100]]), ("fx3", [[16.0, 20], [24.0, 100]])]
    drums = out["parts"]["drums"].score
    assert drums.notes and all(4.0 <= n.start < 24.0 for n in drums.notes)   # only during the two A passes
    assert len([n for n in drums.notes if n.midi == 53]) == 4                # one bar clip looped over 2 bars, twice
    assert "keys" in out["timeline"] and "drums" in out["timeline"]
    assert len(compile_events(keys)) > 0


def test_clip_longer_than_its_section_is_an_error():
    bad = dict(DOC, nodes=dict(DOC["nodes"], intro={"type": "section", "bars": 1}))
    bad["nodes"]["keys"] = dict(DOC["nodes"]["keys"], clips=dict(DOC["nodes"]["keys"]["clips"], intro={"chords": [{"notes": ["C3"], "beats": 8}]}))
    with pytest.raises(ValueError, match="section 'intro'"):
        compile_arrangement(bad)


def test_unknown_section_in_order_is_a_helpful_error():
    with pytest.raises(ValueError, match="not section nodes"):
        compile_arrangement(dict(DOC, edges=None, order=["intro", "Z"]))


def _song(clips, sections=(("A", 1), ("B", 1)), part=None, **nodes):
    """An arrangement of one part named "keys" over sections of 4/4 at 60 BPM, so beats are seconds."""
    return {"tempo": 60, "nodes": {**{n: {"type": "section", "bars": bars} for n, bars in sections},
                                   "keys": {"type": "part", "sound": {"kind": "synth", "slot": 1}, "clips": clips, **(part or {})}, **nodes},
            "order": [n for n, _ in sections]}


def _keys(doc):
    return compile_arrangement(doc)["parts"]["keys"]


def test_a_clips_controls_bends_and_pedal_come_along_and_repeat_with_it():
    clip = {"score": {"notes": [{"start": 0, "duration": 1, "pitch": 60}], "cc": [{"param": "fx1", "points": [[0, 10], [1, 90]]}],
                      "bends": [{"points": [[0, 0], [1, 2000]]}], "sustain": [{"start": 0, "end": 1}], "length_beats": 2}}
    s = _keys(_song({"B": clip})).score
    assert [n.start for n in s.notes] == [4, 6], "twice in the section it belongs to"
    assert [lane.points for lane in s.cc] == [[[4, 10], [5, 90]], [[6, 10], [7, 90]]] and [b.points[0][0] for b in s.bends] == [4, 6]
    assert [(p.start, p.end) for p in s.sustain] == [(4, 5), (6, 7)]
    held = {"score": {"notes": [{"start": 0, "duration": 4, "pitch": 60}], "sustain": [{"start": 0, "end": 4.5}]}}
    s = _keys(_song({"A": held, "B": held})).score
    assert [n.start for n in s.notes] == [0, 4], "a pedal that is let go a little late makes its clip no longer"


def test_a_ramp_that_outlasts_its_section_is_cut_at_the_value_it_has_there():
    clip = {"score": {"notes": [{"start": 0, "duration": 1, "pitch": 60}], "length_beats": 4, "bends": [{"points": [[3, 0], [5, 8000]]}],
                      "cc": [{"param": "fx1", "points": [[0, 0], [8, 100]]}, {"param": "fx2", "points": [[0, 7], [8, 100]], "step": True}, {"param": "fx3", "points": [[4, 9], [6, 1]]}]}}
    s = _keys(_song({"A": clip})).score
    assert [lane.points for lane in s.cc] == [[[0, 0], [4, 50]], [[0, 7]], [[4, 9]]] and s.bends[0].points == [[3, 0], [4, 4000]]


def test_a_reused_clip_keeps_everything_and_only_its_notes_move():
    clip = {"score": {"notes": [{"start": 0, "duration": 1, "pitch": "C3"}], "cc": [{"param": "fx1", "points": [[0, 10]]}], "length_beats": 4}}
    s = _keys(_song({"A": clip, "B": {"as": "A", "transpose": 7}})).score
    assert [(n.start, n.midi) for n in s.notes] == [(0, 48), (4, 55)] and [lane.points for lane in s.cc] == [[[0, 10]], [[4, 10]]]


def test_swing_and_jitter_reach_the_part():
    swung = {"score": {"swing": 1.0, "humanize_ms": 9, "notes": [{"start": 0.5, "duration": 0.25, "pitch": 60}], "length_beats": 4}}
    straight = {"score": {"notes": [{"start": 0.5, "duration": 0.25, "pitch": 60}], "length_beats": 4}}
    s = _keys(_song({"A": swung, "B": straight})).score
    assert [n.start for n in s.notes] == [0.75, 4.5] and s.swing == 0 and s.humanize_ms == 9, "a clip's swing stays its own"
    s = _keys(_song({"A": straight}, part={"feel": {"swing": 0.5, "humanize_velocity": 6, "seed": 3}})).score
    assert [n.start for n in s.notes] == [0.625] and (s.swing, s.humanize_velocity, s.seed) == (0, 6, 3), "the part's swing is in its notes"
    two = _keys(_song({"A": swung, "B": {"score": {**swung["score"], "humanize_ms": 4}}}))
    assert two.score.humanize_ms == 9 and any("4 and 9" in w for w in two.warnings)
    for feel, words in (({"shuffle": 1}, "the feel of part 'keys' has unknown \\['shuffle'\\]"), ({"swing": 5}, "swing: .*less than or equal to 1"), ({"swing": -1}, "swing: "),
                        ({"swing": "a lot"}, "swing: "), ({"humanize_ms": 500}, "humanize_ms: "), ("loose", "must be an object")):
        with pytest.raises(ValueError, match=words):
            _keys(_song({"A": straight}, part={"feel": feel}))


def test_a_parts_swing_replaces_the_swing_of_its_clips():
    line = {"notes": [{"start": 0.5, "duration": 0.25, "pitch": 60}], "length_beats": 4}
    grid = {"steps_per_bar": 8, "patterns": {"A": {"CH": "xx......"}}}
    def starts(clip, **feel):
        return [n.start for n in _keys(_song({"A": clip}, sections=(("A", 1),), part={"feel": feel} if feel else {})).score.notes]
    assert starts({"score": {**line, "swing": 1.0}}) == [0.75] and starts({"score": {**line, "swing": 1.0}}, swing=0.5) == [0.625] and starts({"score": {**line, "swing": 1.0}}, swing=0) == [0.5]
    assert starts({"pattern": {**grid, "swing": 1.0}}) == [0, 0.75] and starts({"pattern": {**grid, "swing": 1.0}}, swing=0.5) == [0, 0.625] and starts({"pattern": grid}, swing=1.0) == [0, 0.75]
    assert starts({"score": {**line, "swing": 1.0}}, swing=None) == [0.75], "null says nothing"


def test_parts_with_the_same_feel_stay_together():
    """Hats and chords on the 8ths, the hats written on a grid of 16ths: the part's swing moves the same 8ths in both."""
    hats, chords = {"pattern": {"steps_per_bar": 16, "patterns": {"A": {"CH": "x.x.x.x.x.x.x.x."}}}}, {"chords": [{"notes": ["C3"], "beats": 4, "rhythm": "xxxxxxxx"}]}
    hats, chords = ([n.start for n in _keys(_song({"A": clip}, sections=(("A", 1),), part={"feel": {"swing": 0.5}})).score.notes] for clip in (hats, chords))
    assert hats == chords == [0, 0.625, 1, 1.625, 2, 2.625, 3, 3.625]


def test_automation_goes_to_the_tape_track_it_names():
    doc = _song({"A": {"chords": [{"notes": ["C3"], "beats": 4}]}}, fade={"type": "automation", "part": "keys", "param": "mixer_volume", "channel": 3, "sections": {"B": [[0, 100], [4, 0]]}})
    faders = [e for e in compile_events(_keys(doc).score) if e.kind == "cc"]
    assert {(e.a, e.channel) for e in faders} == {(7, 2)} and (faders[0].t, faders[0].b, faders[-1].b) == (4.0, 100, 0), "MIDI counts channels from 0"


def test_automation_stays_inside_the_sections_it_names():
    doc = _song({n: {"chords": [{"notes": ["C3"], "beats": 4}]} for n in "ABC"}, sections=(("A", 1), ("B", 1), ("C", 1)),
                sweep={"type": "automation", "part": "keys", "param": "fx3", "sections": {"A": [[0, 20], [4, 100]], "C": [[0, 5], [4, 6]]}})
    values = [(e.t, e.b) for e in compile_events(_keys(doc).score) if e.kind == "cc"]
    assert not [t for t, _ in values if 4.0 < t < 8.0] and (8.0, 5) in values


def test_chords_follow_their_rhythm_and_refuse_marks_they_do_not_know():
    s = _keys(_song({"A": {"chords": [{"notes": ["C3", "G3"], "beats": 4, "rhythm": "x--. X.x."}]}})).score
    root = [(n.start, round(n.duration, 2), n.velocity) for n in s.notes if n.midi == 48]
    assert root == [(0, 1.45, 84), (2, 0.45, 100), (3, 0.45, 84)]
    assert _keys(_song({"A": {"chords": [{"notes": [], "beats": 2}, {"notes": ["C3"], "beats": 2}]}})).score.notes[0].start == 2, "an empty chord rests"
    for bad, words in (({"notes": ["C3"], "rhythm": "x.q."}, "rhythm"), ({"beats": 4}, "needs \"notes\""), ({"note": "C3"}, "unknown \\['note'\\]")):
        with pytest.raises(ValueError, match=words):
            _keys(_song({"A": {"chords": [bad]}}))


def test_misspelt_names_are_errors_not_silence():
    chord = {"chords": [{"notes": ["C3"], "beats": 4}]}
    for doc, words in ((_song({"Aa": chord}), "has clips for"), (_song({"A": {"as": "Z"}}), "has no clip for"), (_song({"A": {"loop": False}}), "needs one of"),
                       (_song({"A": chord}, s={"type": "automation", "part": "kyes", "param": "fx1", "sections": {}}), "does not exist"),
                       (_song({"A": chord}, s={"type": "automation", "part": "keys", "param": "fx1", "sections": {"Z": [[0, 1]]}}), "not sections"),
                       (_song({"A": chord}, s={"type": "automation", "part": "keys", "sections": {}}), "param")):
        with pytest.raises(ValueError, match=words):
            compile_arrangement(doc)


def test_every_level_of_the_document_refuses_what_it_does_not_know():
    chord = {"chords": [{"notes": ["C3"], "beats": 4}]}
    def sweep(**node):
        return _song({"A": chord}, s={"type": "automation", "part": "keys", "param": "fx1", "sections": {"A": [[0, 1]]}, **node})
    cases = [({**_song({"A": chord}), "tmpo": 90}, "the arrangement has unknown \\['tmpo'\\]"), (_song({"A": {**chord, "lop": False}}), "the clip for section 'A' has unknown \\['lop'\\]"),
             (_song({"A": chord}, part={"trak": 2}), "part 'keys' has unknown \\['trak'\\]"), (_song({"A": chord}, part={"sound": {"kind": "synth", "slt": 2}}), "unknown \\['slt'\\]"),
             (_song({"A": chord}, C={"type": "section", "bars": 1, "beats": 4}), "section 'C' has unknown"), (sweep(curve="ramp"), "automation 's' has unknown"),
             (_song({"A": chord}, sections=(("A", 2.5),)), "whole number"), (_song({"A": chord}, sections=(("A", 0),)), "whole number"),
             (_song({"A": chord}, part={"sound": {"kind": "piano"}}), "\"synth\" or \"drum\""), (_song({"A": chord}, part={"sound": {"kind": "synth", "slot": 0}}), "slots are 1 to 8"),
             (sweep(sections={"A": [[0, 1], [9, 2]]}), "beat 9 of section 'A', which goes from 0 to 4"), (sweep(sections={"A": [["9", 2]]}), "beat 9 of section 'A'"),
             *((sweep(sections={"A": [point]}), "takes a list of \\[beat, value\\] points") for point in (5, "12", [1], [None, 3], [1, "loud"])),
             (_song({"A": {"score": {"notes": [{"start": 0, "duration": 1}]}}}), "score of the clip for section 'A': notes.0.pitch: Field required"),
             (sweep(sections={}), "needs \"sections\"")]
    for doc, words in cases:
        with pytest.raises(ValueError, match=words):
            compile_arrangement(doc)
    noted = {**_song({"A": {**chord, "comment": "the hook"}, "B": {"score": {"name": "riff", "length_beats": 4, "notes": [{"start": 0, "duration": 1, "pitch": 60}]}}}), "title": "with the words a reader leaves"}
    assert len(_keys(noted).score.notes) == 2, "names and comments are for the reader"
    typed = _song({"A": chord}, sections=(("A", "2"),), part={"sound": {"kind": "synth", "slot": "5"}})
    assert _keys(typed).sound == {"kind": "synth", "slot": 5} and len(_keys(typed).score.notes) == 2, "remote clients often send numbers as strings"


def test_a_note_after_its_section_is_left_out_with_a_warning():
    part = _keys(_song({"A": {"score": {"notes": [{"start": 0, "duration": 1, "pitch": 60}, {"start": 5, "duration": 1, "pitch": 62}], "length_beats": 4}}}))
    assert [n.midi for n in part.score.notes] == [60] and any("1 notes of its clip start after the section's end" in w for w in part.warnings)


def test_a_loop_that_does_not_fill_its_section_says_so():
    part = _keys(_song({"A": {"chords": [{"notes": ["C3"], "beats": 3}]}}))
    assert len(part.score.notes) == 1 and any("leaves 1 beats empty" in w for w in part.warnings)
