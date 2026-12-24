"""A basic node-based arrangement layer.

An arrangement is a graph. Section nodes carry a length in bars. Part nodes bind a sound (kind and slot) and a tape
track to one clip per section. Automation nodes add CC curves to a part over chosen sections. Edges (or an explicit
order) give the path through the sections, and a section may appear more than once. Compiling walks the path and
produces one full-length Score per part, ready for play, record_to_tape or the drum tools, plus a timeline.

    {
      "tempo": 78, "beats_per_bar": 4,
      "nodes": {
        "intro": {"type": "section", "bars": 4},
        "A":     {"type": "section", "bars": 8},
        "B":     {"type": "section", "bars": 8},
        "keys":  {"type": "part", "sound": {"kind": "synth", "slot": 2}, "track": 2,
                  "clips": {"intro": {"score": {...}}, "A": {"chords": [...]}, "B": {"as": "A", "transpose": 0}}},
        "drums": {"type": "part", "sound": {"kind": "drum", "slot": 1}, "track": 1,
                  "clips": {"A": {"pattern": {...}}, "B": {"pattern": {...}}}},
        "sweep": {"type": "automation", "part": "keys", "param": "fx3", "sections": {"B": [[0, 40], [32, 90]]}}
                 // points are relative to the section, and the last value holds until the next point;
                 // optional: "step": true, "channel": 1-16 (for the mixer CCs the tape track, 1-4)
      },
      "order": ["intro", "A", "B", "A", "intro"]        // or "edges": [["intro","A"],["A","B"],["B","A"]] walked from "intro"
    }

Clip forms: {"score": <score document with beats relative to the section start>}, {"pattern": <drum grid document>},
{"chords": [{"notes": ["C3","E3","G3"], "beats": 4, "velocity": 80, "rhythm": "x...x.x."}, ...]} (rhythm: x hit, X accent,
. rest, - holds the hit before it), {"as": "<other section>", "transpose": <semitones>} to reuse a clip, or {"rest": true}.
A clip shorter than its section repeats to fill it unless "loop": false; a longer clip is an error.

A score clip brings its notes, automation, pitch bends, sustain pedal and swing; a pattern clip its own swing, and the
names of its rows from the kit map saved for the part's drum slot unless it has a kit_map. The tempo is the arrangement's.
Feel belongs to the whole part: "feel": {"swing": 0.5, "humanize_ms": 8, "humanize_velocity": 6, "seed": 1} on the part, for
every one of its clips. That swing delays the off-beat 8ths, of patterns too, so parts with the same feel stay together. Where
the part names no swing each clip keeps its own (a pattern's moves every second step of its grid: on 16 steps the 16ths), and
where it names no jitter the part plays with the largest its clips ask for.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from pydantic import ValidationError

from .notes import pitch_to_midi
from .score import META_KEYS, Score, problems_in, swing_spans
from . import drums as DR

# Reads a pattern clip against the kit it will play on: (pattern document, drum slot or None) -> (document, what to tell the
# caller, under "warnings"). The server passes one that knows the saved kit maps.
DrumReader = Callable[[dict[str, Any], "int | None"], tuple[DR.DrumDocument, dict[str, Any]]]


@dataclass
class Section:
    name: str
    bars: int
    start_beat: float = 0.0
    beats: float = 0.0


@dataclass
class CompiledPart:
    name: str
    sound: dict[str, Any]
    track: int | None
    score: Score
    clips_used: list[str]
    drums_only: bool = False                    # every note comes from a drum pattern
    warnings: list[str] = field(default_factory=list)


@dataclass
class Clip:
    """What one clip plays: events with beats relative to its section's start, and the jitter it asks for."""
    notes: list[dict[str, Any]] = field(default_factory=list)
    cc: list[dict[str, Any]] = field(default_factory=list)
    bends: list[dict[str, Any]] = field(default_factory=list)
    sustain: list[dict[str, Any]] = field(default_factory=list)
    humanize: dict[str, Any] = field(default_factory=dict)      # humanize_ms, humanize_velocity, seed
    drums: bool = False                                         # a drum pattern: the notes are the keys of a kit
    warnings: list[str] = field(default_factory=list)

    def at(self, beat: float, until: float = float("inf")) -> "Clip":
        """The same events `beat` later, without what would start at or after `until`."""
        def lanes(lanes_in):
            out = []
            for lane in lanes_in:
                points = sorted(([float(b) + beat, float(v)] for b, v in lane["points"]), key=lambda p: p[0])
                inside = [p for p in points if p[0] <= until + 1e-6]
                if inside and len(inside) < len(points) and inside[-1][0] < until - 1e-6 and not lane.get("step"):
                    (b0, v0), (b1, v1) = inside[-1], points[len(inside)]        # a ramp is cut at the value it has there
                    inside.append([until, v0 + (v1 - v0) * (until - b0) / (b1 - b0)])
                if inside:
                    out.append({**lane, "points": inside})
            return out
        return Clip(notes=[{**n, "start": float(n["start"]) + beat} for n in self.notes if float(n["start"]) + beat < until - 1e-6],
                    cc=lanes(self.cc), bends=lanes(self.bends),
                    sustain=[{"start": s["start"] + beat, "end": min(s["end"] + beat, until)} for s in self.sustain if s["start"] + beat < until - 1e-6],
                    humanize=self.humanize, warnings=self.warnings)

    def add(self, other: "Clip") -> None:
        self.notes += other.notes; self.cc += other.cc; self.bends += other.bends; self.sustain += other.sustain


def _order(doc: dict[str, Any], sections: dict[str, dict[str, Any]]) -> list[str]:
    if doc.get("order"):
        order = [str(s) for s in doc["order"]]
    elif doc.get("edges"):
        nxt: dict[str, list[str]] = {}
        for a, b in doc["edges"]:
            nxt.setdefault(str(a), []).append(str(b))
        start = str(doc.get("start") or doc["edges"][0][0])
        order = [start]; seen_edges: set[tuple[str, str]] = set()
        cur = start
        while True:
            outs = [b for b in nxt.get(cur, []) if (cur, b) not in seen_edges]
            if not outs:
                break
            seen_edges.add((cur, outs[0])); cur = outs[0]; order.append(cur)
            if len(order) > 256:
                raise ValueError("the edge walk did not terminate; use an explicit order list")
    else:
        order = list(sections)
    unknown = [s for s in order if s not in sections]
    if unknown:
        raise ValueError(f"order refers to sections that are not section nodes: {unknown}; sections: {list(sections)}")
    return order


def _chords_to_notes(spec: list[dict[str, Any]], beats_per_bar: int) -> tuple[list[dict[str, Any]], float]:
    notes: list[dict[str, Any]] = []
    beat = 0.0
    for ch in spec:
        _only("chord", "a chord", ch)
        if "notes" not in ch and "chord" not in ch:
            raise ValueError(f"a chord needs \"notes\", like {{\"notes\": [\"C3\", \"E3\", \"G3\"], \"beats\": 4}} (an empty list rests), not {ch}")
        pitches = ch.get("notes") or ch.get("chord") or []
        length = float(ch.get("beats", beats_per_bar))
        vel = int(ch.get("velocity", 84))
        rhythm = ch.get("rhythm")
        if rhythm:
            cells = [c for c in str(rhythm) if c not in " |"]
            wrong = sorted({c for c in cells if c not in "xX.-"})
            if wrong:
                raise ValueError(f"chord rhythm {rhythm!r} holds {wrong}; it takes x hit, X accent, . rest and - to hold the hit before it")
            step = length / max(1, len(cells))
            for i, c in enumerate(cells):
                if c not in "xX":
                    continue
                held = 1
                while i + held < len(cells) and cells[i + held] == "-":
                    held += 1
                for p in pitches:
                    notes.append({"start": beat + i * step, "duration": max(0.1, step * (held - 0.1)), "pitch": p, "velocity": min(127, vel + (16 if c == "X" else 0))})
        else:
            for p in pitches:
                notes.append({"start": beat, "duration": max(0.1, length - 0.05), "pitch": p, "velocity": vel})
        beat += length
    return notes, beat


def _read_clip(clip: dict[str, Any], section: Section, doc: dict[str, Any], part: dict[str, Any], read_drums: DrumReader, depth: int = 0) -> Clip:
    """One clip laid out over its section, repeated to fill it."""
    tempo = float(doc.get("tempo", 100)); bpb = int(doc.get("beats_per_bar", 4))
    clips = part.get("clips") or {}
    _only("clip", f"the clip for section {section.name!r}", clip)
    if clip.get("rest"):
        return Clip()
    if "as" in clip:
        if depth > 4:
            raise ValueError("clip reuse chain too deep")
        src = clips.get(clip["as"])
        if src is None:
            raise ValueError(f"clip refers to section {clip['as']!r} which this part has no clip for")
        out = _read_clip(src, section, doc, part, read_drums, depth + 1)
        t = int(clip.get("transpose", 0))
        if t:
            out.notes = [{**n, "pitch": pitch_to_midi(n["pitch"]) + t} for n in out.notes]
        return out
    one, feel = Clip(), _feel(part)
    swing, whole_part = feel.get("swing", 0.0), "swing" in feel     # a part's swing is that of every clip, whatever a clip says itself
    if "pattern" in clip:
        pat = dict(clip["pattern"]); pat.setdefault("tempo", tempo); pat.setdefault("beats_per_bar", bpb)
        if whole_part:
            pat["swing"] = 0.0
        sound = _sound(part)
        d, told = read_drums(pat, sound.get("slot") if sound.get("kind") == "drum" else None)
        sc = DR.compile_drums(d)            # its swing is already in the start times
        one.drums = True
        one.warnings += told.get("warnings", [])
        length = float(sc.length_beats or 0.0)
    elif "chords" in clip:
        one.notes, length = _chords_to_notes(clip["chords"], bpb)
        sc = None
    elif "score" in clip:
        try:
            sc = Score.model_validate(dict(clip["score"], tempo=tempo))
        except ValidationError as e:
            raise ValueError(f"the score of the clip for section {section.name!r}: {'; '.join(problems_in(e))}") from None
        length = float(sc.length_beats or sc.model_copy(update={"sustain": []}).end_beat())      # a held pedal makes no clip longer
    else:
        raise ValueError(f"clip for section {section.name!r} needs one of score, pattern, chords, as or rest")
    if sc is not None:
        swing = swing if whole_part else sc.swing
        one.notes = [n.model_dump() for n in sc.notes]
        one.cc = [a.model_dump() for a in sc.cc]
        one.bends = [b.model_dump() for b in sc.bends]
        one.sustain = [s.model_dump() for s in sc.sustain]
        one.humanize = {k: getattr(sc, k) for k in ("humanize_ms", "humanize_velocity", "seed")}
    if length <= 0:
        return one
    if length > section.beats + 1e-6:
        raise ValueError(f"clip for section {section.name!r} is {length:.2f} beats but the section is {section.beats:.2f}; shorten the clip or lengthen the section")
    out = one
    if clip.get("loop", True) and length < section.beats - 1e-6:
        reps = int((section.beats + 1e-6) // length)
        out = Clip(humanize=one.humanize, drums=one.drums, warnings=one.warnings)
        for k in range(reps):
            out.add(one.at(k * length, until=section.beats))
        if reps * length < section.beats - 1e-6:
            out.warnings.append(f"section {section.name!r}: clip of {length:g} beats loops {reps} times and leaves {section.beats - reps * length:g} beats empty")
    if swing:
        written = [(float(n["start"]), float(n["start"]) + float(n["duration"])) for n in out.notes]
        # a note written to stop with the section still does, so it never runs into the next one
        out.notes = [{**n, "start": s, "duration": (min(e, section.beats) if end <= section.beats + 1e-6 else e) - s}
                     for n, (_, end), (s, e) in zip(out.notes, written, swing_spans(written, swing))]
    return out


def _part_feel(part: dict[str, Any], clips: list[Clip], warnings: list[str]) -> dict[str, Any]:
    """The jitter of a whole part: its own "feel", and where that is silent what its clips ask for. Clips that ask for
    different amounts play with the largest, and a warning says so. (Swing is already in the notes: _read_clip.)"""
    own = _feel(part)
    out: dict[str, Any] = {}
    playing = [c.humanize for c in clips if c.notes and c.humanize]
    for key in ("humanize_ms", "humanize_velocity"):
        asked = sorted({h[key] for h in playing if h[key]})
        out[key] = own[key] if key in own else (asked[-1] if asked else 0)
        if key not in own and len(asked) > 1:
            warnings.append(f"its clips ask for {key} {' and '.join(f'{a:g}' for a in asked)}; the part plays with {asked[-1]:g}: set \"feel\" on the part to choose")
    out["seed"] = own["seed"] if "seed" in own else next((h["seed"] for h in playing if h.get("seed") is not None), None)
    return out


# What each piece of the document may say, beside the keys that are for its readers (META_KEYS).
_KEYS: dict[str, set[str]] = {
    "arrangement": {"tempo", "beats_per_bar", "nodes", "order", "edges", "start"},
    "section": {"type", "bars"},
    "part": {"type", "sound", "track", "clips", "feel", "tail_seconds"},
    "automation": {"type", "part", "param", "sections", "step", "channel"},
    "sound": {"kind", "slot"},
    "feel": {"swing", "humanize_ms", "humanize_velocity", "seed"},
    "clip": {"score", "pattern", "chords", "as", "transpose", "rest", "loop"},
    "chord": {"notes", "chord", "beats", "velocity", "rhythm"},
}


def _only(kind: str, where: str, given: Any) -> None:
    """Refuse a key the document format does not know: a misspelt one would be ignored without a word."""
    if not isinstance(given, dict):
        raise ValueError(f"{where} must be an object, not {given!r}")
    unknown = sorted(set(given) - _KEYS[kind] - META_KEYS)
    if unknown:
        raise ValueError(f"{where} has unknown {unknown}; it takes {', '.join(sorted(_KEYS[kind]))}")


def _whole(value: Any) -> int | None:
    """The whole number a document gives, as 4, 4.0 or "4"; None for anything else."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return int(number) if number.is_integer() and not isinstance(value, bool) else None


def _feel(part: dict[str, Any], where: str = "a part") -> dict[str, Any]:
    """What a part says of its feel, inside the limits of a score. Null counts as nothing said."""
    given = part.get("feel") or {}
    _only("feel", f"the feel of {where}", given)
    said = {k: v for k, v in given.items() if k in _KEYS["feel"] and v is not None}
    try:
        return Score(**said).model_dump(include=set(said))
    except ValidationError as e:
        raise ValueError(f"the feel of {where}: {'; '.join(problems_in(e))}") from None


def _sound(part: dict[str, Any], where: str = "a part") -> dict[str, Any]:
    """What a part plays on, checked: {"kind": "synth" or "drum", "slot": 1-8 when it names one}, or {} for whatever is loaded."""
    given = part.get("sound")
    if not given:
        return {}
    _only("sound", f"the sound of {where}", given)
    kind, slot = given.get("kind", "synth"), given.get("slot")
    if kind not in ("synth", "drum"):
        raise ValueError(f"{where} has a sound of kind {kind!r}; it is \"synth\" or \"drum\"")
    if slot is None:
        return {"kind": kind}
    if _whole(slot) not in range(1, 9):
        raise ValueError(f"{where} has sound slot {slot!r}; slots are 1 to 8, and without one the part plays on what is loaded")
    return {"kind": kind, "slot": _whole(slot)}


def _track(part: dict[str, Any], where: str = "a part") -> int | None:
    """The tape track a part is meant for, checked."""
    track = part.get("track")
    if track is not None and _whole(track) not in range(1, 5):
        raise ValueError(f"{where} has track {track!r}; tape tracks are 1 to 4")
    return _whole(track)


def _bars(section: dict[str, Any]) -> int | None:
    return _whole(section.get("bars", 4))


def _check_names(sections: dict[str, Any], parts: dict[str, Any], autos: dict[str, Any], beats_per_bar: int) -> None:
    """Clips and automation must name sections and parts that exist, and every piece hold only what the format knows."""
    for sname, section in sections.items():
        _only("section", f"section {sname!r}", section)
        if (_bars(section) or 0) < 1:
            raise ValueError(f"section {sname!r} has bars {section.get('bars')!r}; it takes a whole number, 1 or more")
    for pname, part in parts.items():
        _only("part", f"part {pname!r}", part)
        _sound(part, f"part {pname!r}"); _feel(part, f"part {pname!r}"); _track(part, f"part {pname!r}")
        wrong = [s for s in (part.get("clips") or {}) if s not in sections]
        if wrong:
            raise ValueError(f"part {pname!r} has clips for {wrong}, which are not sections; sections: {list(sections)}")
    for aname, auto in autos.items():
        _only("automation", f"automation {aname!r}", auto)
        if auto.get("part") not in parts:
            raise ValueError(f"automation {aname!r} is for part {auto.get('part')!r}, which does not exist; parts: {list(parts)}")
        if "param" not in auto:
            raise ValueError(f"automation {aname!r} needs a \"param\", like \"fx3\"")
        if not auto.get("sections"):
            raise ValueError(f"automation {aname!r} needs \"sections\": the points for each section it moves in, like {{\"{next(iter(sections))}\": [[0, 40], [8, 90]]}}")
        wrong = [s for s in auto["sections"] if s not in sections]
        if wrong:
            raise ValueError(f"automation {aname!r} has points for {wrong}, which are not sections; sections: {list(sections)}")
        for sname, points in auto["sections"].items():
            beats = _bars(sections[sname]) * beats_per_bar
            for point in points if isinstance(points, list) else [points]:
                try:
                    at, _ = [float(x) for x in point] if isinstance(point, (list, tuple)) else ()
                except (TypeError, ValueError):
                    raise ValueError(f"automation {aname!r}: section {sname!r} takes a list of [beat, value] points, and has {point!r}") from None
                if not 0 <= at <= beats:
                    raise ValueError(f"automation {aname!r} has a point at beat {at:g} of section {sname!r}, which goes from 0 to {beats}")


def compile_arrangement(doc: dict[str, Any], read_drums: DrumReader | None = None) -> dict[str, Any]:
    """Walk the sections and compile one full-length Score per part, with a timeline. Raises ValueError for a document that
    does not hold together."""
    read_drums = read_drums or (lambda pattern, slot: (DR.parse_pattern(pattern), {}))
    _only("arrangement", "the arrangement", doc)
    nodes = doc.get("nodes") or {}
    if not nodes:
        raise ValueError("an arrangement needs nodes")
    tempo = float(doc.get("tempo", 100)); bpb = int(doc.get("beats_per_bar", 4))
    sections = {n: v for n, v in nodes.items() if v.get("type") == "section"}
    parts = {n: v for n, v in nodes.items() if v.get("type") == "part"}
    autos = {n: v for n, v in nodes.items() if v.get("type") == "automation"}
    other = [n for n, v in nodes.items() if v.get("type") not in ("section", "part", "automation")]
    if other:
        raise ValueError(f"unknown node types on {other}; use section, part or automation")
    if not sections or not parts:
        raise ValueError("an arrangement needs at least one section node and one part node")
    _check_names(sections, parts, autos, bpb)
    order = _order(doc, sections)
    timeline: list[Section] = []
    beat = 0.0
    for name in order:
        bars = _bars(sections[name])
        s = Section(name=name, bars=bars, start_beat=beat, beats=bars * bpb)
        timeline.append(s); beat += s.beats
    total_beats = beat
    compiled: dict[str, CompiledPart] = {}
    for pname, part in parts.items():
        clips = part.get("clips") or {}
        whole = Clip()
        played: list[Clip] = []
        used: list[str] = []
        warnings: list[str] = []
        for s in timeline:
            if clips.get(s.name) is None:
                continue
            clip = _read_clip(clips[s.name], s, doc, part, read_drums)
            late = sum(float(n["start"]) >= s.beats - 1e-6 for n in clip.notes)
            if late:
                warnings.append(f"section {s.name!r}: {late} notes of its clip start after the section's end and are left out")
            whole.add(clip.at(s.start_beat, until=s.start_beat + s.beats))
            played.append(clip); used.append(s.name); warnings += clip.warnings
        for auto in autos.values():
            if auto["part"] != pname:
                continue
            for s in timeline:              # one lane per section, so nothing ramps through a section the node does not name
                points = (auto.get("sections") or {}).get(s.name)
                if points:
                    whole.cc.append({"param": auto["param"], "points": [[float(b) + s.start_beat, float(v)] for b, v in points],
                                     "step": bool(auto.get("step", False)), "channel": auto.get("channel")})
        feel = _part_feel(part, played, warnings)
        score = Score(tempo=tempo, beats_per_bar=bpb, notes=whole.notes, cc=whole.cc, bends=whole.bends, sustain=whole.sustain, **feel,
                      length_beats=total_beats, tail_seconds=float(part.get("tail_seconds", 1.5)), send_clock=True)
        compiled[pname] = CompiledPart(name=pname, sound=_sound(part), track=_track(part), score=score, clips_used=used,
                                       drums_only=bool(score.notes) and all(c.drums for c in played if c.notes), warnings=list(dict.fromkeys(warnings)))
    lines = [f"{'section':10s} {'bars':>4s} {'start':>7s}  parts"]
    for s in timeline:
        lines.append(f"{s.name:10s} {s.bars:4d} {s.start_beat / bpb + 1:7.1f}  " + ", ".join(p for p, c in compiled.items() if s.name in (parts[p].get('clips') or {})))
    return {"tempo": tempo, "beats_per_bar": bpb, "order": order, "total_bars": int(total_beats // bpb), "seconds": round(total_beats * 60 / tempo, 1),
            "timeline": "\n".join(lines), "sections": timeline, "parts": compiled}
