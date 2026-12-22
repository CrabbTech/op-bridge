"""Capture a starting point from the player: notes, chords, knob moves and the sound itself."""
from __future__ import annotations

import time
from collections import Counter
from typing import Any

import mido
import numpy as np

from . import analysis as an
from .device import Field, Recorder, clock_bpm, note_spans
from .notes import PITCH_NAMES, midi_to_name
from .session import SCALES

CHORD_TEMPLATES = {
    "": {0, 4, 7}, "m": {0, 3, 7}, "dim": {0, 3, 6}, "aug": {0, 4, 8}, "sus2": {0, 2, 7}, "sus4": {0, 5, 7},
    "7": {0, 4, 7, 10}, "maj7": {0, 4, 7, 11}, "m7": {0, 3, 7, 10}, "m7b5": {0, 3, 6, 10}, "dim7": {0, 3, 6, 9},
    "6": {0, 4, 7, 9}, "m6": {0, 3, 7, 9}, "add9": {0, 2, 4, 7}, "madd9": {0, 2, 3, 7}, "5": {0, 7},
}


def name_chord(pitches: list[int]) -> str:
    pcs = sorted({p % 12 for p in pitches})
    if len(pcs) == 1:
        return PITCH_NAMES[pcs[0]]
    best = None
    for root in pcs:
        rel = {(p - root) % 12 for p in pcs}
        for suffix, tmpl in CHORD_TEMPLATES.items():
            if rel == tmpl:
                score = (len(tmpl) == len(rel), root == min(pitches) % 12)
                if best is None or score > best[0]:
                    best = (score, f"{PITCH_NAMES[root]}{suffix}")
    if best:
        bass = min(pitches) % 12
        name = best[1]
        if not name.startswith(PITCH_NAMES[bass]) and len(pcs) >= 3:
            name += f"/{PITCH_NAMES[bass]}"
        return name
    return "+".join(PITCH_NAMES[p] for p in pcs)


def guess_key(pitches: list[int], basses: list[int] = ()) -> list[dict[str, Any]]:
    """Rank keys by how many of the played pitch classes fit, weighted by occurrence. Relative keys and modes share their
    notes, so between equals the one whose root is in the bass of the first or last chord comes first, then major and minor."""
    hist = Counter(p % 12 for p in pitches)
    total = sum(hist.values()) or 1
    ends = [b % 12 for b in (basses[:1] + basses[-1:] if basses else [])]
    ranked = []
    for order, scale in enumerate(("major", "minor", "dorian", "mixolydian", "pentatonic_minor", "pentatonic_major")):
        for root in range(12):
            members = {(root + i) % 12 for i in SCALES[scale]}
            fit = sum(c for pc, c in hist.items() if pc in members) / total
            ranked.append((-fit, len(members), -ends.count(root), order, f"{PITCH_NAMES[root]} {scale}"))
    return [{"key": key, "fit": round(-fit, 2)} for fit, *_, key in sorted(ranked)[:5]]


def guess_tempo(onsets: list[float]) -> dict[str, Any] | None:
    if len(onsets) < 4:
        return None
    iois = np.diff(sorted(onsets))
    iois = iois[(iois > 0.08) & (iois < 2.5)]
    if len(iois) < 3:
        return None
    # fold every interval into the 60-180 bpm range and take the densest cluster
    cands = []
    for i in iois:
        b = 60.0 / i
        while b < 60: b *= 2
        while b > 180: b /= 2
        cands.append(b)
    cands = np.array(cands)
    hist, edges = np.histogram(cands, bins=np.arange(60, 181, 4))
    k = int(np.argmax(hist))
    sel = cands[(cands >= edges[k]) & (cands < edges[k + 1])]
    return {"bpm": round(float(np.median(sel)), 1), "confidence": round(float(hist[k] / len(cands)), 2)}


def _event(m: "mido.Message") -> dict[str, Any] | None:
    """A MIDI message as the seed keeps it (None for clock and other messages it does not)."""
    if m.type in ("note_on", "note_off"):
        kind = "note_off" if m.type == "note_on" and m.velocity == 0 else m.type
        return {"type": kind, "note": m.note, "velocity": m.velocity, "channel": m.channel + 1}
    if m.type == "control_change":
        return {"type": m.type, "cc": m.control, "value": m.value, "channel": m.channel + 1}
    if m.type == "pitchwheel":
        return {"type": m.type, "bend": m.pitch, "channel": m.channel + 1}
    if m.type == "program_change":
        return {"type": m.type, "program": m.program, "channel": m.channel + 1}
    return None


def capture_seed(field: Field, wait_seconds: float = 60.0, max_seconds: float = 40.0, silence_seconds: float = 4.0, record_audio: bool = True, on_status=None, cancel=None) -> dict[str, Any]:
    """Listen to what the player does on the Field. Returns notes, chords, knob moves, key and tempo guesses, and audio.
    It ends after `silence_seconds` without a key held or a control moved, or `max_seconds` after the first event. A set
    `cancel` event ends the listening early (what was heard so far is returned; nothing heard counts as not captured)."""
    events: list[dict[str, Any]] = []
    messages: list[tuple[float, mido.Message]] = []
    ticks: list[float] = []             # the Field's own MIDI clock, if it sends one
    held: set[tuple[int, int]] = set()
    first: float | None = None
    r = None
    with field.ear() as ear:
        rec: Recorder | None = field.recorder().start() if record_audio and field.audio is not None else None
        try:
            t_start = last_activity = time.perf_counter()
            while True:
                now = time.perf_counter()
                for at, m in ear.heard():
                    if m.type == "clock":
                        ticks.append(at)
                    d = _event(m)
                    if d is None:
                        continue
                    if first is None:
                        first = at
                        if rec: rec.mark("first_event")
                        if on_status: on_status("player started")
                    last_activity = at
                    if d["type"] == "note_on":
                        held.add((d["channel"], d["note"]))
                    elif d["type"] == "note_off":
                        held.discard((d["channel"], d["note"]))
                    events.append({"t": round(at - first, 4), **d})
                    messages.append((at - first, m))
                if first is None and now - t_start > wait_seconds:
                    break
                if first is not None and (now - first > max_seconds or (not held and now - last_activity > silence_seconds)):
                    break
                if cancel is not None and cancel.is_set():
                    break
                time.sleep(0.005)
            if rec:
                time.sleep(0.3)
        finally:
            if rec:
                r = rec.stop()
    if first is None:
        return {"captured": False, "reason": "cancelled before anything was played" if cancel is not None and cancel.is_set() else f"nothing played within {wait_seconds:.0f} s"}
    notes = [{"t": round(on, 4), "pitch": n, "name": midi_to_name(n), "velocity": v, "duration": None if off is None else round(off - on, 3)}
             for on, off, n, v in note_spans(messages)]
    # chords: note-ons within 80 ms of each other
    chords: list[dict[str, Any]] = []
    group: list[dict[str, Any]] = []
    for n in notes:
        if group and n["t"] - group[0]["t"] > 0.08:
            chords.append(group); group = []
        group.append(n)
    if group:
        chords.append(group)
    chord_list = [{"t": g[0]["t"], "pitches": [x["pitch"] for x in g], "names": [x["name"] for x in g], "chord": name_chord([x["pitch"] for x in g]) if len(g) > 1 else g[0]["name"], "duration": max((x["duration"] or 0) for x in g)} for g in chords]
    knob_moves = [e for e in events if e["type"] == "control_change"]
    out: dict[str, Any] = {
        "captured": True,
        "seconds": round(events[-1]["t"], 2) if events else 0,
        "note_count": len(notes),
        "notes": notes,
        "chords": chord_list,
        "progression": [c["chord"] for c in chord_list],
        "key_guesses": guess_key([n["pitch"] for n in notes], [min(c["pitches"]) for c in chord_list]) if notes else [],
        "tempo_guess": guess_tempo([c["t"] for c in chord_list]),
        "field_tempo_bpm": clock_bpm(ticks),
        "knob_moves": knob_moves,
        "raw_event_count": len(events),
    }
    if r is not None and r.live_pair is not None:
        out["audio"] = {"live_usb_channels": list(r.live_pair), "peak_db": round(an.peak_db(r.pair()), 1), "rms_db": round(an.rms_db(r.pair()), 1), "spectral_centroid_hz": an.brightness(r.mono, r.samplerate)["median"]}
        out["_recording"] = r
    return out
