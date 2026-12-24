"""Plays compiled events on the Field with tight timing, optionally recording a take and checking what came back."""
from __future__ import annotations

import contextlib
import time
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import analysis as an
from .device import MAIN_MIX, Field, Recorder, Recording, Watch, clock_bpm, note_spans, sounding_tracks, tempo_cc_value, usb_layout
from .jobs import check as _check_cancel
from .notes import drum_key_label, midi_to_name
from .score import Event, Score, compile_events, played_notes

NOTES_LISTED = 64           # rows of the per-note report a take keeps; its counts cover every note
BEND_SEMITONES = 24         # how far a full bend moves the widest preset heard; others moved 0, 12 and 13: it is part of the preset
SAME_ATTACK_S = 0.03        # notes that start closer together than this have one onset between them
SILENT = "no audio came back from the Field: is a tape track selected, and is it in synth or drum mode?"


def sleep_until(t_target: float, cancel=None) -> None:
    """Sleep until a perf_counter time, spinning the last two milliseconds; a cancel flag is polled every 0.2 s."""
    while True:
        now = time.perf_counter()
        d = t_target - now
        if d <= 0:
            return
        if d > 0.25:
            time.sleep(0.2)
            _check_cancel(cancel)
            continue
        if d > 0.003:
            time.sleep(d - 0.002)
        # spin the last two milliseconds


def play_events(field: Field, events: list[Event], t0: float, cancel=None) -> None:
    """Send events at their times after t0 (perf_counter). With a cancel event, stops between events by raising
    jobs.Cancelled."""
    field.hold_state(True)          # no file is written between two notes
    try:
        for e in events:
            _check_cancel(cancel)               # before the wait: nothing comes between that and the note
            sleep_until(t0 + e.t, cancel)
            if e.kind == "note_on":
                field.note_on(e.a, e.b, e.channel)
            elif e.kind == "note_off":
                field.note_off(e.a, e.channel)
            elif e.kind == "cc":
                field.cc(e.a, e.b, e.channel)
            elif e.kind == "bend":
                field.pitch_bend(e.a, e.channel)
            elif e.kind == "clock":
                field.clock()
    finally:
        field.hold_state(False)


def strike(field: Field, rec: Recorder, notes: list[int], velocity: int, seconds: float, ring: float, label: str = "", cancel=None) -> tuple[int, int]:
    """Hold `notes` for `seconds` and let them ring for `ring` more while recording, for the tools that listen to single
    sounds. Returns the samples of the recording at which the notes went on and off."""
    cancel, on = Watch(cancel, rec), rec.mark(f"on{label}")
    for n in notes:
        field.note_on(n, velocity)
    sleep_until(time.perf_counter() + seconds, cancel)
    off = rec.mark(f"off{label}")
    for n in notes:
        field.note_off(n)
    sleep_until(time.perf_counter() + ring, cancel)
    return on, off


@dataclass
class TakeResult:
    recording: Recording | None
    t_score_start_sample: int | None       # sample index of beat 0 in the recording
    events: int
    seconds: float
    analysis: dict[str, Any] = field(default_factory=dict)
    caught: list[tuple[float, float, int, int]] = field(default_factory=list)   # what the Field played by itself: (on, off, MIDI note, velocity), seconds from beat 0
    field_bpm: float | None = None         # the tempo of its own clock meanwhile


@contextlib.contextmanager
def listening(field: Field):
    """The Field's MIDI output during a take; None when it will not open. Neither that nor trouble with closing it costs the take."""
    try:
        ear = field.ear()
    except Exception:
        ear = None
    try:
        yield ear
    finally:
        if ear is not None:
            with contextlib.suppress(Exception):
                ear.close()


def play_score(field: Field, score: Score, record: bool = True, latency_ms: float = 8.0, pre_roll: float = 0.5, playback: np.ndarray | None = None, playback_gain: float = 1.0, set_tempo: bool = True,
               percussion: bool = False, cancel=None, track: int | None = None, roll: bool = False) -> TakeResult:
    """Play a score (and stream `playback` into the Field's USB input when given), recording the take. `percussion` checks
    the hits of a drum kit by their onsets, not by pitch; `track` is the tape track the part plays on, when it is known. With
    `roll` the Field records it on its tape, which has to stand where beat 0 belongs: that is then the moment the tape begins to
    run, whatever clock the notes were written to.
    `cancel` is a threading.Event from a background job: when set, playback stops between events with jobs.Cancelled and
    the recorder is closed; closing the Field lets go of what is still held."""
    events = compile_events(score)
    total = score.seconds()
    if score.send_clock and set_tempo:
        # The Field keeps its own song BPM and follows external clock by scaling the tape speed.
        # Set its BPM to the score tempo first so the tape runs at 100 percent while clock is sent.
        field.cc("tempo", tempo_cc_value(score.tempo))
        time.sleep(0.05)
    if not record:
        cancel, t0 = Watch(cancel), time.perf_counter() + 0.05
        play_events(field, events, t0, cancel=cancel)
        sleep_until(t0 + total, cancel)
        return TakeResult(None, None, len(events), total)
    with listening(field) as ear:
        rec = field.duplex_recorder(playback, gain=playback_gain) if playback is not None else field.recorder()
        rec.start()
        cancel = Watch(cancel, rec)
        try:
            time.sleep(pre_roll)
            if roll and ear is None:
                raise RuntimeError("the Field's MIDI output will not open, so nothing tells when its tape runs")
            _check_cancel(cancel)               # the last moment at which nothing is on the tape
            t0 = field.roll(ear, record=True) if roll else time.perf_counter() + 0.02
            start_mark = rec.mark("score_start") + int((t0 - time.perf_counter()) * rec.samplerate)
            play_events(field, events, t0, cancel=cancel)
            sleep_until(t0 + total, cancel)
        finally:
            try:
                if roll:
                    field.cc("tape_stop", 127)      # at once, not after the analysis: whatever somebody plays then would be on the tape
            finally:
                r = rec.stop()                      # also when the port is gone: a stream left open keeps every later one from opening
        heard = [(at - t0 - latency_ms / 1000.0, m) for at, m in ear.heard()] if ear else []     # a note comes back about when it sounds
    caught = [(on, total if off is None else off, n, v) for on, off, n, v in note_spans(heard) if -0.02 < on < total]     # the recorder takes 0.13 s to close, and a sequencer plays on
    return TakeResult(r, start_mark, len(events), total, analyze_take(r, start_mark, score, events, latency_ms, percussion, track, caught),
                      caught, clock_bpm([at for at, m in heard if m.type == "clock" and 0 <= at <= total], digits=4))      # not while the recorder closes: those are read late


def _onset_windows(starts: list[float]) -> list[tuple[float, float]]:
    """How far before and after each start (seconds, sorted) its onset may lie, in ms: half the way to the neighbouring
    attack, so a hit that failed is not excused by the next one."""
    out = []
    for t in starts:
        i, j = bisect_left(starts, t - SAME_ATTACK_S) - 1, bisect_right(starts, t + SAME_ATTACK_S)
        before = (t - starts[i]) * 500.0 if i >= 0 else an.ONSET_WINDOW_MS
        after = (starts[j] - t) * 500.0 if j < len(starts) else an.ONSET_WINDOW_MS
        out.append((min(before, an.ONSET_WINDOW_MS), min(after, an.ONSET_WINDOW_MS)))
    return out


def _bent_pitches(notes: list[tuple[float, float, int]], events: list[Event]) -> list[list[float]]:
    """The pitches each note may have while the score bends it, half a semitone apart: its own alone when no bend is on."""
    bends = [(e.t, e.a) for e in events if e.kind == "bend"]
    times = [t for t, _ in bends]
    out = []
    for begin, stop, midi in notes:
        turned = [0, *(v for _, v in bends[max(0, bisect_right(times, begin) - 1): bisect_left(times, stop)])]
        low, high = (round(2 * BEND_SEMITONES * v / 8192) for v in (min(turned), max(turned)))
        out.append([midi + k / 2 for k in range(low, high + 1)])
    return out


def _stands_out(seg: np.ndarray, sr: int, pitches: list[float]) -> float | None:
    """How far a note stands out at the best of the pitches it may have; None when a louder tone beside it hides whether it sounds."""
    found = list(an.note_prominence(seg, sr, pitches, harmonics=2, covered=None).values())
    best = max((v for v in found if v is not None), default=-60.0)
    return None if best < an.HEARD_DB and None in found else best


def _grade(x: np.ndarray, sr: int, start: int, plan: list[tuple[tuple[float, float, int], tuple[float, float], list[float]]],
           latency_ms: float, percussion: bool, spb: float) -> list[dict[str, Any]]:
    """For every note, or drum hit, whether it sounds in the audio at the moment it was played (None where that cannot be told),
    and how far off its onset is. `plan` holds each note with its onset window and the pitches it may have. A bent one counts
    when any of them sounds."""
    rows: list[dict[str, Any]] = []
    for (begin, stop, midi), (before, after), pitches in plan:
        s = start + int((begin + latency_ms / 1000.0) * sr)
        seg = x[s: s + int(min(max(stop - begin, 0.06), 1.5) * sr)]         # a very short note is heard in its tail
        if len(seg) < 0.05 * sr:
            continue                                                        # the recording ended before it
        onset = an.onset_offset_ms(x, sr, s, before, after)
        row: dict[str, Any] = {"beat": round(begin / spb, 3)}
        if percussion:
            row.update({"key": drum_key_label(midi), "heard": onset is not None})
        else:
            stands = _stands_out(seg, sr, pitches)
            if len(pitches) > 1 and (stands or 0.0) < an.HEARD_DB:      # a pitch that glides all the time is nowhere for long: look piece by piece
                pieces = (_stands_out(seg[i: i + int(0.15 * sr)], sr, pitches) for i in range(0, len(seg), int(0.15 * sr)))
                stands = next((v for v in pieces if v is not None and v >= an.HEARD_DB), stands)
            row.update({"pitch": midi_to_name(midi), **({"bent": True} if len(pitches) > 1 else {}),
                        "heard": None if stands is None else stands >= an.HEARD_DB, "prominence_db": None if stands is None else round(stands, 1)})
        rows.append({**row, "onset_offset_ms": onset})
    return rows


def analyze_take(r: Recording, start: int, score: Score, events: list[Event], latency_ms: float, percussion: bool = False,
                 track: int | None = None, caught: list[tuple[float, float, int, int]] | None = None) -> dict[str, Any]:
    """What came back: the level and brightness of the live pair and, for every note at the moment it was played (after
    swing and humanize), whether its pitch sounded and how far from that moment something new began. Drum hits have no
    pitch to check, so they are judged by the onset alone: that proves the timing, not which drum it was.
    Where a sequencer ran, the Field played other notes than the score's, and sent them back: `caught`. Then those are judged,
    which takes at least one for every key or chord the score strikes, as a sequencer makes, and as many heard as of the score's:
    a key somebody touches in passing comes back too, and is only mentioned.
    While the tape runs, earlier takes come back too, each on its own track's channels. The part is then the one on `track`,
    also when nothing sounds there, or, when that is not known, on the pair where most of what was played is heard and starts
    when it should; the recording's live_pair is set to it."""
    if r.live_pair is None:
        return {"silent": True, "hint": SILENT}
    sr = r.samplerate
    end = start + int(score.seconds() * sr)
    written, back = played_notes(events), [(on, off, n) for on, off, n, _ in caught or []]
    plans = [list(zip(notes, _onset_windows([n[0] for n in notes]), _bent_pitches(notes, events))) for notes in (written, back)]
    tracks = sounding_tracks(r.audio)
    own = usb_layout(r.audio.shape[1]).get(f"track{track}") if tracks else None
    if own:
        r.live_pair = own
    elif len(tracks) > 1:
        def holds(pair: tuple[int, int]) -> float:
            """How much of the part is on a pair. A louder take in harmony with it may hold every pitch too, but does not strike them."""
            some, mono = [note for plan in plans for note in plan[:: len(plan) // 24 + 1]], r.pair(pair).mean(axis=1)
            return sum(1.0 if row["onset_offset_ms"] is None else 1.25 for row in _grade(mono, sr, start, some, latency_ms, percussion, score.spb) if row["heard"])
        r.live_pair = max(tracks.values(), key=holds)
    others = {name: round(an.peak_db(r.pair(pair)[start:end]), 1) for name, pair in tracks.items() if pair != r.live_pair}
    along = {"tape_played_along": {"peak_db": others, "note": "these tracks sounded too; the take holds only the live pair"}} if others else {}
    if own and own not in tracks.values():
        return {"silent": True, "hint": f"track {track}, where the part was to go, stayed silent, and {' and '.join(others)} sounded: was another track selected, or no sound playing?", **along}
    x = r.mono
    rows, sent_back = (_grade(x, sr, start, plan, latency_ms, percussion, score.spb) for plan in plans)
    body, live = x[start:end], r.pair()[start:end]
    bright = an.brightness(body, sr)
    out: dict[str, Any] = {
        "live_usb_channels": list(r.live_pair),
        "main_mix": _levels(r.pair(MAIN_MIX)[start:end]) if r.audio.shape[1] >= 10 else None,
        **_levels(live),
        "spectral_centroid_hz": {k: bright[k] for k in ("median", "min", "max")},
        **along,
    }
    heard = sum(1 for n in rows if n["heard"])
    if back:
        too = sum(1 for n in sent_back if n["heard"])
        if len(back) >= len({round(on, 2) for on, _, _ in written}) and too >= heard:
            of_score = f", not of the score, of whose {len(rows)} notes {heard} were heard" if written else ""
            note = f"the Field sent these back: a sequencer is switched on, or somebody played along. The counts and the list are of them{of_score}"
            rows, heard = sent_back, too
        else:
            note = "the Field sent these back: somebody touched its keys, or a sequencer is on that played less than the score. The counts and the list are of the score's own notes"
        out["played_by_the_field"] = {"notes": len(back), "heard": too, "note": note}
    open_ = sum(1 for n in rows if n["heard"] is None)
    if percussion:
        offsets = sorted(n["onset_offset_ms"] for n in rows if n["heard"])
        out.update({"hits_checked": len(rows), "hits_heard": heard,
                    "timing_ms": {"median": offsets[len(offsets) // 2], "max_abs": max(abs(o) for o in offsets)} if offsets else {"median": None, "max_abs": None},
                    "hits_note": "a hit counts as heard when something new sounds near its beat: that checks the timing, not which drum played"})
    else:
        out.update({"notes_checked": len(rows) - open_, "notes_heard": heard})
        if open_:
            out["notes_covered"] = {"count": open_, "note": "a louder note a semitone away sounds with these (heard: null), so whether they do cannot be told"}
    if len(rows) > NOTES_LISTED:
        out["not_heard"] = [n for n in rows if n["heard"] is False][:NOTES_LISTED]
        out["notes_listed"] = f"the first {NOTES_LISTED} of {len(rows)}; the counts cover all of them, and not_heard lists the misses"
    out["notes"] = rows[:NOTES_LISTED]
    return out


def _levels(x: np.ndarray) -> dict[str, float]:
    return {"peak_db": round(an.peak_db(x), 1), "rms_db": round(an.rms_db(x), 1),
            "clipping_fraction": round(float(np.mean(np.abs(x) >= 0.999)), 5) if len(x) else 0.0}
