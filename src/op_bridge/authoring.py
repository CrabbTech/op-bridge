"""Composing a synth preset: a sound of the wanted engine to start from, every setting within what the Field itself writes, and
the check that it is so. The Field plays a preset with any other value as a plain sample. Audio turned into a sampler preset is
in sampler.py."""
from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

from . import presets as P
from .sampler import check_sampler_preset


def check_preset(preset: P.PresetFile) -> list[str]:
    """What makes a file unlike anything the Field writes; empty when nothing does."""
    if preset.kind == "drum":
        return P.check_drum_kit(preset)
    return (check_sampler_preset if preset.engine == "sampler" else P.check_synth)(preset)


def compose_synth_preset(start: P.PresetFile, name: str, fx: str | None = None, lfo: str | None = None, fx_active: bool | None = None, lfo_active: bool | None = None,
                         knobs: Sequence[float | None] | None = None, adsr: Sequence[float | None] | None = None,
                         voice: P.Voice | None = None, fx_knobs: Sequence[float | None] | None = None,
                         lfo_knobs: Sequence[float | None] | None = None) -> tuple[P.PresetFile, dict[str, Any]]:
    """A preset made from another of the same engine, and what there is to say about it. All knobs are fractions of their encoder's range."""
    meta, notes = dict(start.meta), {}
    meta.pop("original_folder", None)           # the Field writes it only on factory and browser items (its own snapshots and imports lack it)
    meta["name"], name_note = P.normalize_preset_name(name)
    if name_note:
        notes["name_truncated"] = name_note
    P.set_block(meta, "fx", fx, fx_active, fx_knobs, notes)
    P.set_block(meta, "lfo", lfo, lfo_active, lfo_knobs, notes)
    if knobs is not None and start.engine == "sampler":
        notes["knobs_left_alone"] = ("a sampler's engine knobs are the region on its own audio, so they stay as they were: move them with set_parameters (engine1-4) "
                                     "once the sound is loaded, or make a new one of your audio with author_sampler_preset")
    elif knobs is not None:
        values = (list(meta.get("knobs") or []) + [0] * 8)[:8]
        P.place(values, list(knobs)[:4], P.RANGES["synth"][start.engine])
        meta["knobs"] = values
    P.set_envelope(meta, adsr, voice, notes)
    meta["mtime"] = float(int(time.time()))
    out = P.PresetFile(form_type=start.form_type, chunks=list(start.chunks), meta=meta)
    problems = check_preset(out)
    if problems:
        raise ValueError("the composed preset does not match the Field's files: " + "; ".join(problems))
    return out, notes
