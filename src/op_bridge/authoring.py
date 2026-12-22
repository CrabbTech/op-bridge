"""Composing a synth preset from what the Field has written, and the last check before any preset file is installed.

The Field rejects a preset whose values it would not have written itself and plays the file as a plain sample instead. So a
preset starts from a file of the wanted engine, and every change stays inside what the Field's own files show (presets.py
keeps those). Audio turned into a sampler preset is in sampler.py."""
from __future__ import annotations

import filecmp
import os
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


def _written_by_the_field(home: str, path: str) -> bool:
    """Whether a staged file is a copy of one the Field wrote (restore_slot stages those). The Field takes its own files back,
    also with an effect that came with a firmware the bridge does not know. What an install put on the Field is in every later
    copy of the disk as well, so the oldest copy says whose it is."""
    kind, size = os.path.basename(os.path.dirname(path)), os.path.getsize(path)
    for folder in P.backup_dirs(home, installed=True):
        if any(os.path.getsize(p) == size and filecmp.cmp(p, path, shallow=False) for p in P.preset_paths(folder, (kind,))):
            return not folder.endswith("-installed")
    return False


def check_staged(home: str) -> list[dict[str, Any]]:
    """The staged files that must not be installed, as {kind, slot, path, problems}; empty when all are fine."""
    bad = []
    for entry in P.staged_presets(home):
        if "error" in entry:
            problems = [entry["error"]]
        else:
            problems = check_preset(P.read_preset(entry["path"]))
            if problems and _written_by_the_field(home, entry["path"]):
                problems = []
        if problems:
            bad.append({**entry, "problems": problems})
    return bad


def compose_synth_preset(home: str, catalog_path: str, engine: str, name: str, fx: str | None = None, lfo: str | None = None,
                         fx_active: bool | None = None, lfo_active: bool | None = None, octave: int | None = None,
                         knobs: Sequence[float | None] | None = None, adsr: Sequence[float | None] | None = None,
                         voice: P.Voice | None = None, fx_knobs: Sequence[float | None] | None = None,
                         lfo_knobs: Sequence[float | None] | None = None, based_on: str | None = None) -> tuple[P.PresetFile, dict[str, Any]]:
    """A preset whose every value lies within what the Field has written, and what each part was taken from.

    The engine block (knobs, envelope, sample) comes from a file of `engine` in the backups: the one called `based_on`, or a
    factory preset. Effect and LFO: presets.set_block. All knobs are fractions of the range the Field's files show for that
    encoder; one they show a single value for keeps it, and is shaped live over CC after loading."""
    src = P.factory_example(home, engine, based_on)
    names = sorted({e["name"] for e in P.catalog_examples(catalog_path, "synth", engine)})
    if not src:
        if based_on is not None and P.factory_example(home, engine):
            raise ValueError(f"no {engine} preset called {based_on!r} in the backups; known: {names}")
        raise ValueError(f"engine {engine!r} has not been seen in a file from this Field; known: {P.known_engine_ids(catalog_path)['synth']}. "
                         "Ask the human to load a factory preset of it into a slot, enter disk mode, and call learn_engines.")
    pf = P.read_preset(src)
    meta = dict(pf.meta)
    # the Field writes original_folder only on factory and browser items (its own snapshots and imports lack it)
    meta.pop("original_folder", None)
    notes: dict[str, Any] = {"engine_from": f"{pf.name} ({os.path.relpath(src, os.path.join(home, 'field-backup'))})"}
    if len(names) > 1:
        notes["other_examples"] = [n for n in names if n != pf.name]
    meta["name"], name_note = P.normalize_preset_name(name)
    if name_note:
        notes["name_truncated"] = name_note
    if octave is not None:
        P.set_octave(meta, octave, notes)
    P.set_block(meta, catalog_path, "fx", fx, fx_active, fx_knobs, notes)
    P.set_block(meta, catalog_path, "lfo", lfo, lfo_active, lfo_knobs, notes)
    if knobs is not None and engine == "sampler":
        # the sampler's four knobs are start, loop in, loop out and end on this file's own audio: positions, not
        # independent parameters, so ranges from other sample files would write regions the Field never does
        notes["knobs_kept_from_example"] = [1, 2, 3, 4]
        notes["hint"] = ("a sampler's engine knobs are the region on the example's audio, kept as the Field wrote it; "
                         "shape them live with set_parameters (engine1-4), or author a new sample with author_sampler_preset")
    elif knobs is not None:
        values = (list(meta.get("knobs") or []) + [0] * 8)[:8]
        reach = 8 if any(P.SYNTH_ENGINES.get(engine, {}).get("shift", [])) else 4
        examples = P.catalog_examples(catalog_path, "synth", engine)
        done, kept = P.place(values, list(knobs)[:reach], P.value_ranges([values, *(e.get("knobs") for e in examples)]))
        meta["knobs"] = values
        notes["knobs_applied_within_observed_range"] = done
        if kept:
            notes["knobs_kept_from_example"] = kept
            notes["hint"] = (f"the Field's {engine} files show one value for those knobs, so they keep it. Shape them live with set_parameters (engine1-4) "
                             "after loading. To set them here, ask the human for two snapshots with the encoders at both ends (human_steps teach_engine), then call learn_engines in disk mode.")
    P.set_envelope(meta, catalog_path, adsr, voice, notes)
    meta["mtime"] = float(int(time.time()))
    out = P.PresetFile(form_type=pf.form_type, chunks=list(pf.chunks), meta=meta)
    problems = check_preset(out)
    if problems:
        raise ValueError("the composed preset does not match the Field's files: " + "; ".join(problems))
    return out, notes
