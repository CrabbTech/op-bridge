"""Stage eight test sounds with the preset options nobody has heard on the Field yet, and say what each should do.

They take all eight synth slots, so this only stages them: install_presets puts them on the Field (in disk mode) and keeps
a copy of what was there. To get your own sounds back, call restore_slot for synth 1 to 8 and install_presets again; the
Field then shows them by slot number instead of by name. Refuses when something is staged already.

    uv run python scripts/stage_test_presets.py

Write what you hear into docs/device.md, and take the matching "unverified" note out of presets.py or sampler.py.
"""
import os
import sys
import tempfile

import numpy as np
import soundfile as sf

from op_bridge import server as srv
from op_bridge.presets import Voice

PLAIN = dict(engine="voltage", knobs=[0.1, 0.0, 0.7, 0.0], lfo_active=False, adsr=[0.0, 0.5, 1.0, 0.1])     # a steady tone, so that only the option is heard
VOICES = {      # play mode, portamento, bend range: what to expect
    1: (("poly", 0.0, 0.0), "a chord sounds whole, nothing glides, and a full pitch bend does nothing or next to nothing"),
    2: (("mono", 0.6, 0.33), "of a chord one note sounds; a second key glides there and strikes anew"),
    3: (("legato", 0.6, 0.66), "as mono, but a key pressed before the last is let go does not strike anew"),
    4: (("unison", 0.0, 1.0), "one key sounds like several voices, and a full pitch bend goes furthest"),
}
SAMPLES = {     # the sample is C4 for half a second, then G4
    6: ("t once", dict(loop=False), "C4 then G4 once, then silence, however long the key is held"),
    7: ("t back", dict(direction="reverse"), "G4 first, then C4"),
    8: ("t loud", dict(gain=2.0, fine_tune=0.5), "6 dB louder than synth 6, and sharp"),
}


def two_notes(path: str, sr: int = 44100) -> str:
    t = np.arange(sr // 2) / sr
    fade = np.minimum(1.0, np.minimum(t, 0.5 - t) / 0.01)
    x = np.concatenate([0.4 * np.sin(2 * np.pi * hz * t) * fade for hz in (261.63, 392.0)]).astype(np.float32)
    sf.write(path, np.stack([x, x], axis=1), sr, subtype="FLOAT")
    return path


def main() -> None:
    staged = srv.list_staged_presets()
    if staged:
        sys.exit(f"{len(staged)} preset(s) are staged already: install or discard them first")
    for slot, ((mode, glide, bend), expect) in VOICES.items():
        srv.author_synth_preset(slot=slot, name=f"t {mode}", fx_active=False, voice=Voice(play_mode=mode, portamento=glide, bend_range=bend), **PLAIN)
        print(f"synth {slot}  {mode:8} {expect}")
    srv.author_synth_preset(slot=5, name="t fazer", fx="fazer", fx_knobs=[0.5, 0.5, 0.6, 0.9], **PLAIN)
    print("synth 5  fazer    the sweep rings, because its feedback is nearly all the way up")
    with tempfile.TemporaryDirectory() as d:
        wav = two_notes(os.path.join(d, "two-notes.wav"))
        for slot, (name, options, expect) in SAMPLES.items():
            srv.author_sampler_preset(slot=slot, wav_path=wav, name=name, root_note="C4", **options)
            print(f"synth {slot}  {name[2:]:8} {expect}")
    print("\nNext: install_presets, then play C4 (and C4 E4 G4, held and overlapping) on each slot.")


if __name__ == "__main__":
    main()
